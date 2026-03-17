import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
# from mamba_ssm import Mamba
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from torcheeg.models.gan.eegfusenet import EEGfuseNet
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import svd
from scipy.spatial.distance import cdist

def compute_pca_basis(X, dim):
    """计算 PCA 子空间基，输出正交矩阵 P (d × dim)"""
    pca = PCA(n_components=dim, svd_solver='full')
    pca.fit(X)
    return pca.components_.T

def gfk_kernel(Ps, Pt):
    """
    手写 GFK: Geodesic Flow Kernel (Gong et al., CVPR 2012)
    输入: Ps, Pt 为两个 PCA 子空间基 (d×k)
    输出: G (d×d)，可作为核矩阵或投影矩阵
    """
    # 确保正交
    Ps, _ = np.linalg.qr(Ps)
    Pt, _ = np.linalg.qr(Pt)

    # 计算正交补空间
    Qs = np.linalg.qr(np.eye(Ps.shape[0]) - Ps @ Ps.T)[0]

    # 子空间主角度
    N = Ps.T @ Pt
    M = Qs.T @ Pt
    U1, S, V1t = svd(N)
    V2, S2, V2t = svd(M)
    V1 = V1t.T
    V2 = V2t.T
    theta = np.arccos(np.clip(S, -1, 1))

    # GFK 核计算 (简化闭式解)
    B1 = U1 @ np.diag(np.sin(2*theta)/(2*theta + 1e-9)) @ U1.T
    B2 = U1 @ np.diag(np.cos(2*theta)/(2*theta + 1e-9)) @ U1.T
    G = Ps @ (B1 + B2) @ Ps.T
    return G

def gfk_transform(Xs, Xt, dim=30):
    """
    用 GFK 得到源域和目标域的域不变投影。
    输出: Xs_new, Xt_new, G (投影后的特征与核矩阵)
    """
    Ps = compute_pca_basis(Xs, dim)
    Pt = compute_pca_basis(Xt, dim)
    G = gfk_kernel(Ps, Pt)
    # 映射源域/目标域特征
    Xs_new = Xs @ G
    Xt_new = Xt @ G
    return Xs_new, Xt_new, G

# ==========================================================
# 2️⃣ mRMR 特征选择 (最小冗余最大相关)
# ==========================================================
def mrmr_select(X, y, k):
    """
    贪心 mRMR: 最大化 I(f; y) - 平均_j∈S I(f; j)
    用互信息近似冗余，计算效率较高。
    返回选择的特征索引和得分。
    """
    X = StandardScaler().fit_transform(X)
    d = X.shape[1]

    # 计算每个特征与标签的互信息 (relevance)
    mi_feat = mutual_info_classif(X, y, discrete_features='auto')
    selected = []
    remaining = list(range(d))
    scores = []

    # 贪心选择
    for _ in range(k):
        best_feat = None
        best_score = -np.inf
        for i in remaining:
            relevance = mi_feat[i]
            if len(selected) == 0:
                redundancy = 0
            else:
                # 用特征间相关性近似冗余
                redundancy = np.mean([abs(np.corrcoef(X[:, i], X[:, j])[0, 1]) for j in selected])
            score = relevance - redundancy
            if score > best_score:
                best_score = score
                best_feat = i
        selected.append(best_feat)
        remaining.remove(best_feat)
        scores.append(best_score)

    return selected, scores

# ==========================================================
# 3️⃣ MEDA 对齐: MMD + 自适应 μ
# ==========================================================
def rbf_mmd2(X, Y, gamma=None):
    """计算 RBF 核的 MMD²"""
    if gamma is None:
        # median heuristic
        D = cdist(np.vstack([X, Y]), np.vstack([X, Y]), 'sqeuclidean')
        median = np.median(D[D > 0])
        gamma = 1.0 / (2 * (median + 1e-8))

    Kxx = rbf_kernel(X, X, gamma=gamma)
    Kyy = rbf_kernel(Y, Y, gamma=gamma)
    Kxy = rbf_kernel(X, Y, gamma=gamma)
    n, m = len(X), len(Y)
    mmd2 = (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1)) \
         + (np.sum(Kyy) - np.trace(Kyy)) / (m * (m - 1)) \
         - 2 * np.sum(Kxy) / (n * m)
    return max(0, mmd2)

def meda_alignment_loss(Xs, ys, Xt, Xt_pseudo=None, gamma=None):
    """
    MEDA: 同时对齐边际与条件分布
    μ = 1 - d_M / (d_M + Σ_c d_c)
    L = (1-μ)*d_M + μ*Σ_c d_c
    """
    # 边际 MMD
    d_M = rbf_mmd2(Xs, Xt, gamma)
    classes = np.unique(ys)
    d_c_sum = 0
    d_c_dict = {}

    for c in classes:
        Xs_c = Xs[ys == c]
        if Xt_pseudo is not None:
            Xt_c = Xt[Xt_pseudo == c]
        else:
            # 启发式：选择离 source 类中心最近的 target 样本
            centroid = Xs_c.mean(0, keepdims=True)
            dist = np.linalg.norm(Xt - centroid, axis=1)
            Xt_c = Xt[np.argsort(dist)[:max(1, len(Xt)//len(classes))]]
        if len(Xs_c) > 1 and len(Xt_c) > 1:
            d_c = rbf_mmd2(Xs_c, Xt_c, gamma)
        else:
            d_c = 0
        d_c_sum += d_c
        d_c_dict[c] = d_c

    μ = 1 - d_M / (d_M + d_c_sum + 1e-8)
    L = (1 - μ) * d_M + μ * d_c_sum
    return L, {"mu": μ, "dM": d_M, "dcs": d_c_dict, "d_c_sum": d_c_sum}

def flatten_if_needed(X):
    """将 [B,C,D] 变为 [B, C*D]，若已是二维则直接返回"""
    if X.ndim == 3:
        B, C, D = X.shape
        return X.reshape(B, C * D)
    elif X.ndim == 2:
        return X
    else:
        raise ValueError(f"输入维度 {X.shape} 不合法，应为 [B,F] 或 [B,C,D].")
# -----------------------------
# time
# -----------------------------
class TimeTransformer(nn.Module):
    # def __init__(self, input_len=128, dim=64, heads=4, depth=2):
    def __init__(self, input_channels=40, input_dim=128, num_classes=2, embed_dim=64, num_heads=4, ff_dim=128):
        super().__init__()
        # self.embed = nn.Linear(input_len, dim)
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=5, padding=2)
        self.cnn = nn.Sequential(
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )
        
        # Positional Encoding
        # self.pos_embedding = nn.Parameter(torch.randn(1, input_dim, embed_dim))
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, input_dim, embed_dim)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        print("check init:", torch.isnan(self.pos_embedding).any(), torch.isinf(self.pos_embedding).any())
        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        # print("check init:", torch.isnan(self.transformer).any(), torch.isinf(self.transformer).any())

        # Classification Head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # shape: [B, embed_dim, 1]
            nn.Flatten()            # shape: [B, embed_dim]
        )
        # self.fc =  nn.Linear(embed_dim, num_classes)

        
    def forward(self, x):
        x = self.conv1(x)
        x = self.cnn(x)  # [B, embed_dim, 128]
        x = x.permute(0, 2, 1)  # [B, 128, embed_dim]
        print("check init 0:", torch.isnan(x).any(), torch.isinf(x).any())
        x = x + self.pos_embedding[:, :x.size(1), :]  # Add positional encoding
        print("check init 1:", torch.isnan(x).any(), torch.isinf(x).any())

        x = self.transformer(x)  # [B, 128, embed_dim]
        x = x.permute(0, 2, 1)  # [B, embed_dim, 128]
        out = self.classifier(x)  # [B, num_classes]
        print("check init 2:", torch.isnan(x).any(), torch.isinf(x).any())

        return out
    
# class TimeTransformer(nn.Module):
#     def __init__(self, input_len=128, dim=64, heads=4, depth=2):
#         super().__init__()
#         self.embed = nn.Linear(input_len, dim)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
#         self.conv = nn.Sequential(
#             nn.Conv1d(40, 20, kernel_size=3, padding=1),  # 降通道或抽象
#             nn.ReLU(),
#             nn.Conv1d(20, 10, kernel_size=3, padding=1),
#             nn.ReLU()
#         )
#         self.fc = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(640, 64)
#         )

#     def forward(self, x):  # x: [B, C, 200]
#         x = self.embed(x)  # [B, C, dim]
#         x = self.transformer(x)  # [B, C, dim]
#         x = self.conv(x)
#         x = self.fc(x)
#         return x

# class TimeMamba(nn.Module):
#     def __init__(self, input_len=200, dim=64, depth=2):
#         super().__init__()
#         self.proj = nn.Linear(input_len, dim)
#         self.mamba_blocks = nn.Sequential(*[Mamba(d_model=dim) for _ in range(depth)])

#     def forward(self, x):  # [B, C, 200]
#         x = self.proj(x)   # [B, C, dim]
#         x = self.mamba_blocks(x)  # [B, C, dim]
#         return x  # [B, C, dim]
    
# -----------------------------
# frequency
# -----------------------------
class FreqMLP(nn.Module):
    def __init__(self, in_dim=160, hidden_dim=64, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):  # [B, C, 4]
        x = x.view(x.shape[0],-1)
        
        return self.net(x)  # [B, C, out_dim]


# -----------------------------
# connectivity
# -----------------------------
class ConnCNNMLP(nn.Module):
    def __init__(self, input_size=40, out_dim=32):
        super(ConnCNNMLP, self).__init__()

        # 2D CNN 提取特征
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # -> [B, 8, 62, 62]
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> [B, 8, 31, 31]

            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # -> [B, 16, 31, 31]
            nn.ReLU(),
            nn.MaxPool2d(2),                             # -> [B, 16, 15, 15]
        )
        l = int(input_size/4)
        # 扁平化 + MLP 分类头
        self.classifier = nn.Sequential(
            nn.Flatten(),                                # -> [B, 16*15*15 = 3600]
            nn.Linear(16 * l * l, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, x):
        # 输入 x: [B, C, C]
        x = x.unsqueeze(1)             # -> [B, 1, C, C]
        x = self.feature_extractor(x) # -> [B, 16, 15, 15]
        x = self.classifier(x)        # -> [B, num_classes]
        return x
    
# class ConnCNNMLP(nn.Module):
#     def __init__(self, channels=62, out_dim=32):
#         super().__init__()
#         self.cnn = nn.Sequential(
#             nn.Conv2d(1, 8, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(8, 16, kernel_size=3, padding=1),
#             nn.ReLU(),
#             nn.AdaptiveAvgPool2d((channels, 1))  # [B, 16, C, 1]
#         )
#         self.mlp = nn.Linear(16, out_dim)
#         self.conv = nn.Sequential(
#             nn.Conv1d(40, 20, kernel_size=3, padding=1),  # 降通道或抽象
#             nn.ReLU(),
#             nn.Conv1d(20, 10, kernel_size=3, padding=1),
#             nn.ReLU()
#         )
#         self.fc = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(160, 32)
#         )

#     def forward(self, x):  # [B, C, C]
#         x = x.unsqueeze(1)  # [B, 1, C, C]
#         x = self.cnn(x)     # [B, 16, C, 1]
#         x = x.squeeze(-1).permute(0, 2, 1)  # [B, C, 16]
#         feat = self.mlp(x)  # [B, C, out_dim]
#         x = self.conv(x)
#         x = self.fc(x)
#         weights = feat.mean(dim=-1, keepdim=True)  # [B, C, 1]
#         return x, weights

class ConnCNNTransformer(nn.Module):
    def __init__(self, channels=62, dim=32, heads=4, depth=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((channels, 1))  # [B, dim, C, 1]
        )
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):  # [B, C, C]
        x = x.unsqueeze(1)  # [B, 1, C, C]
        x = self.cnn(x)     # [B, dim, C, 1]
        x = x.squeeze(-1).permute(0, 2, 1)  # [B, C, dim]
        feat = self.transformer(x)         # [B, C, dim]
        weights = feat.mean(dim=-1, keepdim=True)  # [B, C, 1]
        return feat, weights

# -----------------------------
# classify
# -----------------------------
class SimpleFusionClassifier(nn.Module):
    def __init__(self, D_t=64, D_f=32, D_c=32, hidden_dim=128, num_classes=2):
        super().__init__()
        fusion_dim = D_t + D_f + D_c
        self.fuse_proj = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.ReLU()
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, fusion):
    # def forward(self,time_feat, freq_feat, conn_feat):
        # print(time_feat.shape, freq_feat.shape, conn_feat.shape)
        # fusion = torch.cat([time_feat, freq_feat, conn_feat], dim=-1)  # [B, C, D_t + D_f + D_c]
        fusion = self.fuse_proj(fusion)  # [B, C, hidden]
        # pooled = fusion.mean(dim=1)  # [B, hidden]
        logits = self.classifier(fusion)  # [B, num_classes]
        return logits

class TransformerFusionClassifier(nn.Module):
    def __init__(self, D_t=64, D_f=32, D_c=32, hidden_dim=128, num_classes=2, heads=4, depth=2):
        super().__init__()
        self.fuse_proj = nn.Linear(D_t + D_f + D_c, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, time_feat, freq_feat, conn_feat):
        
        fusion = torch.cat([time_feat, freq_feat, conn_feat], dim=-1)  # [B, C, D_total]
        print(fusion.shape)
        fusion = self.fuse_proj(fusion)  # [B, C, hidden]
        fusion = self.transformer(fusion)  # [B, C, hidden]
        print(fusion.shape)
        pooled = fusion.mean(dim=1)  # [B, hidden]
        print(pooled.shape)
        logits = self.classifier(pooled)  # [B, num_classes]
        return logits
# -----------------------------
# 主体
# -----------------------------
class EEGFeatureModel(nn.Module):
    def __init__(
        self,
        input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False,
    ):
        super().__init__()
        # ====== 时序特征模块 ======
        
        # if use_mamba:
        #     self.time_encoder = TimeMamba(input_len, time_dim)
        # else:
        self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)

        # # ====== 融合分类模块 ======
        # if use_fusion_transformer:
        #     self.classifier = TransformerFusionClassifier(
        #         D_t=time_dim, D_f=freq_dim, D_c=conn_dim,
        #         hidden_dim=hidden_dim, num_classes=num_classes
        #     )
        # else:
        #     self.classifier = SimpleFusionClassifier(
        #         D_t=time_dim, D_f=freq_dim, D_c=conn_dim,
        #         hidden_dim=hidden_dim, num_classes=num_classes
        #     )

    def forward(self, raw_data, freq_data, conn_data):
        """
        raw_data:   [B, C, 200]
        freq_data:  [B, C, 4]
        conn_data:  [B, C, C]
        """
        # 连通性（返回值含权重）
        conn_feat = self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # raw_data = raw_data * conn_weight
        # freq_data = freq_data * conn_weight
        # conn_feat= self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # 时序
        time_feat = self.time_encoder(raw_data)  # [B, C, D_t]
        # 频域
        freq_feat = self.freq_encoder(freq_data)  # [B, C, D_f]

        
        # 通道加权
        # time_feat = time_feat * conn_weight  # [B, C, D_t]
        # freq_feat = freq_feat * conn_weight  # [B, C, D_f]
        

        # 分类
        # logits = self.classifier(time_feat, freq_feat, conn_feat)  # [B, num_classes]

        return time_feat, freq_feat,conn_feat
    
class EEGFusionModel(nn.Module):
    def __init__(self,eegmodel,classfier):
        super().__init__()
        self.featuremodel = eegmodel
        self.classifier = classfier

    def forward(self, raw_data, freq_data, conn_data):
        """
        raw_data:   [B, C, 200]
        freq_data:  [B, C, 4]
        conn_data:  [B, C, C]
        """
        time_feat, freq_feat, conn_feat= self.featuremodel(raw_data, freq_data, conn_data)
        logits = self.classifier(time_feat, freq_feat, conn_feat)  # [B, num_classes]

        return logits


class EEGFusionModel1(nn.Module):
    def __init__(self):
        super().__init__()
        self.featuremodel = EEGFeatureModel(input_len=128,channels=32,time_dim=64,freq_dim=32,conn_dim=32,hidden_dim=128,num_classes=2,use_mamba=False,use_conn_transformer=False)
        self.classifier = SimpleFusionClassifier(D_t=64, D_f=32, D_c=32,hidden_dim=128, num_classes=2)
    def forward(self, raw_data, freq_data, conn_data):
        """
        raw_data:   [B, C, 200]
        freq_data:  [B, C, 4]
        conn_data:  [B, C, C]
        """
        f= self.featuremodel(raw_data, freq_data, conn_data)
        f = torch.cat(f, dim=-1)
        logits = self.classifier(f)  # [B, num_classes]

        return logits


class DDC(nn.Module):
    def __init__(
        self,
        input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False,
    ):
        super().__init__()
        # ====== 时序特征模块 ======
        
        # if use_mamba:
        #     self.time_encoder = TimeMamba(input_len, time_dim)
        # else:
        self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)
        self.classifier = nn.Sequential(nn.Linear(128, 32),
                                        nn.ReLU(),
                                        nn.Linear(32, num_classes))

    def forward(self, raw_data, freq_data, conn_data):
        """
        raw_data:   [B, C, 200]
        freq_data:  [B, C, 4]
        conn_data:  [B, C, C]
        """
        # 连通性（返回值含权重）
        conn_feat = self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # raw_data = raw_data * conn_weight
        # freq_data = freq_data * conn_weight
        conn_feat= self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # 时序
        time_feat = self.time_encoder(raw_data)  # [B, C, D_t]
        # 频域
        freq_feat = self.freq_encoder(freq_data)  # [B, C, D_f]
        fusion = torch.cat([time_feat, freq_feat, conn_feat], dim=-1)
        out = self.classifier(fusion)

        return fusion,out
    
from torch.autograd import Function
class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None

class GRL(nn.Module):
    def __init__(self, lambda_=1.0):
        super(GRL, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversal.apply(x, self.lambda_)
    
class DANN(nn.Module):
    def __init__(self, input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False):
        super().__init__()
        self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)
        self.classifier = nn.Sequential(nn.Linear(128, 32),
                                        nn.ReLU(),
                                        nn.Linear(32, num_classes))

        self.domain_discriminator = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

        self.grl = GRL(lambda_=1.0)

    def forward(self, time_x, freq_x, conn_x, is_target=False):
        ft = self.time_encoder(time_x)
        ff = self.freq_encoder(freq_x)
        fc = self.conn_encoder(conn_x)

        f_all = torch.cat([ft, ff, fc], dim=1)  # [B, 3 * feature_dim]

        class_output = self.classifier(f_all)

        if is_target:  # 在训练阶段传入控制
            f_grl = self.grl(f_all)
            domain_output = self.domain_discriminator(f_grl)
            return class_output, domain_output
        else:
            return class_output
        
class DAN(nn.Module):
    def __init__(self, input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False):
        super().__init__()
        self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)
        self.classifier = nn.Sequential(nn.Linear(128, 32),
                                        nn.ReLU(),
                                        nn.Linear(32, num_classes))

        self.domain_discriminator = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )


    def forward(self, time_x, freq_x, conn_x, is_target=False):
        ft = self.time_encoder(time_x)
        ff = self.freq_encoder(freq_x)
        fc = self.conn_encoder(conn_x)

        f_all = torch.cat([ft, ff, fc], dim=1)  # [B, 3 * feature_dim]

        class_output = self.classifier(f_all)


        return f_all, class_output


class FuseNet(nn.Module):
    def __init__(self, input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False):
        super().__init__()
        # self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)
        self.classifier = nn.Sequential(nn.Linear(128, 32),
                                        nn.ReLU(),
                                        nn.Linear(32, num_classes))
        self.time_encoder = EEGfuseNet(
                            num_electrodes=channels,
                            hid_channels_gru=16,
                            num_layers_gru=1,
                            hid_channels_cnn=1,
                            chunk_size=128
                        )


    def forward(self, time_x, freq_x, conn_x, is_target=False):
        time_x = time_x.unsqueeze(1)
        # print(time_x.shape)
        _,ft = self.time_encoder(time_x)
        ff = self.freq_encoder(freq_x)
        fc = self.conn_encoder(conn_x)
        # print(ft.shape)
        # assert(1==0)
        f_all = torch.cat([ft, ff, fc], dim=1)  # [B, 3 * feature_dim]

        class_output = self.classifier(f_all)


        return f_all, class_output
    

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None

def grad_reverse(x, alpha=1.0):
    return GradReverse.apply(x, alpha)

# 边缘判别器
class MarginalDiscriminator(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 2)  # 源/目标
        )
    def forward(self, x, alpha):
        x = grad_reverse(x, alpha)
        return self.net(x)

# 条件判别器（K类分别处理）
class ConditionalDiscriminator(nn.Module):
    def __init__(self, feat_dim, num_classes):
        super().__init__()
        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feat_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 2)  # 源/目标
            ) for _ in range(num_classes)
        ])
    def forward(self, x, y_pred, alpha):
        x = grad_reverse(x, alpha)
        outputs = []
        y_soft = F.softmax(y_pred, dim=1)
        for i, clf in enumerate(self.classifiers):
            # softmax score 作为权重加权输入
            weight = y_soft[:, i].unsqueeze(1)
            out = clf(x * weight)
            outputs.append(out)
        return outputs  # List of logits, each shape [B, 2]
    
class DAANModel(nn.Module):
    def __init__(self, input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False):
        super().__init__()
        # self.extractor_a = feat_extractor_a
        # self.extractor_b = feat_extractor_b
        # self.extractor_c = feat_extractor_c
        self.extractor_b = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.extractor_c = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.extractor_c = ConnCNNMLP(channels, out_dim=conn_dim)
        self.classifier = nn.Sequential(nn.Linear(128, 32),
                                        nn.ReLU(),
                                        nn.Linear(32, num_classes))
        self.extractor_a = TimeTransformer(input_channels=channels)
        self.marginal_disc = MarginalDiscriminator(128)
        self.cond_disc = ConditionalDiscriminator(128, num_classes)

    def forward(self, x_a, x_b, x_c, alpha=1.0):
        f_a = self.extractor_a(x_a)
        f_b = self.extractor_b(x_b)
        f_c = self.extractor_c(x_c)

        feat = torch.cat([f_a, f_b, f_c], dim=1)
        y_pred = self.classifier(feat)
        
        d_marginal = self.marginal_disc(feat, alpha)
        d_conditional = self.cond_disc(feat, y_pred, alpha)

        return feat, y_pred, d_marginal, d_conditional

# ======= 训练函数 =======
def train_DAAN(model, source_loader, target_loader, optimizer, criterion,device, num_classes, lambda_adv=0.3, epoch=0, max_epoch=50):
    model.train()
    total_loss = 0
    total_cls_loss = 0
    total_domain_loss = 0
    total_cond_loss = 0

    target_iter = iter(target_loader)
    batch_idx=0
    for (src_a, src_b, src_c, labels_s), (tgt_a, tgt_b, tgt_c, _) in zip(source_loader, target_loader):
    #     xs_t, xs_f, xs_c, ys = xs_t.to(device), xs_f.to(device), xs_c.to(device), ys.to(device)
    #     xt_t, xt_f, xt_c = xt_t.to(device), xt_f.to(device), xt_c.to(device)
        
    # for batch_idx, (src_a, src_b, src_c, labels_s) in enumerate(source_loader):
    #     try:
    #         tgt_a, tgt_b, tgt_c = next(target_iter)
    #     except StopIteration:
    #         target_iter = iter(target_loader)
    #         tgt_a, tgt_b, tgt_c = next(target_iter)

    #     # 移动设备
        src_a, src_b, src_c, labels_s = src_a.to(device), src_b.to(device), src_c.to(device), labels_s.to(device)
        tgt_a, tgt_b, tgt_c = tgt_a.to(device), tgt_b.to(device), tgt_c.to(device)

        # 动态调整 alpha（GRL强度）
        p = float(batch_idx + epoch * len(source_loader)) / (max_epoch * len(source_loader))
        alpha = 2. / (1. + np.exp(-10 * p)) - 1

        # 源域预测
        feat_s, y_pred_s, d_marginal_s, d_conditional_s = model(src_a, src_b, src_c, alpha)

        # 目标域特征，用于域判别
        with torch.no_grad():
            # f_a_t = model.extractor_a(tgt_a)
            # f_b_t = model.extractor_b(tgt_b)
            # f_c_t = model.extractor_c(tgt_c)
            # feat_t = torch.cat([f_a_t, f_b_t, f_c_t], dim=1)
            feat_t, y_pred_t, d_marginal_t, d_conditional_t = model(tgt_a, tgt_b, tgt_c)

        # 拼接源目标域特征与标签
        # feat_s = torch.cat([model.extractor_a(src_a), model.extractor_b(src_b), model.extractor_c(src_c)], dim=1)
        feat_all = torch.cat([feat_s, feat_t], dim=0)
        domain_labels = torch.cat([
            torch.zeros(feat_s.size(0), dtype=torch.long),
            torch.ones(feat_t.size(0), dtype=torch.long)
        ]).to(device)

        # 域判别
        d_marginal_all = model.marginal_disc(feat_all, alpha)
        # d_marginal_all = torch.cat([d_marginal_s, d_marginal_t], dim=0)
        d_conditional_all = model.cond_disc(feat_all, torch.cat([y_pred_s, torch.zeros_like(y_pred_t)], dim=0), alpha)

        # 计算分类损失
        loss_cls = criterion(y_pred_s, labels_s)

        # 域判别损失
        loss_domain = criterion(d_marginal_all, domain_labels)

        # 条件判别损失，逐类别加权求和
        loss_cond = 0
        y_soft = F.softmax(torch.cat([y_pred_s, torch.zeros_like(y_pred_s)], dim=0), dim=1)
        for i in range(num_classes):
            domain_pred = d_conditional_all[i]
            domain_label_i = domain_labels
            loss_cond += criterion(domain_pred, domain_label_i)

        # 总损失
        loss = loss_cls + lambda_adv * (loss_domain + loss_cond)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_cls_loss += loss_cls.item()
        total_domain_loss += loss_domain.item()
        total_cond_loss += loss_cond.item()
        batch_idx+=1
    total_cls_loss/=len(source_loader)
    total_domain_loss/=len(source_loader)
    total_cond_loss/=len(source_loader)
    total_loss/=len(source_loader)
    print(f"Epoch {epoch}: Total loss={total_loss:.4f}, Cls loss={total_cls_loss:.4f}, Domain loss={total_domain_loss:.4f}, Cond loss={total_cond_loss:.4f}")
    return 0,0


# ======= 测试函数 =======
def test_DAAN(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    test_preds = []
    test_trues = []
    with torch.no_grad():
        for x_a, x_b, x_c, labels in test_loader:
            x_a, x_b, x_c, labels = x_a.to(device), x_b.to(device), x_c.to(device), labels.to(device)
            _,y_pred, _, _ = model(x_a, x_b, x_c, alpha=0.0)
            pred_label = y_pred.argmax(dim=1)
            test_preds.extend(pred_label.detach().cpu().numpy())
            test_trues.extend(labels.detach().cpu().numpy())
            correct += (pred_label == labels).sum().item()
            total += labels.size(0)
    acc = correct / total
    sklearn_f1 = f1_score(test_trues, test_preds, average='macro')
    martix=confusion_matrix(test_trues,test_preds)
    print(f"Test Accuracy: {acc*100:.2f}%")
    return acc,sklearn_f1,martix


class EEGFeatureModel1(nn.Module):
    def __init__(
        self,
        input_len=128,
        channels=62,
        time_dim=64,
        freq_dim=32,
        conn_dim=32,
        hidden_dim=128,
        num_classes=2,
        use_mamba=False,
        use_conn_transformer=False,
    ):
        super().__init__()
        # ====== 时序特征模块 ======
        
        # if use_mamba:
        #     self.time_encoder = TimeMamba(input_len, time_dim)
        # else:
        self.time_encoder = TimeTransformer(input_channels=channels)

        # ====== 频域特征模块 ======
        self.freq_encoder = FreqMLP(in_dim=(channels*4), out_dim=freq_dim)

        # ====== 连通性特征模块 ======
        if use_conn_transformer:
            self.conn_encoder = ConnCNNTransformer(channels, dim=conn_dim)
        else:
            self.conn_encoder = ConnCNNMLP(channels, out_dim=conn_dim)

        # # ====== 融合分类模块 ======
        # if use_fusion_transformer:
        #     self.classifier = TransformerFusionClassifier(
        #         D_t=time_dim, D_f=freq_dim, D_c=conn_dim,
        #         hidden_dim=hidden_dim, num_classes=num_classes
        #     )
        # else:
        #     self.classifier = SimpleFusionClassifier(
        #         D_t=time_dim, D_f=freq_dim, D_c=conn_dim,
        #         hidden_dim=hidden_dim, num_classes=num_classes
        #     )

    def forward(self, raw_data, freq_data, conn_data):
        """
        raw_data:   [B, C, 200]
        freq_data:  [B, C, 4]
        conn_data:  [B, C, C]
        """
        # 连通性（返回值含权重）
        conn_feat = self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # raw_data = raw_data * conn_weight
        # freq_data = freq_data * conn_weight
        conn_feat= self.conn_encoder(conn_data)  # [B, C, D_c], [B, C, 1]
        # 时序
        # time_feat = self.time_encoder(raw_data)  # [B, C, D_t]
        # time_feat = flatten_if_needed(raw_data)
        # 频域
        freq_feat = self.freq_encoder(freq_data)  # [B, C, D_f]

        
        # 通道加权
        # time_feat = time_feat * conn_weight  # [B, C, D_t]
        # freq_feat = freq_feat * conn_weight  # [B, C, D_f]
        

        # 分类
        # logits = self.classifier(time_feat, freq_feat, conn_feat)  # [B, num_classes]

        return time_feat, freq_feat,conn_feat