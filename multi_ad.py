# ====== 模块导入 ======
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np
from tqdm import tqdm
# ====== 模型定义 ======
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
import math

def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)

    total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
    total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    return sum(kernel_val)

def mmd_loss(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """
    source: [B, D]
    target: [B, D]
    """

    B = source.size(0)
    total = torch.cat([source, target], dim=0)  # [2B, D]

    # 更稳定的 pairwise distance（不用 expand）
    dist = torch.cdist(total, total, p=2) ** 2  # [2B, 2B]

    # 自适应带宽（更稳定）
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.median(dist.detach())

    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = [torch.exp(-dist / bw) for bw in bandwidth_list]
    kernel = sum(kernel_val)

    XX = kernel[:B, :B]
    YY = kernel[B:, B:]
    XY = kernel[:B, B:]
    YX = kernel[B:, :B]

    loss = XX.mean() + YY.mean() - XY.mean() - YX.mean()
    return loss

def coral_loss(source, target):
    d = source.size(1)

    # 计算协方差
    source_c = source - torch.mean(source, dim=0, keepdim=True)
    target_c = target - torch.mean(target, dim=0, keepdim=True)

    cov_s = (source_c.t() @ source_c) / (source.size(0) - 1)
    cov_t = (target_c.t() @ target_c) / (target.size(0) - 1)

    loss = torch.mean((cov_s - cov_t) ** 2)
    loss = loss / (4 * d * d)
    return loss

def flatten_if_needed(X: torch.Tensor):
    if X.dim() == 3:
        return X.reshape(X.size(0), -1)
    elif X.dim() == 2:
        return X
    else:
        raise ValueError(f"Invalid shape {tuple(X.shape)}: expected [B,F] or [B,C,D].")

# ==========================================================
# 🔹 1) Grassmann 流形投影 + GFK 核 (Torch 版)
# ==========================================================
def compute_pca_basis(X, dim):
    """计算 PCA 子空间基 (Torch)"""
    X = X - X.mean(0, keepdim=True)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return Vh[:dim].T  # shape [d, dim]
    
def gfk_kernel(Ps, Pt):
    """Torch 实现的 GFK 核 (简化版)"""
    Qs = torch.linalg.qr(torch.eye(Ps.size(0), device=Ps.device) - Ps @ Ps.T)[0]
    N = Ps.T @ Pt
    M = Qs.T @ Pt
    U1, S, V1t = torch.linalg.svd(N)
    V1 = V1t.T
    theta = torch.arccos(torch.clamp(S, -1.0, 1.0))
    B1 = U1 @ torch.diag(torch.sin(2*theta)/(2*theta + 1e-9)) @ U1.T
    B2 = U1 @ torch.diag(torch.cos(2*theta)/(2*theta + 1e-9)) @ U1.T
    G = Ps @ (B1 + B2) @ Ps.T
    return G

def gfk_transform(Xs, Xt, dim=30):
    """GFK 域不变映射"""
    Xs = flatten_if_needed(Xs)
    Xt = flatten_if_needed(Xt)
    Ps = compute_pca_basis(Xs, dim)
    Pt = compute_pca_basis(Xt, dim)
    G = gfk_kernel(Ps, Pt)
    Xs_new = Xs @ G
    Xt_new = Xt @ G
    return Xs_new, Xt_new, G

# ==========================================================
# 🔹 2) mRMR 特征选择 (Torch 近似)
# ==========================================================
def mrmr_select(X, y, k):
    """
    Torch 版 mRMR 近似：
    relevance ≈ MI(Xi, y)；冗余 ≈ mean(|corr(Xi, Xj)|)
    """
    X = flatten_if_needed(X)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y = y.long()

    d = X.size(1)
    selected, scores = [], []
    # 互信息近似：基于离散化
    y_ = y - y.min()
    n_class = int(y_.max().item() + 1)

    def mutual_info(x, y):
        x_d = torch.bucketize(x, torch.quantile(x, torch.linspace(0,1,11,device=x.device)))
        joint = torch.zeros((x_d.max()+1, n_class), device=x.device)
        for i in range(x.size(0)):
            joint[x_d[i], y_[i]] += 1
        joint /= x.size(0)
        px = joint.sum(1, keepdim=True)
        py = joint.sum(0, keepdim=True)
        mi = (joint * torch.log((joint + 1e-12)/(px@py + 1e-12))).nansum()
        return mi

    mi_feat = torch.tensor([mutual_info(X[:,i], y_) for i in range(d)], device=X.device)

    for _ in range(k):
        best_feat, best_score = None, -1e9
        for i in range(d):
            if i in selected: continue
            relevance = mi_feat[i]
            if len(selected)==0:
                redundancy = 0.
            else:
                corr = torch.abs(torch.corrcoef(torch.cat([X[:,i:i+1], X[:,selected]],1).T))[0,1:].mean()
                redundancy = corr
            score = relevance - redundancy
            if score > best_score:
                best_score, best_feat = score, i
        selected.append(best_feat)
        scores.append(best_score.item())

    return selected, scores

# ==========================================================
# 🔹 3) MEDA-style 对齐 (Torch 实现，可反传)
# ==========================================================
def rbf_mmd2(X, Y, gamma=None):
    """Torch 实现的 MMD²"""
    X, Y = flatten_if_needed(X), flatten_if_needed(Y)
    if gamma is None:
        with torch.no_grad():
            D = torch.cdist(torch.cat([X, Y]), torch.cat([X, Y]), p=2).pow(2)
            median = torch.median(D[D>0])
            gamma = 1.0 / (2*median + 1e-9)
    Kxx = torch.exp(-gamma*torch.cdist(X, X, p=2).pow(2))
    Kyy = torch.exp(-gamma*torch.cdist(Y, Y, p=2).pow(2))
    Kxy = torch.exp(-gamma*torch.cdist(X, Y, p=2).pow(2))
    n, m = X.size(0), Y.size(0)
    loss = (Kxx.sum() - Kxx.trace())/(n*(n-1)+1e-9) \
         + (Kyy.sum() - Kyy.trace())/(m*(m-1)+1e-9) \
         - 2*Kxy.mean()
    return torch.relu(loss)

def meda_alignment_loss(Xs, ys, Xt, Xt_pseudo=None, gamma=None):
    """Torch 实现 MEDA 损失 (边际+条件 + 自适应 μ)"""
    Xs, Xt = flatten_if_needed(Xs), flatten_if_needed(Xt)
    ys = ys.long()
    dM = rbf_mmd2(Xs, Xt, gamma)
    d_c_sum = torch.tensor(0.0, device=Xs.device)
    dcs = {}
    classes = ys.unique()
    for c in classes:
        Xs_c = Xs[ys==c]
        if Xt_pseudo is not None:
            Xt_c = Xt[Xt_pseudo==c]
        else:
            # 选取距离 source 类中心最近的一部分 target
            centroid = Xs_c.mean(0, keepdim=True)
            dist = torch.norm(Xt - centroid, dim=1)
            k_sel = max(1, Xt.size(0)//len(classes))
            Xt_c = Xt[dist.topk(k_sel, largest=False).indices]
        if Xs_c.size(0)>1 and Xt_c.size(0)>1:
            d_c = rbf_mmd2(Xs_c, Xt_c, gamma)
        else:
            d_c = torch.tensor(0.0, device=Xs.device)
        dcs[int(c.item())] = d_c.item()
        d_c_sum += d_c
    mu = 1 - dM / (dM + d_c_sum + 1e-9)
    L = (1 - mu)*dM + mu*d_c_sum
    return L, {"mu": mu.item(), "dM": dM.item(), "dcs": dcs, "d_c_sum": d_c_sum.item()}

class SourceDomainWeightNet(nn.Module):
    def __init__(self, num_sources):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_sources))  # 初始全1，可学习
    
    def forward(self):
        # 输出 soft 权重，保证和为1
        return torch.softmax(self.weights, dim=0)

class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None
class CDANLoss(nn.Module):
    def __init__(self, domain_discriminator, entropy_conditioning=False):
        super(CDANLoss, self).__init__()
        self.domain_discriminator = domain_discriminator
        self.entropy_conditioning = entropy_conditioning
        self.bce = nn.BCELoss()

    def forward(self, f, y_pred, domain_label):
        # f: [B, D]      特征
        # y_pred: [B, C] softmax
        # domain_label: 1 for source, 0 for target

        # 张量积：f ⊗ y_pred
        op = torch.bmm(y_pred.unsqueeze(2), f.unsqueeze(1))  # [B, C, D]
        op = op.view(f.size(0), -1)  # [B, C*D]
        op = GradientReversal.apply(op, 1.0)
        d_pred = self.domain_discriminator(op)
        # pred_label = d_pred.argmax(dim=1)
        # 域标签
        d_label = torch.ones_like(d_pred) if domain_label == 1 else torch.zeros_like(d_pred)

        # 损失计算
        loss = self.bce(d_pred, d_label)
        return loss
    
class DomainDiscriminator(nn.Module):
    def __init__(self, in_dim=256, hidden=64):
        super(DomainDiscriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)
    
def contrastive_loss(anchor, positive, temperature=0.07):
    """
    支持 anchor 和 positive 数量不等的 class-wise 对比损失。
    anchor: [N, D] 来自源域
    positive: [M, D] 来自目标域（同一类）
    """
    # L2 normalize
    anchor = F.normalize(anchor, dim=1)  # [N, D]
    positive = F.normalize(positive, dim=1)  # [M, D]

    # 计算 anchor 与所有 positive 的相似度矩阵 [N, M]
    logits = torch.matmul(anchor, positive.T) / temperature  # [N, M]

    # 对每个 anchor，它的所有 positive 都是正样本：做 softmax
    # 构造 label：目标是最大化每行的 softmax 最大值
    labels = torch.arange(logits.size(0), device=logits.device)

    # 使用 cross_entropy 需要 square logits（N=M），所以不能用
    # 改为对每个 anchor 的 positive 相似度做 logsumexp-style 对比损失
    # 方法：使用 log-softmax + mean NLL（每个 anchor 应该对某个 positive 高分）

    log_prob = F.log_softmax(logits, dim=1)  # [N, M]
    loss = -log_prob.max(dim=1)[0].mean()  # 选择与 anchor 最接近的 positive 分数最大化

    return loss

def get_all_data_from_dataloader(dataloader):
    all_x = []
    all_y = []
    all_z = []
    all_labels = []

    for x,y,z, label in dataloader:
        all_x.append(x)
        all_y.append(y)
        all_z.append(z)
        all_labels.append(label)

    all_x = torch.cat(all_x, dim=0)
    all_y = torch.cat(all_y, dim=0)
    all_z = torch.cat(all_z, dim=0)

    all_labels = torch.cat(all_labels, dim=0)

    return all_x,all_y,all_z,all_labels

def select_representative_samples(data, n=100, pca_components=50, random_state=42):
    """
    参数：
        data: numpy array，形状为 [num_samples, channel, dim]
        n: 每类中选出的代表样本数
        pca_components: PCA降维后的维度
    返回：
        selected_indices_dict: 字典，key为类别，value为该类代表性样本的索引列表
    """
    num_samples, channel, dim = data.shape
    flattened = data.reshape(num_samples, -1)  # [num_samples, channel * dim]

    # 归一化
    scaler = StandardScaler()
    scaled = scaler.fit_transform(flattened)

    # PCA降维
    if scaled.shape[1] > pca_components:
        pca = PCA(n_components=pca_components, random_state=random_state)
        reduced = pca.fit_transform(scaled)
    else:
        reduced = scaled  # 特征数不高时可略过降维

    # KMeans 聚类为 2 类
    kmeans = KMeans(n_clusters=2, random_state=random_state)
    cluster_labels = kmeans.fit_predict(reduced)

    # 选择每类中最靠近聚类中心的 n 个样本
    selected_indices_dict = {}
    for cluster_id in [0, 1]:
        cluster_idx = np.where(cluster_labels == cluster_id)[0]
        cluster_features = reduced[cluster_idx]

        center = kmeans.cluster_centers_[cluster_id]
        distances = cdist(cluster_features, [center], metric='euclidean').flatten()

        select_n = min(n, len(cluster_idx))
        top_n_indices = cluster_idx[np.argsort(distances)[:select_n]]
        selected_indices_dict[cluster_id] = top_n_indices.tolist()

    return selected_indices_dict

class Classifier(nn.Module):
    def __init__(self, feature_dim=128, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(feature_dim, 32)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32, num_classes)
    def forward(self, x):
        x =self.fc(x)
        x = self.relu(x)
        x = self.fc1(x)
        return x

# ====== 多阶矩匹配（MMM）损失函数 ======
def moment_matching_loss(source_feats, target_feats):
    # 一阶（均值）对齐
    loss_mean = F.mse_loss(source_feats.mean(dim=0), target_feats.mean(dim=0))

    # 二阶（协方差）对齐
    def compute_cov(x):
        x = x - x.mean(dim=0)
        return x.T @ x / (x.size(0) - 1 + 1e-5)

    cov_s = compute_cov(source_feats)
    cov_t = compute_cov(target_feats)
    loss_cov = F.mse_loss(cov_s, cov_t)

    return loss_mean + loss_cov




def evaluate_MMM(encoder, classifiers, target_loader, device='cuda'):
    encoder.eval()
    for clf in classifiers:
        clf.eval()

    y_true = []
    y_preds_group = [[] for _ in classifiers]

    with torch.no_grad():
        for s_time,s_de,s_plv,s_label in target_loader:
            s_time,s_de,s_plv,s_label=s_time.to(device),s_de.to(device),s_plv.to(device),s_label.to(device)
            f = encoder(s_time,s_de,s_plv)
            f = torch.cat(f, dim=-1)
            for i, clf in enumerate(classifiers):
                # logits = clf(s_time,s_de,s_plv)
                logits = clf(f)
                preds = torch.argmax(logits, dim=1)
                y_preds_group[i].extend(preds.cpu().numpy())
            y_true.extend(s_label.cpu().numpy())

    y_true = np.array(y_true)
    results = {}

    for i, y_pred in enumerate(y_preds_group):
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')
        cm = confusion_matrix(y_true, y_pred)
        results[f'Classifier_{i}'] = {
            'accuracy': acc,
            'macro_f1': f1,
            'confusion_matrix': cm
        }

    return results

CONF_THRESH = 0.85
def sharpen_probs(probs, T=0.5):
    sharp_probs = probs ** (1.0 / T)
    sharp_probs = sharp_probs / sharp_probs.sum(dim=1, keepdim=True)
    return sharp_probs

def margin_score(logits):
    probs = F.softmax(logits, dim=1)          # [B, C]
    top2 = torch.topk(probs, 2, dim=1)[0]      # [B, 2]
    margin = top2[:, 0] - top2[:, 1]           # [B]
    return margin

def compute_dynamic_weights(losses, eps=1e-6, mode="inverse"):
    losses = np.array(losses)
    if mode == "inverse":
        inv = 1.0 / (losses + eps)
        weights = inv / inv.sum()
    elif mode == "softmax":
        exp_losses = np.exp(-losses)
        weights = exp_losses / exp_losses.sum()
    else:
        raise ValueError("Invalid mode")
    return weights.tolist()


def train_MMM(encoder, classifiers, source_loaders, target_loader,
              encoder_optimizer, classifier_optimizers,weight,weight_cls,test_num,
              num_epochs=10, lambda_mmm=0.5, device='cuda'):
    criterion = torch.nn.CrossEntropyLoss(reduction="mean")
    encoder.train()
    for clf in classifiers:
        # clf = clf.to(device)
        clf.train()
    target_iter = iter(target_loader)
    num_target_samples = len(target_loader.dataset)  # 或 len(target_dataset)
    exp3_obj = Exp3S(num_arms=num_target_samples, device=device,eta=0.2, epsilon=0.05)
    weight_net = SourceDomainWeightNet(num_sources=len(source_loaders))
    optimizer_weight_net = torch.optim.Adam(weight_net.parameters(), lr=1e-3)
    # domain_weights.train()
    max_f1=0
    for epoch in range(num_epochs):
        cls_loss_list = []
        mmm_loss_list = []
        if epoch == 0:
            torch.save(encoder.state_dict(), '/data0/lyt/emotion/MSDA_model/encoder_ini.pth')
        for j,loader in enumerate(tqdm(source_loaders)):
            # select_f_t,select_f_l = get_adaptive_target_samples(encoder,classifiers[j],target_loader,device,epoch,max_epoch=40,min_ratio=0.1,max_ratio=1)
            select_f_t,select_f_l = get_adaptive_target_samples_bandit(encoder, classifiers[j], target_loader, device,exp3_obj, epoch, max_epoch=40)
            encoder.train()
            classifiers[j].train()
            select_f_t = select_f_t.detach()
            # try:
            #     t_time,t_de,t_plv,t_label = next(target_iter)
            # except StopIteration:
            #     target_iter = iter(target_loader)
            #     t_time,t_de,t_plv,t_label = next(target_iter)
            # t_time,t_de,t_plv,t_label = t_time.to(device),t_de.to(device),t_plv.to(device),t_label.to(device)
            # with torch.no_grad():
            #     f_t = encoder(t_time,t_de,t_plv)
            #     f_t = torch.cat(f_t, dim=-1)

            #     logits_t = classifiers[j](f_t)
            #     probs = F.softmax(logits_t, dim=1)  # 使用第 j 个源的分类器

            #     conf, pseudo_labels = torch.max(probs, dim=1)
            #     mask = conf >= CONF_THRESH
            #     f_t_highconf = f_t[mask]
            #     pseudo_labels_highconf = pseudo_labels[mask]

            total_cls_loss = 0
            total_mmm_loss = 0

            # Step 2: 对每个源组做前向 + 计算分类损失 + MMM损失
            num=0
            for i, (s_time,s_de,s_plv,s_label) in enumerate(loader):
                encoder_optimizer.zero_grad()
                # optimizer_weight_net.zero_grad()
                # domain_optimizer.zero_grad()
                classifier_optimizers[j].zero_grad()


                s_time,s_de,s_plv,s_label=s_time.to(device),s_de.to(device),s_plv.to(device),s_label.to(device)

                # with torch.no_grad():
                for name, param in encoder.named_parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        print(f"NaN or Inf in encoder param {name} at epoch {epoch}")
                f_s = encoder(s_time,s_de,s_plv)
                f_s = torch.cat(f_s, dim=-1)
                # if torch.isnan(s_time).any():
                #     print("NaN detected in time")
                #     assert(1==0)
                #     continue
                # if torch.isnan(s_de).any():
                #     print("NaN detected in de")
                #     assert(1==0)
                #     continue
                # if torch.isnan(s_plv).any():
                #     print("NaN detected in plv")
                #     assert(1==0)
                #     continue
                # if torch.isnan(f_s).any():
                #     print("NaN detected in f_s")
                #     assert(1==0)
                #     continue
                # y_pred = classifiers[j](f_s.detach())
                y_pred = classifiers[j](f_s)
                # if torch.isnan(y_pred).any() or torch.isinf(y_pred).any():
                #     print(f"NaN or Inf detected in y_pred at epoch {epoch}, batch {i}")
                #     print(f"f_s stats: min={f_s.min().item()}, max={f_s.max().item()}, mean={f_s.mean().item()}")
                #     assert(1==0)
                # y_pred = classifiers[i](s_time,s_de,s_plv)
                cls_loss = criterion(y_pred, s_label)
                # if torch.isnan(cls_loss):
                #     print("NaN in cls_loss")
                #     print("s_label:", s_label)
                #     print("y_pred:", y_pred)
                #     assert(1==0)
                #     continue
                # margin_s = margin_score(y_pred)
                # margin_t = margin_score(logits_t)

                # loss_margin = F.mse_loss(margin_s.mean(), margin_t.mean())

                mmm_loss = 0.0
                flag=0
                # if epoch >=5:
                #     for c in range(2):
                #         s_mask = s_label == c
                #         t_mask = pseudo_labels_highconf == c
                #         if s_mask.sum().item() == 0 or t_mask.sum().item() == 0:
                #             continue
                #         flag=1
                #         f_s_c = f_s[s_mask]
                #         f_t_c = f_t_highconf[t_mask]
                #         # mmm_loss += moment_matching_loss(f_s_c, f_t_c)
                #         mmm_loss += contrastive_loss(f_s_c, f_t_c)
                #     # mmm_loss = mmm_loss*weight[j]*lambda_mmm
                # # else:
                # #     flag=1
                # print(select_f_t.shape)
                mmm_loss += mmd_loss(f_s, select_f_t)
                # mmm_loss += coral_loss(f_s, select_f_t)
                # mmm_loss += moment_matching_loss(f_s, select_f_t)
                # mmm_loss += moment_matching_loss(f_s, f_t)
                # if torch.isnan(mmm_loss):
                #     print("NaN in MMM loss. Skipping.")
                #     continue
                # if math.isnan(weight[j]) or math.isnan(weight_cls[j]):
                #     print("NaN in weight. Skipping.")
                #     continue
                mmm_loss = mmm_loss*weight[j]*lambda_mmm
                cls_loss = cls_loss*weight_cls[j]

                # loss = cls_loss + mmm_loss
                loss = cls_loss

                total_mmm_loss += mmm_loss.item()
                total_cls_loss += cls_loss.item()
                # total_adv_loss += adv_loss.item()
                # before = encoder.time_encoder.conv1.weight.clone().detach().cpu()
                loss.backward()
                
                # classifier_optimizers[1].step()
                encoder_optimizer.step()

                classifier_optimizers[j].step()

            total_cls_loss /= len(source_loaders[j])
            total_mmm_loss /= len(source_loaders[j])
            cls_loss_list.append(total_cls_loss)
            mmm_loss_list.append(total_mmm_loss)

            # total_adv_loss /= len(source_loaders[j])

            # total_loss = total_cls_loss

            
            print(f"loader {j}/{len(source_loaders)} | Cls Loss: {total_cls_loss:.4f} | MMM Loss: {total_mmm_loss:.4f}")
        results = evaluate_MMM(encoder,classifiers,target_loader,device)
        # weight_cls = compute_dynamic_weights(cls_loss_list, mode="inverse")  # 分类损失小的权重大
        # weight = compute_dynamic_weights(mmm_loss_list, mode="inverse")
        # results = evaluate_weighted_vote(encoder,classifiers,target_loader,domain_weights=[1,3.5,1,1,1],device=device)
        # results = evaluate_MMM(encoder,classifiers,source_loaders[1],device)
        sen = "Epoch {}:Cls Loss: {}, MMM Loss: {}".format(epoch,total_cls_loss,total_mmm_loss)
        with open('result/no_cluster_deap/mmd_{}.txt'.format(test_num),'a') as f:
            if epoch==0:
                f.write('\n\n')
            f.write(sen+'\n')
            for i in range(len(classifier_optimizers)):
                x=results[f'Classifier_{i}']
                if max_f1<x['macro_f1']:
                    max_f1=x['macro_f1']
                    torch.save(encoder.state_dict(), '/data0/lyt/emotion/MSDA_model/encoder_best.pth')
                        
                # print(i,x)
                f.write("Group {}: acc: {}, f1: {}, mat: {}\n".format(i,x['accuracy'],x['macro_f1'],x['confusion_matrix']))
            # x=results['WeightedVoting']
            # f.write("all: acc: {}, f1: {}, mat: {}\n".format(x['accuracy'],x['macro_f1'],x['confusion_matrix']))
            f.write('\n')
        # assert(1==0)

    return encoder, classifiers

def get_adaptive_target_samples(
    encoder, classifier, target_loader, device,
    epoch, max_epoch=20, min_ratio=0.1, max_ratio=1.0,
    conf_threshold=0.7  # ✅ 新增：置信度下限
):
    encoder.eval()
    classifier.eval()

    all_features, all_probs = [], []

    with torch.no_grad():
        for t_time, t_de, t_plv, _ in target_loader:
            t_time, t_de, t_plv = t_time.to(device), t_de.to(device), t_plv.to(device)
            f_t = encoder(t_time, t_de, t_plv)
            f_t = torch.cat(f_t, dim=-1)  # 拼接多模态特征
            logits = classifier(f_t)
            probs = F.softmax(logits, dim=1)

            all_features.append(f_t)
            all_probs.append(probs)

    features_all = torch.cat(all_features, dim=0)               # [N, D]
    probs_all = torch.cat(all_probs, dim=0)                     # [N, C]
    conf, pseudo_labels = torch.max(probs_all, dim=1)          # [N]

    # ✅ 自适应比例
    ratio = min_ratio + (max_ratio - min_ratio) * (epoch / max_epoch)
    ratio = min(max(ratio, min_ratio), max_ratio)

    conf_threshold = 0.7 - (epoch / max_epoch) * (0.7-0.55)

    # ✅ Step 1: 尝试置信度过滤
    valid_mask = conf >= conf_threshold
    filtered_features = features_all[valid_mask]
    filtered_labels = pseudo_labels[valid_mask]
    filtered_conf = conf[valid_mask]

    if len(filtered_conf) == 0:
        # ⚠️ 没有样本通过置信度阈值，回退为 top 10%
        print("⚠️ No samples passed confidence threshold. Falling back to top-10% of all.")
        sorted_conf, indices = torch.sort(conf, descending=True)
        fallback_K = int(0.1 * len(conf)) # 至少取一个
        selected_idx = indices[:fallback_K]

        selected_features = features_all[selected_idx]
        selected_pseudo_labels = pseudo_labels[selected_idx]
    else:
        # ✅ Step 2: 正常挑选 top-K
        sorted_conf, indices = torch.sort(filtered_conf, descending=True)
        K = int(ratio * len(filtered_conf))
        selected_idx = indices[:K]

        selected_features = filtered_features[selected_idx]
        selected_pseudo_labels = filtered_labels[selected_idx]
    # sorted_conf, indices = torch.sort(features_all, descending=True)
    # K = int(ratio * len(features_all))
    # selected_idx = indices[:K]

    # selected_features = features_all[selected_idx]
    # selected_pseudo_labels = pseudo_labels[selected_idx]
    return selected_features.detach(), selected_pseudo_labels.detach()



@torch.no_grad()
def evaluate_domain_discriminator_accuracy(encoder, discriminator, classfier,source_loader, target_loader, device):
    encoder.eval()
    discriminator.eval()
    classfier.eval()
    total_correct = 0
    total_samples = 0

    # 遍历源域数据（label = 0）
    num=0
    for s_time, s_de, s_plv, _ in source_loader:
        s_time, s_de, s_plv = s_time.to(device), s_de.to(device), s_plv.to(device)
        f_s = encoder(s_time, s_de, s_plv)
        f_s = torch.cat(f_s, dim=-1)
        s_label = torch.zeros(f_s.size(0), dtype=torch.long).to(device)
        y_pred = classfier(f_s)
        p_s = F.softmax(y_pred, dim=1)
        op = torch.bmm(p_s.unsqueeze(2), f_s.unsqueeze(1))  # [B, C, D]
        op = op.view(f_s.size(0), -1)
        d_pred = discriminator(op)
        s_label = s_label.view(-1, 1).float() 
        # print(d_pred.shape,s_label.shape)
        # assert(1==0)
        pred_label = (d_pred > 0.5).float()  # 预测标签：0 or 1
        total_correct += (pred_label == s_label).sum().item()
        total_samples += f_s.size(0)
        num+=1

    # 遍历目标域数据（label = 1）
    for t_time, t_de, t_plv, _ in target_loader:
        if num==0:
            break
        t_time, t_de, t_plv = t_time.to(device), t_de.to(device), t_plv.to(device)
        f_t = encoder(t_time, t_de, t_plv)
        f_t = torch.cat(f_t, dim=-1)
        t_label = torch.ones(f_t.size(0), dtype=torch.long).to(device)
        y_pred = classfier(f_t)
        p_t = F.softmax(y_pred, dim=1)
        op = torch.bmm(p_t.unsqueeze(2), f_t.unsqueeze(1))  # [B, C, D]
        op = op.view(f_t.size(0), -1)
        d_pred = discriminator(op)
        pred_label = (d_pred > 0.5).float()  # 预测标签：0 or 1
        t_label = t_label.view(-1, 1).float() 
        total_correct += (pred_label == t_label).sum().item()
        total_samples += f_t.size(0)
        num-=1

    accuracy = total_correct / total_samples
    return accuracy

def evaluate_weighted_vote(
    encoder, classifiers, target_loader, domain_weights, device='cuda',
    num_classes=2
):
    encoder.eval()
    for clf in classifiers:
        clf.eval()
    # if weight_net is not None:
    #     weight_net.eval()

    y_true = []
    y_preds_group = [[] for _ in classifiers]
    y_pred_vote = []

    # 获取权重
    # if weight_net is not None:
    #     with torch.no_grad():
    #         domain_weights = weight_net().detach().to(device)  # [S]
    #         domain_weights = torch.softmax(domain_weights, dim=0)
    # else:
    #     domain_weights = torch.ones(len(classifiers), device=device) / len(classifiers)

    with torch.no_grad():
        for s_time, s_de, s_plv, s_label in target_loader:
            s_time, s_de, s_plv, s_label = s_time.to(device), s_de.to(device), s_plv.to(device), s_label.to(device)
            f = encoder(s_time, s_de, s_plv)
            f = torch.cat(f, dim=-1)

            batch_size = f.size(0)
            all_preds = []

            for i, clf in enumerate(classifiers):
                logits = clf(f)
                preds = torch.argmax(logits, dim=1)  # [B]
                all_preds.append(preds)  # S 个 [B]
                y_preds_group[i].extend(preds.cpu().numpy())

            all_preds = torch.stack(all_preds, dim=0)  # [S, B]

            # -------- 加权投票 --------
            vote_preds = []
            for b in range(batch_size):
                votes = all_preds[:, b]  # [S]
                weighted_counts = torch.zeros(num_classes, device=device)
                for s in range(len(classifiers)):
                    label = votes[s].item()
                    weighted_counts[label] += domain_weights[s]
                final_label = torch.argmax(weighted_counts)
                vote_preds.append(final_label)
            y_pred_vote.extend([p.item() for p in vote_preds])
            y_true.extend(s_label.cpu().numpy())

    # --- 汇总评估 ---
    y_true = np.array(y_true)
    results = {}

    # 每个分类器的结果
    for i, y_pred in enumerate(y_preds_group):
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro')
        cm = confusion_matrix(y_true, y_pred)
        results[f'Classifier_{i}'] = {
            'accuracy': acc,
            'macro_f1': f1,
            'confusion_matrix': cm
        }

    # 加权投票结果
    acc = accuracy_score(y_true, y_pred_vote)
    f1 = f1_score(y_true, y_pred_vote, average='macro')
    cm = confusion_matrix(y_true, y_pred_vote)
    results['WeightedVoting'] = {
        'accuracy': acc,
        'macro_f1': f1,
        'confusion_matrix': cm
    }

    return results


class Exp3S:
    def __init__(self, num_arms, device,eta=0.2, epsilon=0.05):
        self.num_arms = num_arms
        self.eta = eta
        self.epsilon = epsilon
        self.device = device
        self.weights = torch.zeros(num_arms, device=self.device)
        self.probs = torch.ones(num_arms, device=self.device) / num_arms

    def update_probs(self):
        exp_w = torch.exp(self.weights - self.weights.max())  # 数值稳定
        softmax_probs = exp_w / exp_w.sum()

        self.probs = (1 - self.epsilon) * softmax_probs + self.epsilon / self.num_arms
        self.probs = torch.clamp(self.probs, min=1e-8)  # 防止0概率
        self.probs = self.probs / self.probs.sum()  # 确保归一化

        if torch.isnan(self.probs).any() or torch.isinf(self.probs).any():
            print("⚠️ probs contain nan/inf, resetting to uniform.")
            self.probs = torch.ones(self.num_arms, device=self.device) / self.num_arms

    def select(self, k):
        self.update_probs()
        selected = torch.multinomial(self.probs, k, replacement=False)
        return selected

    def update(self, selected_idx, rewards):
        for idx, r in zip(selected_idx, rewards):
            pi = self.probs[idx].item()
            delta = self.eta * r / (pi + 1e-8)
            delta = torch.clamp(delta, -10.0, 10.0)  # 防止权重爆炸
            self.weights[idx] += delta

def get_adaptive_target_samples_bandit(
    encoder, classifier, target_loader, device,
    exp3_obj, epoch, max_epoch=20, min_ratio=0.1, max_ratio=1.0
):
    encoder.eval()
    classifier.eval()

    all_features, all_probs = [], []

    with torch.no_grad():
        for t_time, t_de, t_plv, _ in target_loader:
            t_time, t_de, t_plv = t_time.to(device), t_de.to(device), t_plv.to(device)
            f_t = encoder(t_time, t_de, t_plv)
            f_t = torch.cat(f_t, dim=-1)
            logits = classifier(f_t)
            probs = F.softmax(logits, dim=1)

            all_features.append(f_t)
            all_probs.append(probs)

    features_all = torch.cat(all_features, dim=0)       # [N, D]
    probs_all = torch.cat(all_probs, dim=0)             # [N, C]
    conf, pseudo_labels = torch.max(probs_all, dim=1)  # [N]

    # 动态选取比例
    ratio = min_ratio + (max_ratio - min_ratio) * (epoch / max_epoch)
    ratio = min(max(ratio, min_ratio), max_ratio)

    # 确定选样数
    K = int(ratio * len(conf))
    K = max(1, K)  # 至少选一个

    # bandit 选择样本
    selected_idx = exp3_obj.select(K)

    # 取出样本
    selected_features = features_all[selected_idx]
    selected_pseudo_labels = pseudo_labels[selected_idx]

    # 更新 bandit 权重
    rewards = conf[selected_idx].to(device)  # 保证一致
    exp3_obj.update(selected_idx.to(device), rewards)

    return selected_features.detach(), selected_pseudo_labels.detach()