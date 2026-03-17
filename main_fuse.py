import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
import mne
import glob
import math
import os
import sys
import pywt
import matplotlib.pyplot as plt
import matplotlib
import torcheeg

# from generate_data import generate
from torchvision import transforms
from sklearn.metrics import f1_score
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy import signal
import sys
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts

from emodataset import LoadDataset,EmoDataset,RAWdataset,DEAPdataset

from Fuse import EEGFeatureModel,TransformerFusionClassifier,SimpleFusionClassifier,EEGFusionModel


from multi_ad import train_MMM
from torch.utils.data import ConcatDataset, DataLoader
# from fusionmamba import LiteFusionEEG
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lds import smooth_feature
all_fre ={"theta": [4, 8],
                  "alpha": [8, 14],
                  "beta": [14, 30],
                  "gama": [30, 50]}
t = torcheeg.transforms.BandDifferentialEntropy(band_dict=all_fre)

device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
p = "/data0/lyt/emotion/seed/plv.npy"
# data = np.load(p)
# print(data.shape)
# assert(1==0)
label15=[1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
# label15=[1, 0, -1, 0, 1, -1, 1, 0, -1, -1, 0, 1, -1, 0, 1]
for i in range(15):
    label15[i]+=1
len15=[47000 ,46600, 41200 ,47600, 37000 ,39000, 47400, 43200, 53000, 47400 ,47000 ,46600, 47000, 47600, 41200]
# group_label = {'0': [23, 26, 28, 30, 31], '1': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], '2': [25, 29], '3': [24], '4': [27]}
class TimeTransformer(nn.Module):
    # def __init__(self, input_len=128, dim=64, heads=4, depth=2):
    def __init__(self, input_channels=40, seq_len=128, num_classes=2, embed_dim=64, num_heads=4, ff_dim=128):
        super().__init__()
        # self.embed = nn.Linear(input_len, dim)
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )
        
        # Positional Encoding
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim))

        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # shape: [B, embed_dim, 1]
            nn.Flatten(),             # shape: [B, embed_dim]
            nn.Linear(embed_dim, num_classes)
        )
        
    def forward(self, x):
        # x: [B, C, 128]
        x = self.cnn(x)  # [B, embed_dim, 128]
        x = x.permute(0, 2, 1)  # [B, 128, embed_dim]
        x = x + self.pos_embedding[:, :x.size(1), :]  # Add positional encoding
        x = self.transformer(x)  # [B, 128, embed_dim]
        x = x.permute(0, 2, 1)  # [B, embed_dim, 128]
        # print(x.shape)
        # assert(1==0)
        out = self.classifier(x)  # [B, num_classes]
        return out

def trainer(model, train_loader,optimizer, criterion, device):
    model.train()
    running_loss=0
    correct = 0
    train_preds = []
    train_trues = []
    # print(len(train_loader))
    # assert(1==0)
    for time,freq,conn, target in tqdm(train_loader):
        time,freq,conn,target= time.to(device),freq.to(device),conn.to(device), target.to(device)

        optimizer.zero_grad()

        output = model(time,freq,conn)
        pred = output.argmax(dim=1, keepdim=True)

        train_preds.extend(pred.detach().cpu().numpy())
        train_trues.extend(target.detach().cpu().numpy())
        correct += pred.eq(target.view_as(pred)).sum().item()
        # output = model(de)
        # print(output.shape)
        loss = criterion(output, target)
        # print(loss.item())
        # assert(1==0)
        loss.backward()
        running_loss+=loss.item()
        optimizer.step()
    acc = 100 * correct / len(train_loader.dataset)
    running_loss/=len(train_loader)
    return acc, running_loss

def evaluator(model,test_loader,device):
    model.eval()
    correct = 0
    test_preds = []
    test_trues = []
    with torch.no_grad():
        for time,freq,conn, target in tqdm(test_loader):
            time,freq,conn,target= time.to(device),freq.to(device),conn.to(device), target.to(device)

            output = model(time,freq,conn)

            pred = output.argmax(dim=1, keepdim=True)
            test_preds.extend(pred.detach().cpu().numpy())
            test_trues.extend(target.detach().cpu().numpy())
            correct += pred.eq(target.view_as(pred)).sum().item()
    acc = 100 * correct / len(test_loader.dataset)
    sklearn_f1 = f1_score(test_trues, test_preds, average='macro')
    martix=confusion_matrix(test_trues,test_preds)
    print('Accuracy: {}%\n'.format(acc))
    return acc,sklearn_f1,martix


def split_folds(splits,num):
    kf = KFold(n_splits=splits, shuffle=True, random_state=20)
    all = [i for i in range(num)]
    train_index=[]
    test_index=[]
    for train_idx,test_idx in kf.split(all):
        train_index.append(train_idx)
        test_index.append(test_idx)
    return train_index,test_index

# from Diffusion import Diffusion,train_diffusion_with_mmd,get_sample,Discriminator,TransformerGenerator
# def diffusion_data(dataloader):
#     model = TransformerGenerator().to(device)
#     diff = Diffusion(device=device)
#     discriminator = Discriminator().to(device)
#     train_diffusion_with_mmd(model, diff, dataloader, discriminator,epochs=100)

#     # 生成样本
#     generated = get_sample(model, diff, n_samples=100, shape=(40, 128))
#     print(generated.shape)
#     assert(1==0)
#     pass

class Classifiertest(nn.Module):
    def __init__(self, input, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input, 128),
            nn.BatchNorm1d(128),
            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.Linear(32, 3),
        )
    def forward(self, x):
        x = x.view(x.shape[0],-1)
        # print(x.shape)
        # assert(1==0)
        x = self.net(x)
        return x



if __name__ == '__main__':
    path_list=['/data0/lyt/emotion/seed/DEAP/deap.npy','/data0/lyt/emotion/seed/DEAP/deLDS4band.npy','/data0/lyt/emotion/seed/DEAP/plv.npy','/data0/lyt/emotion/seed/DEAP/label.npy']
    psd_data=np.load(path_list[0])
    label_data=np.load(path_list[3])
    dif_data=np.load(path_list[1])
    plv_data=np.load(path_list[2])
    
    dif_data = np.nan_to_num(dif_data, nan=0.0)
    plv_data = np.nan_to_num(plv_data, nan=0.0)
    
    # print("x3", psd_data.shape, torch.isnan(torch.from_numpy(psd_data)).any(), torch.isinf(torch.from_numpy(psd_data)).any())
    # print("x3", dif_data.shape, torch.isnan(torch.from_numpy(dif_data)).any(), torch.isinf(torch.from_numpy(dif_data)).any())
    # print("x3", plv_data.shape, torch.isnan(torch.from_numpy(plv_data)).any(), torch.isinf(torch.from_numpy(plv_data)).any())
    print(psd_data.shape,dif_data.shape,plv_data.shape,label_data.shape)
    
    # assert(1==0)
    # assert(1==0)
    data_list=[psd_data,dif_data,plv_data,label_data]
    # save_augment(data_list)

    fo = 32

    group_label = {'0': [9, 14, 21], '1': [1, 3, 13, 22], '2': [31], '3': [26], '4': [0, 2, 4, 5, 6, 7, 8, 10, 11, 12, 15, 16, 17, 18, 19, 20], '5': [29], '6': [30], '7': [24], '8': [25], '9': [27], '10': [28], '11': [23]}

    for fold in range(9,12):
        # datasets_dir = '/data0/lyt/SEED/DEAP_V_1'
        # batch_size = 64
        # dataset = LoadDataset(datasets_dir, batch_size)
        # data_loader = dataset.get_data_loader()
        # train_loader = data_loader['train']
        # test_loader = data_loader['test']
        train1=[]
        test1=[]
        train_loader_list=[]
        weight=[]
        weight_cls=[]
        for k in range(32):
            if k==fold:
                test1.append(k)
            else:
                train1.append(k)

        BATCH_SIZE=256
        test_set = DEAPdataset(data_list,test1)
        test_loader=DataLoader(test_set,batch_size=BATCH_SIZE,shuffle=True)
        
        all_train=[]
        
        for key in group_label.keys():
            train1 = group_label[key]
            flag=1
            if fold in train1:
                train1.remove(fold)
                flag=0
            if len(train1)==0:
                continue
            if flag==1:
                weight.append(0.1)
                weight_cls.append(0.1)
            else:
                weight.append(0.6)
                weight_cls.append(0.6)
            print("train",train1)
            
            train_set = DEAPdataset(data_list,train1,domain_id=(len(weight)-1))
            # all_train.append(train_set)
            train_loader=DataLoader(train_set,batch_size=512,shuffle=True)
            train_loader_list.append(train_loader)


        if len(train_loader_list)==(len(group_label.keys())-1):
            tem = []
            for i in range(len(group_label.keys())-1):
                tem.append(0.2)
            weight=tem
            weight_cls=tem

        feature_model = EEGFeatureModel(input_len=128,channels=32,time_dim=64,freq_dim=32,conn_dim=32,hidden_dim=128,num_classes=2,use_mamba=False,use_conn_transformer=False).to(device)
        encoder_optimizer = torch.optim.Adam(feature_model.parameters(),lr=0.001)
        classfier_list = []
        classfier_opt = []
        for xx in range(len(train_loader_list)):
            class_model = SimpleFusionClassifier(D_t=64, D_f=32, D_c=32,hidden_dim=128, num_classes=2).to(device)
            # class_model = SimpleFusionClassifier(D_t=12, D_f=6, D_c=6,hidden_dim=24, num_classes=2).to(device)
            # model1 = EEGFusionModel(feature_model,class_model).to(device)
            optimizer = torch.optim.Adam(class_model.parameters(),lr=0.001)
            classfier_opt.append(optimizer)
            classfier_list.append(class_model)
        train_MMM(feature_model,classfier_list,train_loader_list,test_loader,encoder_optimizer,classfier_opt,weight=weight,weight_cls=weight_cls,test_num=fold,num_epochs=40,lambda_mmm=3,device=device)
        