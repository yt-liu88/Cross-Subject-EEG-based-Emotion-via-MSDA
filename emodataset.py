import pickle
import lmdb
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torch
from data_agumention import sample_data,augment_eeg_time_series
from torcheeg import transforms
from extract_feature import extract_connectivity,data_append
from lds import smooth_feature
from tqdm import tqdm
all_fre ={"theta": [4, 8],
                  "alpha": [8, 14],
                  "beta": [14, 30],
                  "gama": [30, 50]}
t = transforms.BandDifferentialEntropy(band_dict=all_fre)
class EmoDataset(Dataset):
    def __init__(
            self,
            data_dir='/data0/cyn/Cross_dataset/Faced',
            mode='train',
    ):
        super().__init__()
        self.db = lmdb.open(data_dir, readonly=True, lock=False, readahead=True, meminit=False)
        with self.db.begin(write=False) as txn:
            self.keys = pickle.loads(txn.get('__keys__'.encode()))[mode]

    def __len__(self):
        return len((self.keys))

    def __getitem__(self, idx):
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            pair = pickle.loads(txn.get(key.encode()))
        data = pair['sample']
        data = data.reshape(data.shape[0],-1)
        label = pair['label']
        if label>5:
            label=1
        else:
            label=0
        return data, int(label)

    def collate(self, batch):
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        x_data = torch.from_numpy(x_data).float()
        y_label = torch.from_numpy(y_label).long()
        return x_data, y_label

class LoadDataset(object):
    def __init__(self, datasets_dir, batch_size=32):
        self.batch_size = batch_size
        self.datasets_dir = datasets_dir

    def get_data_loader(self):
        train_set = EmoDataset(self.datasets_dir, mode='train')
        val_set = EmoDataset(self.datasets_dir, mode='val')
        test_set = EmoDataset(self.datasets_dir, mode='test')
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set)+len(val_set)+len(test_set))
        data_loader = {
            'train': DataLoader(
                train_set,
                batch_size=self.batch_size,
                collate_fn=train_set.collate,
                shuffle=True,
                num_workers=16,
            ),
            'val': DataLoader(
                val_set,
                batch_size=self.batch_size,
                collate_fn=val_set.collate,
                shuffle=False,
                num_workers=16,
            ),
            'test': DataLoader(
                test_set,
                batch_size=self.batch_size,
                collate_fn=test_set.collate,
                shuffle=False,
                num_workers=16,
            ),
        }
        return data_loader
    
class DEAPdataset(Dataset):
    def __init__(self,data_list,index,augmention=False,test=0,domain_id=0):
        super().__init__()
        tem_psd=data_list[0]
        tem_com=data_list[1]
        tem_con=data_list[2]
        tem_label=data_list[3]
        self.psd=np.array([tem_psd[i] for i in index])
        self.con=np.array([tem_con[i] for i in index])
        self.com=np.array([tem_com[i] for i in index])
        self.all_label=np.array([tem_label[i] for i in index])
        self.psd = np.nan_to_num(self.psd, nan=0.0)
        self.com = np.nan_to_num(self.com, nan=0.0)
        self.con = np.nan_to_num(self.con, nan=0.0)
        self.domain_id=domain_id
        # if augmention:
        #     new_data,new_de,new_plv,new_label = self.data_agu()
        #     print(new_data.shape,new_de.shape,new_plv.shape,new_label.shape)
        #     new_data = new_data.reshape(-1,40,128)
        #     new_de = new_de.reshape(-1,40,4)
        #     new_plv = new_plv.reshape(-1,40,40)
        #     new_label = new_label.reshape(-1,4)
        # print(self.psd.shape,self.com.shape,self.con.shape,self.all_label.shape)
        self.psd=self.psd.reshape(-1,40,128)
        self.com=self.com.reshape(-1,40,4)
        # self.com=self.com.reshape(-1,40,40)
        self.con=self.con.reshape(-1,40,40)
        self.all_label=self.all_label.reshape(-1,4)
        # self.psd = np.append(self.psd,new_data,axis=0)
        # self.com = np.append(self.com,new_de,axis=0)
        # self.con = np.append(self.con,new_plv,axis=0)
        # self.all_label = np.append(self.all_label,new_label,axis=0)
        self.psd = self.psd[:,:32,:]
        self.com = self.com[:,:32,:]
        # self.com = self.com[:,:32,:]
        self.con = self.con[:,:32,:32]
        # self.psd = self.psd[:,32:,:]
        # self.com = self.com[:,32:,:]
        # self.con = self.con[:,32:,32:]

        print(self.psd.shape,self.con.shape,self.com.shape,self.all_label.shape)
        # assert(1==0)
        # if augmention:
        #     np.save('/data0/lyt/emotion/seed/DEAP/agumen_raw_group{}_test{}.npy'.format(test),self.psd)
        #     np.save('/data0/lyt/emotion/seed/DEAP/agumen_delds_group{}_test{}.npy'.format(test),self.com)
        #     np.save('/data0/lyt/emotion/seed/DEAP/agumen_plv_group{}_test{}.npy'.format(test),self.con)
        #     np.save('/data0/lyt/emotion/seed/DEAP/agumen_label_group{}_test{}.npy'.format(test),self.all_label)
        self.all_label = self.all_label[:,0]
    def __len__(self):
        return self.psd.shape[0]
    def __getitem__(self,idx):
        psd = self.psd[idx]
        con = self.con[idx]
        com = self.com[idx]
        label = self.all_label[idx]
        psd = torch.from_numpy(psd)
        con = torch.from_numpy(con)
        com = torch.from_numpy(com)

        psd_mean = torch.mean(psd, dim=1, keepdim=True)
        psd_std = torch.std(psd, dim=1, keepdim=True)
        psd = (psd - psd_mean) / psd_std

        de_mean = torch.mean(con, dim=1, keepdim=True)
        de_std = torch.std(con, dim=1, keepdim=True)
        con = (con - de_mean) / de_std

        con = torch.where(torch.isnan(con) | torch.isinf(con), torch.zeros_like(con), con)
        psd = torch.where(torch.isnan(psd) | torch.isinf(psd), torch.zeros_like(psd), psd)
        com = torch.where(torch.isnan(com) | torch.isinf(com), torch.zeros_like(com), com)
        # plv = torch.from_numpy(plv)
        if label>=5:
            label=0
        else:
            label=1
        return psd.float(),com.float(),con.float(),label
    
        

    
class RAWdataset(Dataset):
    def __init__(self,data_list,index):
        super().__init__()
        tem_data=data_list[0]
        tem_label=data_list[1]
        # print(tem_data.shape,index)
        # assert(1==0)
        self.data=np.array([tem_data[i] for i in index])
        self.all_label=np.array([tem_label[i] for i in index])
        # self.data=self.data.reshape(-1,40,40)
        # self.data = self.data[:,:32,:32]
        self.data=self.data.reshape(-1,40,47)
        self.data = self.data[:,:32,:]
        # print(self.data.shape)
        # assert(1==0)
        self.all_label=self.all_label.reshape(-1,4)
        self.all_label = self.all_label[:,0]
        print(self.all_label.shape,self.data.shape)
        # assert(1==0)
    def __len__(self):
        return self.data.shape[0]
    def __getitem__(self,idx):
        data = self.data[idx]
        label = self.all_label[idx]
        data = torch.from_numpy(data)
        if label>=5:
            label=0
        else:
            label=1
        # print(data)
        # assert(1==0)
        return data.float(),label

class DEAPdataset1(Dataset):
    def __init__(self,data_list,augmention=False,test=0):
        super().__init__()
        self.psd=data_list[0]
        self.com=data_list[1]
        self.con=data_list[2]
        self.all_label=data_list[3]
        self.psd = np.nan_to_num(self.psd, nan=0.0)
        self.com = np.nan_to_num(self.com, nan=0.0)
        self.con = np.nan_to_num(self.con, nan=0.0)

        # num_inf = np.isinf(self.com).sum()
        # print(f"Number of inf values: {num_inf}")
        # self.com[np.isinf(self.com)] = 0

        self.psd=self.psd.reshape(-1,40,128)
        self.com=self.com.reshape(-1,40,4)
        self.con=self.con.reshape(-1,40,40)
        self.all_label=self.all_label.reshape(-1,4)

        print(self.psd.shape,self.con.shape,self.com.shape,self.all_label.shape)

        self.all_label = self.all_label[:,0]
    def __len__(self):
        return self.psd.shape[0]
    def __getitem__(self,idx):
        psd = self.psd[idx]
        con = self.con[idx]
        com = self.com[idx]
        label = self.all_label[idx]
        psd = torch.from_numpy(psd)
        con = torch.from_numpy(con)
        com = torch.from_numpy(com)
        com = com.float()
        com = torch.where(torch.isinf(com), torch.zeros_like(com), com)
        # inf_e = torch.isinf(com).any()
        # if inf_e:
        #     inf_mask = torch.isinf(com)
        #     nan_mask = torch.isnan(com)

        #     # 打印位置（索引）
        #     print("inf 位置索引：", torch.nonzero(inf_mask, as_tuple=False))
        #     print("nan 位置索引：", torch.nonzero(nan_mask, as_tuple=False))
        #     pos = torch.nonzero(inf_mask, as_tuple=False)[0][0]
        #     before = self.com[idx]
        #     print(before[pos-3:pos+3])
        #     print(com[pos-3:pos+3])
        #     assert(1==0)
        # com = torch.where(torch.isnan(com) | torch.isinf(com), torch.zeros_like(com), com)
        if label>=5:
            label=0
        else:
            label=1
        return psd.float(),com,con.float(),label
    
label15=[1,0,-1,-1,0,1,-1,0,1,1,0,-1,0,1,-1]
for i in range(15):
    label15[i]+=1
class RAWseeddataset(Dataset):
    def __init__(self,data_list,index):
        super().__init__()
        self.psd=data_list[0]
        self.de=data_list[1]
        self.plv=data_list[2]
        # self.de=data_list
        self.all_label=[]
        # print(raw.shape,self.de.shape,self.plv.shape)
        sub,session,trial,second,channel,dim = self.de.shape
        # self.psd=raw
        # print(len(index),session,trial,second)
        for i in range(len(index)):
            for j in range(session):
                for k in range(trial):
                    for m in range(second):
                        self.all_label.append(label15[k])
        # print(self.psd.shape)
        # self.psd = np.transpose(self.psd, (0, 1, 2, 4,3,5))
        self.psd=np.array([self.psd[i] for i in index])
        self.de=np.array([self.de[i] for i in index])
        self.plv=np.array([self.plv[i] for i in index])

        self.psd=self.psd.reshape(-1,62,200)
        self.de=self.de.reshape(-1,62,5)
        self.plv=self.plv.reshape(-1,62,62)

        print(self.psd.shape,self.de.shape,self.plv.shape,len(self.all_label))
        # print(self.all_label.count(0),self.all_label.count(1),self.all_label.count(2))
        # print(self.de.shape,len(self.all_label))
        # print(self.all_label.count(0),self.all_label.count(1),self.all_label.count(2))
        # assert(1==0)
    def __len__(self):
        return self.de.shape[0]
    def __getitem__(self,idx):
        psd = self.psd[idx]
        
        de = self.de[idx]
        
        plv = self.plv[idx]

        label = self.all_label[idx]

        psd = torch.from_numpy(psd)
        psd_mean = torch.mean(psd, dim=1, keepdim=True)
        psd_std = torch.std(psd, dim=1, keepdim=True)
        psd = (psd - psd_mean) / psd_std

        de = torch.from_numpy(de)
        de_mean = torch.mean(de, dim=1, keepdim=True)
        de_std = torch.std(de, dim=1, keepdim=True)
        de = (de - de_mean) / de_std

        plv = torch.from_numpy(plv)
        return psd.float(),de.float(),plv.float(),label
        # return de.float(),label

class SEEDdataset(Dataset):
    def __init__(self,data_list,augmention=False,test=0):
        super().__init__()
        self.psd=data_list[0]
        self.com=data_list[1]
        self.con=data_list[2]
        self.all_label=data_list[3]
        self.com = np.nan_to_num(self.com, nan=0.0)
        self.con = np.nan_to_num(self.con, nan=0.0)
        self.psd=self.psd.reshape(-1,62,200)
        self.com=self.com.reshape(-1,62,5)
        self.con=self.con.reshape(-1,62,62)
        print(self.psd.shape,self.con.shape,self.com.shape,self.all_label.shape)
    def __len__(self):
        return self.psd.shape[0]
    def __getitem__(self,idx):
        psd = self.psd[idx]
        con = self.con[idx]
        com = self.com[idx]
        label = self.all_label[idx]
        psd = torch.from_numpy(psd)
        con = torch.from_numpy(con)
        com = torch.from_numpy(com)
        return psd.float(),com.float(),con.float(),label+1

labels28 = np.array([0,0,0,1,1,1,2,2,2,3,3,3,4,4,4,4,5,5,5,6,6,6,7,7,7,8,8,8])
class RAWFacedDataset(Dataset):
    def __init__(self,data_list,index):
        super().__init__()
        self.raw=data_list[0]
        self.de=data_list[1]
        self.plv=data_list[2]

        self.all_label=[]
        # print(self.raw.shape,self.de.shape,self.plv.shape)

        for i in range(len(index)):
            for j in range(28):
                for k in range(6):
                    self.all_label.append(labels28[j])
        # print(self.psd.shape)
        # self.psd = np.transpose(self.psd, (0, 1, 2, 4,3,5))
        self.raw=np.array([self.raw[i] for i in index])
        self.de=np.array([self.de[i] for i in index])
        self.plv=np.array([self.plv[i] for i in index])

        self.raw=self.raw.reshape(-1,32,1250)
        self.de=self.de.reshape(-1,32,5)
        self.plv=self.plv.reshape(-1,32,32)
        print(self.raw.shape,self.de.shape,self.plv.shape,len(self.all_label))
        # assert(1==0)
    def __len__(self):
        return self.raw.shape[0]
    def __getitem__(self,idx):
        raw = self.raw[idx]
        de = self.de[idx]
        plv = self.plv[idx]
        label = self.all_label[idx]
        raw = torch.from_numpy(raw)
        de = torch.from_numpy(de)
        plv = torch.from_numpy(plv)
        return raw.float(),de.float(),plv.float(),label
    
if __name__ == '__main__':
    datasets_dir = '/data0/lyt/SEED/DEAP'
    batch_size = 32
    dataset = LoadDataset(datasets_dir, batch_size)
    data_loader = dataset.get_data_loader()
    # print(len(data_loader['train']))
    # print(len(data_loader['test']))
    # assert(1==0)
    for i, (data, label) in enumerate(data_loader['train']):
        print(data.shape, label)
        if i == 1:
            break
