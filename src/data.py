import numpy as np
import torch
from torch.utils.data import Dataset

class SSv2FeaturesDataset(Dataset):
    def __init__(self, x_path, y_path, mean_pool=False):
        self.x_path = x_path
        self.mean_pool = mean_pool
        self.y = np.load(y_path).astype(np.int64)  

        if self.mean_pool:      # [8, 1024] -> [1024]
            arr = np.load(x_path, mmap_mode="r")
            x = np.empty((arr.shape[0], arr.shape[-1]), dtype=np.float32)
            for i in range(0, arr.shape[0], 4096):
                x[i:i+4096] = arr[i:i+4096].astype(np.float32).mean(axis=1)
            self.x = torch.from_numpy(x)
        else:
            self.x = None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        
        if self.mean_pool: return self.x[idx], torch.tensor(self.y[idx], dtype=torch.long)
        if self.x is None: self.x = np.load(self.x_path, mmap_mode="r")

        feat = self.x[idx].astype(np.float32)
        
        if self.mean_pool: feat = feat.mean(axis=0)  # [8, 1024] -> [1024]

        return torch.from_numpy(feat), torch.tensor(self.y[idx], dtype=torch.long)