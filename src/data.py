import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class SSv2FeaturesDataset(Dataset):
    def __init__(self, x_path, y_path, mean_pool=False):
        self.x_path = x_path
        self.mean_pool = mean_pool
        self.x = None  
        self.y = np.load(y_path).astype(np.int64)  

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):

        if self.x is None: self.x = np.load(self.x_path, mmap_mode="r")

        feat = self.x[idx].astype(np.float32)
        
        if self.mean_pool: feat = feat.mean(axis=0)  # [8, 1024] -> [1024]

        return torch.from_numpy(feat), torch.tensor(self.y[idx], dtype=torch.long)