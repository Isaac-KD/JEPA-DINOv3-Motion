import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class SSv2FeaturesDataset(Dataset):
    def __init__(self, x_path, y_path, mean_pool=False, preload=True):
        self.x_path = x_path
        self.mean_pool = mean_pool
        self.preload = preload
        self.y = torch.from_numpy(np.load(y_path).astype(np.int64))

        if self.mean_pool:  # [N, T, D] -> [N, D]
            arr = np.load(x_path, mmap_mode="r")
            x = np.empty((arr.shape[0], arr.shape[-1]), dtype=np.float32)
            for i in range(0, arr.shape[0], 4096):
                x[i:i+4096] = arr[i:i+4096].astype(np.float32).mean(axis=1)
            self.x = torch.from_numpy(x)
        elif self.preload:  # garde le dtype d'origine (float16) en RAM
            self.x = torch.from_numpy(np.load(x_path))
        else:
            self.x = None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.x is None:
            self.x = np.load(self.x_path, mmap_mode="r")

        if isinstance(self.x, torch.Tensor):
            return self.x[idx], self.y[idx]

        feat = np.array(self.x[idx], copy=True)
        return torch.from_numpy(feat), self.y[idx]


def make_loader(dataset, batch_size, shuffle=False, seed=28042004, **kwargs):
    """DataLoader qui slice un batch entier d'un coup (evite N appels __getitem__)."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    base_sampler = RandomSampler(dataset, generator=gen) if shuffle else SequentialSampler(dataset)
    sampler = BatchSampler(base_sampler, batch_size=batch_size, drop_last=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None, **kwargs)