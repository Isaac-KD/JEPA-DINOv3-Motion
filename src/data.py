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


def make_loader(dataset, batch_size, shuffle=False, seed=28092004, **kwargs):
    """DataLoader qui slice un batch entier d'un coup (evite N appels __getitem__)."""
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    base_sampler = RandomSampler(dataset, generator=gen) if shuffle else SequentialSampler(dataset)
    sampler = BatchSampler(base_sampler, batch_size=batch_size, drop_last=False)
    return DataLoader(dataset, sampler=sampler, batch_size=None, **kwargs)


def _mean_pool_npy(path, chunk=4096) -> torch.Tensor:
    arr = np.load(path, mmap_mode="r")
    out = np.empty((arr.shape[0], arr.shape[-1]), dtype=np.float32)
    for i in range(0, arr.shape[0], chunk):
        out[i:i + chunk] = arr[i:i + chunk].astype(np.float32).mean(axis=1)
    return torch.from_numpy(out)


class OrderDataset(Dataset):
    """Dataset 3 classes (0=normal, 1=reversed, 2=shuffled) pour l'Option 2.

    - Mode per-frame (dino / image): un seul fichier x_path [N, T, D] + perm_path [N, T].
      Reordonne a la volee sans dupliquer les 5.5 Go en RAM.
    - Mode clip (V-JEPA video): 3 fichiers clip_paths=(normal, rev, shuf) [N, 8, D].
    L'index global idx in [0, 3*N) encode order = idx // N et clip = idx % N.
    """

    def __init__(self, x_path=None, perm_path=None, clip_paths=None, mean_pool=False, preload=True, max_clips=None):
        self.mean_pool = mean_pool
        self.preload = preload
        self.mode = "clip" if clip_paths is not None else "frame"

        if self.mode == "frame":
            if x_path is None or perm_path is None:
                raise ValueError("Mode frame requiert x_path et perm_path")
            perm_np = np.load(perm_path).astype(np.int64)
            if max_clips is not None:
                perm_np = perm_np[:max_clips]
            self.perm = torch.from_numpy(perm_np)
            self.n, self.T = self.perm.shape
            self.rev_idx = torch.arange(self.T - 1, -1, -1, dtype=torch.long)
            self.fwd_idx = torch.arange(self.T, dtype=torch.long)
            self.x_path = x_path

            if mean_pool:
                x = _mean_pool_npy(x_path)
                self.x = x[:self.n] if max_clips is not None else x
                self.D = int(self.x.shape[-1])
            elif preload:
                arr = np.load(x_path, mmap_mode="r")
                self.x = torch.from_numpy(np.array(arr[:self.n], copy=True))
                self.D = int(self.x.shape[-1])
            else:
                arr = np.load(x_path, mmap_mode="r")
                self.x = None
                self.D = int(arr.shape[-1])
        else:
            if len(clip_paths) != 3:
                raise ValueError("clip_paths doit contenir (normal, rev, shuf)")
            self.clip_paths = list(clip_paths)
            ref = np.load(self.clip_paths[0], mmap_mode="r")
            self.n = min(ref.shape[0], max_clips) if max_clips is not None else int(ref.shape[0])
            self.T = int(ref.shape[1])
            self.D = int(ref.shape[-1])

            if mean_pool:
                self.xs = [_mean_pool_npy(p)[:self.n] for p in self.clip_paths]
            elif preload:
                self.xs = [torch.from_numpy(np.array(np.load(p, mmap_mode="r")[:self.n], copy=True)) for p in self.clip_paths]
            else:
                self.xs = None

    def __len__(self):
        return 3 * self.n

    def _gather_clip(self, clip_idx: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
        if self.xs is None:
            self.xs = [np.load(p, mmap_mode="r") for p in self.clip_paths]
        first = self.xs[0]
        dtype = first.dtype if isinstance(first, torch.Tensor) else torch.from_numpy(np.empty(0, dtype=first.dtype)).dtype
        shape = (len(clip_idx), self.D) if self.mean_pool else (len(clip_idx), self.T, self.D)
        out = torch.empty(shape, dtype=dtype)
        for o in (0, 1, 2):
            mask = order == o
            if mask.any():
                c_o = clip_idx[mask]
                arr = self.xs[o]
                if isinstance(arr, torch.Tensor):
                    out[mask] = arr[c_o]
                else:
                    out[mask] = torch.from_numpy(np.array(arr[c_o.numpy()], copy=True))
        return out

    def __getitem__(self, idx):
        scalar = isinstance(idx, (int, np.integer))
        idx_t = torch.tensor([int(idx)], dtype=torch.long) if scalar else torch.as_tensor(idx, dtype=torch.long)
        order = idx_t // self.n
        clip = idx_t % self.n

        if self.mode == "frame":
            if self.mean_pool:
                out = self.x[clip]
            else:
                if self.x is None:
                    self.x = np.load(self.x_path, mmap_mode="r")
                frame_idx = self.fwd_idx.unsqueeze(0).expand(len(clip), self.T).clone()
                rev_m = order == 1
                if rev_m.any():
                    frame_idx[rev_m] = self.rev_idx
                shuf_m = order == 2
                if shuf_m.any():
                    frame_idx[shuf_m] = self.perm[clip[shuf_m]]
                if isinstance(self.x, torch.Tensor):
                    out = self.x[clip.unsqueeze(1), frame_idx]
                else:
                    c_np = clip.numpy()
                    f_np = frame_idx.numpy()
                    out = torch.from_numpy(np.array(self.x[c_np[:, None], f_np], copy=True))
        else:
            out = self._gather_clip(clip, order)

        if scalar:
            return out[0], order[0]
        return out, order
