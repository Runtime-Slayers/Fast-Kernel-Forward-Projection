"""Dataset loading utilities (Mendeley fp_datasets, accession fb7xddyxs4)."""
import glob, os
import numpy as np
import torch

DATA_DIR = os.environ.get(
    "FKFP_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)


def load_dataset(name):
    matches = glob.glob(os.path.join(DATA_DIR, "**", f"{name}_data.npz"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"{name}_data.npz not found in {DATA_DIR}")
    npz = np.load(matches[0], allow_pickle=True)
    arrs = []
    for k in ["X_trainval", "Y_trainval", "X_test", "Y_test", "folds"]:
        arr = npz[k]
        if arr.dtype == object:
            arr = arr.item() if arr.ndim == 0 else np.array(list(arr))
        arrs.append(torch.tensor(np.asarray(arr)))
    X_tv, Y_tv, X_te, Y_te, folds = arrs
    return X_tv.float(), Y_tv.float(), X_te.float(), Y_te.float(), folds


def subsample_dataset(x, y, n_per_class, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    idxs = []
    for c in range(y.shape[1]):
        idx_c = torch.where(y[:, c] == 1)[0]
        perm = torch.randperm(len(idx_c), generator=g)
        idxs.append(idx_c[perm[:n_per_class]])
    idx = torch.cat(idxs)
    return x[idx], y[idx]
