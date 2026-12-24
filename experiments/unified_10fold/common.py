"""Shared configuration, path discovery, device helpers, and data loaders."""
import glob
import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Auto-discover Kaggle dataset & code directories (works offline on Kaggle)
# ---------------------------------------------------------------------------
SEARCH_ROOTS = [
    os.environ.get("FKFP_INPUT_ROOT", "/kaggle/input"),
    os.path.dirname(os.path.abspath(__file__)),
]


def _discover_paths():
    data_hits = []
    code_hits = []
    for root in SEARCH_ROOTS:
        if not os.path.isdir(root):
            continue
        data_hits.extend(glob.glob(os.path.join(root, "**", "FashionMNIST_data.npz"), recursive=True))
        code_hits.extend(glob.glob(os.path.join(root, "**", "src", "fkfp", "core.py"), recursive=True))
    if not data_hits:
        raise FileNotFoundError(f"Could not find FashionMNIST_data.npz under {SEARCH_ROOTS}")
    if not code_hits:
        raise FileNotFoundError(f"Could not find src/fkfp/core.py under {SEARCH_ROOTS}")
    data_dir = os.path.dirname(data_hits[0])
    code_root = os.path.dirname(os.path.dirname(os.path.dirname(code_hits[0])))
    return data_dir, code_root


OUT_DIR = os.environ.get("FKFP_OUT_DIR", "/kaggle/working/q1_unified_results")
os.makedirs(OUT_DIR, exist_ok=True)
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

N_FOLDS = int(os.environ.get("FKFP_N_FOLDS", "10"))
FEWSHOT_REPS = int(os.environ.get("FKFP_FS_REPS", "5"))
FORCE_CPU = os.environ.get("FKFP_FORCE_CPU", "0") == "1"
DEV = torch.device("cpu" if FORCE_CPU else ("cuda" if torch.cuda.is_available() else "cpu"))

# Import FK-FP library
if "--cpu-worker" not in sys.argv:
    DATA_DIR, CODE_ROOT = _discover_paths()
else:
    DATA_DIR = os.environ["FKFP_DATA_DIR"]
    CODE_ROOT = os.environ["FKFP_CODE_ROOT"]
os.environ["FKFP_DATA_DIR"] = DATA_DIR
sys.path.insert(0, os.path.join(CODE_ROOT, "src"))


from fkfp.data import load_dataset, subsample_dataset
from fkfp.models import train_conv1d_fp, train_conv2d_fp, train_mlp_fp, train_vit_fp

# ---------------------------------------------------------------------------
# Device / Tensor helpers (strict float32 everywhere!)
# ---------------------------------------------------------------------------
def _to_cpu_np(t):
    if torch.is_tensor(t):
        return t.detach().cpu().float().numpy()
    return np.asarray(t, dtype=np.float32)


def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize(DEV)


def _reset_gpu_peak():
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats(DEV)


def _gpu_peak_mb():
    if DEV.type == "cuda":
        return float(torch.cuda.max_memory_allocated(DEV) / (1024.0 * 1024.0))
    return float("nan")


def _ds_avg2(x):
    return (
        F.avg_pool2d(x.permute(0, 3, 1, 2).float(), kernel_size=2, stride=2)
        .permute(0, 2, 3, 1)
        .contiguous()
        .float()
    )


def _save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ---------------------------------------------------------------------------
# Dataset loader + deterministic 10-fold stratified splitter (strict float32)
# ---------------------------------------------------------------------------
ALL_DATASETS = [
    "ecg5000", "breast", "oct", "cxr", "pneumonia", "organa",
    "blood", "cifar2", "ptbxl", "fmnist", "promoters", "cifar10",
]


def _load_prepared(ds_key):
    mapping = {
        "fmnist": ("FashionMNIST", "FMNIST", "MLP (3x1000)", False),
        "promoters": ("human_nontata_promoters", "Promoters", "1D-CNN", False),
        "ptbxl": ("ptbxl_mi", "PTBXL-MI", "1D-CNN", False),
        "cifar2": ("CIFAR10", "CIFAR2", "2D-ViT", False),
        "cifar10": ("CIFAR10", "CIFAR10", "2D-CNN", False),
        "cxr": ("cxr", "CXR", "2D-CNN", True),
        "oct": ("oct", "OCT", "2D-CNN", True),
        "ecg5000": ("ECG5000", "ECG5000", "1D-CNN", False),
        "blood": ("bloodmnist", "BloodMNIST", "2D-CNN", False),
        "breast": ("breastmnist", "BreastMNIST", "2D-CNN", False),
        "organa": ("organamnist", "OrganAMNIST", "2D-CNN", False),
        "pneumonia": ("pneumoniamnist", "PneumoniaMNIST", "2D-CNN", False),
    }
    load_key, label, fam, do_avg2 = mapping[ds_key]
    X_tv, Y_tv, X_te, Y_te, _ = load_dataset(load_key)
    X_tv, Y_tv = X_tv.float(), Y_tv.float()
    X_te, Y_te = X_te.float(), Y_te.float()
    if ds_key == "cifar2":
        s_tv = Y_tv[:, :2].any(dim=1)
        s_te = Y_te[:, :2].any(dim=1)
        X_tv, Y_tv = X_tv[s_tv].contiguous(), Y_tv[s_tv][:, :2].contiguous()
        X_te, Y_te = X_te[s_te].contiguous(), Y_te[s_te][:, :2].contiguous()
    if do_avg2:
        X_tv = _ds_avg2(X_tv)
        X_te = _ds_avg2(X_te)
    return label, fam, X_tv, Y_tv, X_te, Y_te


def _make_stratified_folds(Y_tv, n_folds=10, seed=42):
    y_cls = np.argmax(_to_cpu_np(Y_tv), axis=1)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(y_cls), dtype=np.int64)
    for fi, (_, va_idx) in enumerate(skf.split(np.zeros(len(y_cls)), y_cls)):
        folds[va_idx] = fi
    return torch.tensor(folds, dtype=torch.long)


def _model_cfg(ds_key):
    if ds_key == "fmnist":
        return train_mlp_fp, dict(hidden_dims=(1000, 1000, 1000), method="fk", g="tanh",
                                  orthogonal_qu=True, auto_layers=True, label_gain=None)
    if ds_key in ("promoters", "ptbxl", "ecg5000"):
        return train_conv1d_fp, dict(method="fk", hidden_dim=32, n_blocks=4, g="tanh",
                                     orthogonal_qu=True, auto_layers=True, label_gain=None,
                                     batch_size=500 if ds_key != "ecg5000" else 100)
    if ds_key == "cifar2":
        return train_vit_fp, dict(method="fk")
    hd = 64 if ds_key == "cifar10" else 16
    pad = ds_key in ("cifar10", "blood", "breast", "organa", "pneumonia")
    rf = 0.01 if ds_key == "cifar10" else 1.0
    bs = 50 if ds_key == "cifar10" else 100
    return train_conv2d_fp, dict(method="fk", hidden_dim=hd, n_blocks=4, pad=pad,
                                 reduce_factor=rf, g="tanh", orthogonal_qu=True,
                                 auto_layers=True, label_gain=None, batch_size=bs)



def _split_fold(ds_key, fold, X_tv, Y_tv, folds):
    if ds_key == "cifar10":
        # 10 deterministic draws of 1,000/class (10,000 train) + held-out fold-0 val pool (200/class)
        # Strict disjointness: train pool is folds != 0; val pool is folds == 0
        tr_pool = folds != 0
        va_pool = folds == 0
        X_tr, Y_tr = subsample_dataset(X_tv[tr_pool], Y_tv[tr_pool], 1000, seed=fold)
        X_va, Y_va = subsample_dataset(X_tv[va_pool], Y_tv[va_pool], 200, seed=fold)
        return X_tr.float(), Y_tr.float(), X_va.float(), Y_va.float()
    tr_m = folds != fold
    va_m = folds == fold
    return X_tv[tr_m].float(), Y_tv[tr_m].float(), X_tv[va_m].float(), Y_tv[va_m].float()


