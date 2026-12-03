"""Convert MedMNIST npz -> fp_data format (X_trainval, Y_trainval, X_test, Y_test, folds)."""
import os
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("FKFP_DATA_DIR", os.path.join(ROOT_DIR, "data"))
MED = os.path.join(DATA_DIR, "medmnist")

def conv(name, n_test_max=None, n_train_max_per_class=None):
    z = np.load(f"{MED}/{name}.npz")
    def get(split):
        imgs = z[f"{split}_images"]
        if imgs.ndim == 3:
            imgs = imgs[..., None]
        labels = z[f"{split}_labels"].ravel()
        return imgs, labels
    Xtr, ytr = get("train")
    Xva, yva = get("val")
    Xte, yte = get("test")
    Xtr = np.concatenate([Xtr, Xva], axis=0)
    ytr = np.concatenate([ytr, yva], axis=0)
    n_cls = int(max(ytr.max(), yte.max())) + 1

    if n_train_max_per_class:
        rng = np.random.RandomState(0)
        keep = []
        for c in range(n_cls):
            idx = np.where(ytr == c)[0]
            rng.shuffle(idx)
            keep.append(idx[:n_train_max_per_class])
        idx = np.concatenate(keep)
        Xtr, ytr = Xtr[idx], ytr[idx]
    if n_test_max and Xte.shape[0] > n_test_max:
        rng = np.random.RandomState(1)
        idx = rng.choice(Xte.shape[0], n_test_max, replace=False)
        Xte, yte = Xte[idx], yte[idx]

    Ytr = np.eye(n_cls)[ytr].astype(np.float32)
    Yte = np.eye(n_cls)[yte].astype(np.float32)
    folds = np.random.RandomState(0).randint(0, 5, size=Xtr.shape[0])
    Xtr = (Xtr.astype(np.float32) / 255.0)
    Xte = (Xte.astype(np.float32) / 255.0)
    out = os.path.join(DATA_DIR, f"{name}_data.npz")
    np.savez_compressed(out, X_trainval=Xtr, Y_trainval=Ytr, X_test=Xte, Y_test=Yte, folds=folds)
    print(name, "X", Xtr.shape, "Y", Ytr.shape, "test", Xte.shape, "->", out)

conv("pneumoniamnist")
conv("breastmnist")
conv("bloodmnist", n_train_max_per_class=800, n_test_max=1500)
conv("organamnist", n_train_max_per_class=300, n_test_max=1500)
