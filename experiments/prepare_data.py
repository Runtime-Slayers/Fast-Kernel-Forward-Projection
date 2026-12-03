"""Download & convert MedMNIST v2 and UCR ECG5000 datasets into data/<name>_data.npz."""
import os
import urllib.request
import zipfile
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("FKFP_DATA_DIR", os.path.join(ROOT_DIR, "data"))
MED_DIR = os.path.join(DATA_DIR, "medmnist")
os.makedirs(MED_DIR, exist_ok=True)


def download_medmnist():
    base = "https://zenodo.org/records/10526286/files/{name}.npz?download=1"
    files = ["pneumoniamnist.npz", "breastmnist.npz", "bloodmnist.npz", "organamnist.npz"]
    for fname in files:
        dest = os.path.join(MED_DIR, fname)
        if os.path.exists(dest) and os.path.getsize(dest) > 1e5:
            print("SKIP", fname)
            continue
        try:
            urllib.request.urlretrieve(base.format(name=fname.split(".")[0]), dest)
            print("OK", fname, os.path.getsize(dest))
        except Exception as exc:
            print("FAIL", fname, exc)


def convert_medmnist(name, n_test_max=None, n_train_max_per_class=None):
    src = os.path.join(MED_DIR, f"{name}.npz")
    if not os.path.exists(src):
        print("MISSING", src, "— skipping conversion")
        return
    z = np.load(src)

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
    Xtr = Xtr.astype(np.float32) / 255.0
    Xte = Xte.astype(np.float32) / 255.0
    out = os.path.join(DATA_DIR, f"{name}_data.npz")
    np.savez_compressed(out, X_trainval=Xtr, Y_trainval=Ytr, X_test=Xte, Y_test=Yte, folds=folds)
    print(name, "X", Xtr.shape, "Y", Ytr.shape, "test", Xte.shape, "->", out)


def prepare_ecg5000():
    tr_path = os.path.join(DATA_DIR, "ECG5000_TRAIN.txt")
    te_path = os.path.join(DATA_DIR, "ECG5000_TEST.txt")
    # Support legacy extensionless names if user placed them manually
    if not os.path.exists(tr_path) and os.path.exists(os.path.join(DATA_DIR, "ECG5000_TRAIN")):
        tr_path = os.path.join(DATA_DIR, "ECG5000_TRAIN")
        te_path = os.path.join(DATA_DIR, "ECG5000_TEST")

    if not (os.path.exists(tr_path) and os.path.exists(te_path)):
        zip_path = os.path.join(DATA_DIR, "ECG5000.zip")
        url = "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
        try:
            print("Downloading ECG5000 from UCR archive...")
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(DATA_DIR)
        except Exception as exc:
            print("ECG5000 download failed:", exc)
            return

    def load_txt(p):
        data = np.loadtxt(p, delimiter="," if "," in open(p, encoding="utf-8").readline() else None)
        y = data[:, 0].astype(int)
        X = data[:, 1:]
        Y = np.eye(5)[y - 1]
        return X[:, :, None].astype(np.float32), Y.astype(np.float32)

    Xtr, Ytr = load_txt(tr_path)
    Xte, Yte = load_txt(te_path)
    rng = np.random.RandomState(0)
    folds = rng.randint(0, 5, size=Xtr.shape[0])
    out = os.path.join(DATA_DIR, "ECG5000_data.npz")
    np.savez_compressed(out, X_trainval=Xtr, Y_trainval=Ytr, X_test=Xte, Y_test=Yte, folds=folds)
    print("ECG5000 npz:", Xtr.shape, Ytr.shape, Xte.shape, Yte.shape, "->", out)


if __name__ == "__main__":
    download_medmnist()
    convert_medmnist("pneumoniamnist")
    convert_medmnist("breastmnist")
    convert_medmnist("bloodmnist", n_train_max_per_class=800, n_test_max=1500)
    convert_medmnist("organamnist", n_train_max_per_class=300, n_test_max=1500)
    prepare_ecg5000()
