"""Download MedMNIST npz files + prepare ECG5000 as npz in fp_data format."""
import os, urllib.request
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("FKFP_DATA_DIR", os.path.join(ROOT_DIR, "data"))
MED = os.path.join(DATA_DIR, "medmnist")
os.makedirs(MED, exist_ok=True)
BASE = "https://zenodo.org/records/10526286/files/{name}.npz?download=1"
FILES = ["pneumoniamnist.npz", "breastmnist.npz", "bloodmnist.npz", "organamnist.npz"]
for f in FILES:
    dest = os.path.join(MED, f)
    if os.path.exists(dest) and os.path.getsize(dest) > 1e5:
        print("SKIP", f)
        continue
    try:
        urllib.request.urlretrieve(BASE.format(name=f.split(".")[0]), dest)
        print("OK", f, os.path.getsize(dest))
    except Exception as e:
        print("FAIL", f, e)

# ECG5000 -> npz (X (N,140,1), Y onehot)
def load_txt(p):
    data = np.loadtxt(p, delimiter=",")
    y = data[:, 0].astype(int)
    # ECG5000 labels are 1..5 -> 0..4
    X = data[:, 1:]
    Y = np.eye(5)[y - 1]
    return X[:, :, None].astype(np.float32), Y.astype(np.float32)

Xtr, Ytr = load_txt(os.path.join(DATA_DIR, "ECG5000_TRAIN"))
Xte, Yte = load_txt(os.path.join(DATA_DIR, "ECG5000_TEST"))
rng = np.random.RandomState(0)
folds = rng.randint(0, 5, size=Xtr.shape[0])
np.savez_compressed(os.path.join(DATA_DIR, "ECG5000_data.npz"),
                    X_trainval=Xtr, Y_trainval=Ytr, X_test=Xte, Y_test=Yte, folds=folds)
print("ECG5000 npz:", Xtr.shape, Ytr.shape, Xte.shape, Yte.shape)
