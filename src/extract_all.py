"""Trích đặc trưng bộ dữ liệu vào features.npz."""
import os, sys, time, numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(__file__)); import features as F
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def one(path):
    t = time.time(); names, v = F.extract(F.load(os.path.join(ROOT, "data", path)))
    return names, v, time.time() - t

if __name__ == "__main__":
    m = pd.read_csv(os.path.join(ROOT, "data", "metadata.csv"))
    out = Parallel(n_jobs=4)(delayed(one)(p) for p in m.path)
    names = out[0][0]; X = np.vstack([o[1] for o in out]); tx = np.array([o[2] for o in out])
    print("handcrafted", X.shape, "s/file", tx.mean().round(4))
    np.savez(os.path.join(ROOT, "data", "features.npz"), names=np.array(names), X=X, files=m.file.values, t_hand=tx)
