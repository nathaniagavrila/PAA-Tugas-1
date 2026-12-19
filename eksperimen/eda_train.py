import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.decomposition import PCA

from solusi.data import load_train


def main():
    X = np.asarray(load_train(), dtype=np.float32)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    norms = np.linalg.norm(X, axis=1)
    pca = PCA(n_components=min(X.shape), svd_solver="randomized", random_state=42)
    pca.fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components_95 = int(np.searchsorted(cumulative, 0.95) + 1)

    print("shape:", X.shape)
    print("dtype:", X.dtype)
    print("finite:", bool(np.isfinite(X).all()))
    print("min:", X.min(axis=0).tolist())
    print("max:", X.max(axis=0).tolist())
    print("mean:", means.tolist())
    print("std:", stds.tolist())
    print("norm_min:", float(norms.min()))
    print("norm_max:", float(norms.max()))
    print("norm_mean:", float(norms.mean()))
    print("pca_components_95:", components_95)
    print("pca_variance_95:", float(cumulative[components_95 - 1]))


if __name__ == "__main__":
    main()
