from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def load_train(path=None):
    path = Path(path) if path else DATA_DIR / "our_AgriFood_memory_bank.npy"
    return np.load(path, mmap_mode="r")


def load_test(path=None):
    path = Path(path) if path else DATA_DIR / "our_AgriFoodall_features.npy"
    return np.load(path, mmap_mode="r")


def load_labels(path=None):
    path = Path(path) if path else DATA_DIR / "AgriFood_labels.npy"
    return np.asarray(np.load(path)).ravel()


def split_train(X, validation_fraction=0.2, seed=42):
    """Split train data randomly and reproducibly into build and validation sets."""
    X = np.asarray(X)
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    n_val = max(1, int(n * validation_fraction))
    validation_indices = indices[:n_val]
    build_indices = indices[n_val:]
    return X[build_indices].copy(), X[validation_indices].copy()
