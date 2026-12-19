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
    """Split a contiguous train block into build and validation sets."""
    del seed
    n_val = int(X.shape[0] * validation_fraction)
    n_build = X.shape[0] - n_val
    X = np.asarray(X)
    return X[:n_build].copy(), X[n_build:].copy()
