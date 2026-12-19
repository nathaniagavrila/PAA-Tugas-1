"""Memuat dataset AgriFood dan membagi data train.

Cek struktur dataset dari root repo:
    python -m solusi.data
"""

from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

N_TRAIN = 337_500
H, W = 1000, 900
N_FITUR = 32


def load_train():
    """Fitur train (337500, 32), semuanya dianggap normal."""
    return np.load(DATA_DIR / "our_AgriFood_memory_bank.npy", mmap_mode="r")


def load_test():
    """Fitur test (900000, 32). Hanya untuk testing."""
    return np.load(DATA_DIR / "our_AgriFoodall_features.npy", mmap_mode="r")


def load_labels():
    """Label test (900000,). Hanya untuk evaluasi akhir."""
    return np.load(DATA_DIR / "AgriFood_labels.npy").ravel()


def split_indices(n, n_blok=50, setiap=5):
    """Bagi indeks 0..n-1 menjadi build dan validasi per blok berurutan.

    Satu dari setiap `setiap` blok menjadi validasi (default 20%). Dibagi per
    blok, bukan acak per baris, karena baris yang berdekatan mungkin mirip.
    Validasi diambil dari blok yang tersebar agar mewakili seluruh data.
    Hasilnya selalu sama karena tidak memakai bilangan acak.
    """
    blok = np.arange(n) * n_blok // n
    is_val = blok % setiap == setiap - 1
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def split_train(X_train):
    """Kembalikan (X_build, X_val) dari data train."""
    idx_build, idx_val = split_indices(len(X_train))
    return X_train[idx_build], X_train[idx_val]


def cek_struktur():
    """Cek struktur saja, tanpa statistik test atau proporsi label."""
    for nama, X, shape in [
        ("train", load_train(), (N_TRAIN, N_FITUR)),
        ("test", load_test(), (H * W, N_FITUR)),
    ]:
        assert X.shape == shape, f"shape {nama}: {X.shape}, seharusnya {shape}"
        assert X.dtype == np.float32, f"dtype {nama}: {X.dtype}"
        n_rusak = int((~np.isfinite(X)).sum())
        print(f"{nama:<6} shape={X.shape} dtype={X.dtype} NaN/Inf={n_rusak}")

    y = load_labels()
    nilai = np.unique(y).tolist()
    assert y.shape == (H * W,), f"shape label: {y.shape}"
    assert nilai == [0, 1], f"nilai label: {nilai}"
    print(f"label  shape={y.shape} dtype={y.dtype} nilai unik={nilai}")

    idx_build, idx_val = split_indices(N_TRAIN)
    gabungan = np.sort(np.concatenate([idx_build, idx_val]))
    assert np.array_equal(gabungan, np.arange(N_TRAIN)), "pembagian tidak lengkap"
    print(f"split  build={len(idx_build)} validasi={len(idx_val)}")


if __name__ == "__main__":
    cek_struktur()
