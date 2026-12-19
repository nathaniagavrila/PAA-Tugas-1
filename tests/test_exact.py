import numpy as np

from solusi.data import split_indices
from solusi.exact import ExactKNN


def test_sama_dengan_loop_sederhana():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 32)).astype(np.float32)
    Q = rng.normal(size=(57, 32)).astype(np.float32)
    acuan = [np.linalg.norm(X - q, axis=1).min() for q in Q]
    # 57 tidak habis dibagi 10, jadi batch terakhir yang lebih kecil ikut teruji.
    np.testing.assert_allclose(ExactKNN(batch_size=10).fit(X).score(Q), acuan, rtol=1e-5)


def test_data_train_berskor_nol():
    X = np.random.default_rng(1).normal(size=(300, 32)).astype(np.float32)
    np.testing.assert_allclose(ExactKNN().fit(X).score(X), 0, atol=1e-6)


def test_jarak_sangat_kecil_dibanding_norm():
    rng = np.random.default_rng(2)
    pusat = rng.normal(size=32)
    X = (pusat + 1e-4 * rng.normal(size=(2000, 32))).astype(np.float32)
    Q = (pusat + 1e-4 * rng.normal(size=(50, 32))).astype(np.float32)
    acuan = [np.linalg.norm(X.astype(np.float64) - q, axis=1).min() for q in Q]
    np.testing.assert_allclose(ExactKNN().fit(X).score(Q), acuan, rtol=1e-5)


def test_split_lengkap_tanpa_tumpang_tindih():
    build, val = split_indices(1000)
    assert len(val) == 200
    assert sorted([*build, *val]) == list(range(1000))
