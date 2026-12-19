import numpy as np

from solusi.exact import ExactKNN
from solusi.partisi_cepat import PartisiCepat


def data(n, seed):
    """Data rapat di sekitar titik yang jauh dari nol, seperti dataset asli."""
    rng = np.random.default_rng(seed)
    return (0.7 + 0.001 * rng.normal(size=(n, 32))).astype(np.float32)


def test_semua_cluster_diperiksa_sama_dengan_exact():
    X, Q = data(600, 0), data(80, 1)
    cepat = PartisiCepat(k=12, p=12, sampel=300).fit(X).score(Q)
    np.testing.assert_allclose(cepat, ExactKNN().fit(X).score(Q), rtol=1e-5)


def test_skor_tidak_pernah_di_bawah_exact():
    X, Q = data(600, 2), data(80, 3)
    cepat = PartisiCepat(k=12, p=2).fit(X).score(Q)
    assert (cepat >= ExactKNN().fit(X).score(Q) - 1e-7).all()


def test_ukuran_blok_tidak_mengubah_skor():
    X, Q = data(600, 4), data(80, 5)
    a = PartisiCepat(k=12, p=3).fit(X).score(Q)
    b = PartisiCepat(k=12, p=3, blok_centroid=7, blok_cluster=5).fit(X).score(Q)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_data_kembar_dan_k_lebih_besar_dari_n():
    X = np.ones((5, 32), dtype=np.float32)
    assert (PartisiCepat(k=50, p=4).fit(X).score(X) == 0).all()
