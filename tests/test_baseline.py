import numpy as np

from benchmark.baseline_knn import b0, b1
from solusi.exact import ExactKNN

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 32)).astype(np.float32)
Q = rng.normal(size=(15, 32)).astype(np.float32)


def test_b0_sama_dengan_rumus_dosen():
    acuan = [np.min(np.linalg.norm(X - q, axis=0)) for q in Q]
    np.testing.assert_array_equal(b0(Q, X), acuan)


def test_b1_sama_dengan_knn_exact():
    np.testing.assert_allclose(b1(Q, X), ExactKNN().fit(X).score(Q), rtol=1e-5)
