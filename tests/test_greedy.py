from itertools import combinations

import numpy as np
import pytest

from solusi.exact import ExactKNN
from solusi.greedy import GreedyDetector, pilih_wakil


def test_contoh_kecil():
    X = np.array([[1], [2], [3], [10], [12], [20]], dtype=float)
    indeks, radius = pilih_wakil(X, 3)
    assert X[indeks].ravel().tolist() == [1, 20, 10]
    np.testing.assert_allclose(radius, [19, 9, 2])


def test_batas_skor():
    rng = np.random.default_rng(0)
    X, Q = rng.normal(size=(400, 8)), rng.normal(size=(50, 8))
    exact = ExactKNN().fit(X).score(Q)
    det = GreedyDetector(n_wakil=40).fit(X)
    skor = det.score(Q)
    assert (skor >= exact - 1e-9).all()
    assert (skor <= exact + det.radius + 1e-9).all()


def test_semua_jadi_wakil_sama_dengan_exact():
    rng = np.random.default_rng(1)
    X, Q = rng.normal(size=(100, 8)), rng.normal(size=(20, 8))
    np.testing.assert_allclose(
        GreedyDetector(n_wakil=100).fit(X).score(Q), ExactKNN().fit(X).score(Q)
    )


def test_radius_maksimal_dua_kali_optimal():
    X = np.random.default_rng(2).normal(size=(12, 2))
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    optimal = min(D[:, list(c)].min(axis=1).max() for c in combinations(range(12), 3))
    assert pilih_wakil(X, 3)[1][-1] <= 2 * optimal + 1e-9


def test_m_tidak_valid():
    with pytest.raises(ValueError):
        pilih_wakil(np.zeros((3, 2)), 4)
