import numpy as np
import pytest

from solusi.exact import ExactKNN
from solusi.partisi_cepat import PartisiCepat
from solusi.partisi_maks import ExactGPU, PartisiGPU, PartisiMaks


def data(n, seed):
    rng = np.random.default_rng(seed)
    return (0.7 + 0.001 * rng.normal(size=(n, 32))).astype(np.float32)


X, Q = data(600, 0), data(80, 1)


@pytest.mark.parametrize("thread", [1, 3])
def test_cpu_sama_dengan_partisi_cepat(thread):
    acuan = PartisiCepat(k=12, p=3).fit(X).score(Q)
    np.testing.assert_allclose(
        PartisiMaks(k=12, p=3, thread=thread, blok_cluster=7).fit(X).score(Q), acuan, rtol=1e-5)


def test_cpu_semua_cluster_sama_dengan_exact():
    np.testing.assert_allclose(
        PartisiMaks(k=12, p=12).fit(X).score(Q), ExactKNN().fit(X).score(Q), rtol=1e-5)


def test_gpu_sama_dengan_acuan():
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    np.testing.assert_allclose(PartisiGPU(k=12, p=3, device=device, maks_elemen=500).fit(X).score(Q),
                               PartisiCepat(k=12, p=3).fit(X).score(Q), rtol=1e-5)
    exact = ExactKNN().fit(X).score(Q)
    np.testing.assert_allclose(PartisiGPU(k=12, p=12, device=device).fit(X).score(Q), exact, rtol=1e-5)
    np.testing.assert_allclose(ExactGPU(device=device, blok=30).fit(X).score(Q), exact, rtol=1e-5)
