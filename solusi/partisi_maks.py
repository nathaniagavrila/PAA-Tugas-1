"""Partisi cepat dengan optimasi lanjutan, untuk CPU (NumPy) dan GPU (PyTorch).

Cluster, jumlah cluster yang diperiksa, dan hasil skornya mengikuti ide yang sama
dengan solusi/partisi_cepat.py. Bedanya, semua pasangan (data test, cluster)
dikelompokkan sekaligus, sehingga setiap cluster cukup dikunjungi satu kali.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from solusi.partisi_cepat import PartisiCepat


class PartisiMaks(PartisiCepat):
    """Versi CPU. `thread` > 1 membagi pekerjaan per cluster."""

    def __init__(self, k=1024, p=16, thread=1, blok_centroid=512, blok_cluster=256, **lain):
        super().__init__(k, p, blok_centroid=blok_centroid, blok_cluster=blok_cluster, **lain)
        if k > 65536:
            raise ValueError("k maksimal 65536")
        self.thread = thread

    def fit(self, X_train):
        super().fit(X_train)
        # Kolom tambahan berisi |z|^2 / 2, jadi satu perkalian matriks langsung
        # menghasilkan |z|^2 / 2 - q.z.
        self.ZA = np.hstack([-self.Z, self.setengah_sq[:, None]])
        return self

    def _centroid(self, X):
        return self._terdekat(X, self.p)

    def _satu_cluster(self, g, X, urut, batas_q, jarak, indeks):
        z0, z1 = self.batas[g], self.batas[g + 1]
        if z0 == z1:
            return
        A = self.ZA[z0:z1].T
        for i in range(batas_q[g], batas_q[g + 1], self.blok_cluster):
            posisi = urut[i:min(i + self.blok_cluster, batas_q[g + 1])]
            q = np.ones((len(posisi), X.shape[1] + 1), dtype=np.float32)
            q[:, :-1] = X[posisi // self.p] - self.C[g]
            D = q @ A
            a = D.argmin(axis=1)
            sq = np.einsum("ij,ij->i", q[:, :-1], q[:, :-1])
            jarak[posisi] = D[np.arange(len(a)), a] + 0.5 * sq
            indeks[posisi] = z0 + a

    def score(self, X_test):
        X_test = np.asarray(X_test)
        X = (X_test - self.pusat).astype(np.float32)
        with ThreadPoolExecutor(self.thread) as pool:
            potongan = np.array_split(X, self.thread)
            kandidat = np.concatenate(list(pool.map(self._centroid, potongan))).ravel()

            # uint16 membuat NumPy memakai radix sort, yang waktunya linear.
            urut = np.argsort(kandidat.astype(np.uint16), kind="stable")
            jumlah = np.bincount(kandidat, minlength=self.k)
            batas_q = np.concatenate(([0], np.cumsum(jumlah)))
            jarak = np.full(len(kandidat), np.inf, dtype=np.float32)
            indeks = np.zeros(len(kandidat), dtype=np.int32)
            list(pool.map(
                lambda g: self._satu_cluster(g, X, urut, batas_q, jarak, indeks),
                np.argsort(-jumlah)))  # cluster paling ramai lebih dulu

        pilih = jarak.reshape(-1, self.p).argmin(axis=1)
        z = indeks.reshape(-1, self.p)[np.arange(len(X)), pilih]
        selisih = X_test.astype(np.float64) - self.Z64[z]
        return np.sqrt(np.einsum("ij,ij->i", selisih, selisih))


def buat_final(thread=1):
    """Algoritma final: 512 cluster, 8 cluster diperiksa."""
    return PartisiMaks(k=512, p=8, thread=thread)


class PartisiGPU:
    """Versi PyTorch. Waktu memindahkan data ke dan dari GPU termasuk di fit/score."""

    def __init__(self, k=1024, p=16, iterasi=5, sampel=50_000, seed=42,
                 device="cuda", blok=65_536, maks_elemen=50_000_000):
        self.k, self.p, self.iterasi = k, p, iterasi
        self.sampel, self.seed, self.device = sampel, seed, device
        self.blok, self.maks_elemen = blok, maks_elemen

    def _ke_gpu(self, X):
        import torch
        return torch.as_tensor(np.array(X), device=self.device).double()

    def _terdekat(self, X, p):
        import torch
        h = 0.5 * (self.C * self.C).sum(1)
        return torch.cat([torch.topk(h - x @ self.C.T, p, dim=1, largest=False, sorted=False).indices
                          for x in X.split(self.blok)])

    def fit(self, X_train):
        import torch
        X64 = self._ke_gpu(X_train)
        self.k = min(self.k, len(X64))
        self.p = min(self.p, self.k)
        self.pusat = X64.mean(0)
        X = (X64 - self.pusat).float()
        rng = np.random.default_rng(self.seed)
        n = min(len(X), max(self.sampel, self.k))
        S = X[torch.as_tensor(rng.choice(len(X), n, replace=False), device=self.device)]
        self.C = S[:self.k].clone()
        for _ in range(self.iterasi):
            a = self._terdekat(S, 1)[:, 0]
            jumlah = torch.bincount(a, minlength=self.k)
            total = torch.zeros(self.k, X.shape[1], dtype=torch.float64, device=self.device)
            total.index_add_(0, a, S.double())
            rata = (total / jumlah.clamp(min=1)[:, None]).float()
            self.C = torch.where(jumlah[:, None] > 0, rata, self.C)
        a = self._terdekat(X, 1)[:, 0]
        urut = torch.argsort(a, stable=True)
        self.batas = [0] + torch.bincount(a, minlength=self.k).cumsum(0).tolist()
        self.Z64 = X64[urut]
        self.Z = (self.Z64 - self.pusat - self.C[a[urut]].double()).float()
        self.h = 0.5 * (self.Z * self.Z).sum(1)
        return self

    def score(self, X_test):
        import torch
        T = self._ke_gpu(X_test)
        X = (T - self.pusat).float()
        kandidat = self._terdekat(X, self.p).ravel()
        urut = torch.argsort(kandidat, stable=True)
        batas_q = [0] + torch.bincount(kandidat, minlength=self.k).cumsum(0).tolist()
        jarak = torch.full((len(kandidat),), float("inf"), device=self.device)
        indeks = torch.zeros(len(kandidat), dtype=torch.int64, device=self.device)
        for g in range(self.k):
            z0, z1 = self.batas[g], self.batas[g + 1]
            if z0 == z1:
                continue
            langkah = max(1, self.maks_elemen // (z1 - z0))
            for i in range(batas_q[g], batas_q[g + 1], langkah):
                posisi = urut[i:min(i + langkah, batas_q[g + 1])]
                q = X[torch.div(posisi, self.p, rounding_mode="floor")] - self.C[g]
                d, a = (self.h[z0:z1] - q @ self.Z[z0:z1].T).min(dim=1)
                jarak[posisi] = d + 0.5 * (q * q).sum(1)
                indeks[posisi] = z0 + a
        pilih = jarak.view(-1, self.p).argmin(1, keepdim=True)
        z = indeks.view(-1, self.p).gather(1, pilih)[:, 0]
        return (T - self.Z64[z]).square().sum(1).sqrt().cpu().numpy()


class ExactGPU:
    """KNN exact di GPU: setiap data test dibandingkan dengan semua data train."""

    def __init__(self, device="cuda", blok=512):
        self.device, self.blok = device, blok

    def fit(self, X_train):
        import torch
        self.Z64 = torch.as_tensor(np.array(X_train), device=self.device).double()
        self.pusat = self.Z64.mean(0)
        self.Z = (self.Z64 - self.pusat).float()
        self.h = 0.5 * (self.Z * self.Z).sum(1)
        return self

    def score(self, X_test):
        import torch
        T = torch.as_tensor(np.array(X_test), device=self.device).double()
        X = (T - self.pusat).float()
        z = torch.cat([(self.h - x @ self.Z.T).argmin(1) for x in X.split(self.blok)])
        return (T - self.Z64[z]).square().sum(1).sqrt().cpu().numpy()
