"""Partisi versi cepat: ide sama dengan solusi/partisi.py, implementasi dioptimasi.

Perbedaannya:
1. K-means dilatih pada sampel data train, lalu semua data dibagi sekali saja.
2. Cluster lebih banyak dan lebih kecil, jadi lebih sedikit jarak yang dihitung.
3. Data disimpan relatif terhadap centroid-nya. Nilainya jadi kecil, sehingga
   float32 cukup teliti untuk mencari tetangga terdekat.
4. Data test dikelompokkan per cluster sebelum dihitung, jadi operasi matriksnya
   besar dan jumlah panggilannya sedikit.
5. Jarak akhir dihitung ulang dengan float64 dari selisih langsung.
"""

import numpy as np


class PartisiCepat:
    def __init__(self, k=1024, p=4, iterasi=5, sampel=50_000, seed=42,
                 blok_centroid=4096, blok_cluster=2048):
        self.k, self.p, self.iterasi = k, p, iterasi
        self.sampel, self.seed = sampel, seed
        self.blok_centroid, self.blok_cluster = blok_centroid, blok_cluster

    def _terdekat(self, X, p):
        """Indeks p centroid terdekat untuk setiap baris X, bentuk (len(X), p)."""
        hasil = np.empty((len(X), p), dtype=np.int32)
        setengah_sq = 0.5 * np.einsum("ij,ij->i", self.C, self.C)
        for i in range(0, len(X), self.blok_centroid):
            # |x|^2 sama untuk semua centroid, jadi tidak perlu untuk urutan.
            D = setengah_sq - X[i:i + self.blok_centroid] @ self.C.T
            baris = np.arange(len(D))
            for j in range(p):
                c = D.argmin(axis=1)
                hasil[i:i + len(D), j] = c
                D[baris, c] = np.inf
        return hasil

    def fit(self, X_train):
        X_train = np.asarray(X_train)
        self.k = min(self.k, len(X_train))
        self.p = min(self.p, self.k)
        rng = np.random.default_rng(self.seed)
        self.pusat = X_train.mean(axis=0, dtype=np.float64)
        X = (X_train - self.pusat).astype(np.float32)

        n = min(len(X), max(self.sampel, self.k))
        S = X[rng.choice(len(X), n, replace=False)]
        self.C = S[:self.k].copy()
        for _ in range(self.iterasi):
            a = self._terdekat(S, 1)[:, 0]
            urut = np.argsort(a, kind="stable")
            jumlah = np.bincount(a, minlength=self.k)
            isi = np.flatnonzero(jumlah)
            awal = np.concatenate(([0], np.cumsum(jumlah)[:-1]))[isi]
            total = np.add.reduceat(S[urut], awal, axis=0, dtype=np.float64)
            self.C[isi] = total / jumlah[isi, None]

        a = self._terdekat(X, 1)[:, 0]
        urut = np.argsort(a, kind="stable")
        self.batas = np.concatenate(([0], np.cumsum(np.bincount(a, minlength=self.k))))
        self.Z64 = X_train[urut].astype(np.float64)
        self.C64 = self.C.astype(np.float64) + self.pusat
        self.Z = (self.Z64 - self.C64[a[urut]]).astype(np.float32)
        self.setengah_sq = 0.5 * np.einsum("ij,ij->i", self.Z, self.Z)
        return self

    def score(self, X_test):
        X_test = np.asarray(X_test)
        kandidat = self._terdekat((X_test - self.pusat).astype(np.float32), self.p)
        terbaik = np.full(len(X_test), np.inf)
        for j in range(self.p):
            c = kandidat[:, j]
            urut = np.argsort(c, kind="stable")
            batas_q = np.concatenate(([0], np.cumsum(np.bincount(c, minlength=self.k))))
            for g in range(self.k):
                z0, z1 = self.batas[g], self.batas[g + 1]
                if z0 == z1:
                    continue
                for i in range(batas_q[g], batas_q[g + 1], self.blok_cluster):
                    baris = urut[i:min(i + self.blok_cluster, batas_q[g + 1])]
                    Q = X_test[baris].astype(np.float64)
                    D = self.setengah_sq[z0:z1] - (Q - self.C64[g]).astype(np.float32) @ self.Z[z0:z1].T
                    selisih = Q - self.Z64[z0 + D.argmin(axis=1)]
                    d2 = np.einsum("ij,ij->i", selisih, selisih)
                    terbaik[baris] = np.minimum(terbaik[baris], d2)
        return np.sqrt(terbaik)
