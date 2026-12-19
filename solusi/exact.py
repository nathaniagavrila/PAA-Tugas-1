"""KNN exact (k=1) versi batch, sebagai acuan kebenaran untuk solusi lain."""

import numpy as np


class ExactKNN:
    """Skor anomali = jarak Euclidean ke data train terdekat.

    Waktu score O(M * N * d). Memori tambahan O(batch_size * N).
    Batch 100 dengan N = 337.500 membutuhkan sekitar 270 MB.

    Perhitungan memakai float64. Jarak di dataset ini sangat kecil dibanding
    norm datanya, sehingga float32 bisa salah memilih tetangga terdekat.
    """

    def __init__(self, batch_size=100):
        self.batch_size = batch_size

    def fit(self, X_train):
        self.X = np.asarray(X_train, dtype=np.float64)
        self.sq = np.einsum("ij,ij->i", self.X, self.X)
        return self

    def score(self, X_test):
        skor = np.empty(len(X_test))
        for awal in range(0, len(X_test), self.batch_size):
            Q = np.asarray(X_test[awal : awal + self.batch_size], dtype=np.float64)
            # |q - x|^2 = |q|^2 + |x|^2 - 2 q.x, dan |q|^2 tidak memengaruhi argmin.
            D = Q @ self.X.T
            D *= -2
            D += self.sq
            terdekat = D.argmin(axis=1)
            # Hitung ulang langsung agar nilai jaraknya tidak terkena galat pembulatan.
            skor[awal : awal + len(Q)] = np.linalg.norm(Q - self.X[terdekat], axis=1)
        return skor
