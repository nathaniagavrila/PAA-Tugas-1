"""Kandidat greedy: k-center (farthest-first traversal)."""

import numpy as np

from solusi.exact import ExactKNN


def pilih_wakil(X, m, awal=0):
    """Pilih m wakil secara greedy.

    Pilihan greedy: di setiap langkah, ambil data yang paling jauh dari semua
    wakil yang sudah terpilih. Pilihan itu tidak pernah diubah lagi.

    Mengembalikan (indeks, radius). radius[i] adalah jarak terjauh data mana pun
    ke wakil terdekatnya setelah i+1 wakil terpilih. Karena urutannya tetap,
    i+1 indeks pertama juga merupakan hasil greedy untuk m = i+1.

    Waktu O(N * m * d), memori O(N * d).
    """
    X = np.asarray(X, dtype=np.float64)
    if not 1 <= m <= len(X):
        raise ValueError("m harus di antara 1 dan jumlah data")
    sq = np.einsum("ij,ij->i", X, X)
    jarak_sq = np.full(len(X), np.inf)
    indeks = np.empty(m, dtype=np.int64)
    radius = np.empty(m)

    terpilih = awal
    for i in range(m):
        indeks[i] = terpilih
        # Hanya jarak ke wakil terbaru yang perlu dihitung.
        ke_wakil_baru = sq + sq[terpilih] - 2 * (X @ X[terpilih])
        np.minimum(jarak_sq, ke_wakil_baru, out=jarak_sq)
        jarak_sq[terpilih] = 0
        terpilih = int(jarak_sq.argmax())
        radius[i] = np.sqrt(max(jarak_sq[terpilih], 0))
    return indeks, radius


class GreedyDetector:
    """Skor anomali = jarak ke wakil terdekat.

    Untuk setiap data: skor exact <= skor greedy <= skor exact + radius.
    Waktu score O(M * m * d).
    """

    def __init__(self, n_wakil=2700, batch_size=1000):
        self.n_wakil = n_wakil
        self.batch_size = batch_size

    def fit(self, X_train):
        self.indeks, radius = pilih_wakil(X_train, self.n_wakil)
        self.radius = float(radius[-1])
        self.knn = ExactKNN(self.batch_size).fit(X_train[self.indeks])
        return self

    def score(self, X_test):
        return self.knn.score(X_test)
