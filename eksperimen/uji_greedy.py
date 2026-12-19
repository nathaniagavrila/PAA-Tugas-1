"""Uji jumlah wakil greedy memakai data build dan validasi saja (tanpa data test).

Jalankan dari root repo: python -m eksperimen.uji_greedy
"""

import csv
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from solusi.data import load_train, split_train
from solusi.exact import ExactKNN
from solusi.greedy import pilih_wakil

PERSEN = (1, 3, 10)
N_QUERY = 5000
OUTPUT = Path("hasil/greedy_m.csv")


def ukur(knn, Q):
    knn.score(Q[:100])  # pemanasan
    waktu = []
    for _ in range(3):
        mulai = time.perf_counter()
        skor = knn.score(Q)
        waktu.append(time.perf_counter() - mulai)
    return skor, float(np.median(waktu))


def main():
    build, val = split_train(load_train())
    Q = val[np.linspace(0, len(val) - 1, N_QUERY).astype(int)]
    exact, t_exact = ukur(ExactKNN().fit(build), Q)

    baris = [dict(metode="exact", m=len(build), fit_detik="", score_detik=t_exact,
                  radius=0, spearman=1, median_skor=np.median(exact))]
    for persen in PERSEN:
        m = len(build) * persen // 100
        mulai = time.perf_counter()
        indeks, radius = pilih_wakil(build, m)
        t_fit = time.perf_counter() - mulai
        rng = np.random.default_rng(0)
        for metode, idx in [("greedy", indeks),
                            ("acak", rng.choice(len(build), m, replace=False))]:
            skor, t = ukur(ExactKNN(1000).fit(build[idx]), Q)
            baris.append(dict(
                metode=metode, m=m,
                fit_detik=t_fit if metode == "greedy" else "", score_detik=t,
                radius=radius[-1] if metode == "greedy" else "",
                spearman=spearmanr(exact, skor).statistic,
                median_skor=np.median(skor)))

    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris[0])
        w.writeheader()
        w.writerows(baris)
    print(OUTPUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
