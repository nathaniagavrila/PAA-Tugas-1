"""Ukur waktu algoritma final, uji skalanya, dan partisi versi awal.

Jalankan dari root repo: python -m benchmark.ukur_final --mesin rog
Semua memakai 1 thread dan median beberapa ulangan. Label tidak dipakai.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from solusi.data import load_test, load_train
from solusi.partisi import PartitionDetector
from solusi.partisi_maks import buat_final

UKURAN_N = [50_000, 100_000, 200_000, 337_500]
UKURAN_M = [10_000, 100_000, 300_000, 900_000]


def ukur(buat, train, test, ulang):
    """Median waktu fit dan score."""
    buat().fit(train[:20_000]).score(test[:5])  # pemanasan
    fit, score = [], []
    for _ in range(ulang):
        detector = buat()
        t0 = time.perf_counter()
        detector.fit(train)
        t1 = time.perf_counter()
        detector.score(test)
        t2 = time.perf_counter()
        fit.append(t1 - t0)
        score.append(t2 - t1)
    return float(np.median(fit)), float(np.median(score))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesin", required=True, help="nama mesin, misalnya rog")
    p.add_argument("--ulang", type=int, default=3)
    p.add_argument("--tanpa-awal", action="store_true", help="lewati partisi versi awal")
    p.add_argument("--output", default="hasil/waktu_final.csv")
    args = p.parse_args()

    # np.array menyalin ke RAM agar waktu baca disk tidak ikut terukur.
    train, test = np.array(load_train()), np.array(load_test())
    acak_n = np.random.default_rng(0).permutation(len(train))
    acak_m = np.random.default_rng(1).permutation(len(test))

    uji = [("utama", "final", buat_final, train, test)]
    # Subset diambil acak agar sebaran datanya mirip dengan data penuh.
    uji += [("skala_N", "final", buat_final, train[acak_n[:n]], test) for n in UKURAN_N]
    uji += [("skala_M", "final", buat_final, train, test[acak_m[:m]]) for m in UKURAN_M]
    if not args.tanpa_awal:
        uji += [("utama", "partisi_awal", PartitionDetector, train, test)]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    baris = []
    with threadpool_limits(limits=1):
        for jenis, metode, buat, X, Q in uji:
            fit, score = ukur(buat, X, Q, args.ulang)
            baris.append(dict(mesin=args.mesin, uji=jenis, metode=metode, N=len(X), M=len(Q),
                              thread=1, ulang=args.ulang, fit_detik=fit, score_detik=score,
                              total_detik=fit + score))
            print(f"{jenis} {metode} N={len(X)} M={len(Q)}: fit {fit:.2f}, "
                  f"score {score:.2f}, total {fit + score:.2f} detik", flush=True)
            with output.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=baris[0])
                w.writeheader()
                w.writerows(baris)
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
