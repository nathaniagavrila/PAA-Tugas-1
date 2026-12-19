"""Ukur waktu B0, B1, dan B2, lalu ekstrapolasi ke seluruh data test.

Jalankan dari root repo: python -m benchmark.ukur_baseline --mesin rog
Semua metode memakai 1 thread BLAS dan data test yang sama. Label tidak dipakai.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark.baseline_knn import b0, b1
from solusi.data import load_test, load_train
from solusi.exact import ExactKNN


def b2(features_test, memory_bank):
    """KNN exact versi batch, termasuk waktu fit."""
    return ExactKNN().fit(memory_bank).score(features_test)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesin", required=True, help="nama mesin, misalnya rog")
    p.add_argument("--ukuran", type=int, nargs="+", default=[100, 500, 1000])
    p.add_argument("--ulang", type=int, default=3)
    p.add_argument("--output", default="hasil/waktu.csv")
    args = p.parse_args()
    if len(set(args.ukuran)) < 2:
        p.error("--ukuran butuh minimal dua nilai berbeda untuk ekstrapolasi")

    # np.array menyalin ke RAM agar waktu baca disk tidak ikut terukur.
    train = np.array(load_train())
    test = load_test()
    n_penuh = len(test)

    baris = []
    with threadpool_limits(limits=1):
        for nama, fungsi in [("B0", b0), ("B1", b1), ("B2", b2)]:
            fungsi(np.array(test[:5]), train)  # pemanasan
            median = []
            for m in args.ukuran:
                Q = np.array(test[np.linspace(0, n_penuh - 1, m).astype(int)])
                waktu = []
                for _ in range(args.ulang):
                    mulai = time.perf_counter()
                    fungsi(Q, train)
                    waktu.append(time.perf_counter() - mulai)
                median.append(float(np.median(waktu)))
                baris.append(dict(mesin=args.mesin, metode=nama, jenis="diukur",
                                  M=m, N=len(train), thread=1, ulang=args.ulang,
                                  detik=median[-1], r2=""))
                print(f"{nama} M={m}: {median[-1]:.3f} detik", flush=True)

            # Waktu = a*M + b. R^2 mendekati 1 berarti ekstrapolasi linear wajar.
            a, b = np.polyfit(args.ukuran, median, 1)
            r2 = np.corrcoef(args.ukuran, median)[0, 1] ** 2
            penuh = a * n_penuh + b
            baris.append(dict(mesin=args.mesin, metode=nama, jenis="ekstrapolasi",
                              M=n_penuh, N=len(train), thread=1, ulang="",
                              detik=penuh, r2=r2))
            print(f"{nama} perkiraan M={n_penuh}: {penuh / 3600:.2f} jam (R2={r2:.4f})",
                  flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris[0])
        w.writeheader()
        w.writerows(baris)
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
