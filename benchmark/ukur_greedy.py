"""Ukur waktu greedy langsung pada seluruh data test.

Jalankan dari root repo: python -m benchmark.ukur_greedy --mesin rog
Memakai 1 thread dan median, sama seperti pengukuran partisi. Label tidak dipakai.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from solusi.data import load_test, load_train
from solusi.greedy import GreedyDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesin", required=True, help="nama mesin, misalnya rog")
    p.add_argument("--wakil", type=int, default=2700)
    p.add_argument("--ulang", type=int, default=3)
    p.add_argument("--coba", type=int, help="pakai sejumlah data test saja")
    p.add_argument("--output", default="hasil/waktu_greedy.csv")
    args = p.parse_args()

    # np.array menyalin ke RAM agar waktu baca disk tidak ikut terukur.
    train = np.array(load_train())
    test = np.array(load_test()[:args.coba])

    fit, score = [], []
    with threadpool_limits(limits=1):
        for i in range(args.ulang):
            detector = GreedyDetector(n_wakil=args.wakil)
            mulai = time.perf_counter()
            detector.fit(train)
            fit.append(time.perf_counter() - mulai)

            detector.score(test[:5])  # pemanasan
            mulai = time.perf_counter()
            detector.score(test)
            score.append(time.perf_counter() - mulai)
            print(f"Ulangan {i + 1}: fit {fit[-1]:.2f} detik, "
                  f"score {score[-1]:.2f} detik", flush=True)

    fit, score = float(np.median(fit)), float(np.median(score))
    baris = dict(mesin=args.mesin, metode="greedy", n_wakil=args.wakil,
                 N=len(train), M=len(test), thread=1, ulang=args.ulang,
                 fit_detik=fit, score_detik=score, total_detik=fit + score)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris)
        w.writeheader()
        w.writerow(baris)
    print(f"Median: fit {fit:.2f}, score {score:.2f}, total {fit + score:.2f} detik")
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
