"""Uji batas kecepatan partisi versi cepat. Label test tidak dipakai.

Jalankan dari root repo: python -m eksperimen.uji_partisi_cepat --mesin rog

Kualitas : Spearman terhadap KNN exact pada 5.000 data validasi (data build 270.000).
Waktu    : seluruh data train dan data test, median beberapa ulangan.
Aturan memilih, ditetapkan sebelum pengujian di ROG: konfigurasi 1 thread tercepat
dengan Spearman minimal 0,999.
"""

import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from solusi.data import load_test, load_train, split_train
from solusi.exact import ExactKNN
from solusi.partisi_cepat import PartisiCepat

KONFIGURASI = [(128, 4), (256, 4), (256, 8), (512, 4), (512, 8),
               (1024, 4), (1024, 8), (1024, 16)]
BATAS_SPEARMAN = 0.999


def score_paralel(detector, X, thread):
    """Bagi data test ke beberapa thread. BLAS tetap 1 thread per pekerja."""
    if thread == 1:
        return detector.score(X)
    with ThreadPoolExecutor(thread) as pool:
        return np.concatenate(list(pool.map(detector.score, np.array_split(X, thread))))


def ukur(fungsi, ulang):
    waktu = []
    for _ in range(ulang):
        mulai = time.perf_counter()
        hasil = fungsi()
        waktu.append(time.perf_counter() - mulai)
    return float(np.median(waktu)), hasil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesin", required=True)
    p.add_argument("--ulang", type=int, default=3)
    p.add_argument("--thread", type=int, default=os.cpu_count())
    p.add_argument("--output", default="hasil/partisi_cepat.csv")
    args = p.parse_args()

    train, test = np.array(load_train()), np.array(load_test())
    build, validasi = split_train(train)
    Q = validasi[np.linspace(0, len(validasi) - 1, 5000).astype(int)]
    exact = ExactKNN().fit(build).score(Q)

    baris = []
    with threadpool_limits(limits=1):
        for k, periksa in KONFIGURASI:
            skor = PartisiCepat(k, periksa).fit(build).score(Q)
            rho = float(spearmanr(exact, skor)[0])
            sama = float(np.mean(np.abs(skor - exact) < 1e-9))

            fit, detector = ukur(lambda: PartisiCepat(k, periksa).fit(train), args.ulang)
            for thread in sorted({1, args.thread}):
                score, _ = ukur(lambda: score_paralel(detector, test, thread), args.ulang)
                baris.append(dict(
                    mesin=args.mesin, k=k, p=periksa, N=len(train), M=len(test),
                    thread_fit=1, thread_score=thread, ulang=args.ulang,
                    fit_detik=fit, score_detik=score, total_detik=fit + score,
                    spearman=rho, skor_sama=sama))
                print(f"k={k} p={periksa} thread={thread}: fit {fit:.2f}, score {score:.2f}, "
                      f"total {fit + score:.2f} detik | Spearman {rho:.5f}, "
                      f"skor sama {sama:.1%}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris[0])
        w.writeheader()
        w.writerows(baris)

    lolos = [b for b in baris if b["thread_score"] == 1 and b["spearman"] >= BATAS_SPEARMAN]
    if lolos:
        b = min(lolos, key=lambda b: b["total_detik"])
        print(f"Terpilih: k={b['k']} p={b['p']}, total {b['total_detik']:.2f} detik")
    else:
        print("Tidak ada konfigurasi yang memenuhi batas Spearman")
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
