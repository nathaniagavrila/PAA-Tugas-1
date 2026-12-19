"""Cari batas kecepatan partisi di CPU dan GPU. Label test tidak dipakai.

Jalankan dari root repo: python -m eksperimen.uji_batas --mesin rog

Kualitas: Spearman terhadap KNN exact pada 5.000 data validasi (data build 270.000).
Waktu   : seluruh data train dan data test, median beberapa ulangan.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from solusi.data import load_test, load_train, split_train
from solusi.exact import ExactKNN
from solusi.partisi_maks import ExactGPU, PartisiGPU, PartisiMaks

KONFIGURASI = [(256, 4), (512, 4), (512, 8), (1024, 4), (1024, 8), (1024, 16), (2048, 16)]
BATAS_SPEARMAN = 0.999


def ukur(fungsi, ulang):
    waktu = []
    for _ in range(ulang):
        mulai = time.perf_counter()
        hasil = fungsi()
        waktu.append(time.perf_counter() - mulai)
    return float(np.median(waktu)), hasil


def nama_gpu():
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesin", required=True)
    p.add_argument("--ulang", type=int, default=3)
    p.add_argument("--thread", type=int, nargs="+", default=sorted({1, 6, os.cpu_count()}))
    p.add_argument("--coba", type=int, help="pakai sejumlah data test saja")
    p.add_argument("--output", default="hasil/batas_kecepatan.csv")
    args = p.parse_args()

    train, test = np.array(load_train()), np.array(load_test()[:args.coba])
    build, validasi = split_train(train)
    Q = validasi[np.linspace(0, len(validasi) - 1, 5000).astype(int)]
    exact = ExactKNN().fit(build).score(Q)
    gpu = nama_gpu()
    print("GPU:", gpu or "tidak tersedia, hanya CPU yang diuji", flush=True)

    uji = [("CPU", t, k, q, lambda t=t, k=k, q=q: PartisiMaks(k, q, thread=t))
           for t in args.thread for k, q in KONFIGURASI]
    if gpu:
        uji += [("GPU", "", k, q, lambda k=k, q=q: PartisiGPU(k, q)) for k, q in KONFIGURASI]
        uji += [("GPU exact", "", "", "", ExactGPU)]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    baris = []
    with threadpool_limits(limits=1):
        for alat, thread, k, periksa, buat in uji:
            skor = buat().fit(build).score(Q)  # sekaligus pemanasan
            fit, detector = ukur(lambda: buat().fit(train), args.ulang)
            score, _ = ukur(lambda: detector.score(test), args.ulang)
            baris.append(dict(
                mesin=args.mesin, alat=alat, gpu=gpu if "GPU" in alat else "",
                thread_score=thread, k=k, p=periksa, N=len(train), M=len(test),
                ulang=args.ulang, fit_detik=fit, score_detik=score, total_detik=fit + score,
                spearman=float(spearmanr(exact, skor)[0]),
                skor_sama=float(np.mean(np.abs(skor - exact) < 1e-9))))
            b = baris[-1]
            print(f"{alat} thread={thread} k={k} p={periksa}: fit {fit:.2f}, score {score:.2f}, "
                  f"total {fit + score:.2f} detik | Spearman {b['spearman']:.5f}", flush=True)
            # Ditulis setiap kali agar hasil tidak hilang kalau proses berhenti.
            with output.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=baris[0])
                w.writeheader()
                w.writerows(baris)

    print(f"\nTercepat dengan Spearman minimal {BATAS_SPEARMAN}:")
    for alat, thread in dict.fromkeys((b["alat"], b["thread_score"]) for b in baris):
        lolos = [b for b in baris if (b["alat"], b["thread_score"]) == (alat, thread)
                 and b["spearman"] >= BATAS_SPEARMAN]
        if lolos:
            b = min(lolos, key=lambda b: b["total_detik"])
            print(f"  {alat} thread={thread}: k={b['k']} p={b['p']}, {b['total_detik']:.2f} detik")
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
