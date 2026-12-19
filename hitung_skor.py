"""Hitung skor seluruh data test dan threshold untuk satu metode.

Semua metode memakai prosedur yang sama: fit pada data build, threshold dari
data validasi train, lalu skor data test. Label test tidak dibuka.

Jalankan dari root repo:
    python hitung_skor.py final       (algoritma final: 512 cluster, periksa 8)
    python hitung_skor.py exact
    python hitung_skor.py partisi     (partisi versi awal)
    python hitung_skor.py greedy
    python hitung_skor.py exact --coba 2000     (percobaan, tidak menyimpan file)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from solusi.data import load_test, load_train, split_train
from solusi.exact import ExactKNN
from solusi.greedy import GreedyDetector
from solusi.partisi import PartitionDetector
from solusi.partisi_maks import buat_final
from solusi.threshold import threshold_from_train

DETECTOR = {"final": buat_final, "exact": ExactKNN, "partisi": PartitionDetector,
            "greedy": GreedyDetector}
TNR = 0.95


def skor_bertahap(detector, X, nama, potongan=20_000):
    """Skor per potongan agar hemat RAM dan progresnya terlihat."""
    hasil = []
    mulai = time.perf_counter()
    for awal in range(0, len(X), potongan):
        hasil.append(detector.score(np.array(X[awal : awal + potongan])))
        selesai = min(awal + potongan, len(X))
        menit = (time.perf_counter() - mulai) / 60
        print(f"{nama}: {selesai}/{len(X)} ({menit:.1f} menit)", flush=True)
    return np.concatenate(hasil)


def cek_skor(skor):
    if not np.isfinite(skor).all():
        raise ValueError("skor mengandung NaN atau Inf")
    if (skor == 0).mean() > 0.5:
        raise ValueError("lebih dari separuh skor bernilai 0, kemungkinan masalah presisi float32")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("metode", choices=DETECTOR)
    p.add_argument("--coba", type=int, metavar="JUMLAH",
                   help="pakai sebagian data saja dan jangan simpan hasil")
    p.add_argument("--output-dir", default="hasil")
    args = p.parse_args()

    build, val = split_train(load_train())
    test = load_test()
    if args.coba:
        val = val[np.linspace(0, len(val) - 1, args.coba).astype(int)]
        test = test[np.linspace(0, len(test) - 1, args.coba).astype(int)]

    detector = DETECTOR[args.metode]()
    parameter = {k: v for k, v in vars(detector).items() if isinstance(v, (int, float))}
    detector.fit(build)

    skor_val = skor_bertahap(detector, val, "validasi")
    cek_skor(skor_val)
    threshold = threshold_from_train(skor_val, tnr=TNR)
    print(f"threshold = {threshold!r}")

    skor_test = skor_bertahap(detector, test, "test")
    cek_skor(skor_test)

    if args.coba:
        print("Mode percobaan: hasil tidak disimpan.")
        return

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    file_skor = output / f"skor_{args.metode}.npy"
    np.save(file_skor, skor_test)
    info = dict(metode=args.metode, parameter=parameter, threshold=threshold, tnr=TNR,
                n_build=len(build), n_validasi=len(val), n_test=len(test))
    (output / f"skor_{args.metode}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f'Argumen evaluasi: --metode "{args.metode}" {file_skor.as_posix()} {threshold!r}')


if __name__ == "__main__":
    main()
