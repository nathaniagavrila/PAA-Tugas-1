"""Evaluasi akhir: tabel metrik, kurva, dan mask.

PERHATIAN: skrip ini membuka label test. Jalankan hanya setelah algoritma,
parameter, dan threshold final sudah di-commit.

Contoh dari root repo, dengan format --metode NAMA FILE_SKOR THRESHOLD:
    python -m evaluasi.jalankan --metode "KNN exact" hasil/skor_b2.npy 0.0021 \
                                --metode "Partisi" hasil/scores.npy 0.0021
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from evaluasi.metrik import evaluate
from evaluasi.visual import gambar_kurva, gambar_mask
from solusi.data import H, W, load_labels


def evaluasi(metode, labels, bentuk, output_dir):
    """metode: dict nama -> (skor, threshold). Mengembalikan baris tabel metrik."""
    output_dir = Path(output_dir)
    (output_dir / "gambar").mkdir(parents=True, exist_ok=True)

    baris = [{"metode": nama, **evaluate(s, labels, t)} for nama, (s, t) in metode.items()]
    with (output_dir / "metrik.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=baris[0])
        w.writeheader()
        w.writerows(baris)

    gambar_kurva({n: s for n, (s, _) in metode.items()}, labels,
                 output_dir / "gambar" / "kurva.png")
    gambar_mask({"Label": labels, **{n: np.ravel(s) >= t for n, (s, t) in metode.items()}},
                bentuk, output_dir / "gambar" / "mask.png")
    return baris


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metode", nargs=3, action="append", required=True,
                   metavar=("NAMA", "FILE_SKOR", "THRESHOLD"))
    p.add_argument("--output-dir", default="hasil")
    args = p.parse_args()

    metode = {nama: (np.load(file), float(t)) for nama, file, t in args.metode}
    for b in evaluasi(metode, load_labels(), (H, W), args.output_dir):
        print(b)


if __name__ == "__main__":
    main()
