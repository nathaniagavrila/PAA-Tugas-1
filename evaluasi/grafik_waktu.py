"""Grafik perbandingan waktu dan uji skala dari file CSV di hasil/.

Jalankan dari root repo: python -m evaluasi.grafik_waktu
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

BIRU, ABU = "#257de0", "#9a9a9a"
TINTA, TINTA_2, GRID, SUMBU = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def baca(path):
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def angka(x, desimal=1):
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def lama(detik):
    if detik >= 3600:
        return f"{angka(detik / 3600)} jam"
    if detik >= 600:
        return f"{angka(detik / 60)} menit"
    return f"{angka(detik)} detik"


def rapikan(ax, judul):
    ax.set_title(judul, color=TINTA, loc="left", fontsize=12)
    ax.tick_params(colors=TINTA_2, length=0, which="both")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SUMBU)


def grafik_perbandingan(waktu, output):
    """waktu: list (nama, detik, ekstrapolasi). Titik dipakai karena sumbunya log."""
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for y, (nama, detik, ekstrapolasi) in enumerate(reversed(waktu)):
        warna = BIRU if nama.startswith("Final") else ABU
        ax.plot(detik, y, "o", markersize=11, markeredgewidth=2, color=warna,
                markerfacecolor="white" if ekstrapolasi else warna)
        ax.annotate(lama(detik), (detik, y), xytext=(11, 0), textcoords="offset points",
                    va="center", color=TINTA, fontsize=10)
    ax.set_yticks(range(len(waktu)), [n for n, _, _ in reversed(waktu)])
    ax.set_xscale("log")
    nilai = [d for _, d, _ in waktu]
    ax.set_xlim(min(nilai) / 2, max(nilai) * 6)
    ax.set_ylim(-0.6, len(waktu) - 0.4)
    ax.set_xlabel("Total waktu (detik, skala log). Lingkaran kosong = ekstrapolasi", color=TINTA_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    rapikan(ax, "Waktu untuk 900.000 data test, CPU 1 thread")
    ax.tick_params(axis="y", colors=TINTA)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def grafik_skala(x, seri, label_x, judul, output):
    """seri: dict nama -> detik. Mengembalikan kemiringan garis log-log tiap seri."""
    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    kemiringan = {}
    for (nama, y), warna, tanda in zip(seri.items(), [BIRU, "#f47230"], ["o", "s"]):
        kemiringan[nama] = float(np.polyfit(np.log(x), np.log(y), 1)[0])
        ax.plot(x, y, color=warna, marker=tanda, linewidth=2, markersize=8,
                label=f"{nama} (kemiringan {angka(kemiringan[nama], 2)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x, [angka(v, 0) for v in x])
    ax.minorticks_off()
    semua = np.concatenate([np.asarray(v) for v in seri.values()])
    tik = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if semua.min() / 2.5 <= t <= semua.max() * 2.5]
    ax.set_yticks(tik, [f"{t:g}".replace(".", ",") for t in tik])
    ax.set_xlabel(label_x, color=TINTA_2)
    ax.set_ylabel("Waktu (detik)", color=TINTA_2)
    ax.grid(color=GRID, linewidth=0.8)
    rapikan(ax, judul)
    ax.legend(frameon=False, labelcolor=TINTA, loc="best")
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    return kemiringan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", default="hasil/waktu.csv")
    p.add_argument("--greedy", default="hasil/waktu_greedy.csv")
    p.add_argument("--final", default="hasil/waktu_final.csv")
    p.add_argument("--output-dir", default="hasil/gambar")
    args = p.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    penuh = {b["metode"]: float(b["detik"]) for b in baca(args.baseline)
             if b["jenis"] == "ekstrapolasi"}
    final = baca(args.final)
    utama = {b["metode"]: float(b["total_detik"]) for b in final if b["uji"] == "utama"}

    waktu = [("B0: loop dosen", penuh["B0"], True),
             ("B1: loop per data train", penuh["B1"], True),
             ("B2: KNN exact batch", penuh["B2"], True)]
    if "partisi_awal" in utama:
        waktu.append(("Partisi versi awal", utama["partisi_awal"], False))
    waktu += [("Greedy k-center", float(baca(args.greedy)[0]["total_detik"]), False),
              ("Final: partisi cepat", utama["final"], False)]
    grafik_perbandingan(waktu, output / "waktu.png")
    for nama, detik, _ in waktu:
        print(f"{nama}: {lama(detik)}, final {angka(detik / utama['final'])} kali lebih cepat")

    ambil = lambda uji, kolom: [float(b[kolom]) for b in final if b["uji"] == uji]
    print("Kemiringan N:", grafik_skala(
        ambil("skala_N", "N"), {"Fit": ambil("skala_N", "fit_detik"), "Score": ambil("skala_N", "score_detik")},
        "Jumlah data train (N, skala log)", "Waktu terhadap N, dengan M = 900.000", output / "skala_n.png"))
    print("Kemiringan M:", grafik_skala(
        ambil("skala_M", "M"), {"Score": ambil("skala_M", "score_detik")},
        "Jumlah data test (M, skala log)", "Waktu score terhadap M, dengan N = 337.500", output / "skala_m.png"))
    print("Disimpan ke", output)


if __name__ == "__main__":
    main()
