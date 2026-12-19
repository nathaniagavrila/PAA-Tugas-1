"""Kurva ROC/PR dan gambar mask."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.metrics import auc, precision_recall_curve, roc_curve

# Urutan warna tetap. Gaya garis dibedakan karena kurva bisa saling menimpa.
WARNA = ["#257de0", "#f47230", "#00b894"]
GARIS = ["-", (0, (5, 2)), (0, (1.5, 1.5))]
TINTA, TINTA_2, GRID, SUMBU = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _rapikan(ax, judul, x, y):
    ax.set_title(judul, color=TINTA, loc="left", fontsize=12)
    ax.set_xlabel(x, color=TINTA_2)
    ax.set_ylabel(y, color=TINTA_2)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
    ax.tick_params(colors=TINTA_2, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SUMBU)


def gambar_kurva(skor, labels, output):
    """skor: dict nama metode -> array skor, paling banyak 3 metode."""
    if len(skor) > len(WARNA):
        raise ValueError(f"maksimal {len(WARNA)} metode dalam satu gambar")
    labels = np.asarray(labels).ravel()
    fig, (kiri, kanan) = plt.subplots(1, 2, figsize=(11, 5.4), layout="constrained")
    for (nama, s), warna, garis in zip(skor.items(), WARNA, GARIS):
        s = np.asarray(s).ravel()
        fpr, tpr, _ = roc_curve(labels, s)
        precision, recall, _ = precision_recall_curve(labels, s)
        gaya = dict(color=warna, linestyle=garis, linewidth=2)
        kiri.plot(fpr, tpr, label=f"{nama} (AUC {auc(fpr, tpr):.3f})", **gaya)
        kanan.plot(recall, precision,
                   label=f"{nama} (AUC {auc(recall, precision):.3f})", **gaya)
    acak = dict(color=TINTA_2, linewidth=1, label="Tebakan acak", zorder=1)
    kiri.plot([0, 1], [0, 1], **acak)
    kanan.axhline(labels.mean(), **acak)
    _rapikan(kiri, "Kurva ROC", "False positive rate", "True positive rate")
    _rapikan(kanan, "Kurva Precision-Recall", "Recall", "Precision")
    for ax in (kiri, kanan):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  frameon=False, labelcolor=TINTA)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def gambar_mask(mask, bentuk, output):
    """mask: dict judul -> array 0/1, digambar berdampingan."""
    h, w = bentuk
    fig, axes = plt.subplots(1, len(mask), figsize=(5 * len(mask), 5 * h / w + 0.6),
                             layout="constrained", squeeze=False)
    for ax, (judul, m) in zip(axes[0], mask.items()):
        ax.imshow(np.asarray(m).reshape(h, w), cmap=ListedColormap(["#efefef", "#0f4a96"]),
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(judul, color=TINTA, fontsize=13)
        ax.axis("off")
    fig.supxlabel("Biru tua = anomali, abu-abu = normal", color=TINTA_2, fontsize=11)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
