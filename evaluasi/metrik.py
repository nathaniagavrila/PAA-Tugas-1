"""Metrik evaluasi, dengan definisi yang sama seperti baseline/main.py."""

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def metrik_pada_threshold(scores, labels, threshold):
    """Precision, recall, F1, dan akurasi. Data anomali jika skor >= threshold."""
    prediksi = scores >= threshold
    anomali = labels == 1
    tp = int((prediksi & anomali).sum())
    fp = int((prediksi & ~anomali).sum())
    fn = int((~prediksi & anomali).sum())
    tn = int((~prediksi & ~anomali).sum())
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
    }


def evaluate(scores, labels, threshold, tnr=0.95):
    """Hitung semua metrik untuk satu metode.

    `threshold` berasal dari data validasi train dan dipakai sebagai hasil solusi.
    Metrik berakhiran _tnr95 memakai threshold yang dicari dari label test, sama
    seperti baseline/main.py. Itu hanya metrik pembanding, bukan threshold solusi.
    """
    scores = np.asarray(scores).ravel()
    labels = np.asarray(labels).ravel()
    if scores.shape != labels.shape:
        raise ValueError(f"jumlah skor {scores.size} dan label {labels.size} berbeda")
    if not np.isfinite(scores).all():
        raise ValueError("skor mengandung NaN atau Inf")
    if np.unique(labels).tolist() != [0, 1]:
        raise ValueError("label harus berisi kelas 0 dan 1")

    fpr, tpr, batas = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    threshold_tnr = batas[np.flatnonzero(fpr <= 1 - tnr)[-1]]
    di_tnr = metrik_pada_threshold(scores, labels, threshold_tnr)

    return {
        "roc_auc": float(auc(fpr, tpr)),
        "pr_auc": float(auc(recall, precision)),
        "f1_tnr95": di_tnr["f1"],
        "accuracy_tnr95": di_tnr["accuracy"],
        "threshold": float(threshold),
        **metrik_pada_threshold(scores, labels, threshold),
    }
