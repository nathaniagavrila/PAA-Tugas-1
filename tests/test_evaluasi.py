import ast
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sklearn import metrics

from evaluasi.jalankan import evaluasi
from evaluasi.metrik import evaluate

H, W = 40, 30


def data_buatan():
    rng = np.random.default_rng(0)
    labels = np.zeros((H, W), dtype=np.uint8)
    labels[10:20, 5:20] = 1
    return rng.normal(size=H * W) + 1.5 * labels.ravel(), labels.ravel()


def fungsi_dosen():
    """Ambil fungsi dari main.py tanpa menjalankan programnya."""
    sumber = Path(__file__).parents[1] / "baseline" / "main.py"
    pohon = ast.parse(sumber.read_text(encoding="utf-8"))
    pohon.body = [n for n in pohon.body if isinstance(n, ast.FunctionDef)]
    plt = MagicMock()
    plt.subplots.return_value = (MagicMock(), MagicMock())
    ruang = {"np": np, "plt": plt, "H": H, "W": W, **vars(metrics)}
    exec(compile(pohon, str(sumber), "exec"), ruang)
    return ruang


def test_sama_dengan_metrik_dosen():
    skor, labels = data_buatan()
    dosen = fungsi_dosen()
    roc, pr, *_ = dosen["evaluate"](skor, labels)
    f1, acc = dosen["f1_acc_at_tnr95"](skor, labels)
    m = evaluate(skor, labels, threshold=1.0)
    np.testing.assert_allclose(
        [m["roc_auc"], m["pr_auc"], m["f1_tnr95"], m["accuracy_tnr95"]],
        [roc, pr, f1, acc])


def test_metrik_pada_threshold():
    m = evaluate([0.1, 0.9, 0.8, 0.2], [0, 0, 1, 1], threshold=0.5)
    assert (m["precision"], m["recall"], m["f1"], m["accuracy"]) == (0.5, 0.5, 0.5, 0.5)


def test_panjang_berbeda_ditolak():
    with pytest.raises(ValueError):
        evaluate([0.1, 0.2, 0.3], [0, 1], threshold=0.5)


def test_file_hasil_dibuat(tmp_path):
    skor, labels = data_buatan()
    evaluasi({"A": (skor, 1.5), "B": (skor * 2, 3.0)}, labels, (H, W), tmp_path)
    for nama in ("metrik.csv", "gambar/kurva.png", "gambar/mask.png"):
        assert (tmp_path / nama).stat().st_size > 0
