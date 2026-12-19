"""Salinan loop baseline/main.py untuk diukur waktunya.

Satu-satunya perubahan pada loop: print per iterasi dihapus karena ikut
terhitung dalam waktu, dan jumlah data test mengikuti masukan.
"""

import numpy as np


def _loop(features_test, memory_bank, axis):
    all_scores = []
    for i in range(len(features_test)):
        distances = np.linalg.norm(memory_bank - features_test[i], axis=axis)
        all_scores.append(np.min(distances))
    return np.array(all_scores)


def b0(features_test, memory_bank):
    """Baseline asli: axis=0, yaitu norm per fitur."""
    return _loop(features_test, memory_bank, axis=0)


def b1(features_test, memory_bank):
    """KNN exact: axis=1, yaitu jarak ke setiap data train."""
    return _loop(features_test, memory_bank, axis=1)
