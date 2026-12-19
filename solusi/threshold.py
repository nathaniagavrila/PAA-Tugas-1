import numpy as np


def threshold_from_train(scores_val, tnr=0.95):
    """Train-only threshold at the requested true-negative rate."""
    scores = np.asarray(scores_val, dtype=np.float64).ravel()
    return float(np.quantile(scores, tnr, method="higher"))
