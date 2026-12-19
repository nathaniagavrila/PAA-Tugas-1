import time

import numpy as np


def inference_deep_knn(memory_bank, features_test, batch_size=500):
    """B1: exact batch KNN using axis=1 semantics."""
    start = time.perf_counter()
    scores = np.empty(features_test.shape[0], dtype=np.float32)
    train = np.ascontiguousarray(memory_bank, dtype=np.float32)
    train_norm = np.einsum("ij,ij->i", train, train)

    for begin in range(0, features_test.shape[0], batch_size):
        end = min(begin + batch_size, features_test.shape[0])
        batch = np.ascontiguousarray(features_test[begin:end], dtype=np.float32)
        test_norm = np.einsum("ij,ij->i", batch, batch)
        distance_sq = test_norm[:, None] + train_norm[None, :] - 2.0 * (batch @ train.T)
        np.maximum(distance_sq, 0.0, out=distance_sq)
        scores[begin:end] = np.sqrt(np.min(distance_sq, axis=1))

    return scores, time.perf_counter() - start
