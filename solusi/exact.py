import numpy as np


class ExactNearestNeighbor:
    def __init__(self, batch_size=500):
        self.batch_size = int(batch_size)
        self.X_train = None

    def fit(self, X_train):
        self.X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        return self

    def score(self, X_test):
        if self.X_train is None:
            raise RuntimeError("fit must be called before score")
        X_test = np.ascontiguousarray(X_test, dtype=np.float32)
        if X_test.shape[1] != self.X_train.shape[1]:
            raise ValueError("test feature count does not match training feature count")
        train_norm = np.einsum("ij,ij->i", self.X_train, self.X_train)
        result = np.empty(X_test.shape[0], dtype=np.float32)

        for start in range(0, X_test.shape[0], self.batch_size):
            end = min(start + self.batch_size, X_test.shape[0])
            batch = X_test[start:end]
            test_norm = np.einsum("ij,ij->i", batch, batch)
            distances_sq = test_norm[:, None] + train_norm[None, :] - 2.0 * batch @ self.X_train.T
            np.maximum(distances_sq, 0.0, out=distances_sq)
            result[start:end] = np.sqrt(np.min(distances_sq, axis=1))

        return result
