import numpy as np


class PartitionDetector:
    """Divide train data into clusters, then search the nearest p clusters."""

    def __init__(self, n_clusters=128, partitions_to_search=4, lloyd_iterations=5,
                 batch_size=5000, seed=42):
        self.n_clusters = int(n_clusters)
        self.partitions_to_search = int(partitions_to_search)
        self.lloyd_iterations = int(lloyd_iterations)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.centroids = None
        self.members = None

    def fit(self, X_train):
        rng = np.random.default_rng(self.seed)
        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        n = X_train.shape[0]
        init_ids = rng.choice(n, size=self.n_clusters, replace=False)
        centroids = X_train[init_ids].copy()
        assignment = np.empty(n, dtype=np.int32)

        for _ in range(self.lloyd_iterations):
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                batch = X_train[start:end]
                delta = batch[:, None, :] - centroids[None, :, :]
                distances = np.einsum("ijk,ijk->ij", delta, delta)
                assignment[start:end] = np.argmin(distances, axis=1)

            new_centroids = np.empty_like(centroids)
            for cluster in range(self.n_clusters):
                points = X_train[assignment == cluster]
                if points.shape[0]:
                    new_centroids[cluster] = points.mean(axis=0, dtype=np.float64)
                else:
                    new_centroids[cluster] = X_train[rng.integers(n)]
            centroids = new_centroids

        self.centroids = centroids
        self.members = [
            np.ascontiguousarray(X_train[assignment == cluster])
            for cluster in range(self.n_clusters)
        ]
        return self

    def score(self, X_test):
        X_test = np.ascontiguousarray(X_test, dtype=np.float32)
        scores = np.empty(X_test.shape[0], dtype=np.float32)

        for start in range(0, X_test.shape[0], self.batch_size):
            end = min(start + self.batch_size, X_test.shape[0])
            batch = X_test[start:end]
            delta = batch[:, None, :] - self.centroids[None, :, :]
            centroid_distances = np.einsum("ijk,ijk->ij", delta, delta)
            p = min(self.partitions_to_search, self.n_clusters)
            nearest = np.argpartition(
                centroid_distances, kth=p - 1, axis=1
            )[:, :p]

            for row in range(batch.shape[0]):
                minimum = np.inf
                for cluster in nearest[row]:
                    points = self.members[int(cluster)]
                    if points.shape[0]:
                        point_delta = points - batch[row]
                        distances = np.einsum("ij,ij->i", point_delta, point_delta)
                        minimum = min(minimum, float(np.sqrt(np.min(distances))))
                scores[start + row] = minimum

        return scores
