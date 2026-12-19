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
        self.member_norms = None
        self.nonempty_clusters = None
        if self.n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if self.partitions_to_search < 1:
            raise ValueError("partitions_to_search must be at least 1")
        if self.lloyd_iterations < 1:
            raise ValueError("lloyd_iterations must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    def fit(self, X_train):
        rng = np.random.default_rng(self.seed)
        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        n = X_train.shape[0]
        if n == 0:
            raise ValueError("X_train must contain at least one row")
        if self.n_clusters > n:
            raise ValueError("n_clusters cannot exceed the number of training rows")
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
            np.ascontiguousarray(X_train[assignment == cluster], dtype=np.float64)
            for cluster in range(self.n_clusters)
        ]
        self.member_norms = [
            np.einsum("ij,ij->i", points, points) for points in self.members
        ]
        self.nonempty_clusters = np.flatnonzero(
            np.fromiter((len(points) > 0 for points in self.members), dtype=bool)
        )
        return self

    def score(self, X_test):
        X_test = np.ascontiguousarray(X_test, dtype=np.float64)
        scores = np.empty(X_test.shape[0], dtype=np.float64)
        if self.centroids is None:
            raise RuntimeError("fit must be called before score")
        if X_test.shape[1] != self.centroids.shape[1]:
            raise ValueError("test feature count does not match training feature count")

        for start in range(0, X_test.shape[0], self.batch_size):
            end = min(start + self.batch_size, X_test.shape[0])
            batch = X_test[start:end]
            centroids = self.centroids.astype(np.float64, copy=False)
            delta = batch[:, None, :] - centroids[None, :, :]
            centroid_distances = np.einsum("ijk,ijk->ij", delta, delta)
            nonempty_distances = centroid_distances[:, self.nonempty_clusters]
            p = min(self.partitions_to_search, len(self.nonempty_clusters))
            nearest = np.argpartition(
                nonempty_distances, kth=p - 1, axis=1
            )[:, :p]
            nearest = self.nonempty_clusters[nearest]
            batch_scores = np.full(batch.shape[0], np.inf, dtype=np.float64)
            batch_norm = np.einsum("ij,ij->i", batch, batch)

            for cluster in np.unique(nearest):
                points = self.members[int(cluster)]
                rows = np.flatnonzero(np.any(nearest == cluster, axis=1))
                queries = batch[rows]
                query_norm = batch_norm[rows]
                distances_sq = (
                    query_norm[:, None]
                    + self.member_norms[int(cluster)][None, :]
                    - 2.0 * (queries @ points.T)
                )
                np.maximum(distances_sq, 0.0, out=distances_sq)
                batch_minimum = np.sqrt(np.min(distances_sq, axis=1))
                batch_scores[rows] = np.minimum(batch_scores[rows], batch_minimum)

            scores[start:end] = batch_scores

        return scores
