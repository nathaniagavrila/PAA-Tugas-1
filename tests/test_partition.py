import numpy as np

from solusi.exact import ExactNearestNeighbor
from solusi.partisi import PartitionDetector
from solusi.threshold import threshold_from_train


def test_exact_matches_simple_loop():
    train = np.array([[0, 0], [3, 4], [5, 0]], dtype=np.float32)
    test = np.array([[1, 0], [4, 3]], dtype=np.float32)
    scores = ExactNearestNeighbor(batch_size=1).fit(train).score(test)
    expected = np.array([
        np.min(np.linalg.norm(train - test[0], axis=1)),
        np.min(np.linalg.norm(train - test[1], axis=1)),
    ], dtype=np.float32)
    np.testing.assert_allclose(scores, expected, rtol=1e-6)


def test_partition_returns_one_score_per_test_row():
    rng = np.random.default_rng(7)
    train = rng.normal(size=(300, 8)).astype(np.float32)
    test = rng.normal(size=(20, 8)).astype(np.float32)
    detector = PartitionDetector(n_clusters=4, partitions_to_search=2,
                                 lloyd_iterations=2, batch_size=100)
    scores = detector.fit(train).score(test)
    assert scores.shape == (20,)
    assert np.isfinite(scores).all()


def test_partition_preserves_every_training_row():
    rng = np.random.default_rng(3)
    train = rng.normal(size=(300, 8)).astype(np.float32)
    detector = PartitionDetector(n_clusters=4, partitions_to_search=2,
                                 lloyd_iterations=2, batch_size=100)
    detector.fit(train)
    count = sum(len(points) for points in detector.members)
    assert count == train.shape[0]


def test_train_threshold_is_derived_without_labels():
    scores = np.array([1, 2, 3, 4, 5, 6], dtype=np.float32)
    threshold = threshold_from_train(scores, tnr=0.95)
    assert threshold == 6.0
