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


def test_partition_scores_approximate_exact_ordering_on_subset():
    rng = np.random.default_rng(11)
    train = rng.normal(size=(500, 8)).astype(np.float32)
    test = rng.normal(size=(30, 8)).astype(np.float32)
    exact = ExactNearestNeighbor(batch_size=30).fit(train).score(test)
    detector = PartitionDetector(
        n_clusters=16,
        partitions_to_search=4,
        lloyd_iterations=5,
        batch_size=7,
        seed=11,
    )
    approximate = detector.fit(train).score(test)

    correlation = np.corrcoef(exact, approximate)[0, 1]
    assert np.isfinite(correlation)
    assert correlation > 0.5


def test_partition_rejects_invalid_parameters():
    for kwargs in (
        {"n_clusters": 0},
        {"partitions_to_search": 0},
        {"lloyd_iterations": 0},
        {"batch_size": 0},
    ):
        try:
            PartitionDetector(**kwargs)
        except ValueError:
            continue
        raise AssertionError("invalid parameter must raise ValueError")


def test_partition_handles_empty_cluster_and_small_batch():
    train = np.array([
        [0, 0],
        [0, 0],
        [10, 10],
        [10, 10],
    ], dtype=np.float32)
    test = np.array([[1, 1]], dtype=np.float32)
    detector = PartitionDetector(
        n_clusters=4,
        partitions_to_search=4,
        lloyd_iterations=2,
        batch_size=1,
        seed=1,
    )
    scores = detector.fit(train).score(test)
    assert scores.shape == (1,)
    assert np.isfinite(scores).all()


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
