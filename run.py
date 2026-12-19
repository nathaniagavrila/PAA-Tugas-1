import argparse
import time
from pathlib import Path

import numpy as np

from solusi.partisi import PartitionDetector
from solusi.data import load_train, load_test
from solusi.threshold import threshold_from_train
from solusi.data import split_train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clusters", type=int, default=128)
    parser.add_argument("--search", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--output-dir", default="hasil")
    args = parser.parse_args()

    X_train = load_train()
    X_test = load_test()
    if args.test_limit:
        X_test = X_test[:args.test_limit]

    build, validation = split_train(
        X_train,
        validation_fraction=0.2,
        seed=42,
    )

    detector = PartitionDetector(
        n_clusters=args.clusters,
        partitions_to_search=args.search,
        lloyd_iterations=args.iterations,
        batch_size=5000,
    )

    start = time.perf_counter()
    detector.fit(build)
    fit_time = time.perf_counter() - start

    start = time.perf_counter()
    validation_scores = detector.score(validation[:50000])
    score_val_time = time.perf_counter() - start
    threshold = threshold_from_train(validation_scores)

    start = time.perf_counter()
    test_scores = detector.score(X_test)
    score_test_time = time.perf_counter() - start

    predictions = (test_scores >= threshold).astype(np.uint8)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "scores.npy", test_scores)
    np.save(output_dir / "predictions.npy", predictions)

    print(f"fit_seconds={fit_time:.6f}")
    print(f"validation_score_seconds={score_val_time:.6f}")
    print(f"test_score_seconds={score_test_time:.6f}")
    print(f"threshold={threshold:.8f}")
    print(f"test_scores_shape={test_scores.shape}")
    print(f"anomaly_count={int(predictions.sum())}")


if __name__ == "__main__":
    main()
