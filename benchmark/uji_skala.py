import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solusi.data import load_test, load_train
from solusi.partisi import PartitionDetector


REPEATS = 3
M_SIZES = (1_000, 10_000, 100_000, 900_000)


def new_detector(n):
    return PartitionDetector(
        n_clusters=min(128, n),
        partitions_to_search=4,
        lloyd_iterations=5,
        batch_size=5000,
    )


def measure_fit_and_score(train, test):
    fit_times = []
    score_times = []
    detector = None

    for _ in range(REPEATS):
        detector = new_detector(len(train))
        start = time.perf_counter()
        detector.fit(train)
        fit_end = time.perf_counter()
        detector.score(test[:5])
        start_score = time.perf_counter()
        detector.score(test)
        score_end = time.perf_counter()
        fit_times.append(fit_end - start)
        score_times.append(score_end - start_score)

    return float(np.median(fit_times)), float(np.median(score_times)), detector


def measure_score(detector, test):
    detector.score(test[:5])
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        detector.score(test)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def add_row(rows, dimension, size, n, m, fit_seconds, score_seconds):
    rows.append({
        "dimension": dimension,
        "size": size,
        "N": n,
        "M": m,
        "fit_seconds": fit_seconds,
        "score_seconds": score_seconds,
        "total_seconds": fit_seconds + score_seconds,
        "thread": 1,
        "fit_repeats": REPEATS,
        "score_repeats": REPEATS,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="hasil/skala.csv")
    args = parser.parse_args()

    train = np.asarray(load_train())
    test = np.asarray(load_test())
    if test.shape[0] != M_SIZES[-1]:
        raise ValueError(
            f"Expected {M_SIZES[-1]} test rows for the full-M measurement, "
            f"got {test.shape[0]}"
        )
    rows = []

    with threadpool_limits(limits=1):
        for n in (10_000, 30_000, 100_000, 337_500):
            fit_seconds, score_seconds, _ = measure_fit_and_score(
                train[:n], test[:1_000]
            )
            add_row(
                rows, "N", n, n, 1_000, fit_seconds, score_seconds
            )

        full_train = train[:337_500]
        full_fit_seconds, _, detector = measure_fit_and_score(
            full_train, test[:1_000]
        )
        for m in M_SIZES:
            score_seconds = measure_score(detector, test[:m])
            add_row(
                rows, "M", m, len(full_train), m, full_fit_seconds, score_seconds
            )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dimension", "size", "N", "M", "fit_seconds", "score_seconds",
        "total_seconds", "thread", "fit_repeats", "score_repeats",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(output)


if __name__ == "__main__":
    main()
