import argparse
import csv
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solusi.partisi import PartitionDetector
from solusi.data import load_train, load_test


def median_time(detector, train, test, repeats=3):
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        detector.fit(train)
        detector.score(test)
        values.append(time.perf_counter() - start)
    return float(np.median(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="hasil/skala.csv")
    args = parser.parse_args()

    train = np.asarray(load_train())
    test = np.asarray(load_test())
    rows = []

    for n in (10_000, 30_000, 100_000, 337_500):
        elapsed = median_time(
            PartitionDetector(n_clusters=min(128, n // 100), partitions_to_search=4,
                              lloyd_iterations=3, batch_size=5000),
            train[:n],
            test[:1_000],
        )
        rows.append({"dimension": "N", "size": n, "M": 1_000, "N": n,
                     "median_seconds": elapsed})

    n_full = min(train.shape[0], 337_500)
    for m in (1_000, 10_000, 100_000):
        elapsed = median_time(
            PartitionDetector(n_clusters=128, partitions_to_search=4,
                              lloyd_iterations=3, batch_size=5000),
            train[:n_full],
            test[:m],
            repeats=3,
        )
        rows.append({"dimension": "M", "size": m, "N": n_full, "M": m,
                     "median_seconds": elapsed})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(output)


if __name__ == "__main__":
    main()
