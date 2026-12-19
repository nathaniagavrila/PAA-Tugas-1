import gc
import platform
import time

import numpy as np
import psutil


def measure_fit_score(detector, X_train, X_test, repeats=3):
    times = {"fit": [], "score": [], "total": []}
    scores = None

    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        detector.fit(X_train)
        fit_end = time.perf_counter()
        scores = detector.score(X_test)
        score_end = time.perf_counter()

        times["fit"].append(fit_end - start)
        times["score"].append(score_end - fit_end)
        times["total"].append(score_end - start)

    return {
        key: {"median": float(np.median(values)), "values": values}
        for key, values in times.items()
    }, psutil.Process().memory_info().rss, scores


def system_info():
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
