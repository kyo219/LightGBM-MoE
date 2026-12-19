"""Separate starting score, number of boosting rounds and total leaf capacity.

Run after benchmark.py --download. Fixed settings throughout. No model selection.
"""

import csv
import sys

import numpy as np
from benchmark import cost
from benchmark_tasks import SOURCES, load

import lightgbm_moe as lgb


def measure(data, split, method, average):
    params = {
        "boosting": "mixture" if method == "moe" else "gbdt",
        "boost_from_average": average,
        "objective": "regression",
        "learning_rate": 0.15,
        "num_leaves": 8,
        "min_data_in_leaf": 30,
        "num_threads": 1,
        "force_col_wise": True,
        "verbosity": -1,
        "seed": 917,
    }
    train, test = split.train, split.test
    rounds = (1, 21, 168) if method == "moe" else (1, 21, 63, 168, 504)
    model = lgb.Booster({**params, "num_iterations": rounds[-1]}, lgb.Dataset(data.x[train], label=data.y[train]))
    previous = 0
    for count in rounds:
        for _ in range(previous, count):
            model.update()
        previous = count
        error = model.predict(data.x[test]) - data.y[test]
        yield count, count * cost(method, 8), np.mean(error), np.sqrt(np.mean(error**2))


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("task fold n method boost_from_average rounds leaf_cap bias rmse".split())
    for task in SOURCES:
        data = load(task)
        for i, split in enumerate(data.splits):
            for method, average in (("single", True), ("moe", False), ("moe", True)):
                for row in measure(data, split, method, average):
                    writer.writerow([task, i, len(split.test), method, int(average), *row])


if __name__ == "__main__":
    main()
