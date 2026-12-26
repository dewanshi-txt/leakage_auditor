"""Run the probe on every script in labels.csv and compare with the answer key."""
import csv
import importlib
import sys
from pathlib import Path

from common.series import make_series
from pairs.decomposition.settings import STEP, train_end
from probes.future_change import future_change_probe

ROOT = Path(__file__).parent


def load_labels():
    with open(ROOT / "labels.csv", newline="") as f:
        return list(csv.DictReader(f))


def pick_cuts(n):
    """One cut at the start of the test period and two inside it."""
    start = train_end(n)
    return [start, start + 5 * STEP, start + 10 * STEP]


def audit(script, seed=0):
    series = make_series(seed=seed)
    pipeline = importlib.import_module(script)
    return future_change_probe(pipeline.build_features, series, pick_cuts(len(series)))


def main():
    wrong = 0
    print(f"{'script':<40}{'expected':<16}{'got':<16}{'past moved':<13}match")
    for row in load_labels():
        result = audit(row["script"])
        match = result.verdict == row["expected"]
        wrong += not match
        print(f"{row['script']:<40}{row['expected']:<16}{result.verdict:<16}"
              f"{result.change_pct:<13.4f}{'yes' if match else 'NO'}")
    print("('past moved' = biggest change in past features, % of their spread)")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
