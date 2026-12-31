"""Run the right probe on every script in labels.csv and compare with the answer key."""
import csv
import importlib
import sys
from pathlib import Path

from common.series import make_series
from common.settings import STEP, train_end
from probes.future_change import future_change_probe
from probes.timestamps import timestamps_probe

ROOT = Path(__file__).parent


def load_labels():
    with open(ROOT / "labels.csv", newline="") as f:
        return list(csv.DictReader(f))


def pick_cuts(n):
    """Every forecast time in the test period, except the last (nothing comes after it)."""
    return list(range(train_end(n), n, STEP))


def audit(script, seed=0):
    series = make_series(seed=seed)
    pipeline = importlib.import_module(script)
    if hasattr(pipeline, "split_samples"):          # the script decides who goes in train and test
        return timestamps_probe(*pipeline.split_samples(len(series)))
    return future_change_probe(pipeline.build_features, series, pick_cuts(len(series)))


def main():
    wrong = 0
    print(f"{'script':<40}{'expected':<16}{'got':<16}{'match':<7}evidence")
    for row in load_labels():
        result = audit(row["script"])
        match = result.verdict == row["expected"]
        wrong += not match
        print(f"{row['script']:<40}{row['expected']:<16}{result.verdict:<16}"
              f"{'yes' if match else 'NO':<7}{result.evidence}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
