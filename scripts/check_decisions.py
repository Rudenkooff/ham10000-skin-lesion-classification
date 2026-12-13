"""Compare argmax and independent class thresholds on the same saved scores."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(directory):
    thresholds = {r["class"]: float(r["threshold"])
                  for r in rows(directory / "class_thresholds_calibration.csv")}
    if len(thresholds) != 7 or "mel" not in thresholds:
        raise ValueError("Expected seven class thresholds including mel")
    counts = Counter()
    histogram = Counter()
    for row in rows(directory / "final_test_probabilities.csv"):
        scores = {k: float(row["score_" + k]) for k in thresholds}
        winner = max(scores, key=scores.get)
        positives = {k for k in thresholds if scores[k] >= thresholds[k]}
        histogram[len(positives)] += 1
        counts["top_below_threshold"] += winner not in positives
        for rule, predicted in (("argmax", winner == "mel"), ("threshold", "mel" in positives)):
            actual = row["dx"] == "mel"
            key = ("T" if predicted == actual else "F") + ("P" if predicted else "N")
            counts[rule + "_" + key] += 1
    print("Positive classes per image:", dict(sorted(histogram.items())))
    print("Multiple labels:", sum(n for k, n in histogram.items() if k > 1))
    for label, amount in sorted(counts.items()):
        print(label, amount)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
