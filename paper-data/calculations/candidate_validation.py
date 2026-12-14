"""Calculate Table I from the case documents in experiments/candidate_validation."""

import csv
import sys
from pathlib import Path


def _row(framework, verified, excluded):
    candidates = verified + excluded
    if not candidates:
        raise ValueError(f"No case documents for {framework}")
    rate = round(100 * excluded / candidates, 1)
    return dict(framework=framework, candidates=candidates, verified=verified,
                false_alarm_percent=rate)


def validation_rows(root):
    base = root.parent / "experiments" / "candidate_validation"
    rows = []
    total_verified = total_excluded = 0
    for folder, name in (("paddle", "PaddlePaddle"), ("tensorflow", "TensorFlow"),
                         ("pytorch", "PyTorch")):
        directory = base / folder
        verified = sum(p.is_file() for p in directory.glob("issue_*.md"))
        excluded = sum(p.is_file() for p in directory.glob("candidate_*.md"))
        rows.append(_row(name, verified, excluded))
        total_verified += verified
        total_excluded += excluded
    rows.append(_row("Total", total_verified, total_excluded))
    return rows


if __name__ == "__main__":
    results = validation_rows(Path(__file__).resolve().parents[1])
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
