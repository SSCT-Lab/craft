#!/usr/bin/env python3
"""Rebuild Tables II-VII in memory or export them to a separate directory."""

import argparse
import csv
import io
import json
import re
from itertools import groupby
from pathlib import Path

from calculations.execution import conversion_rows, pt2pd_counts
from calculations.migration import cost_rows, migration_rows


ROOT = Path(__file__).resolve().parent


def bug_rows(root):
    """Table II contains manual classifications, transcribed without inferring IDs."""
    text = (root / "provenance/paper_tables.tex").read_text(encoding="utf-8")
    table = text.split(r"\label{tab:bug-summary}", 1)[1].split(r"\bottomrule", 1)[0]
    fields = ("paper_id", "framework", "root_cause", "failure_symptom", "module", "status")
    rows = []
    for line in table.splitlines():
        if not re.match(r"^\s*\d+\s*&", line):
            continue
        cells = re.split(r"(?<!\\)&", line.strip().removesuffix(r"\\"))
        if len(cells) != len(fields):
            raise ValueError(f"Invalid bug summary row: {line}")
        rows.append(dict(zip(fields, (s.strip().replace(r"\&", "&") for s in cells))))
    if [int(r["paper_id"]) for r in rows] != list(range(1, 31)):
        raise ValueError("Incomplete bug summary")
    return rows


def pool(rows):
    """Sum raw counts before computing any rates."""
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def repair_counts(root, folders):
    batches = []
    for folder in folders:
        repair = json.loads((root / folder / "repair_stats_summary.json").read_bytes())["repair_stats"]
        mutate = json.loads((root / folder / "mutate_stats_summary.json").read_bytes())["mutate_stats"]
        counts = {"F0": repair["effective_failed_total"]}
        counts.update({f"R{i}": repair["repaired_at"][str(i)] for i in (1, 2, 3)})
        counts.update({f"VR{i}_count": repair["post_repair_mutation_success"][str(i)] for i in (1, 2)})
        counts["S0"] = mutate["initial_success_total"]
        counts.update({f"VS{i}_count": mutate["mutate_success_at"][str(i)] for i in (1, 2, 3)})
        batches.append(counts)
    return pool(batches)


def recovered(counts):
    return sum(counts[f"R{i}"] for i in (1, 2, 3))


def repair_row(direction, counts):
    row = dict(direction=direction, **counts)
    for i in (1, 2, 3):
        row[f"RR{i}_percent"] = round(100 * counts[f"R{i}"] / counts["F0"], 2)
    for i in (1, 2):
        row[f"VR{i}_percent"] = round(100 * counts[f"VR{i}_count"] / recovered(counts), 2)
    for i in (1, 2, 3):
        row[f"VS{i}_percent"] = round(100 * counts[f"VS{i}_count"] / counts["S0"], 2)
    return row


def ablation_row(direction, counts):
    n = counts["F0"] + counts["S0"]
    return dict(direction=direction, N=n, S_R=counts["S0"] + recovered(counts),
                S_NR=counts["S0"], gain_pp=round(100 * recovered(counts) / n, 2))


def repair_tables(root):
    """Tables VI and VII share the same attempts and effective failure counts."""
    counts = {}
    for group in json.loads((root / "repair/index.json").read_bytes()):
        direction = group["direction"]
        values = repair_counts(root, group["summary_directories"])
        components = group["component_summary_directories"]
        if components and repair_counts(root, components) != values:
            raise ValueError(f"Component batch mismatch: {direction}")
        if direction == "pt2pd" and pt2pd_counts(root) != values:
            raise ValueError("PT-to-PD operator logs disagree with the repair summary")
        counts[direction] = values
    repair = [repair_row(d, v) for d, v in counts.items()]
    repair.append(repair_row("Total", pool(list(counts.values()))))
    ablation = []
    for source, directions in groupby(counts, key=lambda d: d.split("2")[0]):
        pairs = list(directions)
        ablation.extend(ablation_row(d, counts[d]) for d in pairs)
        ablation.append(ablation_row(f"Total ({source})", pool([counts[d] for d in pairs])))
    return repair, ablation


def rebuild(root):
    repair, ablation = repair_tables(root)
    return {
        "02_bug_summary.csv": bug_rows(root),
        "03_traditional_conversion.csv": conversion_rows(root),
        "04_fixed_source_migration.csv": migration_rows(root),
        "05_generation_cost.csv": cost_rows(root),
        "06_repair_fuzzing.csv": repair,
        "07_no_repair_ablation.csv": ablation,
    }


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write new CSVs outside paper-data instead of comparing")
    args = parser.parse_args()
    tables = rebuild(ROOT)
    if args.output_dir:
        dest = args.output_dir.resolve()
        if dest.is_relative_to(ROOT):
            parser.error("Choose an output directory outside paper-data")
        dest.mkdir(parents=True, exist_ok=True)
        if any((dest / name).exists() for name in tables):
            parser.error("Choose a directory without existing table files")
    for name, rows in tables.items():
        data = csv_bytes(rows)
        if args.output_dir:
            with (dest / name).open("xb") as stream:
                stream.write(data)
        elif data != (ROOT / "tables" / name).read_bytes():
            raise ValueError(f"Rebuilt table differs from archive: {name}")
        print(f"{'Wrote' if args.output_dir else 'Matched'} {name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
