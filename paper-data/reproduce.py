#!/usr/bin/env python3
"""Rebuild Tables I-VII in memory or export them to a separate directory."""

import argparse
import csv
import io
import re
from pathlib import Path

from calculations.candidate_validation import validation_rows
from calculations.execution import conversion_rows
from calculations.migration import cost_rows, migration_rows
from calculations.repair import repair_tables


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


def rebuild(root):
    repair, ablation = repair_tables(root)
    return {
        "01_candidate_validation.csv": validation_rows(root),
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
