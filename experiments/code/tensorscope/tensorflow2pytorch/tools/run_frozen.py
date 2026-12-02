"""Run the TensorScope migration adapter on the published TensorFlow fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from experiments.baseline_fixtures import FrozenFixtures, tensorflow_case

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from common import protocol, read_json, write_json
from intent import (build_audit_record, build_source_intent_contract, export_audit_csv,
                    finalize_audits, read_review_csv)
from tensorscope_adapter import TensorScopeAdapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parents[1] / "data" / "tensorflow")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--review-csv", type=Path, action="append", default=[])
    parser.add_argument("--adjudications", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    config = protocol()
    seeds = read_json(args.data / "tf_test_cases.json")
    with FrozenFixtures(args.data) as fixtures:
        rows = [row for row in fixtures.rows if row["source_status"] == "eligible"]
        if args.case_id:
            rows = [row for row in rows if row["case_id"] in args.case_id]
            unknown = set(args.case_id) - {row["case_id"] for row in rows}
            if unknown:
                parser.error(f"Unknown or ineligible source case IDs: {', '.join(sorted(unknown))}")
        outcomes = []
        for row in rows:
            case_id = row["case_id"]
            saved = output / "records" / f"{case_id}.json"
            if saved.is_file():
                previous = read_json(saved)
                if previous["fixture"] != row["fixture"]:
                    raise ValueError(f"Different source fixture in existing record for {case_id}.")
                outcomes.append(previous)
                continue
            source = output / "source" / case_id
            fixtures.extract(row, source)
            case = tensorflow_case(row, seeds, source)
            attempts = output / "attempts" / case_id
            attempts.mkdir(parents=True, exist_ok=True)
            attempt = max((int(path.name) for path in attempts.iterdir() if path.name.isdecimal()), default=0) + 1
            attempt_dir = attempts / f"{attempt:03d}"
            attempt_dir.mkdir()
            adapter = TensorScopeAdapter(
                attempt_dir, timeout=config["conversion_timeout_seconds"],
                execution_timeout=config["execution_timeout_seconds"],
                max_repairs=config["max_repairs"], opset=config["onnx_opset"],
            )
            result = adapter.run(case)
            record = {
                "case_id": case_id, "fixture": row["fixture"], "executable": result["executable"],
                "status": result["status"], "result": result,
                "source_contract": build_source_intent_contract(case),
                "audit": build_audit_record(case, "tensorscope", result.get("execution", {}),
                                            result.get("target_code_path")),
            }
            write_json(saved, record)
            outcomes.append(record)
            print(f"{case_id} {record['status']}", flush=True)
    audits = [row["audit"] for row in outcomes]
    export_audit_csv(audits, output / "reviews_template.csv")
    reviews = [review for path in args.review_csv for review in read_review_csv(path)]
    adjudications = read_json(args.adjudications) if args.adjudications else None
    finalized = finalize_audits(audits, reviews, adjudications=adjudications)
    write_json(output / "audits_finalized.json", finalized)
    successes = sum(row["executable"] for row in outcomes)
    pending = sum(audit["review_status"] in {"pending", "disagreement"} for audit in finalized)
    summary = {"N": len(outcomes), "S": successes, "S_over_N": successes / len(outcomes),
               "P": None if pending else sum(audit["counts_as_preserved"] for audit in finalized),
               "intent_reviews_pending": pending}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
