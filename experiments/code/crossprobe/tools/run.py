"""Run one CrossProbe mapping over published frozen inputs and export review evidence."""

import argparse
import json
from pathlib import Path

from experiments.code.shared.checkpoints import worker_lock
from experiments.code.shared.fixtures import DEFAULT_DATA, FrozenFixtures, plain_name, tensorflow_case
from experiments.code.shared.intent import build_audit_record, export_audit_csv, finalize_audits, read_review_csv

from ..src.alignment import sha256
from ..src.io import read_json, write_json
from ..src.migration import forward_adapter, migrate_forward, migrate_reverse, reverse_audit_case
from ..src.model import Qwen
from .match import CONFIG, protocol
from .prepare import DIRECTIONS, source_apis


def summarize(output, rows):
    results, audits = [], []
    for row in rows:
        task = output / "cases" / row["case_id"] / "terminal.json"
        if task.is_file():
            record = read_json(task)
            results.append(record["result"])
            audits.append(record["audit"])
    reviews_path, adjudications_path = output / "reviews.csv", output / "adjudications.json"
    reviews = read_review_csv(reviews_path) if reviews_path.is_file() else []
    adjudications = read_json(adjudications_path) if adjudications_path.is_file() else None
    final = finalize_audits(audits, reviews, adjudications=adjudications)
    export_audit_csv(audits, output / "reviews_template.csv")
    write_json(output / "audits.json", audits)
    write_json(output / "audits_finalized.json", final)
    for result, audit in zip(results, final):
        result.update(S=int(result["executable"]), P=int(audit["counts_as_preserved"]),
                      intent_label=audit["label"] if result["executable"] else None)
    write_json(output / "case_results.json", results)
    total, completed = len(rows), len(results)
    success = sum(result["S"] for result in results)
    preserved = sum(result["P"] for result in results)
    pending = sum(audit["review_status"] in {"pending", "disagreement"} for audit in final)
    summary = {"N": total, "completed": completed, "S": success,
               "S_over_N": success / total if completed == total else None,
               "P": preserved if completed == total and not pending else None,
               "P_reviewed": preserved, "intent_reviews_pending": pending}
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "summarize"))
    parser.add_argument("--direction", choices=DIRECTIONS, required=True)
    parser.add_argument("--data-root", "--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, help="Process up to this many unfinished cases; the cohort stays fixed.")
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases <= 0:
        parser.error("--max-cases must be positive")
    mapping_result = read_json(args.mapping)
    inputs = mapping_result["basis"]
    variant = inputs["variant"]
    if (inputs["direction"] != args.direction or variant not in {"flash", "bert"}
            or inputs["documentation_sha256"] != sha256(args.docs)
            or inputs["config_sha256"] != sha256(args.config)):
        raise ValueError("Mapping direction, documentation or configuration differs from active inputs.")
    mapping = mapping_result["mapping"]
    if set(mapping) != set(source_apis(args.data_root, args.direction)):
        raise ValueError("The mapping does not cover the published source API cohort.")
    forward = args.direction == "tensorflow2pytorch"
    data_dir = args.data_root / ("tensorflow" if forward else "pytorch")
    docs = read_json(args.docs)["apis"]
    seeds = read_json(data_dir / "tf_test_cases.json") if forward else None
    adapter = forward_adapter(variant, mapping, docs) if forward else None
    settings = protocol(args.config, args.direction)
    output = args.output.resolve()
    manifest = {"direction": args.direction, "variant": variant,
                "mapping_sha256": sha256(args.mapping), "documentation_sha256": sha256(args.docs),
                "source_index_sha256": sha256(data_dir / "source_cases.jsonl"),
                "source_seeds_sha256": sha256(data_dir / "tf_test_cases.json") if forward else None,
                "config_sha256": sha256(args.config)}
    with worker_lock(output), FrozenFixtures(data_dir) as fixtures:
        rows = [row for row in fixtures.rows if row["source_status"] == "eligible"]
        if not rows or not all(plain_name(row["case_id"]) for row in rows):
            raise ValueError("Expected a nonempty cohort with valid case IDs.")
        manifest_path = output / "campaign.json"
        if manifest_path.is_file() and read_json(manifest_path) != manifest:
            raise ValueError("Run inputs changed. Select a new output directory.")
        write_json(manifest_path, manifest)
        if args.phase == "run":
            client = Qwen(settings)
            completed = 0
            for row in rows:
                folder = output / "cases" / row["case_id"]
                terminal = folder / "terminal.json"
                if terminal.is_file():
                    continue
                fixture = folder / "fixture"
                fixtures.extract(row, fixture)
                if forward:
                    case = tensorflow_case(row, seeds, fixture)
                    result = migrate_forward(case, fixture, adapter, client, settings, folder)
                    audit_case = case
                else:
                    case = read_json(fixture / "frozen_case.json")
                    result = migrate_reverse(case, fixture, mapping[row["source_api"]], docs, client, settings, folder)
                    audit_case = reverse_audit_case(case, fixture)
                method = f"crossprobe_{variant}"
                result.update(case_id=row["case_id"], source_api=row["source_api"], method=method)
                audit = build_audit_record(audit_case, method, result.get("execution", {}))
                write_json(terminal, {"result": result, "audit": audit})
                completed += 1
                if args.max_cases is not None and completed >= args.max_cases:
                    break
        print(json.dumps(summarize(output, rows)))


if __name__ == "__main__":
    main()
