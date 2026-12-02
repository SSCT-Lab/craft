"""Preparation and TensorScope-only campaign driver. There is no CRAFT runner.

verify runs synthetic tests only. pilot/full are explicitly locked until the
user's later authorization is recorded. Importing this module starts no work.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

from common import ROOT, read_json, write_json, sha256, utc_now
from craft_reuse import validate_reuse, load_imported_cases


class GateError(RuntimeError):
    pass


def code_lock(root=ROOT):
    root = Path(root)
    paths = sorted([*root.glob("code/*.py"), *root.glob("tests/test_*.py"), root / "configs/protocol.json"])
    return {str(p.relative_to(root)): sha256(p) for p in paths}


def check_authorization(phase, root=ROOT):
    auth = read_json(Path(root) / "configs/authorization.json")
    if not auth.get(phase, {}).get("approved"):
        raise GateError(f"{phase} is locked: user requested preparation only. No campaign started.")


def check_ready(root=ROOT):
    root = Path(root)
    report = read_json(root / "results/preparation/readiness.json")
    if not report.get("ready_for_pilot") or report.get("code_lock") != code_lock(root):
        raise GateError("Preparation verification is missing, failed, or stale; run verify.")
    return validate_reuse(root)


def verify(root=ROOT):
    """Read existing evidence; execute only tests with independently built fixtures."""
    from execution import child_environment
    root = Path(root)
    config = read_json(root / "configs/protocol.json")
    report = {"schema_version": 1, "created_at": utc_now(), "pilot_started": False,
              "craft_executed": False, "llm_requests": 0, "ready_for_pilot": False}
    report["reuse"] = validate_reuse(root)
    actual = {n: version(n) for n in ["tensorflow", "torch", "numpy", "tf2onnx", "onnx", "onnx2torch", "z3-solver"]}
    expected = read_json(root / "configs/runtime.json")["packages"]
    if any(actual[n] != expected[n] for n in actual):
        raise GateError("Dependency versions changed after preparation")
    report["runtime"] = actual
    command = [config["python"], "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", str(root / "tests"), "-p", "test_*.py", "-v"]
    before_lock = code_lock(root)
    env = child_environment(config["seed"], {"PYTHONPATH": str(root / "code")})
    proc = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", timeout=600)
    log = root / "results/verification/unittest.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout, encoding="utf-8")
    count = re.search(r"Ran (\d+) tests?", proc.stdout)
    report["tests"] = {"returncode": proc.returncode, "count": int(count[1]) if count else 0,
                       "has_skipped_tests": "skipped=" in proc.stdout,
                       "log": str(log), "sha256": sha256(log),
                       "scope": "synthetic fixtures only; no CRAFT/real corpus campaign"}
    report["code_lock"] = code_lock(root)
    report["ready_for_pilot"] = (proc.returncode == 0 and report["reuse"]["valid"]
                                 and before_lock == report["code_lock"]
                                 and report["tests"]["count"] > 0 and not report["tests"]["has_skipped_tests"])
    report["full_comparison_ready"] = report["reuse"]["full_comparison_ready"]
    report["authorization"] = read_json(root / "configs/authorization.json")
    write_json(root / "results/preparation/readiness.json", report)
    return report


def run_campaign(phase, run_name, root=ROOT):
    # Authorization precedes all framework imports, output creation and execution.
    root = Path(root)
    check_authorization(phase, root)
    reuse = check_ready(root)
    if phase == "full":
        if not reuse["full_comparison_ready"]:
            raise GateError("No matching existing full CRAFT evidence. CRAFT reruns are prohibited.")
        pilot_gate = read_json(root / "results/preparation/pilot_acceptance.json")
        if not pilot_gate.get("accepted") or not pilot_gate.get("intent_review_complete"):
            raise GateError("Full run requires completed and reviewed pilot acceptance")
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise GateError("Use a simple unique run directory name")
    out = root / "results" / run_name
    if out.exists():
        raise FileExistsError(out)
    cases = load_imported_cases(root, "pilot" if phase == "pilot" else "all")
    if any(c.get("source_preflight", {}).get("status") != "eligible" for c in cases):
        raise GateError("Freeze source eligibility and the matching CRAFT denominator first")
    config = read_json(root / "configs/protocol.json")
    from tensorscope_adapter import TensorScopeAdapter
    from intent import build_source_intent_contract, build_audit_record, export_audit_csv
    out.mkdir(parents=True)
    write_json(out / "campaign.json", {"phase": phase, "case_ids": [c["case_id"] for c in cases],
               "protocol": config, "code_lock": code_lock(root), "craft_policy": "reuse_only",
               "started_at": utc_now(), "status": "running"})
    write_json(out / "source_intent_contracts.json", [build_source_intent_contract(c) for c in cases])
    records, audits = [], []
    adapter = TensorScopeAdapter(out / "tasks", python_executable=config["python"],
                                timeout=config["conversion_timeout_seconds"],
                                execution_timeout=config["execution_timeout_seconds"],
                                max_repairs=config["max_repairs"], opset=config["onnx_opset"])
    for case in cases:
        if "pytorch_api" in case:
            raise GateError("CRAFT target mapping leaked into baseline input")
        record = adapter.run(case)
        if record.get("case_id") != case["case_id"] or record.get("method") != "tensorscope":
            raise GateError("Malformed method result")
        records.append(record)
        execution = record.get("execution", {})
        if bool(record.get("executable")) != bool(execution.get("executable")):
            raise GateError("Target success lacks common execution evidence")
        audits.append(build_audit_record(case, "tensorscope", execution, record.get("target_code_path")))
        write_json(out / "records.json", records)
        write_json(out / "audits.json", audits)
    export_audit_csv(audits, out / "reviews_template.csv")
    campaign = read_json(out / "campaign.json")
    campaign.update(status="execution_complete_awaiting_intent_audit", finished_at=utc_now())
    write_json(out / "campaign.json", campaign)
    return summarize(out, root)


def summarize(directory, root=ROOT):
    from intent import summarize_metrics, finalize_audits, read_review_csv
    root, out = Path(root), Path(directory)
    validate_reuse(root)
    records = read_json(out / "records.json")
    audits = read_json(out / "audits.json")
    ids = read_json(out / "campaign.json")["case_ids"]
    if (len(records) != len(ids) or {r["case_id"] for r in records} != set(ids)
            or any(r.get("method") != "tensorscope" for r in records)):
        raise GateError("TensorScope records must cover every original campaign ID exactly once")
    if (out / "reviews.csv").is_file():
        adjudications = read_json(out / "adjudications.json") if (out / "adjudications.json").is_file() else None
        audits = finalize_audits(audits, read_review_csv(out / "reviews.csv"),
                                adjudications=adjudications, minimum_reviewers=2)
    craft = read_json(root / "data/craft_reuse/records.json")
    craft_audits = read_json(root / "data/craft_reuse/audits.json")
    if set(c["case_id"] for c in craft) != set(ids):
        raise GateError("Existing CRAFT records do not cover the exact campaign denominator")
    metrics = summarize_metrics(craft + records, craft_audits + audits, expected_case_ids=ids)
    for item in metrics.values():
        item["P_final"] = item["P"] if item["intent_review_complete"] else None
    result = {"metrics": metrics, "craft_reexecuted": False,
              "comparison_complete": all(m["intent_review_complete"] for m in metrics.values())}
    write_json(out / "audits_finalized.json", audits)
    write_json(out / "summary.json", result)
    return result


def accept_pilot(run_name, root=ROOT):
    root = Path(root)
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise GateError("Use a simple pilot run name")
    out = root / "results" / run_name
    campaign = read_json(out / "campaign.json")
    if campaign["phase"] != "pilot" or campaign.get("code_lock") != code_lock(root):
        raise GateError("Pilot phase/code lock does not match the verified implementation")
    summary = summarize(out, root)
    if not summary["comparison_complete"]:
        raise GateError("Pilot intent review is incomplete")
    if len(read_json(out / "records.json")) != len(campaign["case_ids"]):
        raise GateError("Pilot has missing terminal records")
    if not campaign.get("engineering_review", {}).get("passed"):
        raise GateError("Record an evidence-backed engineering_review.passed in campaign.json first")
    result = {"accepted": True, "intent_review_complete": True, "run_name": run_name,
              "code_lock": code_lock(root), "summary_sha256": sha256(out / "summary.json"),
              "criteria": "complete_records_and_reviews_no_unresolved_engineering_errors", "created_at": utc_now()}
    write_json(root / "results/preparation/pilot_acceptance.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["verify", "pilot", "full", "summarize", "accept-pilot"])
    parser.add_argument("--run-name")
    args = parser.parse_args()
    try:
        if args.phase == "verify": result = verify()
        elif args.phase == "accept-pilot": result = accept_pilot(args.run_name)
        elif args.phase == "summarize":
            if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}:
                raise GateError("summarize requires a simple --run-name")
            result = summarize(ROOT / "results" / args.run_name)
        else: result = run_campaign(args.phase, args.run_name)
    except (GateError, FileNotFoundError, FileExistsError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
