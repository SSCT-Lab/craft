"""Read-only CRAFT mapping-completed comparison import; no method execution."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re

METHOD = "craft_completed_map"
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}\b")
FIELDS = (("source_code_path", "source_sha256"), ("source_inputs_path", "source_inputs_sha256"),
          ("inputs_path", "inputs_sha256"), ("frozen_case_path", "frozen_case_sha256"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def persist(path, data):
    path = Path(path)
    if path.suffix.lower() in {".py", ".json", ".txt", ".log", ".csv"} and SECRET.search(data):
        raise ValueError("Credential-like content in selected evidence: " + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Refusing changed immutable mapping-completed import: " + str(path))
    if not path.exists(): path.write_bytes(data)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def prepare_import(root=DEFAULT_ROOT, *, source=None):
    root = Path(root).resolve()
    source = Path(source).resolve() if source else root.parents[1] / "craft_vs_crossprobe/tensorflow2pytorch/extensions/matcher_ablation_20261117/results/p1"
    source = source.resolve()
    cases = read(root / "data/pilot_cases.json")
    ids = [c["case_id"] for c in cases]
    campaign = read(source / "campaign.json")
    if campaign["case_ids"] != ids or len(ids) != len(set(ids)):
        raise ValueError("Mapping-completed CRAFT must have the same ordered source denominator")
    audits = [a for a in read(source / "audits_finalized.json") if a.get("method") == METHOD]
    if len(audits) != len(ids) or {a["case_id"] for a in audits} != set(ids):
        raise ValueError("Incomplete mapping-completed intent evidence")
    audit_by_id = {a["case_id"]: a for a in audits}
    evidence = root / "inputs/reused_craft_mapping_completed/evidence"
    data = root / "data/craft_mapping_completed"
    copied = []

    def snapshot(src, dst):
        persist(dst, Path(src).read_bytes())
        copied.append({"original_path": str(src), "snapshot_path": str(dst), "sha256": sha(dst)})

    # Actual source files are already immutable in the TensorScope input import.
    rules = [(source, evidence)]
    for case in cases:
        old = read(source / "tasks" / case["case_id"] / "cf/case.json")
        if any(old[k] != case[k] for k in ["case_id", "tf_api", "seed", "seed_index", "original_case"]):
            raise ValueError("Source task changed: " + case["case_id"])
        for path, hashed in FIELDS:
            if old[hashed] != case[hashed] or sha(old[path]) != case[hashed] or sha(case[path]) != case[hashed]:
                raise ValueError("Frozen source fingerprint differs: " + case["case_id"] + "/" + path)
            rules.append((Path(old[path]), Path(case[path])))

    def rewrite(value):
        if isinstance(value, dict): return {k: rewrite(v) for k, v in value.items()}
        if isinstance(value, list): return [rewrite(v) for v in value]
        if isinstance(value, str):
            for old, new in rules:
                if value.lower() == str(old).lower(): return str(new)
                if value.lower().startswith(str(old).lower() + "\\"):
                    return str(new / Path(value).relative_to(old))
        return value

    records = []
    for case in cases:
        cid = case["case_id"]
        task = source / "tasks" / cid / "cf"
        record = read(task / "record.json")
        if record["case_id"] != cid or record["method"] != METHOD or not record.get("terminal"):
            raise ValueError("Invalid mapping-completed terminal record")
        execution = record["execution"]
        if record["executable"]:
            if not execution["runtime_ok"] or execution["returncode"] != 0 or execution["timed_out"] or execution["torch_operation_count"] <= 0:
                raise ValueError("Missing successful target execution evidence: " + cid)
            normalized = hashlib.sha256(Path(execution["target_code_path"]).read_text(encoding="utf-8").encode()).hexdigest()
            if normalized != execution["code_sha256"]: raise ValueError("Target code changed: " + cid)
        audit = audit_by_id[cid]
        if bool(audit["executable"]) != bool(record["executable"]) or audit["review_status"] not in {"agreed", "adjudicated"}:
            raise ValueError("Execution/intent audit mismatch: " + cid)
        if len({r["reviewer"] for r in audit["reviewers"]}) < 2: raise ValueError("Incomplete independent review: " + cid)
        for path in sorted(task.rglob("*")):
            if not path.is_file() or path.suffix not in {".json", ".py", ".npz", ".txt", ".log"}: continue
            if path.name.startswith(("request_", "response_", "usage_")) or path.name in {"_execute.py", "worker_config.json"}: continue
            snapshot(path, evidence / path.relative_to(source))
        normalized_record = rewrite(copy.deepcopy(record))
        normalized_record.update(method="craft", source_method=METHOD, comparison_variant="mapping_completed")
        records.append(normalized_record)
    normalized_audits = rewrite(copy.deepcopy(audits))
    for audit in normalized_audits: audit.update(method="craft", source_method=METHOD, comparison_variant="mapping_completed")
    for name in ["source_intent_contracts.json", "reviewer1_layout_proof.json"]:
        if (source / name).is_file(): snapshot(source / name, evidence / name)
    n = len(ids); s = sum(bool(r["executable"]) for r in records)
    p = sum(bool(a.get("counts_as_preserved")) for a in normalized_audits)
    metrics = {"N": n, "S": s, "migration_success_rate": s/n, "migration_success_rate_percent": 100*s/n,
               "P": p, "intent_reviews_pending": 0, "intent_review_complete": True}
    expected = read(source / "summary.json")["metrics"][METHOD]
    if any(metrics[k] != expected[k] for k in ["N", "S", "P", "intent_reviews_pending"]):
        raise ValueError("Recomputed mapping-completed metrics differ from source summary")
    derived = {}
    for filename, value in [("records.json", records), ("audits.json", normalized_audits)]:
        dest = data / filename; persist(dest, encoded(value)); derived[str(dest)] = sha(dest)
    selected = {"case_ids": ids, "source_method": METHOD, "verification_passed": campaign.get("verification", {}).get("passed"),
                "generation_code_lock": campaign.get("verification", {}).get("code_lock", {})}
    persist(evidence / "source_campaign_selected.json", encoded(selected))
    copied.append({"original_path": str(source / "campaign.json"), "snapshot_path": str(evidence / "source_campaign_selected.json"),
                   "sha256": sha(evidence / "source_campaign_selected.json"), "selection": "selected metadata only"})
    manifest = {"schema_version": 1, "source_run": str(source), "source_method": METHOD,
                "display_name": "CRAFT：映射补齐版", "variant": "mapping_completed",
                "comparison_only_import": True, "craft_executed": False, "tensorscope_executed": False,
                "model_requests": 0, "same_ordered_case_ids": ids, "same_frozen_source_files_verified": 4*n,
                "stage": "exploratory pilot on the existing fixed 12 tasks", "metrics": metrics,
                "authoritative_source_hashes": {name: sha(source/name) for name in ["campaign.json", "summary.json", "audits_finalized.json", "source_intent_contracts.json"]},
                "copied_files": copied, "derived_file_hashes": derived,
                "paths": {"records": str(data / "records.json"), "audits": str(data / "audits.json")},
                "original_CRAFT_import_preserved": str(root / "data/craft_reuse_manifest.json")}
    persist(data / "manifest.json", encoded(manifest))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    result = prepare_import(args.root)
    print(json.dumps({"metrics": result["metrics"], "same_frozen_source_files_verified": result["same_frozen_source_files_verified"],
                      "copied_evidence_files": len(result["copied_files"]), "method_executions": 0}, ensure_ascii=False))
