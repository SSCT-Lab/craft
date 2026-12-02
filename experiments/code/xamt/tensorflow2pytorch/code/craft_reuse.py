"""Snapshot previously executed CRAFT evidence without running any method.

Only stdlib is imported.  The immutable pilot uses the completed-mapping CRAFT
variant; live full-campaign records are a timestamped, explicitly partial view.
No source.py, target.py, framework, model client or method runtime is imported.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path
import re
import uuid


METHOD = "craft_completed_map"
DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[3] / "craft_vs_crossprobe" / "tensorflow2pytorch"
SOURCE_FIELDS = frozenset({
    "case_id", "tf_api", "seed_index", "seed", "original_case", "flat_case",
    "source_file", "category", "tags", "source_preflight", "inputs_path",
    "frozen_case_path", "source_code_path", "source_inputs_path", "inputs_sha256",
    "frozen_case_sha256", "source_sha256", "source_inputs_sha256",
})
FIXTURE_FIELDS = (("inputs_path", "inputs_sha256"), ("frozen_case_path", "frozen_case_sha256"),
                  ("source_code_path", "source_sha256"), ("source_inputs_path", "source_inputs_sha256"))
FORBIDDEN_FIELDS = frozenset({"pytorch_api", "target_api", "craft_mapping_status", "mapping_status",
                              "target_mapping", "craft_mapping", "method_output"})
SECRET = re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}\b")
GENERATION_KEYS = ("model", "temperature", "enable_thinking", "max_output_tokens", "method_python",
                   "execution_timeout_seconds", "cpu_threads", "repair_bound", "fuzzing_bound", "seed")


def _stable_bytes(path: Path) -> bytes:
    """Atomic-writer-friendly read; never silently imports a partially written JSON."""
    for _ in range(3):
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and len(data) == after.st_size:
            return data
    raise ValueError("Evidence changed during snapshot: " + str(path))


def _read(path: Path):
    return json.loads(_stable_bytes(path).decode("utf-8-sig"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _encoded(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _persist(path: Path, data: bytes, *, replace=False):
    if path.suffix.lower() in {".json", ".jsonl", ".py", ".log", ".txt", ".csv"} and SECRET.search(data):
        raise ValueError("Credential-like content in selected evidence: " + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data and not replace:
        raise ValueError("Refusing changed immutable import: " + str(path))
    if not path.exists() or replace:
        temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex[:8])
        temporary.write_bytes(data)
        temporary.replace(path)


def _without_target(value):
    if isinstance(value, dict):
        return {k: _without_target(v) for k, v in value.items() if k not in FORBIDDEN_FIELDS}
    if isinstance(value, list):
        return [_without_target(v) for v in value]
    return copy.deepcopy(value)


def source_only(case: dict) -> dict:
    return _without_target({key: case[key] for key in SOURCE_FIELDS if key in case})


def _unique(rows, name):
    result = {row["case_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case IDs in " + name)
    return result


def metrics(records, audits, case_ids):
    """P remains null while any executable record lacks independent final review."""
    recs, revs = _unique(records, "CRAFT records"), _unique(audits, "CRAFT audits")
    if set(recs) != set(case_ids):
        raise ValueError("Record denominator mismatch")
    if set(revs) - set(case_ids):
        raise ValueError("Audit outside record denominator")
    labels = Counter()
    preserved = []
    for cid in case_ids:
        record = recs[cid]
        if not record.get("terminal"):
            raise ValueError("Pending CRAFT task must not be interpreted as failure")
        if not record.get("executable"):
            continue
        review = revs.get(cid)
        if review and bool(review.get("executable")) != bool(record["executable"]):
            raise ValueError("Execution/audit disagreement: " + cid)
        reviewers = {r.get("reviewer") for r in (review or {}).get("reviewers", []) if r.get("reviewer")}
        final = review and review.get("review_status") in {"agreed", "adjudicated"} and len(reviewers) >= 2
        if not final:
            labels["pending"] += 1
            continue
        label = review.get("label")
        if label not in {"preserved", "changed", "uncertain"}:
            raise ValueError("Invalid finalized intent label: " + cid)
        if (label == "preserved") != bool(review.get("counts_as_preserved")):
            raise ValueError("Preserved label/count disagreement: " + cid)
        labels[label] += 1
        if label == "preserved":
            preserved.append(cid)
    n, s, p = len(case_ids), sum(bool(r.get("executable")) for r in records), len(preserved)
    return {"N": n, "S": s, "migration_success_rate": s / n if n else None,
            "migration_success_rate_percent": 100 * s / n if n else None,
            "P": None if labels["pending"] else p, "P_provisional": p,
            "changed": labels["changed"], "uncertain": labels["uncertain"],
            "intent_reviews_pending": labels["pending"], "intent_review_complete": not labels["pending"],
            "preserved_case_ids": preserved}


def prepare_import(output_root, *, source_root=DEFAULT_SOURCE_ROOT, full_root=None, refresh_full=False):
    """Copy existing fixtures/results only; no execution, regeneration or requests.

    Repeated ordinary calls validate the fixed snapshot.  Explicit refresh_full
    captures a new full-campaign snapshot and retains the prior timestamped one.
    """
    out, source = Path(output_root).resolve(), Path(source_root).resolve()
    full = Path(full_root).resolve() if full_root else source / "full3_20261117"
    manifest_path = out / "data/craft_reuse_manifest.json"
    if out == source or source in out.parents:
        raise ValueError("Reuse output must be independent of the source experiment")
    if manifest_path.exists() and not refresh_full:
        validate_reuse(out)
        return _read(manifest_path)
    pilot = source / "extensions/matcher_ablation_20261117/results/p1"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    copied, derived, snapshot_cache = [], {}, {}
    rules = []

    def snapshot(src, dst):
        src, dst = Path(src), Path(dst)
        if str(dst) in snapshot_cache:
            return
        raw = _stable_bytes(src)
        _persist(dst, raw)
        entry = {"original_path": str(src), "snapshot_path": str(dst), "sha256": _sha(raw), "bytes": len(raw)}
        copied.append(entry)
        snapshot_cache[str(dst)] = entry

    def derived_json(relative, value):
        path = out / relative
        _persist(path, _encoded(value))
        derived[relative] = _sha(path.read_bytes())
        return path

    def rewrite(value, local_rules=()):
        if isinstance(value, dict):
            return {k: rewrite(v, local_rules) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v, local_rules) for v in value]
        if isinstance(value, str):
            for old, new in (*local_rules, *rules):
                old_text = str(old)
                if value.lower() == old_text.lower():
                    return str(new)
                if value.lower().startswith(old_text.lower() + "\\") or value.lower().startswith(old_text.lower() + "/"):
                    return str(new / Path(value).relative_to(old))
        return value

    inventory = _read(full / "data/all_materialized.json")
    disposition = _read(full / "data/manifest.json")
    by_id = _unique(inventory, "full source inventory")
    status_counts = Counter(c.get("source_preflight", {}).get("status", "pending") for c in inventory)
    eligible_ids = [c["case_id"] for c in inventory if c.get("source_preflight", {}).get("status") == "eligible"]
    if len(inventory) != disposition["universe_count"] or len(eligible_ids) != disposition["eligible_count"]:
        raise ValueError("Existing source dispositions are inconsistent")
    if not disposition.get("all_sources_dispositioned") or disposition.get("pending_count"):
        raise ValueError("Source denominator is not frozen")
    for folder in [source / "data/cases", full / "data/c"]:
        rules.append((folder, out / "inputs/reused_source"))
    neutrals = []
    source_evidence = []
    for original in inventory:
        cid = original["case_id"]
        neutral = source_only(original)
        for field, hash_field in FIXTURE_FIELDS:
            if not original.get(field):
                if cid in eligible_ids:
                    raise ValueError("Eligible case lacks frozen fixture: " + cid + "/" + field)
                continue
            src = Path(original[field])
            if not src.is_file():
                raise ValueError("Frozen source fixture is missing: " + str(src))
            raw = _stable_bytes(src)
            if original.get(hash_field) and _sha(raw) != original[hash_field]:
                raise ValueError("Frozen source fixture hash mismatch: " + cid + "/" + field)
            dst = out / "inputs/reused_source" / cid / src.name
            snapshot(src, dst)
            neutral[field], neutral[hash_field] = str(dst), _sha(raw)
            source_evidence.append({"case_id": cid, "field": field, "sha256": _sha(raw)})
        for field in ["stdout_path", "stderr_path"]:
            name = original.get("source_preflight", {}).get(field)
            if name and Path(name).is_file():
                snapshot(Path(name), out / "inputs/reused_source" / cid / Path(name).name)
        neutrals.append(rewrite(neutral))
    neutral_by_id = _unique(neutrals, "neutral source inventory")
    pcampaign = _read(pilot / "campaign.json")
    pilot_ids = pcampaign["case_ids"]
    if len(set(pilot_ids)) != len(pilot_ids) or not set(pilot_ids).issubset(eligible_ids):
        raise ValueError("Pilot is not a unique subset of the frozen source denominator")
    generation = pcampaign.get("generation", {})
    full_campaign = _read(full / "results/f1/campaign.json")
    for key in GENERATION_KEYS:
        if generation.get(key) != full_campaign.get("generation", {}).get(key):
            raise ValueError("Pilot/full generation protocol mismatch: " + key)
    if generation.get("repair_bound") != 3 or generation.get("fuzzing_bound") != 3:
        raise ValueError("Expected the complete CRAFT repair/fuzzing method")
    for name in ["campaign.json", "summary.json", "audits_finalized.json", "source_intent_contracts.json"]:
        snapshot(pilot / name, out / "sources/craft_reuse/pilot" / name)
    snapshot(full / "results/f1/campaign.json", out / "sources/craft_reuse/full" / stamp / "campaign.json")
    if (full / "configs/full.json").is_file():
        snapshot(full / "configs/full.json", out / "sources/craft_reuse/full" / stamp / "full.json")
    snapshot(full / "data/manifest.json", out / "sources/craft_reuse/source_dispositions.json")
    snapshot(source / "data/input_lock.json", out / "sources/craft_reuse/input_lock.json")

    def import_record(record, evidence_dir):
        cid = record["case_id"]
        if record.get("method") != METHOD or not record.get("terminal"):
            raise ValueError("Not a completed mapping-COMPLETE CRAFT task")
        if cid not in neutral_by_id:
            raise ValueError("CRAFT task not in the frozen source denominator")
        attempt = Path(record["method_result_path"]).parent
        result = _read(Path(record["method_result_path"]))
        if result.get("case_id") != cid:
            raise ValueError("Missing or mismatched method result: " + cid)
        case = _read(attempt / "case.json")
        for field in ["case_id", "tf_api", "seed", "seed_index", "original_case"]:
            if case[field] != by_id[cid][field]:
                raise ValueError("Method source identity mismatch: " + cid + "/" + field)
        for _, hashed in FIXTURE_FIELDS:
            if case.get(hashed) != by_id[cid].get(hashed):
                raise ValueError("Method frozen source differs from common source: " + cid)
        execution = record.get("execution", {})
        if record.get("executable"):
            if not execution.get("runtime_ok") or execution.get("timed_out") or execution.get("returncode") != 0 or execution.get("torch_operation_count", 0) <= 0:
                raise ValueError("Missing successful target execution evidence: " + cid)
            code = Path(execution["target_code_path"])
            normalized_hash = _sha(code.read_text(encoding="utf-8").encode("utf-8"))
            if normalized_hash != execution.get("code_sha256") or not Path(execution["trace_path"]).is_file():
                raise ValueError("Changed target code or missing execution trace: " + cid)
        for path in sorted(attempt.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".json", ".npz", ".py", ".txt", ".log"}:
                continue
            relative = path.relative_to(attempt)
            if any(part in {"requests", "cost", "costs"} for part in relative.parts):
                continue
            if path.name.startswith(("request_", "response_", "usage_")) or path.name in {"worker_config.json", "_execute.py"}:
                continue
            snapshot(path, evidence_dir / relative)
        local_rules = [(attempt, evidence_dir)]
        result = rewrite(record, local_rules)
        result.update(method="craft", source_method=METHOD, comparison_variant="mapping_completed", reused=True)
        return result, local_rules

    pilot_reviews = [r for r in _read(pilot / "audits_finalized.json") if r.get("method") == METHOD]
    pilot_records, pilot_audits = [], []
    pilot_review_by_id = _unique(pilot_reviews, "pilot reviews")
    for cid in pilot_ids:
        record, local_rules = import_record(_read(pilot / "tasks" / cid / "cf/record.json"), out / "inputs/reused_craft/evidence/pilot" / cid)
        pilot_records.append(record)
        audit = rewrite(pilot_review_by_id[cid], local_rules)
        audit.update(method="craft", source_method=METHOD)
        pilot_audits.append(audit)
    pilot_metrics = metrics(pilot_records, pilot_audits, pilot_ids)
    expected = _read(pilot / "summary.json")["metrics"][METHOD]
    if any(pilot_metrics[k] != expected[k] for k in ["N", "S", "P", "intent_reviews_pending"]):
        raise ValueError("Imported pilot metrics differ from their original summary")

    full_run = full / "results/f1"
    full_records_raw = [r for r in _read(full_run / "records_all.json") if r.get("method") == METHOD and r.get("terminal")]
    full_reviews_raw = [r for r in _read(full_run / "audits_finalized.json") if r.get("method") == METHOD]
    full_reviews = _unique(full_reviews_raw, "full reviews")
    full_records, full_audits = [], []
    snapshot_dir = out / "data/craft_reuse/full_snapshots" / stamp
    for record in full_records_raw:
        cid = record["case_id"]
        imported, local_rules = import_record(record, out / "inputs/reused_craft/evidence/full" / stamp / cid)
        full_records.append(imported)
        if cid in full_reviews:
            audit = rewrite(full_reviews[cid], local_rules)
            audit.update(method="craft", source_method=METHOD)
            full_audits.append(audit)
    full_ids = [r["case_id"] for r in full_records]
    if not set(full_ids).issubset(eligible_ids):
        raise ValueError("Full CRAFT completed records escape the eligible source scope")
    full_metrics = metrics(full_records, full_audits, full_ids)
    complete = set(full_ids) == set(eligible_ids) and full_metrics["intent_review_complete"]
    source_contracts = rewrite(_without_target(_read(full_run / "source_intent_contracts.json")))
    derived_json("data/pilot_cases.json", [neutral_by_id[cid] for cid in pilot_ids])
    derived_json("data/eligible_cases.source_only.json", [c for c in neutrals if c["case_id"] in eligible_ids])
    derived_json("data/source_exclusions.json", [c for c in neutrals if c["case_id"] not in eligible_ids])
    derived_json("data/source_intent_contracts.json", source_contracts)
    for relative, value in [("data/craft_reuse/records.json", pilot_records), ("data/craft_reuse/audits.json", pilot_audits),
                            (str((snapshot_dir / "records.json").relative_to(out)), full_records),
                            (str((snapshot_dir / "audits.json").relative_to(out)), full_audits)]:
        derived_json(relative, value)
    all_path = out / "data/all_cases.source_only.jsonl"
    _persist(all_path, ("\n".join(json.dumps(c, ensure_ascii=False) for c in neutrals) + "\n").encode("utf-8"))
    derived["data/all_cases.source_only.jsonl"] = _sha(all_path.read_bytes())
    manifest = {
        "schema_version": 1, "snapshot_time_utc": datetime.now(timezone.utc).isoformat(),
        "variant": "CRAFT_full_method_mapping_completed", "source_experiment": str(source), "source_run": str(pilot),
        "craft_executed": False, "source_regenerated": False, "network_requests": 0,
        "pilot_case_ids": pilot_ids, "metrics": pilot_metrics, "runtime_protocol": {k: generation.get(k) for k in GENERATION_KEYS},
        "original_universe_count": len(inventory), "api_count": len({c["tf_api"] for c in inventory}),
        "eligible_count": len(eligible_ids), "excluded_count": len(inventory) - len(eligible_ids), "source_status_counts": dict(status_counts),
        "source_only_fields": sorted(SOURCE_FIELDS), "source_fixture_evidence": source_evidence,
        "full_comparison_ready": complete, "full_CRAFT_record_count": len(full_records),
        "missing_full_CRAFT_record_count": len(eligible_ids) - len(full_records),
        "full_metrics_on_imported_records_only": full_metrics,
        "full_pending_case_ids": sorted(set(eligible_ids) - set(full_ids)),
        "full_snapshot_path": str(snapshot_dir), "full_source_run": str(full_run),
        "full_scope_note": "Active upstream campaign is a timestamped partial snapshot. Pending cases are not failures; no final full comparison until all eligible CRAFT records and intent reviews exist.",
        "path_note": "Archival .py may embed historical absolute paths; load source-only JSON/NPZ, never execute archival programs during preparation.",
        "copied_files": copied, "derived_file_hashes": derived,
        "paths": {"pilot_cases": str(out / "data/pilot_cases.json"), "all_cases": str(all_path),
                  "eligible_cases": str(out / "data/eligible_cases.source_only.json"),
                  "records": str(out / "data/craft_reuse/records.json"), "audits": str(out / "data/craft_reuse/audits.json"),
                  "full_records": str(snapshot_dir / "records.json"), "full_audits": str(snapshot_dir / "audits.json")},
    }
    _persist(out / "data/craft_reuse/manifests" / (stamp + ".json"), _encoded(manifest))
    _persist(manifest_path, _encoded(manifest), replace=refresh_full)
    return manifest


def validate_reuse(output_root):
    out = Path(output_root).resolve()
    manifest = _read(out / "data/craft_reuse_manifest.json")
    if manifest.get("craft_executed") or manifest.get("source_regenerated") or manifest.get("network_requests"):
        raise ValueError("CRAFT evidence import claims unexpected method execution")
    for item in manifest["copied_files"]:
        if _sha(_stable_bytes(Path(item["snapshot_path"]))) != item["sha256"]:
            raise ValueError("Imported evidence changed: " + item["snapshot_path"])
    for relative, digest in manifest["derived_file_hashes"].items():
        if _sha(_stable_bytes(out / relative)) != digest:
            raise ValueError("Derived import changed: " + relative)
    cases = _read(Path(manifest["paths"]["pilot_cases"]))
    if [c["case_id"] for c in cases] != manifest["pilot_case_ids"] or any(set(c) - SOURCE_FIELDS for c in cases):
        raise ValueError("Pilot source-only denominator changed")
    value = metrics(_read(Path(manifest["paths"]["records"])), _read(Path(manifest["paths"]["audits"])), manifest["pilot_case_ids"])
    if value != manifest["metrics"]:
        raise ValueError("Reused CRAFT metrics changed")
    return {"valid": True, "metrics": value, "full_comparison_ready": manifest["full_comparison_ready"],
            "eligible_count": manifest["eligible_count"], "excluded_count": manifest["excluded_count"],
            "full_CRAFT_record_count": manifest["full_CRAFT_record_count"], "CRAFT_executions": 0}
