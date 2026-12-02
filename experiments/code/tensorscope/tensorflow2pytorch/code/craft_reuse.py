"""Read-only import of an existing complete CRAFT campaign; never runs CRAFT.

The canonical V3 campaign predates the later mapping-completion intervention.
Only stdlib is imported. Source fixtures are copied byte-for-byte; source.py is
archival evidence and may contain its original absolute NPZ path. Consumers
should read frozen_case.json/frozen_inputs.npz rather than execute source.py.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re


DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[3] / "craft_vs_crossprobe" / "tensorflow2pytorch"
CANONICAL_RUN = "pilot_v4_20261117_v3_run"
_SECRET = re.compile(rb"sk-[A-Za-z0-9]{24,}")
_SOURCE_FIELDS = {
    "case_id", "tf_api", "seed_index", "seed", "original_case", "flat_case",
    "source_file", "category", "tags", "source_preflight", "inputs_path",
    "frozen_case_path", "source_code_path", "source_inputs_path", "inputs_sha256",
    "frozen_case_sha256", "source_sha256", "source_inputs_sha256",
}


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text_sha(path: Path) -> str:
    # Original execution.py hashes the LF-normalized Python string before
    # writing it with Windows CRLF line endings.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _unique(items: list[dict], name: str) -> dict[str, dict]:
    result = {item["case_id"]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate {name} case IDs")
    return result


def _source_only(case: dict) -> dict:
    return copy.deepcopy({key: value for key, value in case.items() if key in _SOURCE_FIELDS})


def _rewrite(value, rules: list[tuple[Path, Path]]):
    if isinstance(value, dict):
        return {key: _rewrite(item, rules) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item, rules) for item in value]
    if isinstance(value, str):
        for old, new in rules:
            # Only rewrite absolute path strings, never source code or prose.
            if value.lower().startswith(str(old).lower()):
                try:
                    return str(new / Path(value).relative_to(old))
                except ValueError:
                    pass
    return value


def _persist(path: Path, data: bytes):
    if path.suffix in {".py", ".json", ".jsonl", ".txt", ".csv"} and _SECRET.search(data):
        raise ValueError(f"Credential-like content in selected evidence: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite an immutable import: {path}")
        return
    path.write_bytes(data)


def _json_bytes(data) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _metrics(records: list[dict], audits: list[dict], case_ids: list[str]) -> dict:
    recs, revs = _unique(records, "CRAFT record"), _unique(audits, "CRAFT audit")
    if set(recs) != set(case_ids) or set(revs) != set(case_ids):
        raise ValueError("CRAFT records/audits do not cover the exact frozen denominator")
    executable, preserved, changed, pending = [], [], [], []
    for cid in case_ids:
        record, audit = recs[cid], revs[cid]
        if record.get("method") != "craft" or audit.get("method") != "craft":
            raise ValueError("Non-CRAFT record in the reuse import")
        if bool(record.get("executable")) != bool(audit.get("executable")):
            raise ValueError(f"Execution/audit disagreement for {cid}")
        if not record.get("executable"):
            continue
        executable.append(cid)
        if audit.get("review_status") not in {"agreed", "adjudicated"}:
            pending.append(cid)
        elif audit.get("label") == "preserved" and audit.get("counts_as_preserved"):
            preserved.append(cid)
        elif audit.get("label") == "changed":
            changed.append(cid)
    n, s, p = len(case_ids), len(executable), len(preserved)
    return {"N": n, "S": s, "migration_success_rate": s / n if n else None,
            "migration_success_rate_percent": 100 * s / n if n else None, "P": p,
            "changed": len(changed), "intent_reviews_pending": len(pending),
            "intent_review_complete": not pending, "preserved_case_ids": preserved}


def prepare_import(output_root: str | Path, *, source_root: str | Path = DEFAULT_SOURCE_ROOT) -> dict:
    """Copy and validate canonical evidence without importing a method runtime.

    Repeated identical imports are allowed; a changed source/target snapshot is
    rejected. This operation does not execute source fixtures, CRAFT, TensorScope,
    models, subprocesses, or network requests.
    """
    out, source = Path(output_root).resolve(), Path(source_root).resolve()
    if out == source or source in out.parents:
        raise ValueError("Import destination must be separate from the existing experiment")
    run = source / "results" / CANONICAL_RUN
    campaign = _read(run / "campaign.json")
    if not campaign.get("verification", {}).get("implementation_complete"):
        raise ValueError("Existing CRAFT campaign lacks implementation verification")
    protocol = campaign["protocol"]
    if protocol.get("repair_bound") != 3 or protocol.get("fuzzing_bound") != 3:
        raise ValueError("Expected the complete CRAFT repair/fuzzing bounds")
    case_ids = campaign["case_ids"]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Duplicate campaign case IDs")
    corpus = [json.loads(line) for line in (source / "data/all_cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus_by_id = _unique(corpus, "source corpus")
    input_lock = _read(source / "data/input_lock.json")
    if len(corpus) != input_lock["universe_count"]:
        raise ValueError("Original source corpus count does not match its lock")
    provenance = input_lock["provenance"]
    for entry in provenance.values():
        if _sha(Path(entry["snapshot"])) != entry["sha256"]:
            raise ValueError("A frozen original CRAFT snapshot was modified")

    fixtures_root = out / "inputs/reused_source"
    evidence_root = out / "inputs/reused_craft/evidence"
    rules = [(source / "data/cases", fixtures_root), (run, evidence_root)]
    copied: list[dict] = []

    def snapshot(original: Path, target: Path):
        raw = original.read_bytes()
        _persist(target, raw)
        copied.append({"original_path": str(original), "snapshot_path": str(target),
                       "sha256": hashlib.sha256(raw).hexdigest()})

    for relative in ["data/all_cases.jsonl", "data/input_lock.json", "data/pilot_ids.json"]:
        snapshot(source / relative, out / "sources/craft_reuse" / Path(relative).name)
    snapshot(Path(provenance["seeds"]["snapshot"]), out / "sources/craft_reuse/tf_test_cases.json")
    snapshot(run / "campaign.json", out / "sources/craft_reuse/campaign.json")
    snapshot(run / "source_intent_contracts.json", out / "sources/craft_reuse/source_intent_contracts.original.json")
    if (source / "results/preparation/runtime.json").is_file():
        snapshot(source / "results/preparation/runtime.json", out / "sources/craft_reuse/runtime.json")

    audits = [a for a in _read(run / "audits_finalized.json") if a.get("method") == "craft"]
    records, pilots = [], []
    source_checks = []
    for cid in case_ids:
        method_dir = run / "tasks" / cid / "craft"
        case = _read(method_dir / "case.json")
        if cid not in corpus_by_id or case["case_id"] != cid:
            raise ValueError("Pilot case is absent from the original corpus")
        for field in ["tf_api", "seed_index", "seed", "original_case"]:
            if case[field] != corpus_by_id[cid][field]:
                raise ValueError(f"Pilot source differs from the original corpus: {cid}/{field}")
        if case.get("source_preflight", {}).get("status") != "eligible":
            raise ValueError(f"Reused pilot source is not eligible: {cid}")
        for path_key, hash_key in [("inputs_path", "inputs_sha256"), ("source_code_path", "source_sha256"),
                                   ("frozen_case_path", "frozen_case_sha256"), ("source_inputs_path", "source_inputs_sha256")]:
            original = Path(case[path_key])
            if _sha(original) != case[hash_key]:
                raise ValueError(f"Pilot fixture hash mismatch: {cid}/{path_key}")
            snapshot(original, fixtures_root / cid / original.name)
        for name in ["source_stdout.txt", "source_stderr.txt"]:
            original = source / "data/cases" / cid / name
            if original.is_file():
                snapshot(original, fixtures_root / cid / name)
        neutral = _rewrite(_source_only(case), rules)
        neutral["fixture_origin"] = "reused_frozen_CRAFT_source_no_regeneration"
        pilots.append(neutral)
        source_checks.append({"case_id": cid, "fixture_hashes_verified": True})
        record = _read(method_dir / "record.json")
        if record.get("case_id") != cid:
            raise ValueError("CRAFT result case ID mismatch")
        execution = record.get("execution", {})
        if record.get("executable"):
            code = Path(execution["target_code_path"])
            if _text_sha(code) != execution["code_sha256"]:
                raise ValueError(f"Historical executed target text hash mismatch: {cid}")
        # Full method lineage and target evidence, excluding prompts/responses,
        # cost logs and execution wrappers. These files are evidence, never run.
        for original in sorted(method_dir.rglob("*")):
            if not original.is_file() or original.suffix not in {".json", ".npz", ".py", ".txt"}:
                continue
            if original.name.startswith(("request_", "response_", "usage_")) or original.name in {"worker_config.json", "_execute.py"}:
                continue
            snapshot(original, evidence_root / original.relative_to(run))
        records.append(_rewrite(record, rules))

    metrics = _metrics(records, audits, case_ids)
    reference_metrics = _read(run / "summary.json")["metrics"]["craft"]
    for key in ["N", "S", "P", "intent_reviews_pending"]:
        if metrics[key] != reference_metrics[key]:
            raise ValueError(f"Recomputed CRAFT metric differs from the completed campaign: {key}")
    derived_files = {}
    for relative, value in {
        "data/pilot_cases.json": pilots,
        "data/craft_reuse/records.json": records,
        "data/craft_reuse/audits.json": _rewrite(audits, rules),
        "data/craft_reuse/source_intent_contracts.json": _rewrite(_read(run / "source_intent_contracts.json"), rules),
    }.items():
        target = out / relative
        _persist(target, _json_bytes(value))
        derived_files[relative] = _sha(target)
    all_neutral = [_source_only(case) for case in corpus]
    pilot_by_id = {c["case_id"]: c for c in pilots}
    all_neutral = [pilot_by_id.get(c["case_id"], c) for c in all_neutral]
    target = out / "data/all_cases.source_only.jsonl"
    _persist(target, ("\n".join(json.dumps(c, ensure_ascii=False) for c in all_neutral) + "\n").encode("utf-8"))
    derived_files["data/all_cases.source_only.jsonl"] = _sha(target)
    manifest = {
        "schema_version": 1, "source_experiment": str(source), "canonical_run": CANONICAL_RUN,
        "variant": "original_CRAFT_full_method_before_mapping_completion", "craft_executed": False,
        "source_regenerated": False, "network_requests": 0, "pilot_case_ids": case_ids,
        "original_universe_count": len(corpus), "api_count": input_lock["api_count"],
        "metrics": metrics, "runtime_protocol": {key: protocol[key] for key in [
            "method_python", "model", "temperature", "enable_thinking", "max_output_tokens",
            "execution_timeout_seconds", "cpu_threads", "seed", "repair_bound", "fuzzing_bound"]},
        "frozen_original_provenance": provenance,
        "authoritative_read_hashes": {
            str(run / name): _sha(run / name)
            for name in ["campaign.json", "summary.json", "audits_finalized.json", "source_intent_contracts.json"]
        },
        "historical_code_lock": campaign.get("code_lock", {}), "source_checks": source_checks,
        "full_comparison_ready": len(case_ids) == len(corpus),
        "missing_full_CRAFT_record_count": len(corpus_by_id.keys() - set(case_ids)),
        "full_scope_note": "Only the canonical 12-task CRAFT pilot is available. Full comparison requires compatible externally completed CRAFT records; this experiment never reruns CRAFT.",
        "path_note": "Archival Python scripts remain byte-identical and may embed historical paths. Load frozen_case.json/NPZ via source-only manifests; do not execute archival source/target scripts.",
        "copied_files": copied, "derived_file_hashes": derived_files,
        "paths": {"pilot_cases": str(out / "data/pilot_cases.json"),
                  "all_cases": str(out / "data/all_cases.source_only.jsonl"),
                  "records": str(out / "data/craft_reuse/records.json"),
                  "audits": str(out / "data/craft_reuse/audits.json")},
    }
    _persist(out / "data/craft_reuse_manifest.json", _json_bytes(manifest))
    return manifest


def validate_reuse(output_root: str | Path) -> dict:
    """Validate immutable imported evidence and recompute pilot S/P; read-only."""
    out = Path(output_root).resolve()
    manifest = _read(out / "data/craft_reuse_manifest.json")
    checked = 0
    for entry in manifest["copied_files"]:
        if _sha(Path(entry["snapshot_path"])) != entry["sha256"]:
            raise ValueError(f"Imported evidence changed: {entry['snapshot_path']}")
        checked += 1
    for relative, expected in manifest["derived_file_hashes"].items():
        if _sha(out / relative) != expected:
            raise ValueError(f"Derived import changed: {relative}")
        checked += 1
    metrics = _metrics(_read(Path(manifest["paths"]["records"])),
                       _read(Path(manifest["paths"]["audits"])), manifest["pilot_case_ids"])
    if metrics != manifest["metrics"]:
        raise ValueError("Imported CRAFT metrics were altered")
    return {"valid": True, "checked_files": checked, "metrics": metrics,
            "full_comparison_ready": manifest["full_comparison_ready"], "craft_executed": False}


def load_imported_cases(output_root: str | Path, split: str = "pilot") -> list[dict]:
    """Return source-only records; never exposes CRAFT target mappings to TensorScope."""
    out = Path(output_root).resolve()
    validate_reuse(out)
    if split == "pilot":
        return _read(out / "data/pilot_cases.json")
    if split == "all":
        return [json.loads(line) for line in (out / "data/all_cases.source_only.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError("split must be 'pilot' or 'all'")
