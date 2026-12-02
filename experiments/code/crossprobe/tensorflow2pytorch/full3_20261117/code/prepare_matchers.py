"""Full210 matcher preparation; reuse all frozen Flash pilot knowledge unchanged."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

FULL_ROOT = Path(__file__).resolve().parents[1]
EXP = FULL_ROOT.parent
sys.path.insert(0, str(EXP / "code"))
from alignment_llm import PROMPT, _record_name, digest, normalize_decision, propose
from common import read_json, sanitized, sha256, utc_now, write_json
from crossprobe import normalize_api
from qwen_client import QwenRequestError

FLASH_MODE = "full210_qwen_flash_frozen_pilot_reuse"
BERT_MODE = "full210_bert_v3_frozen_diagnostic"
FIELDS = ["tf_api", "tf_doc", "pytorch_api", "pytorch_doc", "similarity", "method",
          "support_status", "alignment_conditions", "alignment_differences", "alignment_composition", "alignment_record_sha256"]


class PendingRequest(QwenRequestError):
    """Provider failure/unknown outcome must be resolved before comparison."""


class FullMatchingClient:
    """Flash-only matching client: durable per-source ledger and NO auto retry.

    Unknown dispatches are retained. A resumed preparation replays complete paid
    responses and blocks on failed/unknown attempts instead of issuing duplicates.
    Generation is outside this module and remains Qwen Plus.
    """
    def __init__(self, config, output_dir, *, sdk=None, max_http_attempts=400,
                 max_accounted_tokens=12000000):
        self.config = dict(config)
        if self.config.get("model") != "qwen-flash":
            raise ValueError("Full matcher model is fixed to qwen-flash")
        if sdk is None:
            from openai import OpenAI
            key = os.environ.get(config["key_environment"])
            if not key:
                raise RuntimeError("Missing experiment-specific API key environment variable")
            sdk = OpenAI(api_key=key, base_url=config["base_url"],
                         timeout=config["request_timeout_seconds"], max_retries=0)
        self.sdk, self.output = sdk, Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        previous = [read_json(q) for q in self.output.rglob("*.json")]
        self.attempts = len(previous)
        self.accounted = sum(r.get("reserved_accounted_tokens", 0) for r in previous)
        self.max_http_attempts, self.max_accounted_tokens = max_http_attempts, max_accounted_tokens

    def for_source(self, source_api):
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: self.create(source_api, **kw))))

    def create(self, source_api, **kwargs):
        kwargs.update(model="qwen-flash", temperature=0, max_tokens=self.config.get("max_output_tokens", 4096))
        extra = dict(kwargs.get("extra_body") or {}); extra["enable_thinking"] = False
        kwargs["extra_body"] = extra
        reserve = len(json.dumps(kwargs.get("messages", []), ensure_ascii=False).encode("utf-8")) + 1024 + kwargs["max_tokens"]
        with self.lock:
            if self.attempts >= self.max_http_attempts or self.accounted + reserve > self.max_accounted_tokens:
                raise PendingRequest("Declared matching budget exhausted; no request dispatched")
            self.attempts += 1; self.accounted += reserve
            call_id = f"{self.attempts:05d}_{uuid.uuid4().hex[:10]}"
        path = self.output / _record_name(source_api).removesuffix(".json") / (call_id + ".json")
        record = {"call_id": call_id, "source_api": source_api, "started_utc": utc_now(),
                  "purpose": "crossprobe_api_alignment_only", "retry": 0,
                  "status": "dispatched_outcome_unknown", "request": sanitized(kwargs),
                  "reserved_accounted_tokens": reserve}
        write_json(path, record)
        started = time.monotonic()
        try:
            response = self.sdk.chat.completions.create(**kwargs)
            usage = response.usage.model_dump() if response.usage else None
            record.update(status="completed", finished_utc=utc_now(), elapsed_seconds=time.monotonic()-started,
                          usage=usage, response_model=response.model, response_id=response.id,
                          response=sanitized(response.model_dump()))
            write_json(path, record)
            return response
        except Exception as exc:
            unknown = type(exc).__name__ in {"APITimeoutError", "APIConnectionError"}
            record.update(status="request_outcome_unknown" if unknown else "request_error",
                          finished_utc=utc_now(), elapsed_seconds=time.monotonic()-started,
                          error_type=type(exc).__name__, status_code=getattr(exc, "status_code", None),
                          usage=None, automatic_retry=False)
            write_json(path, record)
            raise PendingRequest("Provider request failure/unknown; retained pending without automatic retry") from None


def source_apis(inventory):
    """Use source API names only; never use inventory target/CRAFT-map fields."""
    path = Path(inventory)
    with path.open(encoding="utf-8-sig") as handle:
        sources = sorted({normalize_api(json.loads(line)["tf_api"]) for line in handle if line.strip()})
    if not sources or any(not a.startswith("tf.") for a in sources):
        raise ValueError("Inventory must contain TensorFlow source API names")
    return sources


def _output(path):
    output = Path(path).resolve()
    if FULL_ROOT not in output.parents:
        raise ValueError("Preparation outputs must stay in the isolated full3 directory")
    output.mkdir(parents=True, exist_ok=True)
    return output


def _path_hashes(output, paths):
    return {p.relative_to(output).as_posix(): sha256(p) for p in paths}


def _verify_files(root, artifacts):
    for name, expected in artifacts.items():
        p = (root / name).resolve()
        if root not in p.parents or not p.is_file() or sha256(p) != expected:
            raise ValueError("Frozen artifact is missing or changed: " + name)


def _external_check(artifacts):
    for name, expected in artifacts.items():
        p = Path(name)
        if not p.is_file() or sha256(p) != expected:
            raise ValueError("External frozen source changed: " + name)


def _load_pilot(path, docs_path, anchors_path, sources):
    pilot = Path(path).resolve()
    manifest = read_json(pilot / "variant_manifest.json")
    _verify_files(pilot, manifest["artifact_files"])
    if not manifest.get("structural_ready") or manifest.get("availability") is not True:
        raise ValueError("Pilot matching availability/preparation did not pass")
    if manifest.get("model_requested") != "qwen-flash" or manifest.get("manual_semantic_correction_count") != 0:
        raise ValueError("Reuse requires the unchanged automatic qwen-flash pilot")
    basis = read_json(pilot / "input_basis.json")
    expected = {"documentation_sha256": sha256(docs_path), "anchors_sha256": sha256(anchors_path),
                "prompt_sha256": digest(PROMPT), "proposal_implementation_sha256": sha256(EXP / "code/alignment_llm.py"),
                "retrieval_implementation_sha256": sha256(EXP / "code/candidate_retrieval.py")}
    if any(basis.get(k) != v for k, v in expected.items()):
        raise ValueError("Pilot docs/anchors/prompt/proposal/retrieval do not match the full declaration")
    records = read_json(pilot / "mapping_records.json")["records"]
    if sorted(r["source_api"] for r in records) != sorted(manifest["source_apis"]):
        raise ValueError("Pilot record universe differs")
    if not set(manifest["source_apis"]).issubset(sources):
        raise ValueError("All original pilot APIs must be included; no selective omission")
    if any(r.get("status") != "completed" or r.get("manual_semantic_correction_applied") or r.get("manual_correction") for r in records):
        raise ValueError("Pilot must contain complete unmodified automatic/anchor decisions")
    match = read_json(pilot / "matching_manifest.json")
    ledger = []
    for entry in match.get("request_ledger", []):
        q = pilot / entry["path"]
        x = read_json(q)
        if sha256(q) != entry["sha256"] or x.get("status") != "completed" or x.get("response_model") != "qwen-flash":
            raise ValueError("Pilot real provider ledger is incomplete or differs")
        ledger.append({"path": str(q.resolve()), "sha256": sha256(q), "response_id": x.get("response_id"), "usage": x.get("usage")})
    # Lock the whole original preparation directory, including every original
    # paid-request ledger. Do not modify/relabel any of those historic files.
    external = {str(q.resolve()): sha256(q) for q in pilot.rglob("*") if q.is_file()}
    return records, external, ledger


def _response_from_ledger(value):
    response = value["response"]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c["message"].get("content"))) for c in response["choices"]],
                           usage=value.get("usage"), model=value.get("response_model"), id=value.get("response_id"))


class _ReplayClient:
    def __init__(self, paths, live):
        self.rows = [read_json(p) for p in sorted(paths)]
        self.live = live
        self.offset = 0
        self.response_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        if self.offset < len(self.rows):
            row = self.rows[self.offset]; self.offset += 1
            if row.get("status") != "completed":
                raise PendingRequest("Existing failed/unknown request requires explicit resolution; not automatically resent")
            for field in ["model", "temperature", "max_tokens", "messages"]:
                if row["request"].get(field) != kwargs.get(field):
                    raise PendingRequest("Paid response input differs from resumed proposal; no duplicate request allowed")
            self.response_count += 1
            return _response_from_ledger(row)
        if self.live is None:
            raise PendingRequest("No live matching client; source remains pending")
        response = self.live.chat.completions.create(**kwargs)
        self.response_count += 1
        return response


def _rows_and_support(records, docs):
    rows, support = [], []
    for record in records:
        api, decision = record["source_api"], record.get("decision")
        support.append({"source_api": api, "processing_status": record["status"],
                        "support_status": decision.get("status") if decision else "model_response_invalid" if record["status"] == "error" else "pending_preparation",
                        "principal_counterpart": decision.get("principal_counterpart") if decision else None,
                        "origin": record.get("origin")})
        if record["status"] != "completed" or not decision or decision["status"] not in {"supported", "limited_domain"}:
            continue
        target = decision["principal_counterpart"]
        rows.append({"tf_api": api, "tf_doc": docs[api]["doc"], "pytorch_api": target, "pytorch_doc": docs[target]["doc"],
                     "similarity": "", "method": record.get("origin", "qwen_flash_automatic_alignment"),
                     "support_status": decision["status"], "alignment_conditions": json.dumps(decision["equivalence_conditions"], ensure_ascii=False),
                     "alignment_differences": json.dumps(decision["differences"], ensure_ascii=False),
                     "alignment_composition": json.dumps(decision["composition"], ensure_ascii=False), "alignment_record_sha256": digest(record)})
    return rows, support


def _csv(path, rows, fields):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def _finalize(output, manifest, paths, external):
    manifest.update(schema_version=1, created_utc=utc_now(), artifact_files=_path_hashes(output, paths),
                    external_artifacts=external, generation_model_family="qwen-plus",
                    no_craft_mapping_access=True, no_migration_outcomes_used=True,
                    manual_semantic_correction_count=0, semantic_quality_blocks_execution=False)
    write_json(output / "preparation_manifest.json", manifest)
    write_json(output / "variant_manifest.json", manifest)
    if manifest["structural_ready"]:
        write_json(output / "FROZEN.json", {"preparation_manifest_sha256": sha256(output / "preparation_manifest.json"),
                                           "variant_manifest_sha256": sha256(output / "variant_manifest.json")})
    return manifest


def prepare_flash210(inventory, docs_path, anchors_path, pilot_mapping_dir, output_dir,
                     client=None, *, workers=4, resume=True, dry_run=False, retriever=None):
    sources = source_apis(inventory); output = _output(output_dir)
    if (output / "FROZEN.json").exists():
        return verify_matcher(output, sources)
    raw_docs = read_json(docs_path); docs = raw_docs.get("apis", raw_docs)
    anchor_data = read_json(anchors_path)
    anchors = {}
    for pair in anchor_data["pairs"]:
        if pair.get("approved") and pair.get("reviewed"):
            anchors.setdefault(normalize_api(pair["tf_api"]), pair)
    if retriever is None:
        from candidate_retrieval import CandidateRetriever
        retriever = CandidateRetriever(raw_docs, anchors=anchor_data)
    pilot_records, external, imported_ledger = _load_pilot(pilot_mapping_dir, docs_path, anchors_path, sources)
    external.update({str(Path(docs_path).resolve()): sha256(docs_path), str(Path(anchors_path).resolve()): sha256(anchors_path),
                     str(Path(inventory).resolve()): sha256(inventory)})
    provenance = {"mode": FLASH_MODE, "model_requested": "qwen-flash", "source_apis": sources,
                  "inventory_sha256": sha256(inventory), "documentation_sha256": sha256(docs_path),
                  "anchors_sha256": sha256(anchors_path), "prompt_sha256": digest(PROMPT),
                  "proposal_implementation_sha256": sha256(EXP / "code/alignment_llm.py"),
                  "retrieval_implementation_sha256": sha256(EXP / "code/candidate_retrieval.py"),
                  "full_preparation_implementation_sha256": sha256(Path(__file__)),
                  "pilot_manifest_sha256": sha256(Path(pilot_mapping_dir) / "variant_manifest.json"),
                  "candidate_limit": 12, "shared_anchor_policy": "frozen_v4_reviewed_same_name_anchors_first",
                  "manual_semantic_corrections": False, "transport_retries": 0,
                  "failed_or_unknown_request_policy": "pending_no_automatic_resend"}
    basis_path = output / "input_basis.json"
    if basis_path.exists() and read_json(basis_path) != provenance:
        raise ValueError("Full preparation declaration changed; use a new isolated output directory")
    write_json(basis_path, provenance)
    decision_dir = output / "decisions"; decision_dir.mkdir(exist_ok=True)
    imports = {}
    for record in pilot_records:
        api = record["source_api"]; source = Path(pilot_mapping_dir) / "decisions" / _record_name(api)
        if not source.is_file() or read_json(source) != record:
            raise ValueError("Pilot per-source record differs from original mapping_records: " + api)
        dest = decision_dir / _record_name(api)
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise ValueError("Imported pilot decision was modified: " + api)
        if not dest.exists():dest.write_bytes(source.read_bytes())
        imports[api] = {"source_path": str(source.resolve()), "source_sha256": sha256(source), "local_sha256": sha256(dest)}
    write_json(output / "imported_pilot_lock.json", {"source_apis": sorted(imports), "records": imports,
               "request_ledger": imported_ledger, "all_pilot_decisions_reused_unchanged": True})

    def work(api):
        path = decision_dir / _record_name(api)
        if api in imports:return read_json(path)
        if path.exists():
            old = read_json(path)
            if not resume:raise ValueError("Existing source decisions require explicit resume")
            if old.get("full_input_provenance") != provenance:
                raise ValueError("Source record full declaration differs")
            if old.get("status") in {"completed", "error"}:return old
        write_json(path, {"schema": 4, "source_api": api, "status": "pending", "decision": None,
                          "pending_reason": "preparation_in_progress", "full_input_provenance": provenance})
        ledger_paths = list((output / "requests" / _record_name(api).removesuffix(".json")).glob("*.json"))
        live = None if dry_run or client is None else client.for_source(api) if hasattr(client, "for_source") else client
        replay = _ReplayClient(ledger_paths, live)
        try:
            record = propose(api, retriever, docs, anchors, replay, "qwen-flash", provenance)
            if record.get("origin") == "qwen_plus_alignment":record["origin"] = "qwen_flash_automatic_alignment"
            record["review_status"] = "automatic_no_manual_semantic_correction"
        except Exception as exc:
            schema_failure = isinstance(exc, (ValueError, json.JSONDecodeError, TypeError, KeyError)) and replay.response_count > 0
            record = {"schema": 4, "source_api": api, "status": "error" if schema_failure else "pending",
                      "decision": None, "origin": "qwen_flash_automatic_alignment", "error_type": type(exc).__name__,
                      "failure_kind": "model_response_invalid" if schema_failure else "infrastructure_or_preparation_pending",
                      "pending_reason": None if schema_failure else "provider_failure_unknown_or_unavailable",
                      "detail": sanitized(str(exc)) if isinstance(exc, (ValueError, json.JSONDecodeError)) else "Inspect durable ledger; no automatic resend",
                      "review_status": "automatic_no_manual_semantic_correction"}
        record.update(full_input_provenance=provenance, provider_response_count=replay.response_count,
                      manual_semantic_correction_applied=False)
        write_json(path, record)
        return record

    missing = [api for api in sources if api not in imports]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for future in as_completed([pool.submit(work, api) for api in missing]):
                record = future.result(); print(json.dumps({"source_api": record["source_api"], "status": record["status"]}), flush=True)
    else:
        for api in missing:
            record = work(api); print(json.dumps({"source_api": api, "status": record["status"]}), flush=True)
    records = [read_json(decision_dir / _record_name(api)) for api in sources]
    rows, support = _rows_and_support(records, docs)
    with (Path(pilot_mapping_dir) / "mapping.csv").open(encoding="utf-8-sig", newline="") as handle:
        original_pilot_rows = {row["tf_api"]: row for row in csv.DictReader(handle)}
    rebuilt_pilot_rows = {row["tf_api"]: row for row in rows if row["tf_api"] in imports}
    if rebuilt_pilot_rows != original_pilot_rows:
        raise ValueError("Original pilot CSV rows would change; no prompt/context mutation allowed")
    _csv(output / "mapping.csv", rows, FIELDS)
    write_json(output / "mapping_records.json", {"schema": 4, "records": records})
    write_json(output / "support.json", {"schema": 4, "sources": support})
    pending = sum(r["status"] not in {"completed", "error"} for r in records)
    ready = pending == 0
    ledger_paths = sorted((output / "requests").rglob("*.json")) if (output / "requests").exists() else []
    ledger = [{"path": p.relative_to(output).as_posix(), "sha256": sha256(p), "status": read_json(p)["status"]} for p in ledger_paths]
    match = {"schema": 4, **provenance, "structural_completion": ready, "availability": ready,
             "requested_source_count": len(sources), "decision_count": len(sources)-pending,
             "mapped_source_count": len(rows), "pending_source_count": pending,
             "error_source_count": sum(r["status"] == "error" for r in records),
             "imported_source_count": len(imports), "imported_request_count": len(imported_ledger),
             "new_request_count": len(ledger), "model_request_count": len(ledger)+len(imported_ledger),
             "imported_request_ledger": imported_ledger, "request_ledger": ledger,
             "manual_semantic_correction_count": 0, "generated_test_cases": 0,
             "csv_sha256": sha256(output / "mapping.csv"), "matching_records_sha256": sha256(output / "mapping_records.json"),
             "support_sha256": sha256(output / "support.json"), "created_utc": utc_now()}
    write_json(output / "matching_manifest.json", match)
    write_json(output / "mapping.meta.json", {"schema": 4, "mode": FLASH_MODE, "structural_completion": ready,
               "availability": ready, "matching_manifest_sha256": sha256(output / "matching_manifest.json"),
               "documentation_sha256": sha256(docs_path), "anchors_sha256": sha256(anchors_path),
               "csv_sha256": match["csv_sha256"], "source_count": len(sources), "accepted": len(rows),
               "no_craft_mapping_access": True, "training_checkpoint_verified": False})
    paths = [output/name for name in ["input_basis.json", "imported_pilot_lock.json", "mapping.csv", "mapping.meta.json", "mapping_records.json", "support.json", "matching_manifest.json"]] + sorted(decision_dir.glob("*.json")) + ledger_paths
    manifest = {"variant": "crossprobe_qwen_auto", "mode": FLASH_MODE, "adapter_kind": "v4",
                "structural_ready": ready, "availability": ready, "source_apis": sources, "source_count": len(sources),
                "disposition_count": len(sources)-pending, "mapped_source_count": len(rows), "pending_source_count": pending,
                "error_source_count": match["error_source_count"], "imported_source_count": len(imports),
                "imported_request_count": len(imported_ledger), "new_request_count": len(ledger),
                "csv_sha256": match["csv_sha256"], "documentation_sha256": sha256(docs_path),
                "model_requested": "qwen-flash", "semantic_quality_passed": None, "diagnostic_only": False}
    return _finalize(output, manifest, paths, external)


def prepare_bert210(inventory, docs_path, frozen_mapping_dir, output_dir, *, training_manifest_path=None):
    sources = source_apis(inventory); output = _output(output_dir)
    if (output / "FROZEN.json").exists():return verify_matcher(output, sources)
    original = Path(frozen_mapping_dir); csv_path = original / "mapping.csv"
    meta = read_json(original / "mapping.meta.json"); quality = read_json(original / "quality_review.json")
    if meta.get("csv_sha256") != sha256(csv_path) or quality.get("mapping_sha256") != sha256(csv_path):
        raise ValueError("Original BERT CSV/meta/quality lineage differs")
    if meta.get("documentation_sha256") != sha256(docs_path):raise ValueError("BERT documentation corpus differs")
    training_path = Path(training_manifest_path or quality["training_manifest_path"])
    if sha256(training_path) != meta.get("training_manifest_sha256"):raise ValueError("BERT training manifest differs")
    training = read_json(training_path)
    if not training.get("trained") or not training.get("encoder_finetuned"):raise ValueError("BERT V3 was not actually fine-tuned")
    external = {str(p.resolve()): sha256(p) for p in [csv_path, original / "mapping.meta.json", original / "quality_review.json", training_path, Path(docs_path), Path(inventory)]}
    for name, expected in training.get("checkpoint_files", {}).items():
        q = training_path.parent / name
        if not q.is_file() or sha256(q) != expected:raise ValueError("BERT real checkpoint differs: " + name)
        external[str(q.resolve())] = expected
    if not training.get("checkpoint_files"):raise ValueError("BERT checkpoint files absent")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle); fields = list(reader.fieldnames or []); all_rows = list(reader)
    rows = [row for row in all_rows if normalize_api(row["tf_api"]) in sources]
    if len(rows) != len({normalize_api(row["tf_api"]) for row in rows}):raise ValueError("Duplicate BERT source mappings")
    _csv(output / "mapping.csv", rows, fields)
    mapped = {normalize_api(row["tf_api"]): row["pytorch_api"] for row in rows}
    write_json(output / "support.json", {"schema": 1, "sources": [{"source_api": api, "processing_status": "completed",
        "support_status": "frozen_bert_mapped_unverified" if api in mapped else "frozen_bert_unmapped", "principal_counterpart": mapped.get(api)} for api in sources]})
    write_json(output / "source_quality_review.json", quality)
    write_json(output / "input_basis.json", {"mode": BERT_MODE, "source_apis": sources, "inventory_sha256": sha256(inventory),
               "unchanged_original_rows": True, "no_threshold_or_score_change": True, "no_training_or_prediction": True})
    write_json(output / "mapping.meta.json", {**meta, "mode": BERT_MODE, "csv_sha256": sha256(output / "mapping.csv"),
               "source_count": len(sources), "accepted": len(rows), "original_csv_sha256": sha256(csv_path),
               "diagnostic_only": True, "semantic_quality_passed": quality.get("passed"), "semantic_quality_blocks_execution": False})
    manifest = {"variant": "crossprobe_bert_v3_diagnostic", "mode": BERT_MODE, "adapter_kind": "plain",
                "structural_ready": True, "availability": True, "source_apis": sources, "source_count": len(sources),
                "disposition_count": len(sources), "mapped_source_count": len(rows), "pending_source_count": 0,
                "error_source_count": 0, "csv_sha256": sha256(output / "mapping.csv"),
                "documentation_sha256": sha256(docs_path), "semantic_quality_passed": quality.get("passed"),
                "diagnostic_only": True, "original_author_checkpoint": False,
                "warning": "Previously failed reconstructed full BERT matcher; diagnostic, not faithful original-paper baseline."}
    return _finalize(output, manifest, [output/name for name in ["mapping.csv", "mapping.meta.json", "support.json", "source_quality_review.json", "input_basis.json"]], external)


def verify_matcher(output_dir, expected_apis=None):
    output = Path(output_dir).resolve(); manifest = read_json(output / "preparation_manifest.json")
    if not manifest.get("structural_ready") or manifest.get("pending_source_count") or manifest.get("availability") is not True:
        raise ValueError("Matcher preparation/availability pending; infrastructure is not a model migration failure")
    if not (output / "FROZEN.json").exists():raise ValueError("Matcher has no completed freeze marker")
    marker = read_json(output / "FROZEN.json")
    if marker.get("preparation_manifest_sha256") != sha256(output / "preparation_manifest.json") or marker.get("variant_manifest_sha256") != sha256(output / "variant_manifest.json"):
        raise ValueError("Frozen manifest hash differs")
    if expected_apis is not None and sorted(set(expected_apis)) != manifest["source_apis"]:raise ValueError("Matcher source universe differs")
    if manifest["disposition_count"] != manifest["source_count"]:raise ValueError("Incomplete source dispositions")
    _verify_files(output, manifest["artifact_files"]); _external_check(manifest["external_artifacts"])
    if sha256(output / "mapping.csv") != manifest["csv_sha256"]:raise ValueError("Matcher CSV hash differs")
    meta = read_json(output / "mapping.meta.json")
    if meta.get("csv_sha256") != manifest["csv_sha256"] or meta.get("documentation_sha256") != manifest["documentation_sha256"]:
        raise ValueError("Matcher metadata lineage differs")
    if manifest["mode"] == FLASH_MODE:
        records = read_json(output / "mapping_records.json")["records"]
        if sorted(r["source_api"] for r in records) != manifest["source_apis"]:raise ValueError("Flash source records differ")
        for record in records:
            if record["status"] not in {"completed", "error"}:raise ValueError("Flash HTTP/unknown request remains pending")
            if record["status"] == "error" and (record.get("failure_kind") != "model_response_invalid" or record.get("provider_response_count", 0) < 1):
                raise ValueError("Infrastructure error cannot be counted as model failure")
            if record.get("manual_semantic_correction_applied") or record.get("manual_correction"):raise ValueError("Flash manual semantic correction prohibited")
        if meta.get("matching_manifest_sha256") != sha256(output / "matching_manifest.json"):raise ValueError("Matching manifest lineage differs")
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--variant", choices=["flash210", "bert210"], required=True)
    parser.add_argument("--inventory", default=str(EXP / "data/all_cases.jsonl"))
    parser.add_argument("--docs", default=str(EXP / "data/crossprobe_public_docs_v2.json"))
    parser.add_argument("--anchors", default=str(EXP / "data/anchor_reviewed_v2.json"))
    parser.add_argument("--pilot-mapping-dir", default=str(EXP / "extensions/matcher_ablation_20261117/inputs/crossprobe_qwen_auto_flash"))
    parser.add_argument("--frozen-mapping-dir", default=str(EXP / "inputs/crossprobe_alignment_v3"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(EXP / "configs/protocol.json"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-http-attempts", type=int, default=400)
    parser.add_argument("--max-accounted-tokens", type=int, default=12000000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    sources = source_apis(args.inventory)
    if len(sources) != 210:parser.error("Full declaration requires exactly the existing 210 source APIs")
    output = _output(args.output_dir)
    if args.verify_only or (output / "FROZEN.json").exists():result = verify_matcher(output, sources)
    elif args.variant == "bert210":result = prepare_bert210(args.inventory, args.docs, args.frozen_mapping_dir, output)
    else:
        config = dict(read_json(args.config), model="qwen-flash", transport_retries=0)
        client = None if args.dry_run else FullMatchingClient(config, output / "requests", max_http_attempts=args.max_http_attempts, max_accounted_tokens=args.max_accounted_tokens)
        result = prepare_flash210(args.inventory, args.docs, args.anchors, args.pilot_mapping_dir, output,
                                  client, workers=args.workers, dry_run=args.dry_run)
    print(json.dumps({k:result.get(k) for k in ["variant", "structural_ready", "availability", "source_count", "mapped_source_count", "pending_source_count", "error_source_count", "imported_source_count", "new_request_count"]}))
    if not result["structural_ready"]:raise SystemExit(3)


if __name__ == "__main__":main()
