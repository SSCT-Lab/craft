"""Isolated, outcome-independent CrossProbe matcher sensitivity variants.

Imports the completed experiment as a read-only dependency. It does not change
the original matcher, mappings, generation client, protocol, or outcomes.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

EXPERIMENT = Path(__file__).resolve().parents[3]
LEGACY_CODE = EXPERIMENT / "code"
if str(LEGACY_CODE) not in sys.path:
    sys.path.insert(0, str(LEGACY_CODE))

from alignment import read_source_apis
from alignment_llm import PROMPT, _record_name, digest, propose
from common import read_json, sanitized, sha256, utc_now, write_json
from crossprobe import normalize_api
from qwen_client import QwenClient, QwenRequestError

TURBO_VARIANT = "crossprobe_qwen_auto"
BERT_VARIANT = "crossprobe_bert_v3_diagnostic"
ALLOWED_MATCHING_MODELS = ("qwen-turbo", "qwen-flash")
CSV_FIELDS = ["tf_api", "tf_doc", "pytorch_api", "pytorch_doc", "similarity", "method",
              "support_status", "alignment_conditions", "alignment_differences",
              "alignment_composition", "alignment_record_sha256"]


class MatchingClient(QwenClient):
    """Reuse durable/retry/budget behavior with an explicit matching-only allowlist.

    The base class constructor permits Plus for generation only. This isolated
    constructor deliberately replaces that guard, without altering the base
    class or pretending a Turbo call is a Plus call. ``create`` and accounting
    are inherited unchanged; request records contain the actual Turbo model.
    """
    def __init__(self, config, output_dir, *, max_http_attempts=None,
                 max_accounted_tokens=None, allowed_models=ALLOWED_MATCHING_MODELS,
                 sdk=None):
        self.config = dict(config)
        allowed = tuple(allowed_models)
        if not allowed or any(x not in ALLOWED_MATCHING_MODELS for x in allowed):
            raise ValueError("The isolated matching allowlist must name explicitly authorized models")
        if self.config["model"] not in allowed:
            raise ValueError("Matching model is not in the predeclared exact allowlist")
        if sdk is None:
            from openai import OpenAI
            key = os.environ.get(self.config["key_environment"])
            if not key:
                raise RuntimeError("Missing experiment-specific API key environment variable")
            sdk = OpenAI(api_key=key, base_url=self.config["base_url"],
                         timeout=self.config["request_timeout_seconds"], max_retries=0)
        self._sdk = sdk
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_http_attempts = max_http_attempts
        self.max_accounted_tokens = max_accounted_tokens
        self.attempt_count = 0
        self.accounted_tokens = 0
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))


class _ResponseTracker:
    """Track actual returned responses per source, including schema failures."""
    def __init__(self, client):
        self.client = client
        self.response_count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        response = self.client.chat.completions.create(**kwargs)
        self.response_count += 1
        return response


def _failure_kind(record):
    if record.get("status") != "error":
        return None
    if record.get("error_type") in {"QwenRequestError", "BudgetExceeded"}:
        return "infrastructure"
    return record.get("failure_kind", "unclassified_preparation_error")


def _sources(apis):
    sources = sorted({normalize_api(api) for api in apis})
    if not sources or any(not api.startswith("tf.") for api in sources):
        raise ValueError("A nonempty predeclared TensorFlow source-API universe is required")
    return sources


def _new_output(output_dir):
    output = Path(output_dir).resolve()
    # Every extension artifact must stay inside this isolated extension.
    extension = Path(__file__).resolve().parents[1]
    if output != extension and extension not in output.parents:
        raise ValueError("Variant output must be inside the isolated matcher-ablation extension")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "variant_manifest.json").exists():
        raise ValueError("This output is already frozen; use verify or a new output directory")
    return output


def _write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _files(output, paths):
    return {str(p.relative_to(output)).replace("\\", "/"): sha256(p) for p in paths}


def _freeze_variant(output, manifest, artifact_paths):
    manifest.update(schema_version=1, created_utc=utc_now(),
                    artifact_files=_files(output, artifact_paths),
                    generation_model_family="qwen-plus", no_craft_mapping_access=True,
                    no_migration_outcomes_used=True,
                    semantic_quality_blocks_execution=False)
    write_json(output / "variant_manifest.json", manifest)
    if not manifest.get("structural_ready"):
        # Preserve failed availability/preparation as an immutable artifact;
        # returning its disposition is not permission to execute a comparison.
        return manifest
    return verify_variant(output, expected_apis=manifest["source_apis"])


def build_turbo_alignment(apis, docs_path, anchors_path, output_dir, client=None,
                          model="qwen-turbo", *, workers=4, resume=False,
                          dry_run=False, retriever=None):
    """Run the frozen V4 proposal pipeline without post-proposal human changes.

    Response/schema errors are final method dispositions. Infrastructure errors
    remain preparation failures and block the entire comparison arm. Neither is
    silently repaired or retried on resume; transport retries are predeclared.
    """
    if model not in ALLOWED_MATCHING_MODELS:
        raise ValueError("Use a predeclared matching alias; no automatic model substitution")
    if workers < 1:
        raise ValueError("workers must be positive")
    sources = _sources(apis)
    output = _new_output(output_dir)
    decision_dir = output / "decisions"
    decision_dir.mkdir(exist_ok=True)
    raw_docs = read_json(docs_path)
    docs = raw_docs.get("apis", raw_docs)
    anchor_data = read_json(anchors_path)
    anchors = {}
    for pair in anchor_data["pairs"]:
        if pair.get("reviewed") and pair.get("approved"):
            anchors.setdefault(normalize_api(pair["tf_api"]), pair)
    if retriever is None:
        from candidate_retrieval import CandidateRetriever
        retriever = CandidateRetriever(raw_docs, anchors=anchor_data)
    retrieval_file = inspect.getsourcefile(type(retriever))
    provenance = {
        "mode": TURBO_VARIANT, "model_requested": model,
        "documentation_sha256": sha256(docs_path), "anchors_sha256": sha256(anchors_path),
        "prompt_sha256": digest(PROMPT), "source_apis": sources,
        "retrieval_implementation_sha256": sha256(retrieval_file) if retrieval_file else type(retriever).__name__,
        "proposal_implementation_sha256": sha256(LEGACY_CODE / "alignment_llm.py"),
        "matching_client_base_sha256": sha256(LEGACY_CODE / "qwen_client.py"),
        "variant_implementation_sha256": sha256(Path(__file__)),
        "candidate_limit": 12, "shared_anchor_policy": "frozen_v4_reviewed_same_name_anchors_first",
        "post_proposal_manual_semantic_corrections": False,
        "schema_normalization": "same_v4_lossless_field_alias_only",
        "error_policy": "response_schema_error_is_method_failure_infrastructure_blocks_arm_no_semantic_retry",
        "no_craft_mapping_access": True, "no_migration_outcomes_used": True,
    }
    basis_path = output / "input_basis.json"
    if basis_path.exists() and read_json(basis_path) != provenance:
        raise ValueError("Frozen inputs/model/prompt/code differ; use a new output directory")
    write_json(basis_path, provenance)

    def work(api):
        path = decision_dir / _record_name(api)
        if path.exists():
            old = read_json(path)
            if not resume:
                raise ValueError("Existing paid/proposed decision requires --resume or a new directory")
            if old.get("input_provenance") != provenance:
                # Old propose adds candidate details to the common provenance.
                if not all(old.get("input_provenance", {}).get(k) == v for k, v in provenance.items()):
                    raise ValueError("Existing decision has different provenance")
            if old.get("status") in {"completed", "error"}:
                return old
        tracker = _ResponseTracker(client) if client is not None and not dry_run else None
        try:
            record = propose(api, retriever, docs, anchors, tracker, model, provenance)
            if record.get("origin") == "qwen_plus_alignment":
                record["origin"] = "qwen_automatic_alignment"
            record["review_status"] = "automatic_variant_no_manual_semantic_correction"
        except Exception as exc:
            returned = tracker.response_count if tracker else 0
            if isinstance(exc, QwenRequestError):
                failure_kind = "infrastructure"
            elif isinstance(exc, (ValueError, json.JSONDecodeError)) and returned:
                failure_kind = "model_response_invalid"
            else:
                failure_kind = "preparation_error"
            record = {"schema": 4, "source_api": api, "status": "error", "decision": None,
                      "origin": "qwen_automatic_alignment", "input_provenance": provenance,
                      "created_utc": utc_now(), "error_type": type(exc).__name__,
                      "failure_kind": failure_kind,
                      "detail": sanitized(str(exc)) if isinstance(exc, (ValueError, json.JSONDecodeError)) else "Request/infrastructure error; inspect durable sanitized ledger",
                      "review_status": "automatic_processing_failure_no_manual_repair"}
        record["provider_response_count"] = tracker.response_count if tracker else 0
        record["manual_semantic_correction_applied"] = False
        write_json(path, record)
        return record

    records = []
    if workers == 1:
        records = [work(api) for api in sources]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = [future.result() for future in as_completed([pool.submit(work, api) for api in sources])]
    records.sort(key=lambda r: r["source_api"])
    rows, support = [], []
    for record in records:
        decision = record.get("decision")
        api = record["source_api"]
        support.append({"source_api": api, "processing_status": record["status"],
                        "support_status": decision.get("status") if decision else "processing_error" if record["status"] == "error" else None,
                        "principal_counterpart": decision.get("principal_counterpart") if decision else None,
                        "origin": record.get("origin")})
        if record["status"] != "completed" or not decision or decision["status"] not in {"supported", "limited_domain"}:
            continue
        target = decision["principal_counterpart"]
        rows.append({"tf_api": api, "tf_doc": docs[api]["doc"], "pytorch_api": target,
                     "pytorch_doc": docs[target]["doc"], "similarity": "", "method": record["origin"],
                     "support_status": decision["status"],
                     "alignment_conditions": json.dumps(decision["equivalence_conditions"], ensure_ascii=False),
                     "alignment_differences": json.dumps(decision["differences"], ensure_ascii=False),
                     "alignment_composition": json.dumps(decision["composition"], ensure_ascii=False),
                     "alignment_record_sha256": digest(record)})
    _write_csv(output / "mapping.csv", CSV_FIELDS, rows)
    write_json(output / "mapping_records.json", {"schema": 4, "records": records})
    write_json(output / "support.json", {"schema": 4, "sources": support})
    ledger_paths = sorted((output / "requests").rglob("*.json")) if (output / "requests").exists() else []
    ledger = [{"path": str(q.relative_to(output)).replace("\\", "/"), "sha256": sha256(q),
               "purpose": "crossprobe_api_alignment_only", "status": read_json(q).get("status")} for q in ledger_paths]
    terminal = sum(r["status"] in {"completed", "error"} for r in records)
    complete = terminal == len(sources)
    blocking_errors = [r for r in records if _failure_kind(r) not in {None, "model_response_invalid"}]
    response_errors = [r for r in records if _failure_kind(r) == "model_response_invalid"]
    ready = complete and not blocking_errors
    availability = False if blocking_errors else True if complete else None
    availability_status = ("infrastructure_or_preparation_failure" if blocking_errors else
                           "model_response_observed" if any(r.get("provider_response_count", 0) for r in records) else
                           "no_request_needed_shared_anchors" if complete else "not_confirmed")
    paths = [basis_path, output / "mapping_records.json", output / "support.json"] + sorted(decision_dir.glob("*.json")) + ledger_paths
    matching_manifest = {
        "schema": 4, **provenance, "structural_completion": ready,
        "all_source_dispositions_complete": complete, "availability": availability,
        "availability_status": availability_status,
        "infrastructure_or_preparation_error_count": len(blocking_errors),
        "model_response_error_count": len(response_errors),
        "manual_semantic_audit_required": False, "manual_semantic_correction_count": 0,
        "requested_source_count": len(sources), "decision_count": terminal,
        "completed_source_count": sum(r["status"] == "completed" for r in records),
        "mapped_source_count": len(rows), "pending_source_count": len(sources) - terminal,
        "error_source_count": sum(r["status"] == "error" for r in records),
        "csv_sha256": sha256(output / "mapping.csv"),
        "matching_records_sha256": sha256(output / "mapping_records.json"),
        "support_sha256": sha256(output / "support.json"),
        "model_request_count": len(ledger), "request_ledger": ledger,
        "artifact_files": _files(output, paths), "created_utc": utc_now(),
        "generated_test_cases": 0, "semantic_quality_passed": None,
        "implementation": "V4 automatic proposal stage with " + model + "; no post-proposal manual semantic corrections",
    }
    write_json(output / "matching_manifest.json", matching_manifest)
    write_json(output / "mapping.meta.json", {
        "schema": 4, "mode": TURBO_VARIANT, "structural_completion": ready,
        "availability": availability,
        "matching_manifest_sha256": sha256(output / "matching_manifest.json"),
        "documentation_sha256": provenance["documentation_sha256"],
        "anchors_sha256": provenance["anchors_sha256"],
        "csv_sha256": matching_manifest["csv_sha256"], "source_count": len(sources),
        "accepted": len(rows), "no_craft_mapping_access": True,
        "training_checkpoint_verified": False,
    })
    result = {
        "variant": TURBO_VARIANT, "mode": TURBO_VARIANT, "adapter_kind": "v4",
        "structural_ready": ready, "all_source_dispositions_complete": complete,
        "availability": availability, "availability_status": availability_status,
        "infrastructure_or_preparation_error_count": len(blocking_errors),
        "model_response_error_count": len(response_errors),
        "source_apis": sources, "source_count": len(sources),
        "disposition_count": terminal, "mapped_source_count": len(rows),
        "error_source_count": matching_manifest["error_source_count"],
        "documentation_sha256": provenance["documentation_sha256"],
        "csv_sha256": matching_manifest["csv_sha256"], "model_requested": model,
        "semantic_quality_passed": None, "diagnostic_only": False,
        "manual_semantic_correction_count": 0,
        "shared_anchor_count": sum(r.get("origin") == "independently_reviewed_same_name_anchor" for r in records),
        "model_and_manual_review_policy_both_differ_from_v4": True,
        "all_source_dispositions_keep_common_migration_denominator": True,
    }
    if not complete:
        # Dry-run plans are intentionally not frozen/executable artifacts.
        result["artifact_files"] = _files(output, paths)
        write_json(output / "variant_plan.json", result)
        return result
    return _freeze_variant(output, result, [output / "mapping.csv", output / "matching_manifest.json", output / "mapping.meta.json"] + paths)


def freeze_bert_v3_diagnostic(apis, frozen_mapping_dir, output_dir, docs_path,
                              *, training_manifest_path=None):
    """Subset the already frozen V3 CSV without editing scores or chosen APIs."""
    sources = _sources(apis)
    original = Path(frozen_mapping_dir).resolve()
    output = _new_output(output_dir)
    csv_path = original / "mapping.csv"
    meta = read_json(original / "mapping.meta.json")
    quality_path = original / "quality_review.json"
    quality = read_json(quality_path)
    if meta.get("csv_sha256") != sha256(csv_path):
        raise ValueError("Frozen BERT CSV no longer matches its original metadata")
    if meta.get("documentation_sha256") != sha256(docs_path):
        raise ValueError("Frozen BERT documentation differs from the supplied document corpus")
    if quality.get("mapping_sha256") != sha256(csv_path):
        raise ValueError("BERT semantic-diagnostic review is not bound to the frozen mapping")
    if not meta.get("encoder_finetuned") or not meta.get("training_checkpoint_verified"):
        raise ValueError("This diagnostic requires the actually fine-tuned V3 artifact")
    if training_manifest_path is None:
        training_manifest_path = quality.get("training_manifest_path")
    if not training_manifest_path or not Path(training_manifest_path).is_file():
        raise ValueError("BERT V3 training manifest is missing")
    training_manifest_path = Path(training_manifest_path)
    if sha256(training_manifest_path) != meta.get("training_manifest_sha256"):
        raise ValueError("BERT training manifest hash differs from the frozen mapping")
    training = read_json(training_manifest_path)
    checkpoint_checks = {}
    for name, expected in training.get("checkpoint_files", {}).items():
        q = training_manifest_path.parent / name
        if not q.is_file() or sha256(q) != expected:
            raise ValueError("BERT checkpoint file is missing or differs: " + name)
        checkpoint_checks[str(q.resolve())] = expected
    if not checkpoint_checks or not training.get("trained") or not training.get("encoder_finetuned"):
        raise ValueError("BERT V3 must have real fine-tuned checkpoint files")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        if not {"tf_api", "tf_doc", "pytorch_api", "pytorch_doc"}.issubset(fields):
            raise ValueError("BERT mapping lacks source/target API documentation columns")
        all_rows = list(reader)
    selected = [row for row in all_rows if normalize_api(row["tf_api"]) in sources]
    if len({normalize_api(row["tf_api"]) for row in selected}) != len(selected):
        raise ValueError("Frozen BERT source mapping has duplicate source rows")
    _write_csv(output / "mapping.csv", fields, selected)
    mapped = {normalize_api(row["tf_api"]): row["pytorch_api"] for row in selected}
    support = [{"source_api": api, "processing_status": "completed",
                "support_status": "frozen_bert_mapped_unverified" if api in mapped else "frozen_bert_unmapped",
                "principal_counterpart": mapped.get(api)} for api in sources]
    write_json(output / "support.json", {"schema": 1, "sources": support})
    original_paths = [csv_path, original / "mapping.meta.json", quality_path, training_manifest_path]
    originals = {str(q.resolve()): sha256(q) for q in original_paths}
    provenance = {"variant": BERT_VARIANT, "source_apis": sources,
                  "source_artifacts": originals, "source_checkpoint_files": checkpoint_checks,
                  "source_quality_passed": quality.get("passed"),
                  "source_quality_decision": quality.get("decision"),
                  "unchanged_original_rows": True, "no_threshold_or_score_change": True,
                  "no_manual_semantic_corrections": True, "no_migration_outcomes_used": True}
    write_json(output / "input_basis.json", provenance)
    write_json(output / "source_quality_review.json", quality)
    write_json(output / "mapping.meta.json", {
        **meta, "mode": BERT_VARIANT, "source_count": len(sources), "accepted": len(selected),
        "csv_sha256": sha256(output / "mapping.csv"), "source_original_csv_sha256": sha256(csv_path),
        "diagnostic_only": True, "semantic_quality_passed": quality.get("passed"),
        "semantic_quality_blocks_execution": False,
    })
    result = {"variant": BERT_VARIANT, "mode": BERT_VARIANT, "adapter_kind": "plain",
              "structural_ready": True, "source_apis": sources, "source_count": len(sources),
              "disposition_count": len(sources), "mapped_source_count": len(selected),
              "error_source_count": 0, "documentation_sha256": sha256(docs_path),
              "csv_sha256": sha256(output / "mapping.csv"),
              "semantic_quality_passed": quality.get("passed"), "diagnostic_only": True,
              "source_artifacts": originals, "source_checkpoint_files": checkpoint_checks,
              "original_author_checkpoint": False, "manual_semantic_correction_count": 0,
              "all_source_dispositions_keep_common_migration_denominator": True,
              "warning": "Previously failed BERT reconstruction. This is a diagnostic execution arm, not a faithful original-paper reproduction or an established usable baseline."}
    return _freeze_variant(output, result, [output / name for name in ["mapping.csv", "mapping.meta.json", "support.json", "input_basis.json", "source_quality_review.json"]])


def verify_variant(output_dir, expected_apis=None):
    """Verify structural/freeze integrity; never reject a known-bad semantic arm."""
    output = Path(output_dir).resolve()
    manifest = read_json(output / "variant_manifest.json")
    if manifest.get("variant") not in {TURBO_VARIANT, "crossprobe_qwen_turbo_auto", BERT_VARIANT}:
        raise ValueError("Unrecognized isolated matcher variant")
    if manifest["variant"] in {TURBO_VARIANT, "crossprobe_qwen_turbo_auto"}:
        # Inspect immutable source records even when an older manifest wrongly
        # called terminal API outages a structurally ready model arm. Never
        # rewrite those historic artifacts or infer availability from S=0.
        records = read_json(output / "mapping_records.json").get("records", [])
        blocked = [r for r in records if _failure_kind(r) not in {None, "model_response_invalid"}]
        if blocked or manifest.get("availability") is False:
            raise ValueError("Turbo availability/preparation failure blocks comparison; it is not a model migration failure")
        for record in records:
            if _failure_kind(record) == "model_response_invalid" and record.get("provider_response_count", 0) < 1:
                raise ValueError("Model-response failure lacks evidence of an actual returned response")
    if not manifest.get("structural_ready"):
        raise ValueError("Variant has pending source dispositions")
    if manifest.get("semantic_quality_blocks_execution") is not False:
        raise ValueError("Diagnostic structural policy must be explicit")
    if expected_apis is not None and _sources(expected_apis) != manifest.get("source_apis"):
        raise ValueError("Variant source universe differs from the predeclared phase")
    if manifest.get("source_count") != len(manifest.get("source_apis", [])) or manifest.get("disposition_count") != manifest.get("source_count"):
        raise ValueError("Source disposition counts differ")
    for name, expected in manifest.get("artifact_files", {}).items():
        q = (output / name).resolve()
        if output not in q.parents or not q.is_file() or sha256(q) != expected:
            raise ValueError("Frozen variant artifact differs: " + name)
    for field in ["source_artifacts", "source_checkpoint_files"]:
        for name, expected in manifest.get(field, {}).items():
            q = Path(name)
            if not q.is_file() or sha256(q) != expected:
                raise ValueError("Frozen BERT source artifact differs: " + name)
    csv_path = output / "mapping.csv"
    if sha256(csv_path) != manifest.get("csv_sha256"):
        raise ValueError("Variant CSV hash differs")
    meta = read_json(output / "mapping.meta.json")
    if meta.get("csv_sha256") != manifest["csv_sha256"] or meta.get("documentation_sha256") != manifest.get("documentation_sha256"):
        raise ValueError("Variant metadata lineage differs")
    if manifest["variant"] in {TURBO_VARIANT, "crossprobe_qwen_turbo_auto"}:
        match = read_json(output / "matching_manifest.json")
        if meta.get("matching_manifest_sha256") != sha256(output / "matching_manifest.json") or match.get("csv_sha256") != manifest["csv_sha256"]:
            raise ValueError("Turbo matching-manifest lineage differs")
        if manifest.get("manual_semantic_correction_count") != 0:
            raise ValueError("Automatic Turbo group cannot contain manual semantic corrections")
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--variant", choices=[TURBO_VARIANT, BERT_VARIANT], required=True)
    parser.add_argument("--pilot-apis", required=True, help="Exactly the predeclared phase's API list; no implicit full expansion")
    parser.add_argument("--docs", required=True)
    parser.add_argument("--anchors")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(EXPERIMENT / "configs/protocol.json"))
    parser.add_argument("--matching-model", default="qwen-turbo")
    parser.add_argument("--frozen-mapping-dir", default=str(EXPERIMENT / "inputs/crossprobe_alignment_v3"))
    parser.add_argument("--training-manifest")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--max-http-attempts", type=int, default=48)
    parser.add_argument("--max-accounted-tokens", type=int, default=1500000)
    parser.add_argument("--expected-source-count", type=int, default=12,
                        help="Predeclared phase size; default pilot12, never implicit expansion")
    args = parser.parse_args()
    apis = read_source_apis(args.pilot_apis)
    if len(_sources(apis)) != args.expected_source_count:
        parser.error("API-list size differs from the predeclared phase size")
    if args.verify_only:
        result = verify_variant(args.output_dir, apis)
    elif args.variant == BERT_VARIANT:
        result = freeze_bert_v3_diagnostic(apis, args.frozen_mapping_dir, args.output_dir,
                                          args.docs, training_manifest_path=args.training_manifest)
    else:
        if not args.anchors:
            parser.error("Turbo automatic alignment requires the same frozen anchors as V4")
        config = dict(read_json(args.config), model=args.matching_model)
        client = None
        if not args.dry_run:
            # Validate isolation/freeze status before the client can create a
            # ledger directory. No request or directory may alter old artifacts.
            _new_output(args.output_dir)
            ledger = Path(args.output_dir) / "requests" / (utc_now().replace(":", "-") + "_" + uuid.uuid4().hex[:8])
            client = MatchingClient(config, ledger, max_http_attempts=args.max_http_attempts,
                                    max_accounted_tokens=args.max_accounted_tokens)
        result = build_turbo_alignment(apis, args.docs, args.anchors, args.output_dir,
                                      client, args.matching_model, workers=args.workers,
                                      resume=args.resume, dry_run=args.dry_run)
    print(json.dumps({k:result.get(k) for k in ["variant", "structural_ready", "availability", "source_count", "mapped_source_count", "error_source_count", "semantic_quality_passed", "diagnostic_only"]}))
    if result.get("availability") is False:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
