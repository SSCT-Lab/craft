"""Evidence-backed intent audit, separate from execution success and output equality."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


CHECKS = (
    "core_operation", "tensor_data_and_structure", "parameters", "boundary_condition",
    "property_assertions", "no_bypass",
)
CHECK_LABELS = {"pass", "fail", "not_applicable", "uncertain"}
LABELS = {"preserved", "changed", "uncertain"}


def _read_json(path: str | Path | None) -> dict:
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return {}


def _tensor_evidence(value: Any) -> list[dict]:
    if isinstance(value, dict):
        own = [value] if value.get("kind") in {"tensor", "numpy"} else []
        return own + [item for v in value.values() for item in _tensor_evidence(v)]
    if isinstance(value, list):
        return [item for v in value for item in _tensor_evidence(v)]
    return []


def build_source_intent_contract(case: dict) -> dict:
    """Freeze source-only requirements and actual fixture evidence before generation."""
    original = case.get("original_case", {})
    contract = {
        "schema_version": 1, "case_id": case["case_id"], "source_api": case.get("source_api", case.get("tf_api")),
        "description": original.get("description", ""), "original_case": original,
        "source_file": case.get("source_file"), "source_preflight": case.get("source_preflight"),
        "seed": case.get("seed"), "checks": list(CHECKS),
        "source_code_path": case.get("source_code_path"), "inputs_path": case.get("inputs_path"),
        "source_inputs_path": case.get("source_inputs_path"),
        "scope": "The computation expressed by the existing structured seed and frozen native source program; absent original assertions are unknown.",
        "no_target_mapping_or_method_output_used": True,
        "fixture_hashes": {}, "arrays": [],
    }
    for field in ["source_code_path", "inputs_path", "frozen_case_path", "source_inputs_path"]:
        path = case.get(field)
        if path and Path(path).is_file():
            contract["fixture_hashes"][field] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if case.get("inputs_path") and Path(case["inputs_path"]).is_file():
        import numpy as np
        with np.load(case["inputs_path"], allow_pickle=False) as values:
            for name in values.files:
                array = values[name]
                row = {"key": name, "shape": list(array.shape), "dtype": str(array.dtype),
                       "sha256": hashlib.sha256(array.tobytes()).hexdigest(), "size": int(array.size)}
                if array.dtype.kind in "fc":
                    row.update(nan_count=int(np.isnan(array).sum()), posinf_count=int(np.isposinf(array).sum()) if array.dtype.kind != "c" else None,
                               neginf_count=int(np.isneginf(array).sum()) if array.dtype.kind != "c" else None)
                row["preview"] = [str(value) if isinstance(value, (complex, bytes)) or (isinstance(value, float) and not np.isfinite(value)) else value
                                  for value in array.reshape(-1)[:16].tolist()]
                contract["arrays"].append(row)
    frozen = _read_json(case.get("frozen_case_path"))
    contract["frozen_input_descriptors"] = frozen
    # Capture a real mismatch between prose and materialized fixture as a source
    # quality issue, never as a defect of either migration method.
    description = contract["description"].lower()
    nonfinite_requested = any(term in description for term in ["nan", "inf", "无穷", "非有限"])
    has_nonfinite = any((row.get("nan_count") or 0) + (row.get("posinf_count") or 0) + (row.get("neginf_count") or 0) for row in contract["arrays"])
    contract["source_quality_notes"] = (["Description mentions non-finite values but frozen tensor arrays contain none; review explicit scalar parameters before declaring a mismatch."]
                                          if nonfinite_requested and not has_nonfinite else [])
    return contract


def build_audit_record(case: dict, method: str, execution: dict, target_code_path: str | None = None) -> dict:
    """Prepare source-grounded evidence; no automatic semantic pass decision is made.

    The case's ``pytorch_api`` is deliberately not used as a grading rule:
    only source intent and actual target behavior form the semantic criterion.
    ``execution.expected_api`` records whichever method supplied its own mapping.
    """
    case_id = case["case_id"]
    code_path = target_code_path or execution.get("target_code_path")
    trace = _read_json(execution.get("trace_path"))
    key = f"{case_id}\0{method}\0{execution.get('code_sha256', '')}"
    review_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    original = case.get("original_case", {})
    tensors = _tensor_evidence(trace.get("expected_api_calls", [])) + _tensor_evidence(trace.get("operations", []))
    notes = []
    if not execution.get("expected_api_call_count"):
        notes.append("No method-supplied core API call observed; inspect equivalent composition or missing core operation.")
    source_check = case.get("source_preflight", {})
    if not (source_check.get("executable", source_check.get("success", False)) or source_check.get("status") == "eligible"):
        notes.append("Source preflight evidence must be inspected before treating source behavior as the reference.")
    if not tensors:
        notes.append("No tensor evidence captured; semantic preservation needs additional evidence.")
    return {
        "schema_version": 1, "review_id": review_id, "case_id": case_id, "method": method,
        "executable": bool(execution.get("executable", False)),
        "audit_required": bool(execution.get("executable", False)),
        "label": "uncertain", "review_status": "pending" if execution.get("executable") else "not_required",
        "source_api": case.get("source_api", case.get("tf_api")), "source_file": case.get("source_file"),
        "source_description": original.get("description", ""),
        "original_case": original, "tags": case.get("tags", []),
        "source_code_path": case.get("source_code_path"), "inputs_path": case.get("inputs_path"),
        "source_preflight": case.get("source_preflight"),
        "target_code_path": code_path, "trace_path": execution.get("trace_path"),
        "execution_path": str(Path(execution["output_dir"]) / "execution.json") if execution.get("output_dir") else None,
        "method_target_api": execution.get("expected_api"),
        "actual_core_calls": trace.get("expected_api_calls", []),
        "actual_operations": trace.get("operations", []),
        "tensor_evidence_count": len(tensors), "automatic_notes": notes,
        "checklist": {name: "uncertain" for name in CHECKS},
        "reviewers": [], "rationale": "", "evidence_paths": [],
    }


def export_audit_csv(records: Iterable[dict], path: str | Path, *, blind: bool = True) -> None:
    """Export all runnable cases with blank review fields and unambiguous evidence paths.

    ``blind`` removes method names from columns, but filesystem paths may reveal
    methods. For strict blinding, publish copied randomly named evidence bundles.
    """
    columns = ["review_id", "case_id", "reviewer", "reviewer_kind", "label", *CHECKS,
               "rationale", "evidence_paths_json", "source_api", "source_description",
               "source_code_path", "inputs_path", "target_code_path", "trace_path"]
    if not blind:
        columns.append("method")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            if not record.get("audit_required"):
                continue
            row = {column: record.get(column, "") for column in columns}
            for name in CHECKS:
                row[name] = "uncertain"
            row.update(label="uncertain", reviewer="", reviewer_kind="", rationale="", evidence_paths_json="[]")
            writer.writerow(row)


def read_review_csv(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    reviews = []
    for row in rows:
        # Unfilled template rows are pending, not substantive uncertain decisions.
        if not row.get("reviewer", "").strip():
            continue
        reviews.append({
            "review_id": row["review_id"], "reviewer": row["reviewer"].strip(),
            "reviewer_kind": row.get("reviewer_kind", "human").strip(),
            "label": row["label"].strip(),
            "checklist": {key: row.get(key, "uncertain").strip() for key in CHECKS},
            "rationale": row.get("rationale", "").strip(),
            "evidence_paths": json.loads(row.get("evidence_paths_json") or "[]"),
        })
    return reviews


def validate_review(review: dict, *, check_evidence_files: bool = True) -> None:
    if review.get("label") not in LABELS:
        raise ValueError("Invalid intent label")
    if not review.get("reviewer") or review.get("reviewer_kind") not in {"human", "independent_agent"}:
        raise ValueError("An identified independent reviewer is required")
    if not review.get("rationale", "").strip() or not review.get("evidence_paths"):
        raise ValueError("A substantive rationale and evidence references are required")
    checklist = review.get("checklist", {})
    if set(checklist) != set(CHECKS) or not set(checklist.values()).issubset(CHECK_LABELS):
        raise ValueError("Every intent dimension must have a valid checklist label")
    if review["label"] == "preserved":
        if not set(checklist.values()).issubset({"pass", "not_applicable"}):
            raise ValueError("Preserved intent cannot contain failed or uncertain dimensions")
        if checklist["core_operation"] != "pass" or checklist["no_bypass"] != "pass":
            raise ValueError("Core operation and no-bypass evidence are mandatory")
    if review["label"] == "changed" and "fail" not in checklist.values():
        raise ValueError("Changed intent requires at least one specific failed dimension")
    if check_evidence_files:
        for path in review["evidence_paths"]:
            if not Path(path).is_file():
                raise ValueError(f"Review evidence does not exist: {path}")


def finalize_audits(
    records: list[dict], reviews: list[dict], *, adjudications: list[dict] | None = None,
    minimum_reviewers: int = 2, check_evidence_files: bool = True,
) -> list[dict]:
    """Finalize agreement or explicit third-party adjudication; uncertainty never counts.

    A single reviewer is supported for exploratory runs only when explicitly set
    to 1 and disclosed in the run configuration. The default final protocol needs 2.
    """
    if minimum_reviewers < 1:
        raise ValueError("minimum_reviewers must be positive")
    known = {record["review_id"] for record in records}
    if len(known) != len(records):
        raise ValueError("Duplicate audit records")
    grouped: dict[str, dict[str, dict]] = {}
    adjudicated = {}
    for review in reviews:
        validate_review(review, check_evidence_files=check_evidence_files)
        if review["review_id"] not in known:
            raise ValueError("Review does not correspond to this run")
        by_reviewer = grouped.setdefault(review["review_id"], {})
        if review["reviewer"] in by_reviewer:
            raise ValueError("Duplicate review by the same reviewer")
        by_reviewer[review["reviewer"]] = review
    for review in adjudications or []:
        validate_review(review, check_evidence_files=check_evidence_files)
        if review["review_id"] not in known or review["review_id"] in adjudicated:
            raise ValueError("Unknown or duplicate adjudication")
        if review["reviewer"] in grouped.get(review["review_id"], {}):
            raise ValueError("Adjudicator must be distinct from initial reviewers")
        adjudicated[review["review_id"]] = review
    result = []
    for original in records:
        record = dict(original)
        relevant = list(grouped.get(record["review_id"], {}).values())
        if not record["audit_required"]:
            record.update(label="uncertain", review_status="not_required", counts_as_preserved=False)
        elif len(relevant) < minimum_reviewers:
            record.update(label="uncertain", review_status="pending", counts_as_preserved=False)
        else:
            labels = {review["label"] for review in relevant}
            if len(labels) == 1:
                chosen = relevant[0]
                record.update(label=chosen["label"], review_status="agreed")
            elif record["review_id"] in adjudicated:
                chosen = adjudicated[record["review_id"]]
                record.update(label=chosen["label"], review_status="adjudicated")
                relevant.append(chosen)
            else:
                chosen = None
                record.update(label="uncertain", review_status="disagreement")
            if chosen is not None:
                record.update(checklist=chosen["checklist"], rationale=chosen["rationale"],
                              evidence_paths=sorted({path for review in relevant for path in review["evidence_paths"]}))
            record["counts_as_preserved"] = bool(record["executable"] and record["label"] == "preserved")
        record["reviewers"] = relevant
        result.append(record)
    return result


def summarize_metrics(records: list[dict], audits: list[dict], *, expected_case_ids: list[str] | None = None) -> dict:
    """Count one (case, method) once, with an identical frozen denominator per method."""
    grouped: dict[str, dict[str, dict]] = {}
    for record in records:
        method, case_id = record["method"], record["case_id"]
        if case_id in grouped.setdefault(method, {}):
            raise ValueError("A migration attempt was counted more than once")
        grouped[method][case_id] = record
    case_sets = [set(group) for group in grouped.values()]
    expected = set(expected_case_ids) if expected_case_ids is not None else (case_sets[0] if case_sets else set())
    if any(actual != expected for actual in case_sets):
        raise ValueError("Methods do not share the frozen denominator; save explicit failure records for skipped attempts")
    audited = {(audit["method"], audit["case_id"]): audit for audit in audits}
    if len(audited) != len(audits):
        raise ValueError("Duplicate finalized audit")
    result = {}
    for method, cases in grouped.items():
        n = len(expected)
        executable = [case_id for case_id, record in cases.items() if record.get("executable")]
        preserved = [case_id for case_id in executable if audited.get((method, case_id), {}).get("counts_as_preserved")]
        pending = [case_id for case_id in executable if audited.get((method, case_id), {}).get("review_status", "pending") in {"pending", "disagreement"}]
        labels = {label: sum(audited.get((method, case_id), {}).get("label", "uncertain") == label for case_id in executable)
                  for label in LABELS}
        result[method] = {"N": n, "S": len(executable), "migration_success_rate": len(executable) / n if n else None,
                          "P": len(preserved), "intent_preserving_executable_rate": len(preserved) / n if n else None,
                          "intent_labels_among_executable": labels, "intent_reviews_pending": len(pending),
                          "intent_review_complete": not pending, "preserved_case_ids": preserved}
    return result
