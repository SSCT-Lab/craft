#!/usr/bin/env python3
"""Conservative, offline triage of the saved pt_pd/pt_tf fuzzing alerts.

Uses full result records, not the truncated bug_candidates_report descriptions.
Does not execute frameworks, call an LLM, or classify retained records as bugs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
VERSION = "conservative-log-rules-v1"
TARGETS = {"pt_pd_test": "paddle", "pt_tf_test": "tensorflow"}
RULES = {
    "comparator_exception": "双方执行成功，但比较器自身抛出异常，不能形成有效差分证据",
    "equal_scalar_nan": "双方标量均为 NaN，被比较器误判不一致",
    "tensor_export_failure": "PyTorch 结果转 NumPy 失败，属于测试框架的输出转换问题",
    "dropped_constructor_argument": "用例已有构造参数，但调用层未传入，导致缺少必需参数",
    "dropped_matrix_argument": "Paddle 调用层未传入用例中的 mat2 张量",
    "dot_parameter_alias": "torch.dot 的第二张量以 other 传入，日志明确报告缺少 tensor 参数",
    "string_scalar_argument": "用例将数值或 dtype 参数保留为字符串，日志明确报告参数类型错误",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value: Any) -> str:
    # Historical logs can contain Python JSON's NaN/Infinity extensions.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def strict_json(value: Any) -> str:
    """Write interoperable JSON, explicitly encoding nonfinite log values as strings."""
    normalized = json.loads(canonical(value), parse_constant=lambda token: token)
    return json.dumps(normalized, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def require_object(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected object: {context}")
    return value


def identity(item: dict[str, Any]) -> str:
    keys = ("operator", "file", "round", "mutation_strategy", "torch_error",
            "paddle_error", "tensorflow_error", "comparison_error")
    return canonical({key: item.get(key) for key in keys})


def collect(suite: Path, target: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Rebuild the exact saved report corpus and reject any source/report mismatch."""
    report_path = suite / "fuzzing/bug_candidates_report.json"
    report_bytes = report_path.read_bytes()
    report = json.loads(report_bytes)
    latest: dict[str, Path] = {}
    for path in sorted((suite / "fuzzing/result").glob("*_fuzzing_result_*.json")):
        match = re.fullmatch(r"(.+)_fuzzing_result_(\d{8}_\d{6})\.json", path.name)
        if match:
            latest[match[1]] = path
    if not latest:
        raise ValueError(f"No fuzzing result files: {suite}")
    records: list[dict[str, Any]] = []
    observed: Counter[str] = Counter()
    source_hashes = {str(report_path.relative_to(suite)): digest(report_bytes)}
    for operator, path in sorted(latest.items()):
        content = path.read_bytes()
        sha = digest(content)
        source_hashes[str(path.relative_to(suite))] = sha
        raw = require_object(json.loads(content), str(path))
        if not isinstance(raw.get("results"), list):
            raise ValueError(f"Missing results list: {path}")
        for case_index, row in enumerate(raw["results"]):
            row = require_object(row, f"{path}:results[{case_index}]")
            if not isinstance(row.get("fuzzing_results"), list):
                raise ValueError(f"Missing fuzzing_results list: {path}:{case_index}")
            for fuzz_index, sample in enumerate(row["fuzzing_results"]):
                sample = require_object(sample, f"{path}:{case_index}:{fuzz_index}")
                flag = sample.get("is_bug_candidate", False)
                if not isinstance(flag, bool):
                    raise ValueError(f"Non-boolean is_bug_candidate: {path}")
                if not flag:
                    continue
                execution = require_object(sample.get("execution_result"), str(path))
                for field in ("torch_test_case", f"{target}_test_case"):
                    require_object(sample.get(field), f"{path}:{field}")
                for field in ("torch_success", f"{target}_success"):
                    if not isinstance(execution.get(field), bool):
                        raise ValueError(f"Missing boolean {field}: {path}")
                brief: dict[str, Any] = {
                    "operator": operator, "file": path.name, "round": sample.get("round"),
                    "mutation_strategy": sample.get("mutation_strategy", "")[:50],
                }
                for key in ("torch_error", f"{target}_error", "comparison_error"):
                    value = execution.get(key)
                    brief[key] = str(value)[:100] if value else None
                observed[identity(brief)] += 1
                relative = str(path.relative_to(suite))
                locator = f"{suite.name}/{relative}#/results/{case_index}/fuzzing_results/{fuzz_index}"
                records.append({
                    "candidate_id": digest(locator.encode())[:24],
                    "direction": suite.name, "operator": operator,
                    "source_file": relative, "source_sha256": sha,
                    "case_index": case_index, "fuzzing_index": fuzz_index,
                    "round": sample.get("round"),
                    "source_case_info": row.get("original_case_info"),
                    "sample": sample,
                })
    expected = Counter(identity(item) for group in report["details"].values() for item in group)
    summary = report["summary"]
    if (observed != expected or len(records) != summary["total_bug_candidates"]
            or len(latest) != summary["total_operators"]):
        raise ValueError("Full sources do not match saved report; refusing to mix experiment batches")
    return records, source_hashes


def classify(sample: dict[str, Any], target: str) -> tuple[str, str, list[dict[str, str]]]:
    """Only reject specific, corroborated harness problems. Uncertain cases survive."""
    ex = sample["execution_result"]
    errors = "\n".join(str(ex.get(k) or "") for k in
                       ("torch_error", f"{target}_error", "comparison_error"))
    # A fatal runtime symptom takes precedence even if another problem is present.
    if re.search(r"segmentation fault|segfault|core dump|deadlock|hang\b|timeout|"
                 r"AbortedError|fatal error|access violation|illegal memory access", errors, re.I):
        return "candidate", "critical_runtime_symptom", []
    findings: list[dict[str, str]] = []

    def hit(rule: str, evidence: str) -> None:
        findings.append({"rule": rule, "reason": RULES[rule], "evidence": evidence})

    both_success = ex["torch_success"] and ex[f"{target}_success"]
    comparison = str(ex.get("comparison_error") or "")
    if both_success and "比较过程出错:" in comparison:
        hit("comparator_exception", comparison)
    if both_success and re.fullmatch(r"结果不一致:\s*torch=nan,\s*(?:tf|paddle)=nan", comparison):
        hit("equal_scalar_nan", comparison)
    torch_error = str(ex.get("torch_error") or "")
    if not ex["torch_success"] and "Can't call numpy() on Tensor that has conjugate bit set" in torch_error:
        hit("tensor_export_failure", torch_error)
    for framework in ("torch", target):
        if ex[f"{framework}_success"]:
            continue
        case = sample[f"{framework}_test_case"]
        error = str(ex.get(f"{framework}_error") or "")
        api = case.get("api", "")
        # Confirm a known constructor parameter was present in the recorded input.
        argument = None
        if api in {"torch.nn.ConstantPad1d", "torch.nn.ConstantPad2d", "torch.nn.ConstantPad3d"}:
            argument = "value"
        elif api in {"tf.keras.layers.Dropout", "tf.keras.layers.AlphaDropout",
                     "tf.keras.layers.SpatialDropout2D"}:
            argument = "rate"
        if (argument and argument in case and case[argument] is not None
                and re.search(r"__init__\(\) missing \d+ required positional argument", error)
                and repr(argument) in error):
            hit("dropped_constructor_argument", f"{api}: input has {argument}={case[argument]!r}; {error}")
        if framework == "paddle" and isinstance(case.get("mat2"), dict):
            missing_mm = api == "paddle.mm" and "missing 1 required positional argument: 'mat2'" in error
            missing_bmm = (api == "paddle.bmm" and "argument 'y'" in error
                           and "must be Tensor, but got None" in error)
            if missing_mm or missing_bmm:
                hit("dropped_matrix_argument", f"{api}: input has mat2 tensor specification; {error}")
        if (api == "torch.dot" and isinstance(case.get("other"), dict)
                and "tensor" not in case and re.search(r"dot\(\) missing .*['\"]tensor['\"]", error)):
            hit("dot_parameter_alias", error)
        # Do not discard generic TypeError/overload errors: some are real API bugs.
        for parameter, required in (("dtype", "torch.dtype"), ("fill_value", "Number")):
            if (framework == "torch" and isinstance(case.get(parameter), str)
                    and f"argument '{parameter}' must be {required}, not str" in error):
                hit("string_scalar_argument", f"{parameter}={case[parameter]!r}; {error}")
    if findings:
        return "excluded", findings[0]["rule"], findings
    return "candidate", "requires_manual_validation", []


def write_result(suite: Path, output: Path) -> dict[str, Any]:
    target = TARGETS[suite.name]
    records, hashes = collect(suite, target)
    source_commit = subprocess.check_output(
        ["git", "-C", str(suite.parent), "rev-parse", "HEAD"], text=True).strip()
    for path in sorted((suite / "fuzzing").glob("llm_fuzzing_diff_test*.py")):
        hashes[str(path.relative_to(suite))] = digest(path.read_bytes())
    counts: Counter[str] = Counter()
    for record in records:
        decision, reason_code, findings = classify(record["sample"], target)
        record.update(decision=decision, reason_code=reason_code, findings=findings,
                      requires_manual_review=decision == "candidate")
        if decision == "excluded":
            counts[reason_code] += 1
    retained = [record for record in records if record["decision"] == "candidate"]
    excluded = [record for record in records if record["decision"] == "excluded"]
    assert len(retained) + len(excluded) == len(records)
    assert len({r["candidate_id"] for r in records}) == len(records)
    summary = {
        "input_candidates": len(records), "automatically_excluded": len(excluded),
        "retained_candidates": len(retained), "primary_exclusion_reasons": dict(sorted(counts.items())),
        "retained_source_operator_count": len({r["operator"] for r in retained}),
        "deduplication_performed": False, "human_review_performed": False,
        "framework_reexecution_performed": False,
    }
    payload = {
        "schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": VERSION, "direction": suite.name, "source_commit": source_commit,
        "filter_script_sha256": digest(Path(__file__).read_bytes()),
        "source_file_sha256": hashes, "rules": RULES, "summary": summary,
        "limitations": [
            "This is a new retrospective rule-based run, not the historical Qwen/manual audit.",
            "Retained candidates include uncertain cases; they are not confirmed bugs.",
            "Missing kernels, dtype support, numerical/shape/NaN/Inf divergence and generic binding errors are not excluded without specific harness evidence.",
            "No issue-level deduplication or linkage to the paper's 30 reports is asserted.",
            "Raw inputs are preserved in source files; NaN/Infinity JSON number extensions are encoded as strings in exports.",
        ],
        "results": records,
    }
    # Source and implementation manifests make changes in corpus/rules reviewable.
    output.mkdir(parents=True, exist_ok=True)
    (output / "triage_results.json").write_text(strict_json(payload), encoding="utf-8")
    (output / "candidates.json").write_text(strict_json({
        "method": VERSION, "direction": suite.name, "candidate_count": len(retained),
        "requires_manual_review": True, "candidates": retained}), encoding="utf-8")
    with (output / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["candidate_id", "direction", "operator", "source_file", "case_index",
                  "fuzzing_index", "round", "decision", "reason_code", "reason", "evidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key, "") for key in fields}
            row["reason"] = "; ".join(f["reason"] for f in record["findings"]) or "保留，需人工验证"
            row["evidence"] = "\n".join(f["evidence"] for f in record["findings"])
            writer.writerow(row)
    report = [f"# {suite.name} 自动筛选结果", "", f"方法：`{VERSION}`。新执行的离线规则筛选，不是历史人工审核或 Qwen 筛选结果。", "",
              "| 输入候选 | 自动排除 | 保留待审候选 |", "|---:|---:|---:|",
              f"| {len(records)} | {len(excluded)} | {len(retained)} |", "",
              "保留记录未去重；不能称为已确认 issue，也不能与论文最终报告数相减估算人工排除。",
              "原始报告与完整日志按条目核对一致；输入文件 SHA-256、定位索引及全部决定见 triage_results.json。", "",
              "| 主要排除原因（按第一条命中规则互斥计数） | 数量 |", "|---|---:|"]
    report.extend(f"| {RULES[key]} | {count} |" for key, count in sorted(counts.items()))
    report.extend(["", "输出：candidates.json 为待人工复核清单；decisions.csv 为逐条决定和原因；triage_results.json 包含完整记录和来源清单。", ""])
    (output / "README.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=sorted(TARGETS), action="append", help="Default: both suites")
    parser.add_argument("--output-root", type=Path, help="Write each suite below this directory")
    args = parser.parse_args()
    for name in args.suite or sorted(TARGETS):
        suite = ROOT / name
        output = args.output_root / name if args.output_root else suite / "fuzzing/triage"
        summary = write_result(suite, output)
        print(f"{name}: {summary['input_candidates']} input -> "
              f"{summary['automatically_excluded']} excluded + {summary['retained_candidates']} candidates")


if __name__ == "__main__":
    main()
