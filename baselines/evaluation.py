"""Separate historical CRAFT iterations, native test units, and confirmed evidence."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

from .runtime import ROOT, doctor, read_json, registry, resolve, sha256, write_json

LLM_FIELDS = {
    "llm_requests": "requests",
    "llm_known_prompt_tokens": "known_prompt_tokens",
    "llm_known_completion_tokens": "known_completion_tokens",
    "llm_accounting_unknown": "accounting_unknown",
    "llm_cost_usd_estimated": "cost_usd_estimated",
    "llm_stop_reason": "stop_reason",
}


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def historical_results(root: Path = ROOT) -> list[dict[str, Any]]:
    results = []
    for directory in sorted(root.glob("*_test/analysis")):
        files = sorted(directory.glob("analysis_report_*.csv"))
        if not files:
            continue
        path = files[-1]
        operators = csv_rows(path)
        required = ("total_iterations", "consistent_count", "inconsistent_count")
        sums = {key: 0 for key in required}
        for row in operators:
            for key in required:
                count = int(row[key])
                if count < 0:
                    raise ValueError(f"Negative {key}: {path}")
                sums[key] += count
            if int(row["consistent_count"]) + int(row["inconsistent_count"]) > int(row["total_iterations"]):
                raise ValueError(f"Inconsistent iteration counts: {path}")
        results.append({"tool": "craft", "scope": directory.parent.name, "status": "historical_unmatched_budget",
            "unit": "repair_or_mutation_iteration", "operators": len(operators),
            "executions": sums["total_iterations"], "compared_iterations": sums["consistent_count"] + sums["inconsistent_count"],
            "inconsistent_iterations": sums["inconsistent_count"], "confirmed_bugs": None, "branch_coverage": None,
            "source": str(path.relative_to(root)), "source_sha256": sha256(path), "comparable": False})
    return results


def candidate_scope(config: dict[str, Any], output: Path, root: Path = ROOT) -> dict[str, Any]:
    dllens = resolve(config["tools"]["dllens"]["root"])
    mirror = resolve(config["tools"]["mirrorfuzz"]["root"]) / "MirrorFuzz/src"
    paths = [dllens / "data/torch_filtered_apis.txt", dllens / "data/tf_filtered_apis.txt"]
    dllens_names = {line.split("(", 1)[0].strip() for p in paths for line in p.read_text().splitlines() if line.strip()}
    for fw in ("pytorch", "tensorflow"):
        paths.append(mirror / f"CrawlerAPIs/{fw}/{fw}_api_list_html.csv")
    mirror_names: set[str] = set()
    for p in paths[2:]:
        with p.open(encoding="utf-8-sig", newline="") as stream:
            mirror_names.update(row[0] for row in csv.reader(stream) if row)
    rows = []
    sources: dict[str, str] = {str(p): sha256(p) for p in paths}
    for direction in ("pt_tf_test", "tf_pt_test"):
        p = sorted((root / direction / "analysis").glob("analysis_report_*.csv"))[-1]
        sources[str(p.relative_to(root))] = sha256(p)
        for row in csv_rows(p):
            src = row.get("torch_api") or row["tf_api"]
            dst = row.get("tensorflow_api") or row["pytorch_api"]
            rows.append({"direction": direction, "source_api": src, "target_api": dst,
                "dllens_source_listed": src in dllens_names, "dllens_target_listed": dst in dllens_names,
                "mirrorfuzz_source_listed": src in mirror_names, "mirrorfuzz_target_listed": dst in mirror_names,
                "both_api_names_listed": all(api in names for api in (src, dst) for names in (dllens_names, mirror_names)),
                "semantic_audit": "pending", "gandalf_model_mapping": "pending"})
    output.mkdir(parents=True, exist_ok=True)
    with (output / "api_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    gandalf = resolve(config["tools"]["gandalf"]["root"])
    methods = gandalf / "src/configuration/ops/methods_table.py"
    tree = ast.parse(methods.read_text())
    operations = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "methods_table" for t in n.targets))
    write_json(output / "gandalf_operations.json", {"status": "grammar_names_not_validated_framework_api_mappings", "operations": operations})
    sources[str(methods)] = sha256(methods)
    summary = {"status": "candidate_inventory_only", "rows": len(rows),
               "both_api_names_listed": sum(row["both_api_names_listed"] for row in rows),
               "gandalf_operation_names": len(operations), "source_hashes": sources,
               "warning": "Name overlap neither proves semantic equivalence nor successful generation. No alias guessing; audit and freeze a scope manifest before ranking."}
    write_json(output / "scope_inventory.json", summary)
    return summary


def load_events(run_dir: Path, unit: str) -> dict[str, Any]:
    """Read explicitly instrumented outcomes, never infer validity from file counts."""
    path = run_dir / "events.jsonl"
    if not path.exists():
        return {"generated_tests": None, "valid_tests": None, "candidate_alerts": None, "confirmed_bugs": None}
    seen: set[str] = set()
    counts = {"generated_tests": 0, "valid_tests": 0, "candidate_alerts": 0, "confirmed_bugs": None}
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("unit") != unit:
            raise ValueError("Mixed API/model test units in events.jsonl")
        event_id = event.get("test_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            raise ValueError("Each generated test requires a unique nonempty test_id")
        seen.add(event_id)
        for key in ("valid", "candidate"):
            if not isinstance(event.get(key), bool):
                raise ValueError(f"Missing boolean outcome: {key}")
        evidence = (run_dir / event["evidence"]).resolve()
        if not evidence.is_relative_to(run_dir.resolve()) or not evidence.is_file() or sha256(evidence) != event.get("evidence_sha256"):
            raise ValueError(f"Missing or mismatched test evidence: {event_id}")
        counts["generated_tests"] += 1
        counts["valid_tests"] += int(event["valid"])
        counts["candidate_alerts"] += int(event["candidate"])
    # Empty logs do not prove an instrumented zero-test run.
    if not seen:
        return {k: None for k in counts}
    confirmations = run_dir / "confirmed_bugs.json"
    if confirmations.exists():
        bugs = read_json(confirmations)
        bug_ids: set[str] = set()
        for bug in bugs:
            if bug.get("status") not in ("confirmed", "fixed") or not str(bug.get("issue_url", "")).startswith("https://"):
                raise ValueError("Confirmed bugs require a maintainer evidence URL and confirmed/fixed status")
            if not bug.get("test_ids") or not set(bug["test_ids"]).issubset(seen) or not bug.get("bug_id"):
                raise ValueError("Confirmed bugs must reference tests from this run")
            bug_ids.add(bug["bug_id"])
        counts["confirmed_bugs"] = len(bug_ids)
    return counts


def comparison_report(config: dict[str, Any], runs: Path, output: Path, root: Path = ROOT) -> dict[str, Any]:
    from .implementation import identity, report_identity
    audits = doctor(config)
    history = historical_results(root)
    baseline_rows = []
    for name, spec in registry().items():
        found = []
        if runs.exists():
            for p in sorted(runs.rglob("run.json")):
                record = read_json(p)
                if record.get("tool") == name:
                    if record.get("unit") != spec["unit"]:
                        raise ValueError(f"Run unit mismatch: {p}")
                    metrics = load_events(p.parent, spec["unit"]) if record["status"] == "executed_unvalidated" else {k: None for k in ("generated_tests", "valid_tests", "candidate_alerts", "confirmed_bugs")}
                    usage = record.get("llm_usage") or {}
                    found.append({"tool": name, "scope": record["config"]["experiment"], "seed": record.get("seed"), "status": record["status"],
                        "unit": spec["unit"], **metrics, "branch_coverage": None, "comparable": False, "source": str(p),
                        **{column: usage.get(key) for column, key in LLM_FIELDS.items()},
                        "source_sha256": sha256(p), **report_identity(record)})
        baseline_rows.extend(found or [{"tool": name, "scope": config["experiment"], "seed": None,
            "status": audits["tools"][name]["status"], "unit": spec["unit"], "generated_tests": None,
            "valid_tests": None, "candidate_alerts": None, "confirmed_bugs": None, "branch_coverage": None, "comparable": False,
            **dict.fromkeys(LLM_FIELDS), **report_identity({"implementation": identity(name, config)})}])
    result = {"schema_version": 1, "historical_craft": history, "baseline_runs": baseline_rows, "artifact_audit": audits,
              "ranking_available": False, "reason": "No verified common-budget, common-scope, instrumented campaign has been completed."}
    evidence_files = {"mirrorfuzz": "mirror_real_cache.json", "dllens": "dllens_sample_replay.json",
                      "gandalf": "gandalf_example_replay.json"}
    evidence = []
    for tool, filename in evidence_files.items():
        path = root / "baselines/reports/reimplementation" / filename
        if path.is_file():
            evidence.append({"tool": tool, "file": str(path.relative_to(root)), "sha256": sha256(path)})
    result["component_checks"] = evidence
    migration = root / "baselines/reports/fixed700/comparison.json"
    if migration.is_file():
        result["fixed_source_migration"] = {"file": str(migration.relative_to(root)),
                                             "sha256": sha256(migration),
                                             "results": read_json(migration),
                                             "separate_from_full_fuzzing_campaign": True}
    write_json(output / "comparison.json", result)
    fields = ["tool", "scope", "status", "unit", "seed", "operators", "executions", "compared_iterations", "inconsistent_iterations",
              "generated_tests", "valid_tests", "candidate_alerts", "confirmed_bugs", "branch_coverage", *LLM_FIELDS,
              "implementation_profile", "implementation_origin", "implementation_digest", "comparable", "source", "source_sha256"]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history + baseline_rows)
    lines = ["# CRAFT 与新增 baseline 评估接入", "", "当前没有完成同版本、同范围、同预算的正式实验，不能据此排名。`—` 表示未测量，不表示零。", "",
             "## 新增 baseline", "", "| 工具 | 实现配置 | 状态 | 单位 | 生成测试 | 有效测试 | 候选告警 | 确认 bug |", "|---|---|---|---|---:|---:|---:|---:|"]
    if migration.is_file():
        import os
        link = Path(os.path.relpath(migration.with_suffix('.md'), output)).as_posix()
        lines[2:2] = [f"2026-12-03 固定源输入迁移实验另见 [700 例 PT→TF 对照表]({link})。以下状态指完整 fuzzing 接入，不能用来否定已完成的固定源迁移实测。", ""]
    for row in baseline_rows:
        values = [row[k] if row[k] is not None else "—" for k in ("tool", "implementation_profile", "status", "unit", "generated_tests", "valid_tests", "candidate_alerts", "confirmed_bugs")]
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "## 已有 CRAFT 历史数据", "", "以下是每方向最新的已保存分析报告，日期不同，包含修复/变异迭代；不是新实验，也不是独立有效测试或确认 bug 数。", "",
              "| 方向 | 算子 | 执行迭代 | 得到比较结果的迭代 | 不一致迭代 |", "|---|---:|---:|---:|---:|"]
    for row in history:
        lines.append("| " + " | ".join(str(row[k]) for k in ("scope", "operators", "executions", "compared_iterations", "inconsistent_iterations")) + " |")
    if evidence:
        import os
        lines += ["", "## 本机组件验证", "",
                  "下列记录验证缓存接口、发布样例和示例模型。正式比较仍使用上表中的同预算运行指标。", ""]
        for item in evidence:
            link = Path(os.path.relpath(root / item["file"], output)).as_posix()
            lines.append(f"- [{item['tool']} 验证记录]({link})")
    lines += ["", "## 运行前缺口", ""]
    for name, audit in audits["tools"].items():
        lines.append(f"- {name}: " + ("; ".join(issue.get("symbol", issue.get("path", issue["kind"])) for issue in audit["issues"]) or "源码检查通过，仍需环境与数据验证"))
    lines += ["", "JSON/CSV 已包含 LLM 请求数、已知 token、用量是否完整、估算费用及停止原因；缺少测量时保持空值，历史结果不能补算为零成本。", "",
              "还需固定框架/LLM版本、共同算子语义审计、数据快照与历史 bug 截止日期；补充统一覆盖率、原生结果事件导出、候选去重和维护者确认记录。完整要求见 baselines/README.md。", ""]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return result
