"""Read-only preparation accounting and optional actual-pilot reporting.

No API calls, credentials, CRAFT counterpart tables or provider prices are read.
Unknown usage is unknown, not zero-cost. Preparation is never migration success.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from common import ROOT, read_json, sha256, utc_now, write_json


def preparation_accounting(alignment_dir):
    alignment_dir = Path(alignment_dir)
    ledger = []
    for path in sorted((alignment_dir / "requests").rglob("*.json")):
        row = read_json(path)
        if "request" in row and "status" in row:
            ledger.append((path, row))
    status_counts = collections.Counter(row["status"] for _, row in ledger)
    completed = [row for _, row in ledger if row["status"] == "completed"]
    connection_errors = [row for _, row in ledger if row["status"] == "request_error" and row.get("error_type") == "APIConnectionError"]
    metered = [row["usage"] for _, row in ledger if isinstance(row.get("usage"), dict)]
    runs = {}
    for path, row in ledger:
        item = runs.setdefault(path.parent.name, {"http_attempts": 0, "completed_responses": 0, "connection_errors": 0, "usage_missing": 0, "known_total_tokens": 0})
        item["http_attempts"] += 1
        item["completed_responses"] += row["status"] == "completed"
        item["connection_errors"] += row.get("error_type") == "APIConnectionError"
        item["usage_missing"] += not isinstance(row.get("usage"), dict)
        item["known_total_tokens"] += (row.get("usage") or {}).get("total_tokens", 0)
    return {"purpose": "API alignment preparation only", "http_attempts": len(ledger), "status_counts": dict(status_counts),
            "completed_provider_responses": len(completed), "connection_errors": len(connection_errors),
            "known_prompt_tokens": sum(u.get("prompt_tokens", 0) for u in metered),
            "known_completion_tokens": sum(u.get("completion_tokens", 0) for u in metered),
            "known_total_tokens": sum(u.get("total_tokens", 0) for u in metered),
            "usage_present_attempts": len(metered), "usage_missing_attempts": len(ledger) - len(metered),
            "response_models": sorted({r.get("response_model") for r in completed if r.get("response_model")}),
            "conservative_accounted_tokens": sum(r.get("reserved_accounted_tokens", 0) for _, r in ledger),
            "billing_amount": None, "billing_note": "No provider invoice/pricing supplied. Missing usage and failed requests are not assumed free. Conservative accounting is a run guard, not billed tokens.",
            "initial_connection_note": "The initial execution reported Windows Win10013 network denial. The sanitized ledger itself records APIConnectionError with no HTTP status or usage; it does not retain the low-level message.",
            "runs": runs, "ledger_files": [{"path": str(p.relative_to(alignment_dir)).replace("\\", "/"), "sha256": sha256(p)} for p, _ in ledger]}


def matching_counts(alignment_dir):
    alignment_dir = Path(alignment_dir)
    manifest = read_json(alignment_dir / "matching_manifest.json")
    records = read_json(alignment_dir / "mapping_records.json")["records"]
    support_counts = collections.Counter((r.get("decision") or {}).get("status", r["status"]) for r in records)
    manual = [r for r in records if r.get("manual_correction")]
    return {"stage": "current_api_matching_preparation", "is_migration_benchmark_result": False,
            "matching_manifest_sha256": sha256(alignment_dir / "matching_manifest.json"),
            **{k: manifest.get(k) for k in ["mode", "structural_completion", "requested_source_count", "decision_count", "mapped_source_count", "pending_source_count", "error_source_count"]},
            "support_status_counts": dict(support_counts), "manual_correction_records": len(manual)}


def actual_pilot(summary_path):
    if summary_path is None:
        return {"status": "not_supplied", "metrics": None, "note": "No migration S, success rate or intent-preserving P is inferred from alignment preparation."}
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    directory = summary_path.parent
    if not (directory / "campaign.json").exists():
        raise ValueError("Actual pilot requires its frozen campaign metadata")
    if (directory / "blocked.json").exists():
        return {"status": "blocked_infrastructure_or_method_run", "metrics": None, "summary_sha256": sha256(summary_path), "note": "A blocked/incomplete run is not a comparative method result."}
    campaign = read_json(directory / "campaign.json")
    if campaign.get("phase") != "pilot":
        raise ValueError("This optional result section accepts actual pilot campaigns only")
    methods = summary.get("metrics", {})
    if not methods:
        raise ValueError("No actual pilot metrics supplied")
    n = len(campaign["case_ids"])
    if n == 0:
        raise ValueError("Actual pilot must contain a nonempty frozen cohort")
    metrics = {}
    all_reviewed = all(v.get("intent_review_complete") for v in methods.values())
    for method, value in methods.items():
        if value.get("N") != n or not 0 <= value.get("P", -1) <= value.get("S", -1) <= n:
            raise ValueError("Invalid or unequal pilot denominator/counts")
        actual_successes = 0
        for case_id in campaign["case_ids"]:
            path = directory / "tasks" / case_id / method / "record.json"
            if not path.exists():
                raise ValueError("Missing paired terminal pilot record")
            actual_successes += bool(read_json(path).get("executable"))
        if actual_successes != value["S"]:
            raise ValueError("Pilot success count disagrees with actual terminal records")
        metrics[method] = {"N": n, "S": value["S"], "migration_success_rate_percent": 100 * value["S"] / n if n else None,
                           "P": value["P"] if all_reviewed else None, "intent_review_complete": bool(value.get("intent_review_complete"))}
    return {"status": "actual_pilot_complete" if all_reviewed else "actual_execution_complete_intent_review_pending", "metrics": metrics,
            "summary_sha256": sha256(summary_path), "campaign_sha256": sha256(directory / "campaign.json"),
            "note": "P is omitted until all executable intents have completed independent review."}


def markdown(report):
    costs, current = report["preparation_costs"], report["current_matching"]
    auto = (report.get("automatic_stage_snapshot") or {}).get("counts", {})
    lines = ["# CRAFT 与 CrossProbe V4 实验准备记录", "",
             "V4 使用 Qwen Plus 加独立人工文档审查替换作者未公开且本地未能恢复的 BERT 对齐器。它保留 CrossProbe 的必要 API 筛选、用法差异提示和每个测试的一次迁移生成，属于实用近似变体。", "",
             "## 对齐准备调用与用量", "",
             f"已记录 {costs['http_attempts']} 次 HTTP 尝试，其中 {costs['completed_provider_responses']} 次收到完整模型响应，{costs['connection_errors']} 次为 APIConnectionError。初始 Windows 网络拒绝由运行上下文定位为 Win10013；清理后的请求账本仅保留异常类型，没有 HTTP 状态码。", "",
             f"有用量记录的 {costs['usage_present_attempts']} 次尝试共 {costs['known_total_tokens']:,} tokens（输入 {costs['known_prompt_tokens']:,}，输出 {costs['known_completion_tokens']:,}）。另有 {costs['usage_missing_attempts']} 次缺少 usage。不能把失败或缺失用量请求假定为免费；当前没有供应商账单，因此不填写货币费用。", "",
             "这些调用只生成 API 对应知识，不是迁移测试结果；对齐成本与后续两方法的迁移生成、修复及变异成本分开记录。", "",
             "## 对齐知识状态", "",
             "| 阶段 | 源 API 总数 | 完成决策 | 可映射 | 待处理 | 处理错误 |", "|---|---:|---:|---:|---:|---:|",
             f"| 自动构建快照 | {auto.get('requested_source_count', '—')} | {auto.get('decision_count', '—')} | {auto.get('mapped_source_count', '—')} | {auto.get('pending_source_count', '—')} | {auto.get('error_source_count', '—')} |",
             f"| 当前审查/修订后状态 | {current.get('requested_source_count')} | {current.get('decision_count')} | {current.get('mapped_source_count')} | {current.get('pending_source_count')} | {current.get('error_source_count')} |", "",
             "可映射数属于准备期覆盖信息，不能作为跨框架迁移成功数量或成功率。unsupported/uncertain 不删除共同种子分母；独立语义审查与实现准入仍需单独通过。", "",
             "## 方法版本与改动边界", "",
             "| 版本 | 对齐准备方式 | 使用状态 |", "|---|---|---|",
             "| 原论文 | 用同名 API 描述训练 BERT，发现异名对应；再执行 screening、distinction 和测试迁移 | 作者权重/完整训练材料未公开，不能声称精确复现 |",
             "| V1–V3 | 冻结 BERT 投影、残差投影、完整 Siamese BERT 训练的独立重建 | 独立语义检查未通过，失败工件保留 |",
             "| V4 | 文档候选检索、Qwen Plus 对齐和人工独立审查；保留显式条件与组合 | 用户授权的实用近似变体，按审查后的知识冻结再运行 |", "",
             "V4 没有借用 CRAFT 的目标对应答案或迁移结果，也没有给 CrossProbe 增加执行反馈修复或 fuzzing。人工改动根据公开文档完成于迁移前，有审查者、旧回复、条件、决策及文件哈希。", "",
             "## 实际小批量迁移结果", ""]
    pilot = report["actual_pilot"]
    if pilot["metrics"] is None:
        lines += ["尚无可发布的完整配对小批量迁移结果。本记录不填写 S、迁移成功率或核心测试意图保留数 P。", ""]
    else:
        lines += ["| 方法 | N | 可运行成功数 S | 迁移成功率 | 已完成审查的意图保留数 P |", "|---|---:|---:|---:|---:|"]
        for name, m in pilot["metrics"].items():
            rate = f"{m['migration_success_rate_percent']:.2f}%" if m["migration_success_rate_percent"] is not None else "—"
            lines.append(f"| {name} | {m['N']} | {m['S']} | {rate} | {m['P'] if m['P'] is not None else '审查未完成'} |")
        lines += ["", pilot["note"], ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--alignment-dir", type=Path, default=ROOT / "inputs/crossprobe_alignment_v4")
    p.add_argument("--snapshot", type=Path, default=ROOT / "results/alignment_v4/automatic_stage_snapshot.json")
    p.add_argument("--pilot-summary", type=Path)
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/alignment_v4/report")
    args = p.parse_args()
    report = {"schema": 4, "created_utc": utc_now(), "preparation_costs": preparation_accounting(args.alignment_dir),
              "automatic_stage_snapshot": read_json(args.snapshot) if args.snapshot.exists() else None,
              "current_matching": matching_counts(args.alignment_dir), "actual_pilot": actual_pilot(args.pilot_summary)}
    write_json(args.output_dir / "v4_report.json", report)
    (args.output_dir / "V4_MATCHING_REPORT.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"http_attempts": report["preparation_costs"]["http_attempts"], "known_tokens": report["preparation_costs"]["known_total_tokens"], "pilot_status": report["actual_pilot"]["status"]}))


if __name__ == "__main__":
    main()
