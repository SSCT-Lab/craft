"""Verify durable reverse results against evidence and render the comparison report."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import (
    digest, json_digest, load, worker_lock,
)

from ...tensorflow2pytorch.code.intent_review import existing_decision
from ...tensorflow2pytorch.tools.verify_frozen_input_migration import read_case_csv, require
from ..code.run_experiment import BASE, DEFAULT_RUN, Campaign, runner


def verify(campaign):
    root = campaign.root
    review = root / "intent_review"
    summary = load(root / "summary.json")
    rows, paired = (read_case_csv(root / name) for name in ("case_results.csv", "paired_case_results.csv"))
    cases = campaign.cases
    ids = [case["case_id"] for case in cases]
    require(ids == [row["case_id"] for row in rows] == [row["case_id"] for row in paired],
            "Published case IDs must match the ordered frozen cohort")
    require({p.parent.name for p in (root / "gandalf" / "tasks").glob("*/terminal.json")} == set(ids),
            "Each frozen case must have exactly one terminal")
    sizes = []
    for number, group in enumerate(campaign.batches(), 1):
        sizes.append(len(group))
        batch = load(root / "batches" / f"batch_{number:04d}.json")
        require(batch["complete"] and batch["N"] == len(group)
                and [row["case_id"] for row in batch["cases"]] == [c["case_id"] for c in group]
                and batch["S_observed"] == sum(row["S"] for row in batch["cases"]),
                f"Batch {number} differs from the source cohort or its outcomes")
    states, labels, models = Counter(), Counter(), Counter()
    evidence_count = 0
    for case, row, pair in zip(cases, rows, paired):
        cid = case["case_id"]
        terminal = campaign.terminal(case)
        record = terminal["record"]
        evidence_count += len(terminal["receipts"])
        require(record["source_api"] == case["source_api"] == row["source_api"] == pair["source_api"]
                and row["S"] == pair["gandalf_S"] == str(record["S"])
                and row["status"] == record["status"] and row["P"] == pair["gandalf_P"]
                and all(pair[f"craft_{metric}"] == campaign.craft[cid][metric] for metric in ("S", "P")),
                f"Published results differ from paired checkpoints for {cid}")
        states[row["status"]] += 1
        if row["S"] == "0":
            require(row["P"] == "0" and record["P"] == 0, "Failed case must count as S=P=0")
            continue
        audit_packet = load(review / "packets" / f"{cid}.json")
        require(audit_packet["packet_sha256"] == json_digest({
            key: value for key, value in audit_packet.items() if key != "packet_sha256"})
            and audit_packet["terminal_sha256"] == digest(campaign.store.task_dir(cid) / "terminal.json"),
            f"Audit evidence differs from the executed target for {cid}")
        result = existing_decision(review, audit_packet)
        labels[row["intent_label"]] += 1
        if result is None:
            require(row["P"] == "" and row["intent_label"] == "pending", "Pending review was counted")
            continue
        require(row["P"] == str(result["P"]) and row["intent_label"] == result["intent_label"]
                and result["P"] == int(result["intent_label"] == "preserved"),
                f"Published intent decision differs for {cid}")
        decision_status = result["audit"]["review_status"]
        require(decision_status in {"agreed", "adjudicated"}
                and len(result["ledger_hashes"]) == (3 if decision_status == "adjudicated" else 2),
                "Review lacks verified independent decisions")
        for location in result["ledger_hashes"]:
            ledger = load(review / location)
            require(ledger["status"] == "completed_validated" and ledger["response_model"] == "qwen-plus-2025-12-01",
                    "Unexpected review provider response")
            models[ledger["response_model"]] += 1
    gandalf = summary["methods"]["gandalf"]
    require(summary["N"] == len(ids) and summary["gandalf_status_counts"] == states
            and summary["gandalf_intent_labels"] == labels and gandalf["S"] == states["executed"]
            and gandalf["S_over_N"] == gandalf["S"] / len(ids)
            and gandalf["pending_intent_review"] == labels["pending"]
            and gandalf["P"] == (None if labels["pending"] else labels["preserved"])
            and all(summary["methods"]["craft"][metric] == sum(int(row[f"craft_{metric}"]) for row in paired)
                    for metric in ("S", "P")),
            "Summary differs from the paired evidence")
    result = {
        "status": "execution_complete_intent_pending" if labels["pending"] else "complete",
        "unique_case_ids": len(ids), "batch_sizes": sizes, "verified_case_artifacts": evidence_count,
        "paired_craft_source": "published craft_merged",
        "source_audit": load(root / "data" / "source_audit.json"),
        "source_audit_sha256": digest(root / "data" / "source_audit.json"),
        "frozen_source": load(root / "data" / "cohort_reference.json"),
        "all_failed_cases_have_S_and_P_zero": True,
        "verified_review_responses": dict(models),
        "summary_sha256": digest(root / "summary.json"),
        "case_results_sha256": digest(root / "case_results.csv"),
        "paired_case_results_sha256": digest(root / "paired_case_results.csv"),
    }
    runner.write_progress(root / "final_verification.json", result)
    return summary, result


def render(root, summary, verification):
    craft, gandalf = (summary["methods"][name] for name in ("craft", "gandalf"))
    p = str(gandalf["P"]) if gandalf["P"] is not None else f"待审查（还剩 {gandalf['pending_intent_review']} 条）"
    names = {
        "no_native_counterpart": "冻结规则中缺少相应原生组件",
        "native_weight_binding_unavailable": "缺少冻结权重的原生绑定",
        "unsupported_parameters": "参数、运行模式或形状超出原生接口范围",
        "unsupported_input_binding": "冻结输入无法绑定为 TensorFlow 张量",
        "unsupported_fixed_state": "冻结状态与目标变量不兼容",
        "construction_failed": "TensorFlow 目标构造失败",
        "target_execution_failed": "TensorFlow 原生执行失败",
    }
    failures = "\n".join(f"| {names.get(reason, reason)} | {count} |"
                         for reason, count in summary["gandalf_status_counts"].items() if reason != "executed")
    live = verification['source_audit']['mode'] == 'verified_live_export'
    source = ('本地 MongoDB 的 465 条 FreeFuzz `argVS` 文档导出后与冻结快照匹配。'
              if live else '使用经过原始实验验证的 465 条 FreeFuzz `argVS` 文档冻结快照。')
    content = f"""# CRAFT 与 Gandalf 的 PyTorch → TensorFlow 固定输入迁移

| 方法 | N | S | S/N | P |
| --- | ---: | ---: | ---: | ---: |
| CRAFT（既有合并结果） | {summary['N']} | {craft['S']} | {craft['S_over_N']:.2%} | {craft['P']} |
| Gandalf（固定输入组件适配） | {summary['N']} | {gandalf['S']} | {gandalf['S_over_N']:.2%} | {p} |

{source}原始规则得到 988 条候选，其中 700 条通过源端预检并按原顺序划分为 14 批。已有 CRAFT 标签沿用发布数据，包括 `torch.fmod` 已知误判。

Gandalf 执行锁定版本的 `TFInterpreter`。适配输入、参数和布局，兼容时绑定原冻结变量。迁移失败记 `S=P=0`。成功用例使用原六维意图协议，A/B 为同一 Qwen Plus 模型的独立审查上下文，分歧交由独立 C 上下文裁决。

| Gandalf 未迁移终态 | 用例数 |
| --- | ---: |
{failures}

核验覆盖 {verification['frozen_source']['verified_fixture_members']} 份冻结源工件和 {verification['verified_case_artifacts']} 份逐例执行工件。

- [FreeFuzz 来源核验](data/source_audit.json)
- [逐例结果](case_results.csv)
- [与 CRAFT 按原始 ID 配对的结果](paired_case_results.csv)
- [逐批报告](batches/)
- [结果核验](final_verification.json)
"""
    (root / "RESULTS.md").write_text(content, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN)
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"):
        campaign.prepare()
        summary, verification = verify(campaign)
        render(campaign.root, summary, verification)
        print(verification)


if __name__ == "__main__":
    main()
