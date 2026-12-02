"""Verify the Gandalf campaign and render its current results from durable records."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import (
    digest, json_digest, load, worker_lock,
)

from ..code.intent_review import existing_decision
from ..code.run_experiment import Campaign, fixture_audit, write_progress


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_case_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(campaign):
    root = campaign.root
    directory = root / "intent_review"
    summary = load(root / "summary.json")
    rows = read_case_csv(root / "case_results.csv")
    paired = read_case_csv(root / "paired_case_results.csv")
    ids = [case["case_id"] for case in campaign.cases]
    require(ids == [row["case_id"] for row in rows] == [row["case_id"] for row in paired],
            "CSV results must follow the frozen case order")
    require({path.parent.name for path in (root / "gandalf" / "tasks").glob("*/terminal.json")} == set(ids),
            "Terminal checkpoints must cover exactly the frozen cohort")
    executions, intents, artifact_count = Counter(), Counter(), 0
    batches = list(campaign.batches())
    for number, cases in enumerate(batches, 1):
        report = load(root / "batches" / f"batch_{number:04d}.json")
        keys = [case["case_id"] for case in cases]
        require(report["complete"] and report["N"] == len(keys)
                and [row["case_id"] for row in report["cases"]] == keys,
                f"Batch {number} did not finish on its frozen IDs")
        require(report["S_observed"] == sum(row["S"] for row in report["cases"]),
                f"Batch {number} aggregate differs from its records")
    for case, row, pair in zip(campaign.cases, rows, paired):
        cid = case["case_id"]
        terminal = campaign.terminal(case)
        record = terminal["record"]
        artifact_count += len(terminal["receipts"])
        require(row["source_api"] == pair["source_api"] == record["source_api"] == case["source_api"]
                and row["status"] == record["status"] and int(row["S"]) == record["S"],
                f"CSV execution fields differ from the evidence for {cid}")
        require(pair["craft_S"] == campaign.craft[cid]["S"] and pair["craft_P"] == campaign.craft[cid]["P"]
                and pair["gandalf_S"] == row["S"] and pair["gandalf_P"] == row["P"],
                f"Pairing differs from the original method records for {cid}")
        executions[row["status"]] += 1
        if row["S"] == "0":
            require(row["P"] == "0" and record["P"] == 0, f"Failed case {cid} must have S=P=0")
            continue
        packet = load(directory / "packets" / f"{cid}.json")
        packet_hash = packet["packet_sha256"]
        require(json_digest({key: value for key, value in packet.items() if key != "packet_sha256"}) == packet_hash,
                f"Intent packet changed for {cid}")
        require(packet["terminal_sha256"] == digest(campaign.store.task_dir(cid) / "terminal.json"),
                f"Intent packet refers to a different execution for {cid}")
        decision = existing_decision(directory, packet)
        if decision is None:
            require(row["P"] == "" and row["intent_label"] == "pending", f"Pending decision counted for {cid}")
        else:
            require(row["P"] == str(decision["P"]) and row["intent_label"] == decision["intent_label"]
                    and decision["P"] == int(decision["intent_label"] == "preserved"),
                    f"Intent decision differs from the CSV for {cid}")
        intents[row["intent_label"]] += 1
    require(summary["N"] == len(ids) and summary["gandalf_status_counts"] == executions
            and summary["gandalf_intent_labels"] == intents
            and summary["methods"]["gandalf"]["S"] == executions["executed"]
            and summary["methods"]["gandalf"]["pending_intent_review"] == intents["pending"]
            and summary["methods"]["gandalf"]["P"] == (None if intents["pending"] else intents["preserved"])
            and summary["methods"]["craft"]["S"] == sum(int(row["craft_S"]) for row in paired)
            and summary["methods"]["craft"]["P"] == sum(int(row["craft_P"]) for row in paired),
            "Summary differs from the paired checkpoints")
    status = "execution_complete_intent_pending" if intents["pending"] else "complete"
    result = {
        "status": status, "unique_case_ids": len(ids), "batch_sizes": [len(batch) for batch in batches],
        "verified_case_artifacts": artifact_count,
        "input_audit": fixture_audit(campaign.cases),
        "matched_craft_by_case_id_and_api": True,
        "all_failed_cases_have_S_and_P_zero": True,
        "summary_sha256": digest(root / "summary.json"),
        "case_results_sha256": digest(root / "case_results.csv"),
        "paired_case_results_sha256": digest(root / "paired_case_results.csv"),
    }
    write_progress(root / "final_verification.json", result)
    return summary, result


def render(campaign, summary, verification):
    root = campaign.root
    methods = summary["methods"]
    craft, gandalf = methods["craft"], methods["gandalf"]
    p = str(gandalf["P"]) if gandalf["P"] is not None else f"待审查（还剩 {gandalf['pending_intent_review']} 条）"
    reasons = {
        "no_native_counterpart": "无可用的 Gandalf 原生对应算子",
        "native_weight_binding_unavailable": "原生组件缺少该固定卷积核绑定",
        "unsupported_parameters": "源参数或输入类型超出原生组件表示范围",
        "target_execution_failed": "PyTorch 执行失败",
        "construction_failed": "原生目标构造失败",
        "unsupported_fixed_state": "固定状态与原生参数结构或 dtype 不一致",
    }
    failures = "\n".join(
        f"| {reasons.get(reason, reason)} | {count} |"
        for reason, count in summary["gandalf_status_counts"].items() if reason != "executed"
    )
    content = f"""# CRAFT 与 Gandalf 的 TensorFlow → PyTorch 固定输入迁移

| 方法 | N | S | S/N | P |
| --- | ---: | ---: | ---: | ---: |
| CRAFT（既有合并结果） | {summary['N']} | {craft['S']} | {craft['S_over_N']:.2%} | {craft['P']} |
| Gandalf（固定输入组件适配） | {summary['N']} | {gandalf['S']} | {gandalf['S_over_N']:.2%} | {p} |

805 条冻结用例按原始 ID 配对。Gandalf 由版本锁定的原生 `TorchInterpreter` 构造和执行，适配器绑定原张量、参数和布局。未迁移用例全部留在分母，`S=P=0`。成功用例按原有六维意图审查口径计 P，使用同一 Qwen Plus 模型的 A/B 独立上下文，分歧使用独立 C 上下文。表中的 CRAFT 行沿用原审定标签。

| Gandalf 未迁移终态 | 用例数 |
| --- | ---: |
{failures}

已核验 {verification['input_audit']['verified_members']} 个源工件、{verification['verified_case_artifacts']} 个逐例执行工件和 17 个批次。结果使用修正后的启动器。早期启动器试跑的退出记录保留在标记无效的目录。

- [逐例结果](case_results.csv)
- [按原始 ID 配对](paired_case_results.csv)
- [批次计划](batch_plan.json)
- [逐批报告](batches/)
- [结果核验](final_verification.json)
- [意图审查协议](intent_review/protocol.json)
"""
    (root / "RESULTS.md").write_text(content, encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="tf2pt_gandalf_20261130_v2")
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"):
        campaign.prepare()
        summary, verification = check(campaign)
        render(campaign, summary, verification)
        print(verification)


if __name__ == "__main__":
    main()
