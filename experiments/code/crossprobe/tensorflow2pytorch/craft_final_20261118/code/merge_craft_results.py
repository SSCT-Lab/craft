"""Consolidate final CRAFT observations by original case ID; read-only inputs.

No model calls, source/target execution, or new semantic judgments occur here.
The public result uses one method name, CRAFT. Immutable evidence provenance is
kept separately so each selected result and original review remains traceable.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
OLD = EXP / "full3_20261117/results/f1"
FIX = EXP / "craft_fix_20261117"
OUT = ROOT / "results"
METHOD = "CRAFT"
FIXTURES = (("source_code_path", "source_sha256"), ("inputs_path", "inputs_sha256"),
            ("frozen_case_path", "frozen_case_sha256"), ("source_inputs_path", "source_inputs_sha256"))
CHECKED: dict[str, str] = {}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    path = str(Path(path).resolve())
    if path in CHECKED:
        assert CHECKED[path] == expected, "Conflicting evidence hashes: " + path
        return
    assert sha(path) == expected, "Evidence changed: " + path
    CHECKED[path] = expected


def verify_lock(lock):
    for path, expected in lock.items():
        verify(path, expected)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_csv(path, rows, fields=None):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index_unique(rows):
    result = {row["case_id"]: row for row in rows}
    assert len(result) == len(rows), "Duplicate original case IDs"
    return result


def main():
    assert not (ROOT / "VERIFICATION.json").exists(), "This export is already frozen; preserve it."
    input_files = [OLD / n for n in ("campaign.json", "records_all.json", "audits_finalized.json", "summary.json", "final_export_verification.json")]
    input_files += [FIX / "results/FINAL_SEAL.json", FIX / "results/summary.json", FIX / "results/case_comparison.json"]

    # Original finalized labels and records must still match the prior export.
    original_export = read(OLD / "final_export_verification.json")
    for name, expected in original_export["input_sha256"].items():
        verify(OLD / name, expected)
    assert original_export["migration_complete"] and original_export["intent_review_complete"]
    seal = read(FIX / "results/FINAL_SEAL.json")
    assert seal["passed"] and seal["two_reviewer_complete"]
    verify_lock(seal["artifact_lock"])

    campaign = read(OLD / "campaign.json")
    cases = campaign["cases"]
    case_by_id = index_unique(cases)
    original_records = index_unique([r for r in read(OLD / "records_all.json") if r["group"] == "craft_completed_map"])
    original_audits = index_unique([a for a in read(OLD / "audits_finalized.json") if a.get("group", a.get("method")) == "craft_completed_map"])
    assert len(cases) == 805 and set(case_by_id) == set(original_records) == set(original_audits)

    r1 = FIX / "runs/r1"
    r2 = FIX / "v3/runs/r2"
    retry_records = index_unique(read(r1 / "records_all.json"))
    retry_audits = index_unique(read(r1 / "audits_finalized.json"))
    r1_case_order = {c["case_id"]: i for i, c in enumerate(read(r1 / "campaign.json")["cases"])}
    r2_records = index_unique(read(r2 / "records_all.json"))
    r2_audits = index_unique(read(r2 / "audits_finalized.json"))
    r2_case_order = {c["case_id"]: i for i, c in enumerate(read(r2 / "campaign.json")["cases"])}
    assert len(retry_records) == 219 and len(r2_records) == 8
    assert set(retry_records) == {k for k, r in original_records.items() if not r["executable"]}
    assert set(retry_audits) == set(retry_records) == set(r1_case_order)
    assert set(r2_records) == set(r2_audits) == set(r2_case_order)
    assert all(not retry_records[k]["executable"] for k in r2_records)
    final_retry_records = {**retry_records, **r2_records}
    final_retry_audits = {**retry_audits, **r2_audits}
    retry_table = index_unique(read(FIX / "results/case_comparison.json"))
    assert set(retry_table) == set(final_retry_records)

    records, audits, rows, provenance = [], [], [], []
    per_api = defaultdict(Counter)
    for position, case in enumerate(cases):
        key = case["case_id"]
        for path_field, hash_field in FIXTURES:
            verify(case[path_field], case[hash_field])
        if original_records[key]["executable"]:
            record, audit = original_records[key], original_audits[key]
            terminal_path = OLD / "t" / f"{position:04d}" / "cf/terminal.json"
            record_file, audit_file = OLD / "records_all.json", OLD / "audits_finalized.json"
        else:
            record, audit = final_retry_records[key], final_retry_audits[key]
            if key in r2_records:
                terminal_path = r2 / "t" / f"{r2_case_order[key]:04d}" / "terminal.json"
                record_file, audit_file = r2 / "records_all.json", r2 / "audits_finalized.json"
            else:
                terminal_path = r1 / "t" / f"{r1_case_order[key]:04d}" / "terminal.json"
                record_file, audit_file = r1 / "records_all.json", r1 / "audits_finalized.json"
            expected = retry_table[key]
            assert record["executable"] == expected["S"]
            assert record.get("method_result_path") == expected["method_result_path"]
            assert (record["executable"] and audit["label"] == "preserved") == expected["P"]

        terminal = read(terminal_path)
        verify_lock(terminal["artifact_lock"])
        immutable_record, initial_audit = read(terminal["record_path"]), read(terminal["audit_path"])
        assert terminal["case_id"] == immutable_record["case_id"] == initial_audit["case_id"] == key
        assert record == immutable_record, "Selected record differs from its immutable terminal"
        assert audit["review_id"] == initial_audit["review_id"]
        assert audit["source_api"] == case["tf_api"] and bool(audit["executable"]) == bool(record["executable"])
        successful = bool(record["executable"])
        if successful:
            assert audit["review_status"] in {"agreed", "adjudicated"}
            assert audit["label"] in {"preserved", "changed", "uncertain"}
        preserved = successful and audit["label"] == "preserved"
        assert audit.get("counts_as_preserved", preserved) == preserved

        row = dict(method=METHOD, case_id=key, source_case_index=position, source_api=case["tf_api"],
                   S=successful, P=preserved, intent_label=audit["label"] if successful else None,
                   review_status=audit["review_status"], method_status=record["status"],
                   review_id=audit["review_id"], source_code_path=case["source_code_path"],
                   frozen_inputs_path=case["inputs_path"], target_code_path=record.get("target_code_path"),
                   trace_path=record.get("execution", {}).get("trace_path"))
        rows.append(row)
        public_record = copy.deepcopy(record)
        public_record.update(method=METHOD, group=METHOD, algorithm="craft", source_case_index=position, source_api=case["tf_api"])
        public_audit = copy.deepcopy(audit)
        public_audit.update(method=METHOD, group=METHOD, counts_as_preserved=preserved)
        records.append(public_record)
        audits.append(public_audit)
        provenance.append(dict(case_id=key, method=METHOD, source_record_file=str(record_file),
                               source_final_audit_file=str(audit_file), original_method_identifier=record["group"],
                               terminal_path=str(terminal_path), terminal_sha256=sha(terminal_path),
                               terminal_record_path=terminal["record_path"], terminal_audit_path=terminal["audit_path"],
                               original_review_id=audit["review_id"], existing_evidence_reused=True))
        for path in [terminal_path, record_file, audit_file]:
            input_files.append(path)
        tally = per_api[case["tf_api"]]
        tally["N"] += 1
        tally["S"] += successful
        tally["P"] += preserved
        if successful:
            tally[audit["label"]] += 1

    n, s, p = len(rows), sum(r["S"] for r in rows), sum(r["P"] for r in rows)
    labels = Counter(r["intent_label"] for r in rows if r["S"])
    assert len({r["case_id"] for r in rows}) == len(records) == len(audits) == n == 805
    assert p == labels["preserved"] and sum(labels.values()) == s
    original_metrics = read(OLD / "summary.json")["metrics_on_complete_paired_cases_only"]["craft_completed_map"]
    retry_metrics = read(FIX / "results/summary.json")
    assert s == original_metrics["S"] + retry_metrics["S"]
    assert p == original_metrics["P"] + retry_metrics["P"]
    summary = dict(method=METHOD, direction="tensorflow2pytorch", N=n, S=s, migration_success_rate=s/n,
                   P=p, migration_failed=n-s, intent_labels_among_executable=dict(labels),
                   pending_cases=0, intent_reviews_pending=0,
                   denominator="805 original source-executable cases; one final observation per original case ID")
    api_rows = [dict(method=METHOD, source_api=api, N=v["N"], S=v["S"], migration_success_rate=v["S"]/v["N"],
                     P=v["P"], migration_failed=v["N"]-v["S"]) for api, v in sorted(per_api.items())]
    assert sum(r["N"] for r in api_rows) == n and sum(r["S"] for r in api_rows) == s and sum(r["P"] for r in api_rows) == p

    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "case_results.json", rows)
    write_csv(OUT / "case_results.csv", rows)
    write_json(OUT / "records_final.json", records)
    write_json(OUT / "audits_finalized.json", audits)
    write_json(OUT / "per_api_results.json", api_rows)
    write_csv(OUT / "per_api_results.csv", api_rows)
    write_json(ROOT / "provenance.json", dict(method=METHOD, selection_rule="One final observation per original case ID; immutable source evidence links retained.",
               review_id_policy="Original evidence review IDs are retained; public method/group fields are unified as CRAFT.",
               new_model_calls=0, new_source_executions=0, new_target_executions=0, cases=provenance))
    report = f'''# CRAFT 在 TensorFlow→PyTorch 用例集上的最终结果

已按原始用例 ID 合并全部最终记录，统一记为 **CRAFT**。805条用例完整且无重复。

| 方法 | 总用例数 | 迁移成功数量 | 迁移成功率 | 保留核心测试意图数量 |
|---|---:|---:|---:|---:|
| CRAFT | {n} | {s} | {s/n:.2%} | {p} |

迁移成功率={s}/{n}={s/n:.2%}。仍未成功迁移{n-s}条。

P只计入成功迁移且独立审查确认`preserved`的用例。成功迁移的{s}条中，{p}条为preserved、{labels['changed']}条为changed、{labels['uncertain']}条为uncertain；后两类不计入P。没有尚待完成的用例或意图审查。

分母沿用原实验的805条可运行源用例，未纳入源预检排除项。S依据原始种子选中的目标程序能否独立执行；fuzz后代不增加分子。本次只合并已有最终记录，没有重新调用模型或执行源/目标程序，没有重新判定意图标签。

逐条结果见 [case_results.csv](results/case_results.csv)；逐API结果见 [per_api_results.csv](results/per_api_results.csv)；机器可读汇总见 [summary.json](results/summary.json)。所有公开汇总、逐条结果和逐API表仅使用一个方法名CRAFT。原始证据链接另存[provenance.json](provenance.json)，原始记录保持原样。
'''
    (ROOT / "REPORT.md").write_text(report, encoding="utf-8")

    # Validate the exact serialized result, not only counters in memory.
    saved = read(OUT / "case_results.json")
    with (OUT / "case_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        saved_csv = list(csv.DictReader(stream))
    assert len(saved_csv) == len(saved) == n
    assert {r["method"] for r in saved_csv} == {METHOD}
    assert sum(r["S"] == "True" for r in saved_csv) == s
    assert sum(r["P"] == "True" for r in saved_csv) == p
    for path in set(input_files):
        verify(path, CHECKED.get(str(path.resolve()), sha(path)))
    outputs = [ROOT / "REPORT.md", ROOT / "provenance.json", *OUT.glob("*")]
    output_hashes = {str(path.resolve()): sha(path) for path in outputs}
    verification = dict(passed=True, created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                        method=METHOD, summary=summary, case_ids_unique=True, case_set_complete=True,
                        source_fixtures_unchanged=True, original_review_labels_retained=True,
                        new_model_calls=0, new_source_executions=0, new_target_executions=0,
                        verified_input_file_count=len(CHECKED), input_artifact_lock=CHECKED,
                        output_artifact_lock=output_hashes, script_sha256=sha(__file__))
    write_json(ROOT / "VERIFICATION.json", verification)
    print(json.dumps(dict(passed=True, verified_inputs=len(CHECKED), **summary), ensure_ascii=False))


if __name__ == "__main__":
    main()
