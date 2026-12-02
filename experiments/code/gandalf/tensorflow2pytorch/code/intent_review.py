"""Prepare, resume and summarize the existing six-dimension intent review protocol."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from experiments.craft_vs_tensorscope.tensorflow2pytorch.tools import audit_with_qwen as audit
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import (
    atomic_json, digest, json_digest, load, utc_now, worker_lock,
)
from experiments.pytorch2tensorflow_comparison.tools.intent_review import array_summary, clean_text

from .native_adapter import frozen_member
from .run_experiment import ARCHIVE, BASE, REPO, SOURCE_INTENT_FIELDS, Campaign, freeze, write_progress


def describe_arrays(source):
    with np.load(source, allow_pickle=False) as arrays:
        return {key: array_summary(arrays[key]) for key in arrays.files}


def prepare_packet(campaign, case, terminal, directory):
    cid = case["case_id"]
    folder = campaign.root / terminal["record"]["attempt"]
    terminal_path = campaign.store.task_dir(cid) / "terminal.json"
    binding_path = folder / "binding.json"
    execution_path = folder / "execution.json"
    binding = load(binding_path)
    execution = load(execution_path)
    if execution["S"] != 1 or execution["case_id"] != cid:
        raise ValueError(f"Review requires a native executable target: {cid}")
    contract = campaign.intents[cid]
    paths = {"frozen_source_archive": ARCHIVE, "source_contract": campaign.source_intent,
             "binding": binding_path, "executed_target": execution_path}
    evidence = {
        "source_contract": {key: contract[key] for key in SOURCE_INTENT_FIELDS},
        "source_fixture_sha256": case["fixture"]["sha256"],
        "actual_source_program": clean_text(binding.pop("source_code")),
        "source_inputs": describe_arrays(io.BytesIO(frozen_member(ARCHIVE, case, "source.npz"))),
        "binding": binding,
        "executed_target": {key: execution[key] for key in
                            ("native_layers", "trace", "target_output", "target_in_source_layout")},
    }
    for file, key in (("target_outputs.npz", "target_arrays"), ("reference_outputs.npz", "source_reference_arrays")):
        path = folder / file
        if path.is_file():
            paths[key] = path
            evidence[key] = describe_arrays(path)
    packet = {
        "case_id": cid, "review_id": json_digest([cid, digest(terminal_path)])[:24],
        "scope": "Review the actual frozen TensorFlow invocation against the executed Gandalf PyTorch layers.",
        "checks": list(audit.CHECKS), "evidence": evidence,
        "evidence_paths": {key: path.relative_to(REPO).as_posix() for key, path in paths.items()},
        "evidence_sha256": {key: digest(path) for key, path in paths.items()},
        "terminal_sha256": digest(terminal_path),
    }
    if audit.SECRET.search(audit.canonical(packet)):
        raise ValueError(f"Credential-like text in the frozen audit packet for {cid}")
    packet = audit.sanitize(packet)
    packet["packet_sha256"] = json_digest(packet)
    freeze(directory / "packets" / f"{cid}.json", packet)
    return packet


def prepare(campaign, directory):
    batches = []
    for cases in campaign.batches():
        packets = []
        for case in cases:
            terminal = campaign.terminal(case)
            if terminal is None:
                raise ValueError(f"Finish execution before auditing: missing {case['case_id']}")
            if terminal["record"]["S"]:
                packets.append(prepare_packet(campaign, case, terminal, directory))
        batches.append(packets)
    freeze(directory / "protocol.json", {
        **audit.PROTOCOL, "endpoint": audit.ENDPOINT, "batch_size": campaign.config["batch_size"],
        "review_adjudication": "Two independent stateless contexts A/B; context C receives only original evidence when labels disagree.",
        "array_evidence": "Complete for up to 32 values. Larger arrays use first 12 and last 4, plus statistics.",
        "code_sha256": {
            "intent_review": digest(BASE / "code" / "intent_review.py"),
            "review_backend": digest(Path(audit.__file__)),
        },
    })
    freeze(directory / "batch_plan.json", {
        "source_campaign_sha256": campaign.fingerprint,
        "batches": [[p["case_id"] for p in group] for group in batches],
        "packet_hashes": {p["case_id"]: p["packet_sha256"] for group in batches for p in group},
    })
    return batches


def review_session(directory, packet, session, key):
    attempts = directory / "sessions" / session / packet["case_id"]
    for retry in range(4):
        try:
            row = audit.one_review(directory, packet, session, key, resume=True, retry_uncertain=True)
        except audit.AuditError:
            ledgers = sorted(attempts.glob("attempt_*.json"))
            status = load(ledgers[-1]).get("http_status") if ledgers else None
            if status in {400, 401, 403, 404} or retry == 3:
                raise
            time.sleep(20 if status == 429 else 2 * (retry + 1))
        else:
            ledger = next(path for path in sorted(attempts.glob("attempt_*.json"))
                          if load(path).get("status") == "completed_validated")
            return row, ledger


def existing_decision(directory, packet):
    path = directory / "decisions" / f"{packet['case_id']}.json"
    if not path.is_file():
        return None
    record = load(path)
    if (record["case_id"] != packet["case_id"] or record["packet_sha256"] != packet["packet_sha256"]
            or record["terminal_sha256"] != packet["terminal_sha256"]):
        raise ValueError("An intent decision refers to a different frozen case")
    for relative, expected in record["ledger_hashes"].items():
        if digest(directory / relative) != expected:
            raise ValueError(f"Saved review response changed: {relative}")
    return record


def review_case(directory, packet, key):
    old = existing_decision(directory, packet)
    if old is not None:
        return old
    primary = [review_session(directory, packet, session, key) for session in ("A", "B")]
    resolving = ([review_session(directory, packet, "C", key)]
                 if primary[0][0]["label"] != primary[1][0]["label"] else [])
    final = audit.finalize_audits(
        [{"review_id": packet["review_id"], "audit_required": True, "executable": True}],
        [row for row, _ in primary], adjudications=[row for row, _ in resolving],
    )[0]
    record = {
        "case_id": packet["case_id"], "packet_sha256": packet["packet_sha256"],
        "terminal_sha256": packet["terminal_sha256"],
        "P": int(final["counts_as_preserved"]), "intent_label": final["label"],
        "audit": final, "committed_utc": utc_now(),
        "ledger_hashes": {path.relative_to(directory).as_posix(): digest(path)
                          for _, path in [*primary, *resolving]},
    }
    atomic_json(directory / "decisions" / f"{packet['case_id']}.json", record)
    return record


def run_reviews(directory, batches, workers, max_batches):
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DASHSCOPE_API_KEY is required for the existing intent-review provider")
    completed = 0
    total = sum(map(len, batches))
    new_batches = 0
    for number, packets in enumerate(batches, 1):
        pending = [p for p in packets if existing_decision(directory, p) is None]
        if pending:
            # Check provider access first so an authentication error leaves a single request ledger.
            review_case(directory, pending[0], key)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(review_case, directory, packet, key) for packet in pending[1:]]
                for future in as_completed(futures):
                    future.result()
            new_batches += 1
        decisions = [existing_decision(directory, p) for p in packets]
        if any(item is None for item in decisions):
            raise RuntimeError(f"Incomplete intent audit for batch {number}")
        completed += len(decisions)
        write_progress(directory / "batches" / f"batch_{number:04d}.json", {
            "batch": number, "reviewed": len(decisions), "complete": True,
            "intent_labels": dict(Counter(item["intent_label"] for item in decisions)),
            "cases": [item["case_id"] for item in decisions],
        })
        write_progress(directory / "progress.json", {
            "batch": number, "reviewed": completed, "target": total, "updated_utc": utc_now(),
        })
        if pending:
            print(f"Intent batch {number:02d}: {len(decisions)} reviewed. Cumulative {completed}/{total}.", flush=True)
        if max_batches is not None and new_batches >= max_batches:
            break


def write_csv(path, rows):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                    prefix=f".{path.stem}-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def publish(campaign, directory, batches):
    packets = {packet["case_id"]: packet for group in batches for packet in group}
    rows, paired = [], []
    for case in campaign.cases:
        terminal = campaign.terminal(case)
        cid = case["case_id"]
        record = terminal["record"]
        decision = existing_decision(directory, packets[cid]) if record["S"] else None
        row = {
            "method": "gandalf", "case_id": cid, "source_api": case["source_api"],
            "S": record["S"], "P": decision["P"] if decision else record["P"],
            "intent_label": decision["intent_label"] if decision else ("pending" if record["S"] else ""),
            "status": record["status"], "abstract_op": record["abstract_op"], "detail": record["detail"],
        }
        rows.append(row)
        prior = campaign.craft[cid]
        paired.append({"case_id": cid, "source_api": case["source_api"],
                       "craft_S": int(prior["S"]), "craft_P": int(prior["P"]),
                       "gandalf_S": row["S"], "gandalf_P": row["P"]})
    n = len(rows)
    s = sum(row["S"] for row in rows)
    p = sum(row["P"] == 1 for row in rows)
    pending = sum(row["P"] is None for row in rows)
    if any(row["P"] != 0 for row in rows if not row["S"]):
        raise ValueError("A failed case cannot count as preserved")
    craft_s = sum(row["craft_S"] for row in paired)
    craft_p = sum(row["craft_P"] for row in paired)
    summary = {
        "N": n, "methods": {
            "craft": {"S": craft_s, "S_over_N": craft_s / n, "P": craft_p, "source": "existing merged run"},
            "gandalf": {"S": s, "S_over_N": s / n, "P": None if pending else p,
                        "P_reviewed": p, "pending_intent_review": pending},
        },
        "gandalf_status_counts": dict(Counter(row["status"] for row in rows)),
        "gandalf_intent_labels": dict(Counter(row["intent_label"] for row in rows if row["S"])),
        "joint_frozen_case_ids_sha256": json_digest([row["case_id"] for row in rows]),
    }
    write_csv(campaign.root / "case_results.csv", rows)
    write_csv(campaign.root / "paired_case_results.csv", paired)
    write_progress(campaign.root / "summary.json", summary)
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="tf2pt_gandalf_20261130_v2")
    parser.add_argument("--phase", choices=("prepare", "review", "summarize"), default="review")
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("Worker and batch limits must be positive")
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"):
        campaign.prepare()
        directory = campaign.root / "intent_review"
        batches = prepare(campaign, directory)
        if args.phase == "review":
            try:
                run_reviews(directory, batches, args.workers, args.max_batches)
            finally:
                publish(campaign, directory, batches)
        else:
            publish(campaign, directory, batches)


if __name__ == "__main__":
    main()
