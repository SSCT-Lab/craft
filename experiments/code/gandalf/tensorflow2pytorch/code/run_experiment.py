"""Run or resume the Gandalf baseline on the published CRAFT source cohort."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import zipfile

from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.execution import child_environment
from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.intent import build_source_intent_contract
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import (
    Store, atomic_json, digest, json_digest, load, utc_now, worker_lock,
)
from experiments.pytorch2tensorflow_comparison.code.common import run_name
from ..tools.fixed_common import write as write_progress


BASE = Path(__file__).resolve().parents[1]
EXPERIMENTS = BASE.parents[1]
REPO = EXPERIMENTS.parent
SOURCE = EXPERIMENTS / "data" / "tensorflow"
CASE_INDEX = SOURCE / "source_cases.jsonl"
ARCHIVE = SOURCE / "fixtures-01.zip"
CRAFT = EXPERIMENTS / "results" / "tensorflow2pytorch" / "case_results.csv"
SOURCE_INTENT = EXPERIMENTS / "craft_vs_crossprobe" / "tensorflow2pytorch" / "full3_20261117" / "results" / "f1" / "source_intent_contracts.json"
SOURCE_INTENT_FIELDS = ("source_api", "description", "original_case", "scope", "source_quality_notes")
RAW_SEEDS = SOURCE / "tf_test_cases.json"
CONFIG = BASE / "configs" / "frozen_input_migration.json"
ALIASES = BASE / "configs" / "fixed_suite_operator_candidates.json"
UPSTREAM = BASE / "working" / "Gandalf-tf-pt"
UPSTREAM_LOCK = BASE / "patches" / "manifest.json"
REGISTRY = UPSTREAM / "src" / "configuration" / "ops" / "methods_table.py"
WORKER = "experiments.craft_vs_gandalf.tensorflow2pytorch.code.native_worker"


def freeze(path, value):
    if path.is_file():
        if load(path) != value:
            raise ValueError(f"Frozen campaign artifact changed: {path}")
    else:
        atomic_json(path, value)


def craft_results():
    with CRAFT.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "craft_merged"]
    mapping = {row["case_id"]: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError("Duplicate original CRAFT results")
    return mapping


def registry():
    tree = ast.parse(REGISTRY.read_text(encoding="utf-8"))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "methods_table" for target in statement.targets
        ):
            return ast.literal_eval(statement.value)
    raise ValueError("Cannot resolve Gandalf's native operator registry")


def fixture_audit(cases):
    from hashlib import sha256

    members = 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        for case in cases:
            fixture = case["fixture"]
            if fixture["archive"] != ARCHIVE.name:
                raise ValueError("Unexpected source fixture archive")
            for name, expected in fixture["sha256"].items():
                raw = archive.read(f"{fixture['prefix'].rstrip('/')}/{name}")
                if sha256(raw).hexdigest() != expected:
                    raise ValueError(f"Frozen fixture differs: {case['case_id']} {name}")
                members += 1
    return {"case_count": len(cases), "verified_members": members, "archive_sha256": digest(ARCHIVE)}


def source_intents(cases):
    seeds = load(RAW_SEEDS)["test_cases"]
    result = {}
    with zipfile.ZipFile(ARCHIVE) as archive, TemporaryDirectory() as directory:
        frozen = Path(directory) / "frozen_inputs.npz"
        for case in cases:
            fixture = case["fixture"]
            frozen.write_bytes(archive.read(f"{fixture['prefix'].rstrip('/')}/{frozen.name}"))
            card = build_source_intent_contract({
                "case_id": case["case_id"], "tf_api": case["source_api"], "inputs_path": str(frozen),
                "original_case": seeds[case["source_api"]]["test_cases"][case["seed_index"]],
            })
            result[case["case_id"]] = {name: card[name] for name in SOURCE_INTENT_FIELDS}
    return result


class Campaign:
    def __init__(self, name):
        self.root = BASE / "results" / run_name(name)
        self.config = load(CONFIG)
        self.store = Store(self.root / "gandalf")
        self.cases = [
            row for line in CASE_INDEX.read_text(encoding="utf-8").splitlines()
            if (row := json.loads(line))["source_status"] == "eligible"
        ]
        self.craft = craft_results()
        if (len(self.cases) != self.config["source_case_count"] or len(self.craft) != len(self.cases)
                or len({row["source_api"] for row in self.cases}) != self.config["source_api_count"]
                or len({row["case_id"] for row in self.cases}) != len(self.cases)
                or any(self.craft[row["case_id"]]["source_api"] != row["source_api"] for row in self.cases)):
            raise ValueError("The Gandalf cohort must match the original CRAFT cases and APIs")
        self.source_intent = SOURCE_INTENT if SOURCE_INTENT.is_file() else self.root / "data" / "source_intent_contracts.json"
        self.aliases = {
            api: operator["abstract_op"] for operator in load(ALIASES)["operators"]
            for api in operator["tensorflow_apis"]
        }
        self.aliases.update(self.config["additional_aliases"])
        self.state_blocked = self.config["fixed_weight_binding_unavailable"]
        self.native_registry = registry()
        if (set(self.aliases.values()) | set(self.state_blocked.values())) - self.native_registry.keys():
            raise ValueError("An adapter refers to an unregistered Gandalf operator")

    def prepare(self):
        patch = load(UPSTREAM_LOCK)
        if self.config["gandalf_source_commit"] != patch["upstream_commit"]:
            raise ValueError("Gandalf working commit changed")
        for path, expected in patch["all_working_file_hashes"].items():
            if digest(UPSTREAM / path) != expected:
                raise ValueError(f"Unexpected Gandalf source changes: {path}")
        if self.source_intent != SOURCE_INTENT:
            freeze(self.source_intent, source_intents(self.cases))
        self.intents = load(self.source_intent)
        if set(self.intents) != self.craft.keys():
            raise ValueError("Source intent contracts differ from the shared case IDs")
        assets = [CASE_INDEX, ARCHIVE, CRAFT, self.source_intent, CONFIG, ALIASES, UPSTREAM_LOCK,
                  *(BASE / "code" / name for name in ("native_adapter.py", "native_worker.py", "run_experiment.py"))]
        if self.source_intent != SOURCE_INTENT:
            assets.append(RAW_SEEDS)
        manifest = {
            "schema_version": 1, "protocol": self.config,
            "lock": {path.relative_to(REPO).as_posix(): digest(path) for path in assets},
            "ordered_case_ids_sha256": json_digest([row["case_id"] for row in self.cases]),
            "upstream_working_files_verified": len(patch["all_working_file_hashes"]),
        }
        freeze(self.root / "campaign.json", manifest)
        self.fingerprint = json_digest(manifest)
        audit_path = self.root / "data" / "cohort_reference.json"
        if not audit_path.is_file():
            atomic_json(audit_path, fixture_audit(self.cases))
        else:
            audit = load(audit_path)
            if audit["case_count"] != len(self.cases) or audit["archive_sha256"] != digest(ARCHIVE):
                raise ValueError("Fixture audit disagrees with the frozen cohort")
        freeze(self.root / "data" / "source_cases.json", self.cases)
        inventory = {}
        for api, count in sorted(Counter(row["source_api"] for row in self.cases).items()):
            op, status = self.mapping(api)
            inventory[api] = {"abstract_op": op, "statically_available": status is None,
                              "status": status, "cases": count}
        freeze(self.root / "data" / "mapping_inventory.json", inventory)
        freeze(self.root / "batch_plan.json", {
            "N": len(self.cases), "batch_size": self.config["batch_size"],
            "batches": [[case["case_id"] for case in batch] for batch in self.batches()],
        })

    def mapping(self, api):
        if api in self.state_blocked:
            return self.state_blocked[api], "native_weight_binding_unavailable"
        if api in self.aliases:
            return self.aliases[api], None
        return None, "no_native_counterpart"

    def batches(self):
        size = self.config["batch_size"]
        for offset in range(0, len(self.cases), size):
            yield self.cases[offset:offset + size]

    def case_fingerprint(self, case):
        return json_digest({"campaign": self.fingerprint, "case_id": case["case_id"],
                            "fixture": case["fixture"]})

    def terminal(self, case):
        return self.store.read(case["case_id"], self.case_fingerprint(case))

    def attempts(self, case):
        root = self.store.task_dir(case["case_id"])
        return sorted(root.glob("attempt_[0-9][0-9][0-9][0-9]"))

    def checkpoint(self, case, execution, attempt=None):
        artifacts = sorted(path for path in attempt.iterdir() if path.is_file()) if attempt else []
        rel = lambda path: path.relative_to(self.root).as_posix()
        record = {
            "terminal": True, "method": "gandalf", "source_api": case["source_api"],
            "abstract_op": execution["abstract_op"], "status": execution["status"],
            "detail": execution.get("detail"), "S": execution["S"],
            "P": None if execution["S"] else 0, "attempt": rel(attempt) if attempt else None,
            "elapsed_seconds": execution.get("elapsed_seconds"),
        }
        terminal = self.store.commit(case["case_id"], self.case_fingerprint(case), record,
                                     receipts=[self.store.receipt(path) for path in artifacts])
        self.store.event("case_terminal", case_id=case["case_id"], status=record["status"],
                         S=record["S"], attempt=record["attempt"])
        return terminal

    def batch_report(self, batch, cases, records):
        report = {
            "batch": batch, "N": len(cases), "complete": len(records) == len(cases),
            "S_observed": sum(row["S"] for row in records),
            "status_counts": dict(Counter(row["status"] for row in records)),
            "cases": records,
        }
        write_progress(self.root / "batches" / f"batch_{batch:04d}.json", report)
        return report


class NativeProcess:
    def __init__(self, campaign):
        self.campaign = campaign
        self.proc = None
        self.handles = ExitStack()
        self.replies = Queue()

    def start(self):
        folder = self.campaign.root / "operations"
        folder.mkdir(exist_ok=True)
        number = len(list(folder.glob("native_worker_*.stderr.log"))) + 1
        log = self.handles.enter_context((folder / f"native_worker_{number:03d}.stderr.log").open("xb"))
        self.replies = Queue()
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", "-u", "-m", WORKER],
            cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            env=child_environment(20261116), text=True, encoding="utf-8",
        )
        replies, stream = self.replies, self.proc.stdout

        def receive():
            try:
                for line in stream:
                    replies.put(json.loads(line))
            except (OSError, ValueError) as exc:
                replies.put({"phase": "stream_error", "detail": str(exc)})
            finally:
                replies.put({"phase": "eof"})

        Thread(target=receive, daemon=True).start()
        ready = self.replies.get(timeout=self.campaign.config["execution_timeout_seconds"])
        if ready != {"phase": "ready", "versions": self.campaign.config["versions"]}:
            raise RuntimeError(f"Gandalf worker did not start in the frozen environment: {ready}")
        self.campaign.store.event("worker_ready", versions=ready["versions"], pid=self.proc.pid)

    def close(self, *, kill=False):
        if self.proc is not None:
            proc, self.proc = self.proc, None
            if kill and proc.poll() is None:
                proc.kill()
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            proc.stdout.close()
        self.handles.close()

    def execute(self, case, op, fingerprint, attempt):
        if self.proc is None:
            self.start()
        job = {"case": case, "op": op, "fingerprint": fingerprint,
               "attempt": str(attempt), "archive": str(ARCHIVE)}
        self.proc.stdin.write(json.dumps(job, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        try:
            reply = self.replies.get(timeout=self.campaign.config["execution_timeout_seconds"])
        except Empty:
            self.close(kill=True)
            reply = {"phase": "timeout"}
        if reply == {"phase": "completed", "case_id": case["case_id"]}:
            return load(attempt / "execution.json")
        if reply["phase"] in {"timeout", "eof"}:
            self.close(kill=True)
            completed = attempt / "execution.json"
            if completed.is_file():
                execution = load(completed)
            else:
                if not (attempt / "native_started.json").is_file():
                    raise RuntimeError(f"Gandalf launcher stopped before the native call for {case['case_id']}")
                execution = {"status": "timeout" if reply["phase"] == "timeout" else "target_process_exit",
                             "detail": f"Native worker: {reply['phase']}", "S": 0,
                             "abstract_op": op, "fingerprint": fingerprint, "case_id": case["case_id"]}
                atomic_json(completed, execution)
            atomic_json(attempt / "completed.json", {"fingerprint": fingerprint})
            return execution
        raise RuntimeError(f"Native worker could not record {case['case_id']}: {reply}")


def run_case(campaign, process, case):
    old = campaign.terminal(case)
    if old is not None:
        return old
    fingerprint = campaign.case_fingerprint(case)
    op, status = campaign.mapping(case["source_api"])
    if status:
        detail = ("Upstream component does not bind the source's concrete kernel weights"
                  if status == "native_weight_binding_unavailable"
                  else "No equivalent native Gandalf component in the frozen registry")
        return campaign.checkpoint(case, {"abstract_op": op, "status": status, "detail": detail, "S": 0})
    prior = campaign.attempts(case)
    for attempt in reversed(prior):
        if (attempt / "completed.json").is_file():
            execution = load(attempt / "execution.json")
            if execution["fingerprint"] != fingerprint or execution["case_id"] != case["case_id"]:
                raise ValueError("Recovered attempt was run under a different case or protocol")
            return campaign.checkpoint(case, execution, attempt)
    attempt = campaign.store.task_dir(case["case_id"]) / f"attempt_{len(prior) + 1:04d}"
    attempt.mkdir(parents=True, exist_ok=False)
    campaign.store.event("attempt_started", case_id=case["case_id"], abstract_op=op, attempt=attempt.name)
    execution = process.execute(case, op, fingerprint, attempt)
    if execution["fingerprint"] != fingerprint or execution["case_id"] != case["case_id"]:
        raise ValueError("Native worker result did not match its dispatched case")
    return campaign.checkpoint(case, execution, attempt)


def run(campaign, max_batches=None):
    total = len(campaign.cases)
    completed = success = new_batches = 0
    process = NativeProcess(campaign)
    try:
        for number, cases in enumerate(campaign.batches(), 1):
            rows = []
            had_pending = False
            try:
                for case in cases:
                    terminal = campaign.terminal(case)
                    if terminal is None:
                        had_pending = True
                        terminal = run_case(campaign, process, case)
                    row = {"case_id": case["case_id"], **terminal["record"]}
                    rows.append(row)
                    completed += 1
                    success += row["S"]
                    write_progress(campaign.root / "progress.json", {
                        "phase": "migration", "batch": number, "N": total, "completed": completed,
                        "S_observed": success, "last_case": row["case_id"], "updated_utc": utc_now(),
                    })
            finally:
                campaign.batch_report(number, cases, rows)
            if had_pending:
                new_batches += 1
                print(f"Batch {number:02d}: {len(rows)}/{len(cases)} terminals, "
                      f"{sum(row['S'] for row in rows)} executable. Cumulative {completed}/{total}, S={success}.",
                      flush=True)
            if max_batches is not None and new_batches >= max_batches:
                break
        complete = completed == total
        write_progress(campaign.root / "progress.json", {
            "phase": "execution_complete" if complete else "batch_complete",
            "batch": number, "N": total, "completed": completed, "S_observed": success,
            "updated_utc": utc_now(),
        })
    finally:
        process.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="tf2pt_gandalf_20261130_v2")
    parser.add_argument("--phase", choices=("prepare", "run"), default="run")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"):
        campaign.prepare()
        if args.phase == "run":
            run(campaign, args.max_batches)
        else:
            print(f"Prepared {len(campaign.cases)} frozen cases in {campaign.root}")


if __name__ == "__main__":
    main()
