"""Run native Gandalf components on verified frozen tests in either direction."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import zipfile

from experiments.code.shared.checkpoints import Store, atomic_json, digest, json_digest, load, utc_now
from experiments.code.shared.execution import child_environment
from experiments.code.shared.fixtures import DEFAULT_DATA, read_jsonl
from experiments.code.shared.intent import CHECKS, export_audit_csv

from .upstream import CONFIG, LOCK_PATH, PACKAGE_ROOT, locked_path, registry, verify_engine


def freeze(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f'Existing output was prepared with a different protocol: {path}')
    else:
        atomic_json(path, value)


class Campaign:
    def __init__(self, direction, dataset, output, upstream, selected=None):
        self.direction = direction
        self.source = dataset / ('tensorflow' if direction == 'tensorflow2pytorch' else 'pytorch')
        self.root = output.resolve()
        self.upstream = upstream.resolve()
        self.protocol = CONFIG / f'{direction}.json'
        self.config = load(self.protocol)
        self.index = self.source / 'source_cases.jsonl'
        rows = read_jsonl(self.index)
        cases = [row for row in rows if row['source_status'] == 'eligible']
        if (len(cases) != self.config['source_case_count'] or len({r['case_id'] for r in cases}) != len(cases)
                or len({r['source_api'] for r in cases}) != self.config['source_api_count']):
            raise ValueError('Frozen cohort counts or case identities do not match the protocol')
        if selected:
            wanted = set(selected)
            cases = [row for row in cases if row['case_id'] in wanted]
            if {row['case_id'] for row in cases} != wanted:
                raise ValueError('At least one requested case is absent from the frozen cohort')
        self.cases = cases
        self.source_status = dict(Counter(row['source_status'] for row in rows))
        self.state_blocked = self.config['fixed_weight_binding_unavailable']
        self.inventory_assets = []
        if direction == 'tensorflow2pytorch':
            operators = CONFIG / 'operators.json'
            self.aliases = {api: item['abstract_op'] for item in load(operators)['operators']
                            for api in item['tensorflow_apis']}
            self.aliases.update(self.config['additional_aliases'])
            self.inventory_assets.extend((operators, self.source / 'tf_test_cases.json'))
        else:
            self.aliases = {api: op for op, apis in self.config['aliases'].items() for api in apis}
            export = self.source / 'freefuzz-torch.argVS.jsonl'
            receipt = self.source / 'mongo_export_verification.json'
            verification = load(receipt)
            if (len(rows) != 988 or verification['api_documents'] != 465
                    or not verification['matches_freefuzz_upstream_bson'] or digest(export) != verification['sha256']):
                raise ValueError('Published FreeFuzz fixture index or export differs from the verified source')
            self.inventory_assets.extend((export, receipt))
        if (set(self.aliases.values()) | set(self.state_blocked.values())) - registry(self.upstream).keys():
            raise ValueError('A mapping refers to an unregistered native Gandalf operator')
        self.store = Store(self.root / 'gandalf')

    def prepare(self):
        lock = load(LOCK_PATH)
        if lock['commit'] != self.config['gandalf_source_commit']:
            raise ValueError('Protocol and upstream lock disagree on the Gandalf commit')
        upstream = verify_engine(self.upstream, lock)
        archives = sorted({row['fixture']['archive'] for row in self.cases})
        source_assets = [self.index, *self.inventory_assets, *(locked_path(self.source, name) for name in archives)]
        program = Path(__file__).resolve().parent
        program_assets = [self.protocol, LOCK_PATH, program / 'migration.py', program / 'output.py', program / 'upstream.py',
                          *(program / self.direction / name for name in ('native_worker.py', 'native_adapter.py'))]
        if self.direction == 'pytorch2tensorflow':
            program_assets.extend((program / 'tensorflow2pytorch' / name
                                   for name in ('native_worker.py', 'native_adapter.py')))
        manifest = {'protocol': self.config, 'upstream': upstream,
                    'source_fingerprints': {path.name: digest(path) for path in source_assets},
                    'program_fingerprints': {path.relative_to(PACKAGE_ROOT).as_posix(): digest(path)
                                             for path in program_assets},
                    'ordered_case_ids_sha256': json_digest([row['case_id'] for row in self.cases])}
        freeze(self.root / 'campaign.json', manifest)
        self.fingerprint = json_digest(manifest)
        frozen_audit = self.root / 'source_audit.json'
        if not frozen_audit.is_file():
            checked = 0
            with ExitStack() as stack:
                zips = {name: stack.enter_context(zipfile.ZipFile(locked_path(self.source, name))) for name in archives}
                for case in self.cases:
                    fixture = case['fixture']
                    for filename, expected in fixture['sha256'].items():
                        raw = zips[fixture['archive']].read(f"{fixture['prefix'].rstrip('/')}/{filename}")
                        if sha256(raw).hexdigest() != expected:
                            raise ValueError(f"Frozen fixture changed: {case['case_id']} {filename}")
                        checked += 1
            atomic_json(frozen_audit, {'verified_members': checked, 'source_preflight': self.source_status})
        freeze(self.root / 'batch_plan.json', {
            'N': len(self.cases), 'batch_size': self.config['batch_size'],
            'batches': [[row['case_id'] for row in batch] for batch in self.batches()],
        })

    def archive_location(self, case):
        if self.direction == 'tensorflow2pytorch':
            return locked_path(self.source, case['fixture']['archive'])
        return self.source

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
        atomic_json(self.root / "batches" / f"batch_{batch:04d}.json", report)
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
            [sys.executable, "-B", "-X", "utf8", "-u", "-m",
             f"gandalf_baseline.{self.campaign.direction}.native_worker", str(self.campaign.upstream)],
            cwd=Path(DEFAULT_DATA).resolve().parent.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            env={**child_environment(20261116), "PYTHONPATH": str(PACKAGE_ROOT / "src")},
            text=True, encoding="utf-8",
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
        try:
            ready = self.replies.get(timeout=self.campaign.config["execution_timeout_seconds"])
        except Empty as error:
            self.close(kill=True)
            raise RuntimeError(f"Gandalf worker startup timed out. See {log.name}") from error
        if ready != {"phase": "ready", "versions": self.campaign.config["versions"]}:
            raise RuntimeError(f"Gandalf worker did not start in the frozen environment: {ready}. See {log.name}")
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
               "attempt": str(attempt), "archive": str(self.campaign.archive_location(case))}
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
                    atomic_json(campaign.root / "progress.json", {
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
        atomic_json(campaign.root / "progress.json", {
            "phase": "execution_complete" if complete else "batch_complete",
            "batch": number, "N": total, "completed": completed, "S_observed": success,
            "updated_utc": utc_now(),
        })
    finally:
        process.close()


def publish(campaign):
    rows, audits = [], []
    seeds = None
    if campaign.direction == 'tensorflow2pytorch':
        seeds = load(campaign.source / 'tf_test_cases.json')['test_cases']
    for case in campaign.cases:
        terminal = campaign.terminal(case)
        if terminal is None:
            continue
        row = {'case_id': case['case_id'], **terminal['record']}
        rows.append(row)
        if not row['S']:
            continue
        archive = campaign.source / case['fixture']['archive']
        attempt = campaign.root / row['attempt']
        source = seeds[case['source_api']]['test_cases'][case['seed_index']] if seeds else {}
        audits.append({
            'case_id': case['case_id'], 'method': 'gandalf', 'executable': True, 'audit_required': True,
            'review_id': json_digest([case['case_id'], terminal['case_fingerprint']])[:24],
            'label': 'uncertain', 'review_status': 'pending', 'source_api': case['source_api'],
            'original_case': source, 'source_description': source.get('description', ''),
            'source_code_path': str(archive), 'inputs_path': str(archive),
            'target_code_path': str(attempt / 'binding.json'),
            'execution_path': str(attempt / 'execution.json'),
            'source_archive_member': case['fixture']['prefix'].rstrip('/') + '/source.py',
            'checklist': {name: 'uncertain' for name in CHECKS},
            'rationale': '', 'reviewers': [], 'evidence_paths': [],
        })
    n = len(campaign.cases)
    success = sum(row['S'] for row in rows)
    complete = len(rows) == n
    summary = {'method': 'gandalf', 'direction': campaign.direction, 'N': n, 'completed': len(rows),
               'S': success, 'S_over_N': success / n if complete else None,
               'P': 0 if complete and not success else None, 'intent_reviews_pending': len(audits),
               'status_counts': dict(Counter(row['status'] for row in rows))}
    fields = ('method', 'case_id', 'source_api', 'S', 'P', 'status', 'abstract_op', 'attempt', 'elapsed_seconds')
    temporary = campaign.root / 'case_results.csv.tmp'
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(campaign.root / 'case_results.csv')
    atomic_json(campaign.root / 'audits.json', audits)
    export_audit_csv(audits, campaign.root / 'review_template.csv')
    atomic_json(campaign.root / 'summary.json', summary)
    return summary


