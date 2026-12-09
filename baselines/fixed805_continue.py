"""Continue unchanged campaigns in alternating batches after observed HTTP 429s."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.code.shared.checkpoints import atomic_json, digest, load, worker_lock
from .fixed805 import ROOT, freeze


def reconcile_rate_limits(run):
    report = ROOT / 'baselines/reports/fixed805/rate_limit_reconciliations.json'
    records = load(report)['records'] if report.exists() else []
    added = []
    for path in sorted(run.glob('cases/*/attempt_*/request.json')):
        old = load(path)
        if old['status'] != 'request_error':
            continue
        if (path.parent.parent / 'terminal.json').exists():
            raise ValueError('Refuse to modify completed evidence')
        if not old['transport'] or any(t['http_status'] != 429 for t in old['transport']):
            raise ValueError('An unexpected HTTP error needs separate diagnosis')
        backup = path.with_name('request_before_rate_limit_reconciliation.json')
        if backup.exists():
            raise ValueError('Unexpected existing reconciliation backup')
        backup.write_bytes(path.read_bytes())
        before = digest(backup)
        value = {**old, 'status': 'transport_error', 'error_type': 'HTTP429RetriesExhausted',
                 'reconciled_from': {'path': str(backup), 'sha256': before,
                     'reason': 'Observed HTTP429 responses after permitted retry; no request is resent. Provider token usage absent.'}}
        atomic_json(path, value)
        added.append({'method': run.name, 'case_id': path.parent.parent.name,
                      'attempt': path.parent.name, 'before_sha256': before,
                      'after_sha256': digest(path), 'original_record': str(backup),
                      'requests_resent': 0})
    if added:
        atomic_json(report, {'records': records + added,
                            'scope': 'HTTP429 terminal bookkeeping; model configuration and generation budget unchanged',
                            'diagnostic_probe_status': 200, 'probe_in_formal_usage': False})
    return len(added)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=25)
    parser.add_argument('--cooldown', type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 805 or not 0 <= args.cooldown <= 60:
        parser.error('Invalid batch size or cooldown')
    runs = ROOT / 'baselines/runs/fixed805-20261208-v3'
    reports = ROOT / 'baselines/reports/fixed805'
    reference = reports / 'harness_v2/source_reference.json'
    pool = reports / 'harness_v2/request_pool.json'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    with worker_lock(runs / 'controller'):
        freeze(runs / 'controller/protocol.json', {
            'batch_size': args.batch_size, 'cooldown_seconds': args.cooldown,
            'methods_run_concurrently': False, 'within_method_worker_limit': 4,
            'rate_error_backoff_seconds': 60, 'failed_requests_resent': False,
            'model_or_generation_budget_changed': False, 'code_sha256': digest(Path(__file__))})
        failures = 0
        while True:
            finished = True
            for method in ['dllens', 'mirrorfuzz']:
                run = runs / method
                before = len(list(run.glob('cases/*/terminal.json')))
                if before == 805:
                    continue
                finished = False
                command = [sys.executable, '-u', '-m', 'baselines.fixed805', 'run',
                           '--method', method, '--output', str(run), '--source-reference', str(reference),
                           '--key-file', str(args.key_file.resolve()), '--max-cases', str(args.batch_size)]
                if method == 'dllens':
                    command += ['--reuse-requests', str(pool)]
                else:
                    command += ['--mapping', str(ROOT / 'baselines/work/fixed805/mirror/matches/mapping.json')]
                with (reports / (method + '_batched.log')).open('a') as stream:
                    process = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                after = len(list(run.glob('cases/*/terminal.json')))
                reconciled = reconcile_rate_limits(run) if process.returncode else 0
                event = {'time_utc': datetime.now(timezone.utc).isoformat(), 'method': method,
                         'before': before, 'after': after, 'exit_code': process.returncode,
                         'rate_limit_records_reconciled': reconciled, 'requests_resent': 0}
                with (reports / 'batch_events.jsonl').open('a') as stream:
                    stream.write(json.dumps(event) + '\n')
                print(json.dumps(event), flush=True)
                if process.returncode:
                    if not reconciled:
                        raise RuntimeError('Campaign stopped for a non-rate-limit error; inspect original log')
                    failures += 1
                    if failures >= 3:
                        raise RuntimeError('Three consecutive rate-limited batches; inspect service before continuing')
                    time.sleep(60)
                else:
                    failures = 0
                    if after <= before:
                        raise RuntimeError('No progress; refusing an unbounded retry loop')
                    time.sleep(args.cooldown)
            if finished:
                break


if __name__ == '__main__':
    main()
