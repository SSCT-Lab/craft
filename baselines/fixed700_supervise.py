"""Run a fixed campaign to completion, closing transport interruptions without replay.

No scheduler/daemon: the foreground process exits on completion or any error
other than a logged read timeout or TLS EOF. Certificate validation failures
are not accepted. Prompts, responses and protocol stay frozen.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from experiments.code.shared.checkpoints import digest, load, worker_lock
from .fixed700_reconcile import reconcile


def close_timeouts(run, log):
    content = log.read_text(errors='replace')
    if 'requests.exceptions.ReadTimeout:' in content:
        failure_kind = 'read_timeout'
    elif 'requests.exceptions.SSLError:' in content and 'SSLEOFError' in content:
        failure_kind = 'worker_tls_eof'
    else:
        raise RuntimeError(f'Non-transport failure needs diagnosis: {log}')
    pending = []
    for request in run.glob('cases/*/attempt_*/request.json'):
        if not (request.parent.parent / 'terminal.json').exists() and load(request)['status'] == 'dispatched':
            pending.append(request.parent.parent.name)
    if not pending:
        raise RuntimeError('Transport log has no unmatched request; stop for diagnosis')
    with worker_lock(run):
        for case_id in sorted(set(pending)):
            reconcile(run, case_id, f'Worker exited with {failure_kind}. Log: {log}; SHA256: {digest(log)}. No replay.', failure_kind)
            print(f'Closed unreplied request for {case_id}; token usage remains unknown.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['dllens', 'mirrorfuzz'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--mapping', type=Path)
    parser.add_argument('--previous-timeout-log', type=Path)
    args = parser.parse_args()
    run = args.output.resolve()
    with worker_lock(run / 'supervisor'):
        if args.previous_timeout_log:
            close_timeouts(run, args.previous_timeout_log.resolve())
        command = [sys.executable, '-B', '-m', 'baselines.fixed700', 'run', '--method', args.method, '--output', str(run)]
        if args.key_file: command += ['--key-file', str(args.key_file.resolve())]
        if args.mapping: command += ['--mapping', str(args.mapping.resolve())]
        for _ in range(701):
            number = len(list((run / 'supervisor').glob('worker_*.log'))) + 1
            log = run / 'supervisor' / f'worker_{number:03d}.log'
            with log.open('x') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                print(log.read_text(), flush=True)
                return
            close_timeouts(run, log)
        raise RuntimeError('Reconciliation limit reached')


if __name__ == '__main__': main()
