"""Resume the frozen migration runner with Windows checkpoint replacement retries."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import time

from ..code.common import read, sha, write
from . import model_relay, run_batches


@contextmanager
def checkpoint_retries():
    # Windows readers can briefly deny replacement of a checkpoint they are reading.
    # Wait for the handle and continue using the same atomic operation and temp file.
    replace = os.replace

    def retry_replace(source, destination, **options):
        for attempt in range(12):
            try:
                return replace(source, destination, **options)
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 11:
                    raise
                time.sleep(min(0.025 * 2**attempt, 0.5))

    os.replace = retry_replace
    try:
        yield
    finally:
        os.replace = replace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', choices=('migration', 'model'))
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive.')
    root = model_relay.campaign_root(args.run_name)
    with checkpoint_retries():
        if args.worker == 'migration':
            plan = read(root / 'batch_plan.json')
            write(root / 'operations' / 'checkpoint_recovery.json', {
                'recorded_utc': model_relay.utc_now(),
                'reason': 'Transient Windows access denial during atomic batch checkpoint replacement',
                'runner_sha256': plan['runner_sha256'],
                'transport_wrapper_sha256': sha(Path(__file__)),
                'operation': 'Retry os.replace on Windows errors 5, 32 and 33',
            })
            run_batches.run(args.run_name, None)
        else:
            model_relay.serve_remaining(args.run_name, args.batch)


if __name__ == '__main__':
    main()
