"""Run a Gandalf migration or the fixed-suite component experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1] / 'src'), str(HERE.parents[4])]

from experiments.code.shared.checkpoints import worker_lock
from experiments.code.shared.fixtures import DEFAULT_DATA
from gandalf_baseline.fixed_suite import run_suite
from gandalf_baseline.migration import Campaign, publish, run
from gandalf_baseline.upstream import external_output


def paths(parser):
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA,
                        help='published data root containing tensorflow, pytorch and gandalf subdirectories')
    parser.add_argument('--output-dir', type=Path, required=True, help='external results directory')
    parser.add_argument('--upstream-dir', type=Path, required=True, help='engine directory produced by fetch_upstream.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    migration = commands.add_parser('migration', help='two native fixed-input migration directions')
    paths(migration)
    migration.add_argument('--direction', choices=('tensorflow2pytorch', 'pytorch2tensorflow'), required=True)
    migration.add_argument('--phase', choices=('prepare', 'run'), default='run')
    migration.add_argument('--max-batches', type=int)
    migration.add_argument('--case-id', action='append', help='select one or more original case IDs')
    suite = commands.add_parser('fixed-suite', help='45 native paired tasks and coverage replay')
    paths(suite)
    suite.add_argument('--phase', choices=('prepare', 'performance', 'coverage'), default='performance')
    suite.add_argument('--repetitions', type=int)
    args = parser.parse_args()
    if args.command == 'migration':
        if args.max_batches is not None and args.max_batches < 1:
            parser.error('--max-batches must be positive')
        output = external_output(args.output_dir)
        with worker_lock(output / 'session'):
            campaign = Campaign(args.direction, args.data_dir.resolve(), output, args.upstream_dir, args.case_id)
            campaign.prepare()
            if args.phase == 'prepare':
                result = {'N': len(campaign.cases), 'direction': args.direction, 'phase': 'prepared'}
            else:
                run(campaign, args.max_batches)
                result = publish(campaign)
    else:
        if args.repetitions is not None and args.repetitions < 1:
            parser.error('--repetitions must be positive')
        result = run_suite(args.data_dir / 'gandalf', args.output_dir, args.upstream_dir, args.repetitions, args.phase)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
