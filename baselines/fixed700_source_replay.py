"""Verify native local source execution without altering the published cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load, worker_lock
from experiments.code.shared.reverse.execution import diagnostic, execute
from .fixed700 import cohort, freeze, source_case


def one(row, fixtures, output):
    fixture = fixtures / row['case_id']
    for name, expected in row['fixture']['sha256'].items():
        if digest(fixture / name) != expected:
            raise ValueError('Changed frozen source member')
    directory = output / 'cases' / row['case_id']
    terminal = directory / 'result.json'
    if terminal.exists():
        return load(terminal)
    case = source_case(row, fixture)
    execution = execute('torch', case, fixture, directory / 'source', 60)
    numeric = diagnostic(fixture, directory / 'source', {'atol': 1e-5, 'rtol': 1e-5}) if execution['executable'] else {'agrees': None}
    value = {'case_id': row['case_id'], 'source_api': row['source_api'], 'execution': execution,
             'numeric_vs_archive': numeric, 'not_a_target_baseline_result': True}
    atomic_json(terminal, value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    with worker_lock(args.output):
        index, rows = cohort()
        freeze(args.output / 'protocol.json', {'source_index_sha256': digest(index), 'workers': 2,
                                              'atol': 1e-5, 'rtol': 1e-5, 'timeout': 60,
                                              'script_sha256': digest(Path(__file__))})
        records = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(one, row, args.fixtures.resolve(), args.output) for row in rows]
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 100 == 0: print(f'Source replay {len(records)}/700', flush=True)
        result = {'N': 700, 'completed': len(records), 'native_source_executed': sum(r['execution']['executable'] for r in records),
                  'numeric_agrees_with_archive': sum(r['numeric_vs_archive'].get('agrees') is True for r in records),
                  'status_counts': dict(Counter(r['execution']['status'] for r in records)),
                  'cohort_or_target_outcomes_modified': False}
        atomic_json(args.output / 'summary.json', result)
        atomic_json(args.output / 'case_results.json', sorted(records, key=lambda r: r['case_id']))
        print(result, flush=True)


if __name__ == '__main__': main()
