"""Replay an archived TF-to-PT target without model requests or original paths."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import tarfile

from experiments.code.shared.checkpoints import atomic_json, digest
from experiments.code.shared.fixtures import FrozenFixtures
from .fixed805 import cohort, source_case
from .fixed805_evidence import verify
from .fixed805_execution import execute, diagnostic
from .fixed805_report import result_directory


def replay(method, case_id, attempt, output):
    index, rows = cohort()
    source = next((r for r in rows if r['case_id'] == case_id), None)
    if source is None:
        raise ValueError('Unknown frozen source case')
    if output.exists():
        raise ValueError('Use a new replay directory; never overwrite campaign evidence')
    published = result_directory(method)
    archive = published / 'evidence.tar.gz'
    proof = verify(archive, published / 'evidence_manifest.json')
    prefix = f'run/cases/{case_id}'
    with tarfile.open(archive, 'r:gz') as handle:
        terminal = json.load(handle.extractfile(prefix + '/terminal.json'))
        chosen = terminal['selected_attempt'] if attempt == 'selected' else int(attempt)
        if chosen is None:
            raise ValueError('This case has no returned generated target')
        member = prefix + f'/attempt_{chosen}/target/target.py'
        try:
            body = handle.extractfile(member).read().decode('utf-8')
        except KeyError as exc:
            raise ValueError('The selected attempt has no parsed target program') from exc
    if not body.endswith('\n'):
        raise ValueError('Archived target does not match the frozen writer format')
    fixture = output / 'fixture'
    with FrozenFixtures(index.parent) as frozen:
        frozen.extract(source, fixture)
    case = source_case(source, fixture)
    source_execution = execute('tf', case, fixture, output / 'source', 60)
    # execute appends exactly one newline; preserve the archived target bytes.
    result = execute('torch', case, fixture, output / 'target', 60, body=body[:-1])
    numeric = (diagnostic(output / 'source', output / 'target', {'atol': 1e-5, 'rtol': 1e-5})
               if result['executable'] and source_execution['executable'] else {'agrees': None})
    record = {'kind': 'offline_target_replay_not_new_generation_campaign', 'method': method,
              'direction': 'tensorflow2pytorch', 'case_id': case_id, 'attempt': chosen,
              'source_execution': source_execution, 'execution': result,
              'numeric_diagnostic': numeric, 'numeric_diagnostic_is_P': False,
              'LLM_requests': 0, 'original_results_modified': False,
              'evidence_archive_sha256': proof['archive_sha256'],
              'replayed_code_sha256': digest(output / 'target/target.py'),
              'versions': {name: importlib.metadata.version(name) for name in ('tensorflow', 'torch', 'numpy')},
              'platform': platform.platform()}
    atomic_json(output / 'replay.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['dllens', 'mirrorfuzz'], required=True)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--attempt', choices=['selected', '1', '2'], default='selected')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.method, args.case_id, args.attempt, args.output.resolve())
    print(json.dumps({'case_id': result['case_id'], 'attempt': result['attempt'],
                      'status': result['execution']['status'], 'LLM_requests': 0}))


if __name__ == '__main__':
    main()
