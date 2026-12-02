"""Rerun the 45-task fixed-suite experiment from the published frozen data."""
from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path, PurePosixPath
import re
import shutil

import formal_campaign_v2 as engine
from fixed_common import BASE, REPO, SUITE, read, sha, verify_sources, write


BASE_PROTOCOL = BASE / 'configs/formal_protocol_v2_20261107.json'
AMENDMENT = BASE / 'configs/formal_accounting_amendment_20261107.json'
COVERAGE_SCOPE = BASE / 'configs/fixed_coverage_scope.json'
PUBLISHED = REPO / 'experiments/data/gandalf'


def hydrate(source, config):
    lock = source / 'lock.json'
    if sha(lock) != config['suite_lock_sha256']:
        raise ValueError(f'Wrong fixed-suite lock: {lock}')
    files = {**read(lock)['files'], 'lock.json': sha(lock)}
    for rel, expected in files.items():
        origin = source / rel
        target = SUITE / rel
        if sha(origin) != expected:
            raise ValueError(f'Frozen artifact checksum mismatch: {origin}')
        if target.exists():
            if sha(target) != expected:
                raise ValueError(f'Existing local artifact differs from the frozen data: {target}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)


def protocol():
    config = read(BASE_PROTOCOL)
    if sha(SUITE / 'lock.json') != config['suite_lock_sha256']:
        raise ValueError('Fixed-suite data lock has changed')
    for path, expected in read(SUITE / 'lock.json')['files'].items():
        if sha(SUITE / path) != expected:
            raise ValueError(f'Fixed-suite data has changed: {path}')
    if sha(COVERAGE_SCOPE) != config['coverage_scope_sha256']:
        raise ValueError('Coverage scope reference has changed')
    if verify_sources() != config['gandalf_sources']:
        raise ValueError('The frozen CRAFT comparator or Gandalf compatibility code has changed')
    amendment = read(AMENDMENT)
    if sha(BASE_PROTOCOL) != amendment['base_protocol_sha256']:
        raise ValueError('The protocol does not match the accounting amendment')
    config['limits']['campaign_requests'] = amendment['combined_request_cap']
    config['limits']['campaign_accounted_tokens'] = amendment['new_combined_token_cap']
    config['reproduction'] = {
        'mode': 'new_ten_pair_run',
        'historical_protocol_sha256': sha(BASE_PROTOCOL),
        'accounting_amendment_sha256': sha(AMENDMENT),
        'runner_sha256': sha(Path(__file__)),
        'auxiliary_sha256': {name: sha(BASE / 'tools' / name) for name in config['auxiliary_sha256']},
    }
    return config


def local_coverage_scope(path):
    scope = read(COVERAGE_SCOPE)
    for package, files in scope['groups'].items():
        module = 'torch' if package == 'pytorch' else package
        spec = find_spec(module)
        if spec is None or spec.origin is None:
            raise ValueError(f'Install the experiment version of {module} before measuring coverage')
        root = Path(spec.origin).parent
        for record in files:
            relative = PurePosixPath(record['path'].replace('\\', '/')).parts
            filename = root.joinpath(*relative[relative.index('site-packages') + 2:])
            if not filename.is_file() or sha(filename) != record['sha256']:
                raise ValueError(f'Installed coverage source differs from the locked file: {filename}')
            record['path'] = str(filename)
    write(path, scope)


def summarize(root, config):
    outcomes = {}
    for method, key in (('craft', 'initial'), ('craft', 'final'), ('gandalf', 'final')):
        rows = []
        for repetition in range(1, config['repetitions'] + 1):
            folder = root / f'rep_{repetition:02d}_{method}'
            done = read(folder / 'completed.json')
            terms = [read(folder / file) for file in done['terminal_files']]
            if [term['case_id'] for term in terms] != config['case_ids']:
                raise ValueError(f'Unexpected fixed-suite task order: {folder}')
            rows.extend(term[key] for term in terms)
        results = {name: sum(row[name] for row in rows)
                   for name in ['construct', 'pair_exec', 'pair_match', 'reference_match']}
        label = f'{method}_{key}' if method == 'craft' else method
        outcomes[label] = {'N': len(rows), **results,
                           'reference_success_rate': results['reference_match'] / len(rows),
                           'conditional_reference_rate': (results['reference_match'] / results['pair_exec']
                                                          if results['pair_exec'] else None)}
    write(root / 'reproduction_summary.json', outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'performance', 'coverage', 'summarize'), required=True)
    parser.add_argument('--run-name', default='fixed_suite_reproduction')
    parser.add_argument('--dataset-dir', type=Path, default=PUBLISHED)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', args.run_name):
        parser.error('Use a short run name containing letters, numbers, underscores or hyphens')
    root = BASE / 'results' / args.run_name
    if args.phase == 'prepare':
        hydrate(args.dataset_dir, read(BASE_PROTOCOL))
    config = protocol()
    active_protocol = root / 'portable_protocol.json'
    if args.phase == 'prepare':
        if not active_protocol.exists():
            write(active_protocol, config)
        print(f'Verified {config["N"]} frozen tasks and both source trees.')
    if read(active_protocol) != config:
        raise ValueError('The prepared portable protocol has changed')
    engine.ROOT = root
    engine.CONFIG = active_protocol
    engine.verify_config = lambda: config
    if args.phase == 'performance':
        if not os.environ.get('DASHSCOPE_API_KEY', '').strip():
            parser.error('Set DASHSCOPE_API_KEY before running CRAFT model-assisted repairs')
        engine.run()
    elif args.phase == 'coverage':
        path = root / 'coverage_scope.json'
        local_coverage_scope(path)
        os.environ['CRAFT_GANDALF_COVERAGE_SCOPE'] = str(path)
        engine.replay()
    elif args.phase == 'summarize':
        summarize(root, config)


if __name__ == '__main__':
    main()
