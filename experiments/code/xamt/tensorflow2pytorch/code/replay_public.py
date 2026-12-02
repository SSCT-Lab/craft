"""Run the frozen XAMT adapter using the published TensorFlow source fixtures."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from checkpoint_store import atomic_json, digest, load, worker_lock
from intent import finalize_audits, read_review_csv
from run_experiment import implementation_lock
from run_full import Campaign, ROOT, method_lock, runtime_versions


FIXTURE_FILES = {
    'source.py': ('source_code_path', 'source_sha256'),
    'source.npz': ('source_inputs_path', 'source_inputs_sha256'),
    'frozen_inputs.npz': ('inputs_path', 'inputs_sha256'),
    'frozen_case.json': ('frozen_case_path', 'frozen_case_sha256'),
}


def read_cohort(dataset, case_ids, expected_count):
    with (dataset / 'source_cases.jsonl').open(encoding='utf-8') as stream:
        rows = [row for line in stream if (row := json.loads(line))['source_status'] == 'eligible']
    eligible = {row['case_id'] for row in rows}
    if len(rows) != expected_count or len(rows) != len(eligible):
        raise ValueError('Published TensorFlow source cohort differs from the protocol.')
    if not set(case_ids) <= eligible or len(case_ids) != len(set(case_ids)):
        raise ValueError('Choose distinct, eligible source case IDs.')
    return [row for row in rows if not case_ids or row['case_id'] in case_ids]


def stage_case(row, seeds, dataset, directory, archive_handles, stack):
    case_id = row['case_id']
    fixture = row['fixture']
    archive = fixture['archive']
    if (not re.fullmatch(r'tfpt-[0-9a-f]{16}', case_id)
            or not re.fullmatch(r'fixtures-\d+\.zip', archive)
            or fixture['prefix'] != f'cases/{case_id}/'
            or set(fixture['sha256']) != set(FIXTURE_FILES)):
        raise ValueError(f'Invalid published TensorFlow fixture entry: {case_id}')
    case = {
        'case_id': case_id,
        'tf_api': row['source_api'],
        'seed': row['seed'],
        'seed_index': row['seed_index'],
        'source_file': row['source_test_file'],
        'original_case': seeds[row['source_api']]['test_cases'][row['seed_index']],
        'source_preflight': {'status': 'eligible'},
    }
    if archive not in archive_handles:
        archive_handles[archive] = stack.enter_context(ZipFile(dataset / archive))
    folder = directory / case_id
    folder.mkdir(parents=True, exist_ok=True)
    for filename, (path_field, hash_field) in FIXTURE_FILES.items():
        path = folder / filename
        expected = fixture['sha256'][filename]
        if not path.exists():
            content = archive_handles[archive].read(fixture['prefix'] + filename)
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'Published fixture checksum mismatch: {case_id}/{filename}')
            temporary = path.with_suffix(path.suffix + '.tmp')
            temporary.write_bytes(content)
            temporary.replace(path)
        if digest(path) != expected:
            raise ValueError(f'Staged fixture checksum mismatch: {case_id}/{filename}')
        case[path_field], case[hash_field] = str(path), expected
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'summarize', 'status'))
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--dataset', type=Path, default=ROOT.parents[1] / 'data' / 'tensorflow')
    parser.add_argument('--mapping', type=Path, default=ROOT / 'data' / 'xamt_matching.json')
    parser.add_argument('--case-id', action='append', default=[])
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()

    output = args.run_dir.resolve()
    if args.phase == 'status':
        print(json.dumps(load(output / 'progress.json'), indent=2))
        return
    if args.max_batches is not None and args.max_batches < 1:
        parser.error('--max-batches must be positive')

    config = load(ROOT / 'configs' / 'protocol.json')
    config['method_python'] = sys.executable
    rows = read_cohort(args.dataset, args.case_id, config['source_eligible'])
    seed_path = args.dataset / 'tf_test_cases.json'
    seeds = load(seed_path)['test_cases']
    mapping = load(args.mapping)['mapping']
    settings = load(ROOT / 'configs' / 'full_execution.json')
    manifest = {
        'case_ids': [row['case_id'] for row in rows],
        'dataset': str(args.dataset.resolve()),
        'source_index_sha256': digest(args.dataset / 'source_cases.jsonl'),
        'seed_file_sha256': digest(seed_path),
        'mapping_sha256': digest(args.mapping),
        'implementation_lock': implementation_lock(),
        'method_lock': method_lock(),
        'batch_size': settings['batch_size'],
        'heartbeat_seconds': settings['heartbeat_seconds'],
        'protocol': config,
        'runtime': runtime_versions(config),
    }
    campaign_file = output / 'campaign.json'
    with worker_lock(output), ExitStack() as stack:
        if campaign_file.exists() and load(campaign_file) != manifest:
            raise ValueError('Campaign inputs or implementation changed. Use a fresh run directory.')
        if args.phase == 'summarize' and not campaign_file.is_file():
            raise ValueError('The campaign has no execution records.')
        archive_handles = {}
        cases = [stage_case(row, seeds, args.dataset, output / 'fixtures', archive_handles, stack)
                 for row in rows]
        if not campaign_file.exists():
            atomic_json(campaign_file, manifest)
        campaign = Campaign(ROOT, output, cases, mapping, config, manifest)
        if args.phase == 'run':
            campaign.run(args.max_batches)
        else:
            campaign.state = load(output / 'progress.json')['state']
            pending = load(output / 'audits.json')
            reviews = output / 'reviews.csv'
            adjudications = output / 'adjudications.json'
            finalized = finalize_audits(
                pending, read_review_csv(reviews) if reviews.is_file() else [],
                adjudications=load(adjudications) if adjudications.is_file() else None,
            )
            atomic_json(output / 'audits_finalized.json', finalized)
            print(json.dumps(campaign.aggregates(), indent=2))


if __name__ == '__main__':
    main()
