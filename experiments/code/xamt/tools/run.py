"""Execute XAMT on published frozen inputs and summarize reviewed outcomes."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys

from experiments.code.shared.checkpoints import Store, atomic_json, digest, json_digest, load, worker_lock
from experiments.code.shared.execution import execute_target
from experiments.code.shared.fixtures import DEFAULT_DATA, FrozenFixtures, tensorflow_case
from experiments.code.shared.intent import build_audit_record, export_audit_csv, finalize_audits, read_review_csv

from ..src import pytorch_to_tensorflow, tensorflow_to_pytorch


METHOD = Path(__file__).resolve().parents[1]
CONFIG = METHOD / 'config' / 'protocol.json'


def run_forward(case, pairs, attempt, config):
    if not pairs:
        return {'status': 'no_match', 'executable': False}, None
    job = pairs[0]
    try:
        program = tensorflow_to_pytorch.render_target(case, job['reference'], job['canonical_parameter_alignment'])
    except tensorflow_to_pytorch.UnsupportedAdaptation as exc:
        return {'status': 'unsupported_binding', 'executable': False, 'reason': str(exc)}, None
    execution = execute_target(
        program, attempt / 'execution', python_executable=sys.executable,
        timeout_seconds=config['execution_timeout_seconds'], seed=case['seed'],
        expected_api=None if job['reference'].get('kind') == 'class' else job['target_api'],
    )
    if execution.get('runner_error'):
        raise RuntimeError(f"Unable to start PyTorch worker for {case['case_id']}")
    audit = build_audit_record(case, 'xamt', execution) if execution['executable'] else None
    if audit:
        audit['method_target_api'] = job['target_api']
    return {'status': 'completed', 'executable': execution['executable'], 'execution': execution}, audit


def run_reverse(case, pairs, fixture, attempt, config):
    result = pytorch_to_tensorflow.run(case, fixture, fixture, attempt, config, pairs)
    if not result['executable']:
        return result, None
    evidence = {**case, 'tf_api': case['source_api'], 'source_code_path': str(fixture / 'source.py'),
                'inputs_path': str(fixture / 'inputs.npz'), 'source_preflight': {'status': 'eligible'},
                'original_case': {'description': 'FreeFuzz argVS sample with frozen arguments',
                                  'arguments': case['argument_values']}}
    execution = result['execution']
    audit = build_audit_record(evidence, 'xamt', {**execution, 'expected_api': result['target_api']},
                               execution['code_path'])
    audit['frozen_case_path'] = str(fixture / 'frozen_case.json')
    audit['execution_path'] = str(attempt / 'invocation' / 'execution.json')
    return result, audit


def case_fingerprint(campaign_sha256, case_id):
    return json_digest({'campaign_sha256': campaign_sha256, 'case_id': case_id})


def summarize(store, manifest):
    campaign_sha256 = json_digest(manifest)
    rows = [store.read(case_id, case_fingerprint(campaign_sha256, case_id)) for case_id in manifest['ids']]
    completed = [row for row in rows if row is not None]
    audits = [row['audit'] for row in completed if row['audit']]
    reviews = store.root / 'reviews.csv'
    adjudications = store.root / 'adjudications.json'
    finalized = finalize_audits(audits, read_review_csv(reviews) if reviews.is_file() else [],
                                adjudications=load(adjudications) if adjudications.is_file() else None)
    export_audit_csv(audits, store.root / 'reviews_template.csv')
    atomic_json(store.root / 'audits.json', finalized)
    n = len(rows)
    s = sum(row['record']['executable'] for row in completed)
    p = sum(row['counts_as_preserved'] for row in finalized)
    pending = sum(row['review_status'] in {'pending', 'disagreement'} for row in finalized)
    complete = len(completed) == n
    summary = {'N': n, 'completed': len(completed), 'S': s, 'S/N': s / n if complete else None,
               'P': p if complete and not pending else None, 'P_reviewed': p, 'pending_intent_reviews': pending}
    atomic_json(store.root / 'summary.json', summary)
    return summary


def run(args, store):
    config = load(CONFIG)
    forward = args.direction == 'tf2pt'
    data = args.data_root.resolve() / ('tensorflow' if forward else 'pytorch')
    seed_path = data / 'tf_test_cases.json' if forward else None
    seeds = load(seed_path) if seed_path else None
    mapping_payload = load(args.mapping)
    if forward == (mapping_payload.get('direction') == 'pytorch2tensorflow'):
        raise ValueError('Mapping direction does not match the selected execution direction.')
    mapping = mapping_payload['mapping']
    with FrozenFixtures(data) as fixtures:
        eligible = [row for row in fixtures.rows if row['source_status'] == 'eligible']
        eligible_ids = {row['case_id'] for row in eligible}
        if len(eligible) != config['source_eligible'][args.direction]:
            raise ValueError('Published source count differs from the XAMT protocol.')
        if len(args.case_id) != len(set(args.case_id)) or not set(args.case_id) <= eligible_ids:
            raise ValueError('Choose distinct source-executable case IDs.')
        rows = [row for row in eligible if not args.case_id or row['case_id'] in args.case_id]
        manifest = {
            'direction': args.direction, 'ids': [row['case_id'] for row in rows], 'source_root': str(data),
            'source_index_sha256': digest(data / 'source_cases.jsonl'),
            'source_seeds_sha256': digest(seed_path) if seed_path else None,
            'mapping_sha256': digest(args.mapping), 'config_sha256': digest(CONFIG),
            'interpreter': sys.executable,
            'runtime': {name: version(name) for name in ('numpy', 'torch', 'tensorflow')},
            'code': {path.relative_to(METHOD).as_posix(): digest(path)
                     for path in [Path(__file__), *sorted((METHOD / 'src').glob('*.py'))]},
        }
        campaign_file = store.root / 'campaign.json'
        if campaign_file.exists() and load(campaign_file) != manifest:
            raise ValueError('Campaign data or code changed. Specify a new output directory.')
        if not campaign_file.exists():
            atomic_json(campaign_file, manifest)
        campaign_sha256 = json_digest(manifest)
        newly_completed = 0
        for row in rows:
            case_id = row['case_id']
            fingerprint = case_fingerprint(campaign_sha256, case_id)
            if store.read(case_id, fingerprint):
                continue
            attempts = store.task_dir(case_id) / 'attempts'
            attempt = attempts / f'{len(list(attempts.iterdir())) + 1:04d}' if attempts.is_dir() else attempts / '0001'
            attempt.mkdir(parents=True, exist_ok=False)
            fixture = attempt / 'fixture'
            fixtures.extract(row, fixture)
            pairs = mapping.get(row['source_api'], [])
            if forward:
                record, audit = run_forward(tensorflow_case(row, seeds, fixture), pairs, attempt, config)
            else:
                record, audit = run_reverse(load(fixture / 'frozen_case.json'), pairs, fixture, attempt, config)
            record.update(case_id=case_id, source_api=row['source_api'], method='xamt', terminal=True)
            receipts = [store.receipt(path) for path in sorted(attempt.rglob('*')) if path.is_file()]
            store.commit(case_id, fingerprint, record, audit, receipts)
            newly_completed += 1
            if args.limit == newly_completed:
                break
    return summarize(store, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    migrate = commands.add_parser('run')
    migrate.add_argument('--direction', choices=('tf2pt', 'pt2tf'), required=True)
    migrate.add_argument('--mapping', type=Path, required=True)
    migrate.add_argument('--data-root', '--data', type=Path, default=DEFAULT_DATA)
    migrate.add_argument('--case-id', action='append', default=[])
    migrate.add_argument('--limit', type=int)
    for command in (migrate, commands.add_parser('summarize'), commands.add_parser('status')):
        command.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'status':
        result = load(args.output_dir / 'summary.json')
    else:
        if args.command == 'run' and args.limit is not None and args.limit < 1:
            parser.error('--limit must be positive')
        with worker_lock(args.output_dir):
            store = Store(args.output_dir)
            result = run(args, store) if args.command == 'run' else summarize(store, load(store.root / 'campaign.json'))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
