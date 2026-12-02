"""Isolated rerun of CRAFT's original PT→TF failures."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
from shutil import copyfile
import time

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code import crossprobe
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock
from experiments.pytorch2tensorflow_comparison.code.common import digest, read, sha, write
from experiments.pytorch2tensorflow_comparison.code.run_experiment import Campaign, next_attempt
from experiments.pytorch2tensorflow_comparison.tools.durable_runner import checkpoint_retries
from experiments.pytorch2tensorflow_comparison.tools.frozen_batches import run_batch
from experiments.pytorch2tensorflow_comparison.tools.intent_review import execute_review, freeze
from experiments.pytorch2tensorflow_comparison.tools.model_relay import ModelRequestError, RelayClient, serve_remaining, utc_now

from . import adapter, bindings


EXTENSION = Path(__file__).resolve().parents[1]
REFERENCE = 'pt2tf_20261124'
METHOD = 'craft'
METHODS = (METHOD,)


class RepairCampaign(Campaign):
    def __init__(self, name):
        super().__init__(name)
        self.reference = Campaign(REFERENCE)
        self.root = EXTENSION / 'results' / self.name
        self.path = self.root / 'campaign.json'
        self.protocol = read(self.path)['protocol'] if self.path.is_file() else dict(self.reference.protocol)

    def method_root(self, method):
        if method != METHOD:
            raise ValueError('This extension reruns only CRAFT.')
        return self.root / method

    @property
    def original_cases(self):
        return self.reference.method_root(METHOD) / 'case_results.json'

    def prepared(self):
        sources = super().prepared()
        scope = read(self.root / 'cohort_reference.json')
        rows = read(self.original_cases)
        failed = {r['case_id'] for r in rows if not r['S']}
        chosen = [source for source in sources if source['case_id'] in failed]
        if (sha(self.original_cases) != scope['base_case_results_sha256']
                or [s['case_id'] for s in chosen] != scope['rerun_case_ids']
                or len(sources) != scope['source_N']
                or self.protocol != self.reference.protocol or sources != self.reference.prepared()):
            raise ValueError('The failure cohort differs from the frozen original CRAFT evidence.')
        return chosen


def prepare(campaign):
    import tensorflow as tf

    reference = campaign.reference
    configuration = reference.verify_environment()
    final_path = reference.root / 'final_comparison.json'
    verification_path = reference.root / 'final_verification.json'
    verification = read(verification_path)
    if (not verification['verified'] or sha(final_path) != verification['comparison_sha256']
            or read(reference.root / 'progress.json')['phase'] != 'execution_complete'
            or read(reference.root / 'intent_review' / 'progress.json')['phase'] != 'complete'):
        raise ValueError('The parent CRAFT run must have verified final metrics.')

    original = read(campaign.original_cases)
    all_sources = reference.prepared()
    original_by_id = {r['case_id']: r for r in original}
    ids = [source['case_id'] for source in all_sources]
    parent = read(final_path)['methods'][METHOD]
    failed = [cid for cid in ids if not original_by_id[cid]['S']]
    if (len(ids) != len(original) or len(ids) != len(original_by_id)
            or set(ids) != set(original_by_id)
            or sum(row['S'] for row in original) != parent['S']
            or sum(row['P'] for row in original) != parent['P']
            or parent['N'] != len(ids) or parent['completed'] != len(ids)):
        raise ValueError('The parent case table and metric totals differ.')

    with worker_lock(campaign.root / 'batch_runner'):
        freeze(campaign.path, configuration)
        (campaign.root / 'data').mkdir(parents=True, exist_ok=True)
        files = ('source_cases.json', 'prepared.json', 'source_apis.json', 'public_docs.json', 'craft_mapping.csv')
        for name in files:
            origin = reference.root / 'data' / name
            target = campaign.root / 'data' / name
            if not target.exists():
                temporary = target.with_suffix('.copying')
                copyfile(origin, temporary)
                os.replace(temporary, target)
            if sha(origin) != sha(target):
                raise ValueError(f'Mismatched prepared snapshot: {name}.')
        freeze(campaign.root / 'cohort_reference.json', {
            'base_run': reference.name, 'base_verification_sha256': sha(verification_path),
            'base_comparison_sha256': sha(final_path), 'base_case_results_sha256': sha(campaign.original_cases),
            'source_N': len(ids), 'rerun_N': len(failed), 'rerun_case_ids': failed,
            'ordered_source_ids_sha256': digest(ids), 'base_metrics': parent,
        })
        if [r['case_id'] for r in campaign.prepared()] != failed:
            raise ValueError('Could not freeze the original failures in cohort order.')

        original_mapping, _ = reference.craft_inputs()
        targets = {source: target for source, (target, _) in bindings.RULES.items()}
        supplements = {}
        for api in sorted(set(targets.values())):
            row = crossprobe.runtime_record(tf, api)
            if not row:
                raise ValueError(f'The updated TensorFlow symbol is missing: {api}.')
            supplements[api] = row
        (EXTENSION / 'inputs').mkdir(parents=True, exist_ok=True)
        freeze(EXTENSION / 'inputs' / 'mapping_overlay.json', {
            'base_mapping_sha256': configuration['legacy_craft_mapping_sha256'],
            'tensorflow_version': tf.__version__,
            'rules': {api: {'previous': original_mapping.get(api), 'target': target}
                      for api, target in sorted(targets.items())},
        })
        freeze(EXTENSION / 'inputs' / 'target_docs.json', supplements)
        freeze(campaign.root / 'revision.json', version_record())
        freeze(campaign.root / 'dashscope_authorization.json', {
            'user_reply': '在接下来的所有实验中，我都授权把数据发送到阿里云dashscope。',
            'endpoint': campaign.protocol['base_url'], 'methods': list(METHODS),
            'model': campaign.protocol['migration_model'], 'batch_size': campaign.protocol['batch_size'],
            'usage': 'CRAFT repairs, existing bounded fuzz loop and independent six-dimension intent review',
        })
        write(campaign.root / 'progress.json', {'phase': 'prepared', 'N': len(failed), 'updated_utc': utc_now()})
        print({'original_failures': len(failed), 'unchanged_successes': parent['S'], 'native_rules': len(targets)}, flush=True)


def version_record():
    assets = ('code/adapter.py', 'code/bindings.py', 'inputs/mapping_overlay.json', 'inputs/target_docs.json')
    return {name: sha(EXTENSION / name) for name in assets}


def verify_setup(campaign):
    config = campaign.verify_environment()
    scope = read(campaign.root / 'cohort_reference.json')
    if (config != campaign.reference.verify_environment()
            or sha(campaign.reference.root / 'final_comparison.json') != scope['base_comparison_sha256']
            or sha(campaign.reference.root / 'final_verification.json') != scope['base_verification_sha256']
            or read(campaign.root / 'revision.json') != version_record()):
        raise ValueError('The source campaign or extension assets changed after preparation.')
    return campaign.prepared()


def verify_cloud(campaign):
    protocol = campaign.protocol
    probe = read(campaign.root / 'model_preflight.json')
    authorization = read(campaign.root / 'dashscope_authorization.json')
    if (authorization['methods'] != list(METHODS) or authorization['batch_size'] != protocol['batch_size']
            or authorization['model'] != protocol['migration_model'] or authorization['endpoint'] != protocol['base_url']
            or probe['endpoint'] != protocol['base_url'] or not probe['ok']
            or probe['returned_model'] != protocol['migration_model']):
        raise ValueError('The extension requires its tested and authorized fixed DashScope model.')


def migrate(campaign):
    sources = verify_setup(campaign)
    size = campaign.protocol['batch_size']
    original_mapping, docs = campaign.reference.craft_inputs()
    mapping = bindings.overlay(original_mapping)
    docs.update(read(EXTENSION / 'inputs' / 'target_docs.json'))
    with worker_lock(campaign.root / 'batch_runner'):
        (campaign.method_root(METHOD) / 'tasks').mkdir(parents=True, exist_ok=True)
        freeze(campaign.root / 'batch_plan.json', {
            'methods': list(METHODS), 'batch_size': size, 'source_N': len(sources),
            'source_candidates': len(sources), 'source_order': [s['case_id'] for s in sources],
            'base_run': campaign.reference.name, 'revision_sha256': sha(campaign.root / 'revision.json'),
            'repair_limit': campaign.protocol['craft_repair_bound'], 'fuzz_limit': campaign.protocol['craft_fuzz_bound'],
        })
        totals = {'N': len(sources), 'completed': 0, 'S': 0}
        for offset in range(0, len(sources), size):
            batch = offset // size + 1
            relay = RelayClient(campaign.name, campaign.protocol, batch, root=campaign.root, ledgers=campaign.root)
            for name in ('requests', 'replies'):
                (relay.relay / name).mkdir(parents=True, exist_ok=True)

            def execute(source):
                case, fixture, source_dir = campaign.fixture(source)
                cid = case['case_id']
                folder = campaign.method_root(METHOD) / 'tasks' / cid
                for retry in range(3):
                    attempt = next_attempt(folder)
                    attempt.mkdir()
                    try:
                        result = adapter.run(case, fixture, source_dir, attempt, campaign.protocol,
                                             mapping, docs, relay, folder / 'requests')
                    except ModelRequestError as exc:
                        if not exc.retryable or retry == 2:
                            raise
                        time.sleep(15 * (retry + 1))
                        continue
                    result.update(case_id=cid, source_api=case['source_api'], method=METHOD,
                                  attempt=str(attempt), source_sha256=source['frozen_case_sha256'])
                    write(folder / 'terminal.json', result)
                    return result

            report = run_batch(campaign, METHOD, batch, sources[offset:offset + size], totals, execute)
            if not report['complete']:
                write(campaign.root / 'progress.json', {'phase': 'batch_incomplete', 'batch': batch,
                      'N': len(sources), 'errors': report['errors'], 'updated_utc': utc_now()})
                raise RuntimeError(f'Batch {batch} has pending attempts. Completed terminals were retained.')
            group = report['methods'][METHOD]
            totals['completed'] += group['completed']
            totals['S'] += group['S']
            print(f"Batch {batch}: recovered {group['S']} of {report['N']} original failures.", flush=True)
        metrics = campaign.summarize(sources, METHODS)
        write(campaign.root / 'progress.json', {'phase': 'execution_complete', 'N': len(sources),
              'batches': batch, 'methods': metrics, 'updated_utc': utc_now()})
        print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', choices=('prepare', 'migration', 'model', 'review'))
    parser.add_argument('--run-name', default='r1')
    parser.add_argument('--batch', type=int, default=1)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive.')
    campaign = RepairCampaign(args.run_name)
    with checkpoint_retries():
        if args.worker == 'prepare':
            prepare(campaign)
        elif args.worker == 'migration':
            migrate(campaign)
        else:
            verify_setup(campaign)
            verify_cloud(campaign)
            if args.worker == 'model':
                serve_remaining(campaign.name, args.batch, root=campaign.root, ledgers=campaign.root)
            else:
                execute_review(campaign, methods=METHODS)


if __name__ == '__main__':
    main()

