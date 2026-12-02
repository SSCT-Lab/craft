"""Run the preflighted PT→TF BERT campaign on the shared frozen batches."""
from __future__ import annotations

import argparse
import time

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import worker_lock

from ..code.common import digest, read, sha, write
from ..code.run_experiment import Campaign
from .durable_runner import checkpoint_retries
from .frozen_batches import run_batch as run_frozen_batch
from .intent_review import execute_review, freeze
from .model_relay import ModelRequestError, RelayClient, utc_now


METHOD = 'crossprobe_bert'
METHODS = (METHOD,)


def shared_sources(campaign):
    config = campaign.verify_environment()
    cohort = read(campaign.root / 'cohort_reference.json')
    reference = Campaign(cohort['reference_run'])
    sources = campaign.prepared()
    ids = [source['case_id'] for source in sources]
    mongo = read(campaign.root / 'mongo_preflight.json')
    probe = read(campaign.root / 'model_preflight.json')
    authorization = read(campaign.root / 'dashscope_authorization.json')
    protocol = campaign.protocol
    if (config['kind'] != 'experiment' or config['cases_per_api'] != 3 or config['picks'] is not None
            or protocol != reference.protocol or not mongo['matches_snapshot']
            or mongo['live_sha256'] != config['source_snapshot_sha256']
            or not probe['ok'] or probe['returned_model'] != protocol['migration_model']
            or probe['endpoint'] != protocol['base_url']
            or authorization['methods'] != list(METHODS) or authorization['model'] != protocol['migration_model']
            or authorization['batch_size'] != protocol['batch_size'] or authorization['endpoint'] != protocol['base_url']):
        raise ValueError('The BERT run does not match the prepared protocol and authorization.')
    if (cohort['N'] != len(ids) or cohort['ordered_case_ids_sha256'] != digest(ids)
            or cohort['source_cases_sha256'] != sha(campaign.root / 'data' / 'source_cases.json')
            or cohort['prepared_sha256'] != sha(campaign.root / 'data' / 'prepared.json')
            or cohort['reference_comparison_sha256'] != sha(reference.root / 'final_comparison.json')
            or cohort['reference_verification_sha256'] != sha(reference.root / 'final_verification.json')
            or sources != reference.prepared()):
        raise ValueError('The BERT source cohort differs from the completed CRAFT/Flash run.')
    return sources


def run_batch(campaign, batch, sources, totals, mapping, docs):
    client = RelayClient(campaign.name, campaign.protocol, batch)
    # Create shared directories once before case workers start writing requests.
    for folder in ('requests', 'replies'):
        (client.relay / folder).mkdir(parents=True, exist_ok=True)

    def execute(source):
        for attempt in range(3):
            try:
                return campaign.run_case(METHOD, source, mapping, docs, client)
            except ModelRequestError as exc:
                if not exc.retryable or attempt == 2:
                    raise
                time.sleep(15 * (attempt + 1))

    return run_frozen_batch(campaign, METHOD, batch, sources, totals, execute)


def run_migration(campaign):
    sources = shared_sources(campaign)
    size = campaign.protocol['batch_size']
    with worker_lock(campaign.root / 'batch_runner'):
        (campaign.method_root(METHOD) / 'tasks').mkdir(parents=True, exist_ok=True)
        mapping_path = campaign.method_root(METHOD) / 'matching' / 'mapping.json'
        matching_sha256 = read(campaign.root / 'matching_preflight.json')['matching_sha256']
        if sha(mapping_path) != matching_sha256:
            raise ValueError('The local BERT matching result changed after preflight.')
        mapping = campaign.prepare_matcher(METHOD)
        docs = read(campaign.docs_path)['apis']
        prepared = read(campaign.root / 'data' / 'prepared.json')
        freeze(campaign.root / 'batch_plan.json', {
            'methods': list(METHODS), 'batch_size': size, 'source_N': len(sources),
            'source_candidates': prepared['source_count'], 'source_order': [r['case_id'] for r in sources],
            'documentation_sha256': prepared['public_docs_sha256'], 'matching_sha256': matching_sha256,
            'source_manifest_sha256': prepared['source_cases_sha256'],
        })
        totals = {'N': len(sources), 'completed': 0, 'S': 0}
        for offset in range(0, len(sources), size):
            batch = offset // size + 1
            report = run_batch(campaign, batch, sources[offset:offset + size], totals, mapping, docs)
            if not report['complete']:
                write(campaign.root / 'progress.json', {'phase': 'batch_incomplete', 'batch': batch,
                      'N': len(sources), 'errors': report['errors'], 'updated_utc': utc_now()})
                raise RuntimeError(f'Batch {batch} has pending attempts. Completed terminals were retained.')
            group = report['methods'][METHOD]
            totals['completed'] += group['completed']
            totals['S'] += group['S']
            print(f"Batch {batch} saved. S={group['S']} of {report['N']}.", flush=True)
        metrics = campaign.summarize(sources, METHODS)
        write(campaign.root / 'progress.json', {'phase': 'execution_complete', 'N': len(sources),
              'batches': batch, 'methods': metrics, 'updated_utc': utc_now()})
        print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', choices=('migration', 'review'))
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    with checkpoint_retries():
        if args.worker == 'migration':
            run_migration(campaign)
        else:
            shared_sources(campaign)
            execute_review(campaign, methods=METHODS)


if __name__ == '__main__':
    main()

