"""Run XAMT on the same frozen PT→TF batches as the earlier methods."""
from __future__ import annotations

import argparse

from ..code.common import read, sha
from ..code.run_experiment import Campaign
from .durable_runner import checkpoint_retries
from .frozen_batches import run_local_batches, shared_local_sources
from .intent_review import execute_review


METHOD = 'xamt'
METHODS = (METHOD,)


def checked_mapping(campaign):
    preflight = read(campaign.root / 'matching_preflight.json')
    path = campaign.method_root(METHOD) / 'matching' / 'mapping.json'
    if sha(path) != preflight['matching_sha256']:
        raise ValueError('The local XAMT matching record changed after preflight.')
    result = read(path)
    if (result['model'] != 'all-MiniLM-L6-v2' or result['direction'] != 'pytorch2tensorflow'
            or result['fresh_encoder_check'] is None or result['fresh_encoder_check'] != preflight['fresh_encoder_check']):
        raise ValueError('The XAMT model and its live encoder check do not match the prepared run.')
    return campaign.prepare_matcher(METHOD)


def run_migration(campaign):
    sources = shared_local_sources(campaign)
    mapping = checked_mapping(campaign)
    preflight = read(campaign.root / 'matching_preflight.json')

    def execute(source):
        return campaign.run_case(METHOD, source, mapping=mapping)

    method_plan = {'matching_sha256': preflight['matching_sha256'], 'model': preflight['model'],
                   'execution_timeout_seconds': campaign.protocol['execution_timeout_seconds']}
    run_local_batches(campaign, METHOD, sources, execute, method_plan)


def run_review(campaign):
    shared_local_sources(campaign)
    authorization = read(campaign.root / 'dashscope_authorization.json')
    probe = read(campaign.root / 'model_preflight.json')
    protocol = campaign.protocol
    if (authorization['methods'] != list(METHODS) or authorization['batch_size'] != protocol['batch_size']
            or authorization['model'] != protocol['migration_model'] or authorization['endpoint'] != protocol['base_url']
            or probe['endpoint'] != protocol['base_url'] or not probe['ok']
            or probe['returned_model'] != protocol['migration_model']):
        raise ValueError('XAMT review requires the tested and authorized DashScope protocol.')
    execute_review(campaign, methods=METHODS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', choices=('migration', 'review'))
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    with checkpoint_retries():
        if args.worker == 'migration':
            run_migration(campaign)
        else:
            run_review(campaign)

