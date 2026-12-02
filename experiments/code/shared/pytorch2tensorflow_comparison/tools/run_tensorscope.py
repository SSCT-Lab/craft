"""Run TensorScope on the same frozen PT→TF batches as the earlier methods."""
from __future__ import annotations

import argparse

from ..code.common import digest, read
from ..code.run_experiment import Campaign
from .durable_runner import checkpoint_retries
from .frozen_batches import run_local_batches, shared_local_sources
from .intent_review import execute_review


METHOD = 'tensorscope'
METHODS = (METHOD,)


def shared_sources(campaign):
    sources = shared_local_sources(campaign)
    environment = read(campaign.root / 'environment_preflight.json')
    if not environment['passed'] or environment['protocol_sha256'] != digest(campaign.protocol):
        raise ValueError('The TensorScope run does not match the prepared runtime protocol.')
    return sources


def run_migration(campaign):
    sources = shared_sources(campaign)

    def execute(source):
        return campaign.run_case(METHOD, source)

    method_plan = {key: campaign.protocol[key]
                   for key in ('onnx_opset', 'conversion_timeout_seconds', 'execution_timeout_seconds')}
    run_local_batches(campaign, METHOD, sources, execute, method_plan)


def run_review(campaign):
    shared_sources(campaign)
    authorization = read(campaign.root / 'dashscope_authorization.json')
    probe = read(campaign.root / 'model_preflight.json')
    protocol = campaign.protocol
    if (authorization['methods'] != list(METHODS) or authorization['batch_size'] != protocol['batch_size']
            or authorization['model'] != protocol['migration_model'] or authorization['endpoint'] != protocol['base_url']
            or not probe['ok'] or probe['returned_model'] != protocol['migration_model']):
        raise ValueError('TensorScope review requires the tested and authorized DashScope protocol.')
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

