"""Verify and, when authorized, send the public API-documentation matching prompts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code.crossprobe import runtime_record

from ..code.common import API_NAME, read, sha, write
from ..code.llm import Qwen
from ..code.run_experiment import Campaign
from .model_relay import utc_now
from .run_batches import FlashDecisions


def verified_messages(campaign):
    import tensorflow as tf
    import torch

    inputs = read(campaign.root / 'first_batch_inputs.json')
    if inputs['documentation_sha256'] != sha(campaign.docs_path):
        raise ValueError('Flash documentation fingerprint changed.')
    docs, approved, rejected = {}, {}, {}
    for row in inputs['flash']:
        api = row['source_api']
        if 'draft' not in row:
            continue
        if sha(row['draft']) != row['sha256']:
            raise ValueError(f'Flash draft version changed for {api}.')
        draft = read(row['draft'])
        text = draft['messages'][0]['content']
        prefix, delimiter, payload = text.partition('\nDocs: ')
        context = json.loads(payload) if delimiter else {}
        targets = prefix.rsplit('\nTargets: ', 1)[-1]
        target_names = json.loads(targets)
        if (draft['model'] != 'qwen-flash' or len(draft['messages']) != 1
                or draft['messages'][0]['role'] != 'user' or len(target_names) > 12
                or set(context) != {api, *target_names} or any(not name.startswith('tf.') for name in target_names)):
            rejected[api] = ['unexpected prompt schema']
            continue
        differences = []
        for name, value in context.items():
            if name not in docs:
                root = torch if name.startswith('torch.') else tf
                docs[name] = runtime_record(root, name) if API_NAME.fullmatch(name) else None
            record = docs[name]
            if not record or value != {'signature': record['signature'], 'doc': record['doc'][:1100]}:
                differences.append(name)
        if differences:
            rejected[api] = differences
        else:
            approved[api] = draft['messages']
    write(campaign.root / 'first_batch_flash_public_check.json', {
        'endpoint': campaign.protocol['base_url'], 'model': 'qwen-flash', 'source_cases_in_batch': inputs['N'],
        'validated_source_apis': sorted(approved), 'validation_failures': rejected,
        'comparison': 'Each excerpt and signature matches its installed public framework callable.',
        'checked_utc': utc_now(),
    })
    return approved


class VerifiedFlashClient:
    def __init__(self, protocol, approved):
        allowed = protocol['base_url'] == 'https://dashscope.aliyuncs.com/compatible-mode/v1'
        if not allowed or protocol['flash_matching_model'] != 'qwen-flash':
            raise ValueError('Unexpected Flash endpoint or model.')
        key_name = protocol['key_environment']
        if not os.environ.get(key_name) and os.environ.get('DASHSCOPE_API_KEY'):
            os.environ[key_name] = os.environ['DASHSCOPE_API_KEY']
        self.client = Qwen(protocol)
        self.approved = [approved[api] for api in sorted(approved)]

    def ask(self, model, messages, path):
        if model != 'qwen-flash' or messages not in self.approved:
            raise ValueError('Request differs from the verified public API prompts.')
        return self.client.ask(model, messages, path)


def run(campaign, approved):
    docs = read(campaign.docs_path)['apis']
    matcher = FlashDecisions(campaign, docs, VerifiedFlashClient(campaign.protocol, approved))
    outcomes = {}
    result_path = campaign.root / 'first_batch_flash.json'
    with ThreadPoolExecutor(max_workers=3) as pool:
        for api, result in zip(approved, pool.map(matcher.get, approved)):
            outcomes[api] = result
            write(result_path, {'completed_apis': len(outcomes), 'expected_public_apis': len(approved),
                                'statuses': dict(Counter(row['status'] for row in outcomes.values())),
                                'outcomes': outcomes, 'updated_utc': utc_now()})
    print({key: value for key, value in read(result_path).items() if key != 'outcomes'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args()
    campaign = Campaign(args.run_name)
    approved = verified_messages(campaign)
    print(f'{len(approved)} public Flash prompts verified.', flush=True)
    if args.send and approved:
        run(campaign, approved)
