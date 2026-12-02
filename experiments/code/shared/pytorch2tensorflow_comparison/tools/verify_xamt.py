"""Verify XAMT matching, bindings and intent results on the shared PT→TF cohort."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.craft_vs_xamt.pytorch2tensorflow.code.xamt_adapter import UnsupportedBinding, bind

from ..code.common import read, sha, write
from ..code.execution import run_worker
from ..code.run_experiment import MATCHERS, Campaign, next_attempt
from .durable_runner import checkpoint_retries
from .frozen_batches import shared_local_sources
from .model_relay import utc_now
from .run_batches import terminal_path
from .run_xamt import METHOD, METHODS, checked_mapping
from .verify_final import require, verify, verify_reference_runs


def verify_bindings(campaign, sources, mapping):
    counts = Counter()
    for source in sources:
        cid = source['case_id']
        terminal = read(terminal_path(campaign, METHOD, cid))
        pairs = mapping[source['source_api']]
        if not pairs:
            require(terminal['status'] == 'no_match' and not terminal['executable'],
                    f'Unexpected outcome without an XAMT match: {cid}.')
            counts['no_match_cases_checked'] += 1
            continue

        case, _, _ = campaign.fixture(source)
        rejected = []
        for pair in pairs:
            target_api = pair['candidate']['name']
            try:
                body = bind(case, pair)
            except UnsupportedBinding as exc:
                rejected.append({'candidate': target_api, 'error': str(exc)})
                continue
            execution = terminal['execution']
            path = Path(terminal['attempt']) / 'invocation' / 'target.py'
            code_sha = sha256((body + '\n').encode('utf-8')).hexdigest()
            require(terminal['target_api'] == target_api and terminal['matching'] == pair
                    and terminal['binding_rejections'] == rejected
                    and terminal['status'] == execution['status']
                    and terminal['executable'] == execution['executable']
                    and execution['code_sha256'] == code_sha and sha(path) == code_sha,
                    f'XAMT binding or actual TensorFlow invocation differs: {cid}.')
            counts['bound_invocations_checked'] += 1
            break
        else:
            require(terminal['status'] == 'unsupported_binding' and not terminal['executable']
                    and terminal['binding_rejections'] == rejected, f'Unexpected parameter-binding terminal: {cid}.')
            counts['unsupported_bindings_checked'] += 1
    return dict(counts)


def verify_xamt(campaign):
    sources = shared_local_sources(campaign)
    verification = verify(campaign, METHODS, persist=False)
    baselines = verify_reference_runs(campaign, METHODS, verification['batches'])
    preflight = read(campaign.root / 'matching_preflight.json')
    match_path = campaign.method_root(METHOD) / 'matching' / 'mapping.json'
    recorded = read(match_path)
    mapping = checked_mapping(campaign)
    matching_counts = dict(Counter('matched' if mapping[s['source_api']] else 'no_match' for s in sources))
    require(matching_counts == preflight['source_cases'], 'XAMT match coverage differs from preflight.')
    bindings = verify_bindings(campaign, sources, mapping)
    require(sum(bindings.values()) == len(sources)
            and bindings.get('no_match_cases_checked', 0) == matching_counts.get('no_match', 0),
            'XAMT matching and binding verification did not cover all frozen cases.')

    replay = next_attempt(campaign.root / 'operations' / 'xamt_matching_replay')
    replay_path = replay / 'mapping.json'
    result = run_worker(MATCHERS, [METHOD, campaign.docs_path, campaign.api_path, replay_path, '--verify-encoder'],
                        replay, campaign.protocol['seed'], 1800, campaign.protocol['matching_python'])
    require(result['exit_code'] == 0 and read(replay_path) == recorded,
            f'Could not reproduce the local XAMT matching record. See {replay}.')

    verification.update(baseline_runs=baselines, common_batch_ids_verified=True, same_intent_protocol=True,
                        matching_sha256=sha(match_path), matched_source_cases=matching_counts.get('matched', 0),
                        matching_apis_replayed=len(mapping), verified_utc=utc_now(), **bindings)
    write(campaign.root / 'final_verification.json', verification)
    return verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    with checkpoint_retries():
        print(verify_xamt(Campaign(parser.parse_args().run_name)))

