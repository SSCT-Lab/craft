"""Verify BERT matching, migration and intent review against the shared PT→TF evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ..code.common import read, sha, write
from ..code.execution import run_worker
from ..code.llm import ModelResponseError, python_response, translation_messages
from ..code.run_experiment import MATCHERS, Campaign, next_attempt
from .durable_runner import checkpoint_retries
from .model_relay import utc_now
from .run_batches import terminal_path
from .run_bert import METHOD, METHODS, shared_sources
from .verify_final import RecordedModel, require, verify


def verify_requests(campaign, sources, mapping):
    saved = RecordedModel(campaign.protocol)
    docs = read(campaign.docs_path)['apis']
    for source in sources:
        cid = source['case_id']
        path = terminal_path(campaign, METHOD, cid)
        result = read(path)
        decision = mapping[source['source_api']]
        require(result['matching'] == decision, f'BERT matching decision differs for {cid}.')
        requests = path.parent / 'requests'
        api = decision['target_api']
        if not api:
            require(result['status'] == 'screened_out' and not result['executable']
                    and not list(requests.glob('*.json')), f'Unexpected work on a screened-out seed: {cid}.')
            continue
        request = requests / 'translation.json'
        require(list(requests.glob('*.json')) == [request], f'Expected a single translation ledger for {cid}.')
        case, fixture, _ = campaign.fixture(source)
        program = (fixture / 'source.py').read_text(encoding='utf-8')
        messages = translation_messages(case, program, api, docs,
                                        'CrossProbe: use the screened API and documentation for one translation.')
        raw = saved.ask(campaign.protocol['migration_model'], messages, request)
        try:
            body = python_response(raw)
        except ModelResponseError:
            require(result['status'] == 'invalid_model_output' and not result['executable'],
                    f'The recorded response differs from the invalid-output terminal: {cid}.')
        else:
            code_path = Path(result['attempt']) / 'translation' / 'target.py'
            code_sha = sha256((body + '\n').encode('utf-8')).hexdigest()
            require(result['target_api'] == api and result['execution']['code_sha256'] == code_sha
                    and sha(code_path) == code_sha, f'The target differs from the actual Qwen response: {cid}.')
    return saved.requests


def verify_bert(campaign):
    sources = shared_sources(campaign)
    verification = verify(campaign, METHODS, persist=False)
    cohort = read(campaign.root / 'cohort_reference.json')
    reference = Campaign(cohort['reference_run'])
    intent = read(campaign.root / 'intent_review' / 'protocol.json')
    prior_intent = read(reference.root / 'intent_review' / 'protocol.json')
    require(intent == {**prior_intent, 'run': campaign.name, 'methods': list(METHODS)},
            'The original six-dimension review protocol was not preserved.')
    for batch in range(1, verification['batches'] + 1):
        relative = Path('batches') / f'batch_{batch:04d}.json'
        require(read(campaign.root / relative)['source_case_ids'] == read(reference.root / relative)['source_case_ids'],
                f'Batch {batch} differs from the original paired cohort.')

    map_path = campaign.method_root(METHOD) / 'matching' / 'mapping.json'
    recorded_mapping = read(map_path)
    mapping = campaign.prepare_matcher(METHOD)
    preflight = read(campaign.root / 'matching_preflight.json')
    require(sha(map_path) == preflight['matching_sha256'] and recorded_mapping['checkpoint'] == 'local_finetuned_bert_v3'
            and recorded_mapping['forward_calibration_reused'], 'Unexpected BERT checkpoint or matching output.')
    statuses = dict(Counter(mapping[source['source_api']]['status'] for source in sources))
    require(statuses == preflight['source_cases'], 'The BERT preflight screening counts differ.')
    requests = verify_requests(campaign, sources, mapping)
    require(requests == statuses.get('matched', 0), 'BERT translation coverage differs from local matching.')

    replay = next_attempt(campaign.root / 'operations' / 'bert_matching_replay')
    replay_map = replay / 'mapping.json'
    replay_exec = run_worker(MATCHERS, [METHOD, campaign.docs_path, campaign.api_path, replay_map],
                             replay, campaign.protocol['seed'], 1800, campaign.protocol['matching_python'])
    require(replay_exec['exit_code'] == 0 and read(replay_map) == recorded_mapping,
            f'Could not reproduce local BERT matching. See {replay}.')
    verification.update(reference_run=reference.name, common_batch_ids_verified=True,
                        bert_matching_apis_replayed=len(mapping), matched_cases=statuses.get('matched', 0),
                        translation_responses_checked=requests, same_intent_protocol=True, verified_utc=utc_now())
    write(campaign.root / 'final_verification.json', verification)
    return verification


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    with checkpoint_retries():
        print(verify_bert(Campaign(parser.parse_args().run_name)))

