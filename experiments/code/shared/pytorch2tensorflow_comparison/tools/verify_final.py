"""Recompute the complete paired PT→TF comparison from frozen evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import json

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code.crossprobe import flash_match
from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.intent import finalize_audits

from ..code.common import digest, read, sha, write
from ..code.prepare_data import inventory
from ..code.run_experiment import Campaign
from .intent_review import validated_response
from .model_relay import utc_now
from .run_batches import METHODS, terminal_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_reference_runs(campaign, methods, batches):
    baselines = list(read(campaign.root / 'cohort_reference.json')['baseline_runs'])
    intent = read(campaign.root / 'intent_review' / 'protocol.json')
    for name in baselines:
        reference = Campaign(name)
        prior_intent = read(reference.root / 'intent_review' / 'protocol.json')
        require(intent == {**prior_intent, 'run': campaign.name, 'methods': list(methods)},
                f'Intent review settings differ from {name}.')
        for batch in range(1, batches + 1):
            relative = f'batches/batch_{batch:04d}.json'
            require(read(campaign.root / relative)['source_case_ids'] == read(reference.root / relative)['source_case_ids'],
                    f'Batch {batch} differs from {name}.')
    return baselines


class RecordedModel:
    def __init__(self, protocol):
        self.protocol = protocol
        self.requests = 0

    def ask(self, model, messages, path):
        request = {'model': model, 'messages': messages, 'temperature': self.protocol['temperature'],
                   'max_tokens': self.protocol['max_output_tokens'], 'extra_body': {'enable_thinking': False}}
        ledger = read(path)
        require(ledger['status'] == 'completed' and ledger['response_model'] == model
                and ledger['request'] == request and ledger['request_sha256'] == digest(request),
                f'Recorded model request or response differs: {path}.')
        self.requests += 1
        return ledger['content']


def verify(campaign, methods=METHODS, *, persist=True, reference_sources=None):
    config = campaign.verify_environment()
    sources = campaign.prepared()
    eligible = {s['case_id']: s for s in sources}
    candidates = list(inventory(config['cases_per_api'], seed=campaign.protocol['seed']))
    source_manifest = read(campaign.root / 'data' / 'source_cases.json')
    require(config['cases_per_api'] == 3 and max(Counter(r['source_api'] for r in candidates).values()) <= 3,
            'The default three-case-per-API sampling policy was not used.')
    require([r['case_id'] for r in candidates] == [r['case_id'] for r in source_manifest],
            'The source preflight differs from the frozen default inventory.')
    prepared = read(campaign.root / 'data' / 'prepared.json')
    statuses = dict(Counter(r['source_status'] for r in source_manifest))
    full_cohort = sources if reference_sources is None else reference_sources
    require(dict(prepared['source_status_counts']) == statuses
            and [r for r in source_manifest if r['source_status'] == 'eligible'] == full_cohort,
            'The denominator disagrees with the preflight dispositions.')
    if reference_sources is not None:
        require([r for r in full_cohort if r['case_id'] in eligible] == sources,
                'The replay cohort is not an ordered subset of the original eligible cases.')
    require(read(campaign.root / 'progress.json')['phase'] == 'execution_complete', 'Migration is still incomplete.')
    directory = campaign.root / 'intent_review'
    require(read(directory / 'progress.json')['phase'] == 'complete', 'Intent review is still incomplete.')
    for source in sources:
        _, _, execution = campaign.fixture(source)
        source_trace = read(execution / 'trace.json')
        require(source_trace['framework'] == 'torch' and source_trace['executed'],
                f"Native PyTorch source execution could not be confirmed: {source['case_id']}.")
    protocol = read(directory / 'protocol.json')
    comparison_path = campaign.root / 'final_comparison.json'
    final = read(comparison_path)
    require(final['review_protocol'] == protocol and final['source_preflight'] == prepared,
            'The published result refers to a different protocol or cohort.')
    require(protocol['source_N'] == len(sources) and protocol['methods'] == list(methods)
            and set(final['methods']) == set(methods),
            'The published result does not cover the requested methods.')
    settings = protocol['model_settings']
    size = campaign.protocol['batch_size']
    summary = read(campaign.root / 'summary.json')
    outcomes = {m: {'S': set(), 'P': set()} for m in methods}
    counts = {m: Counter() for m in methods}
    calls = Counter()
    batch_count = 0

    for offset in range(0, len(sources), size):
        batch = offset // size + 1
        report = read(campaign.root / 'batches' / f'batch_{batch:04d}.json')
        frozen_ids = [s['case_id'] for s in sources[offset:offset + size]]
        require(report['complete'] and report['N'] == len(frozen_ids) and report['source_case_ids'] == frozen_ids
                and set(report['methods']) == set(methods),
                f'Batch {batch} differs from the expected 50-case partition.')
        batch_count += 1
        for method in methods:
            group = report['methods'][method]
            require([row['case_id'] for row in group['cases']] == frozen_ids and group['completed'] == len(frozen_ids),
                    f'Batch {batch} differs for {method}.')
            require(group['S'] == sum(row['S'] for row in group['cases']), 'Batch S is inconsistent.')
            for row in group['cases']:
                cid = row['case_id']
                path = terminal_path(campaign, method, cid)
                record = read(path)
                require(sha(path) == row['terminal_sha256'] and row['S'] == record['executable']
                        and record['method'] == method and record['case_id'] == cid
                        and record['source_sha256'] == eligible[cid]['frozen_case_sha256'],
                        f'Terminal hash, identity or executable flag differs for {method} {cid}.')
                if not row['S']:
                    continue
                outcomes[method]['S'].add(cid)
                execution = (record.get('selected') or record)['execution']
                trace = read(execution['trace_path'])
                require(execution['executable'] and execution['exit_code'] == 0 and trace['executed']
                        and trace['framework'] == 'tf' and sha(execution['code_path']) == execution['code_sha256'],
                        f'Native TensorFlow execution could not be confirmed for {method} {cid}.')
                packet_path = directory / 'packets' / method / f'{cid}.json'
                packet = read(packet_path)
                decision = read(directory / 'decisions' / method / f'{cid}.json')
                require(packet['terminal_sha256'] == row['terminal_sha256']
                        and digest(packet['evidence']) == packet['evidence_sha256']
                        and sha(packet_path) == decision['packet_sha256'], 'Audit packet hashes differ.')
                reviews = {}
                for lane, review in decision['reviews'].items():
                    ledger = read(review['ledger'])
                    messages = [{'role': 'system', 'content': protocol['review_prompt'] + '\n' + protocol['contexts'][lane]},
                                {'role': 'user', 'content': json.dumps(packet['evidence'], ensure_ascii=False,
                                                                      separators=(',', ':'), allow_nan=False)}]
                    request = {'model': settings['model'], 'messages': messages, 'temperature': 0,
                               'max_tokens': settings['max_output_tokens'], 'extra_body': {'enable_thinking': False}}
                    require(sha(review['ledger']) == review['ledger_sha256'] and ledger['status'] == 'completed'
                            and ledger['response_model'] == settings['model'] and ledger['request'] == request
                            and ledger['request_sha256'] == digest(request), 'Audit response does not match the assigned context.')
                    reviews[lane] = validated_response(ledger['content'], packet, packet_path, lane)
                    require(reviews[lane] == review['row'], 'Structured intent label differs from the saved model response.')
                    calls[lane] += 1
                disagreement = reviews['A']['label'] != reviews['B']['label']
                require(set(reviews) == ({'A', 'B', 'C'} if disagreement else {'A', 'B'}),
                        'A/B reviews or disagreement adjudication are missing.')
                item = {'review_id': packet['review_id'], 'audit_required': True, 'executable': True}
                decided = finalize_audits([item], [reviews['A'], reviews['B']],
                                          adjudications=[reviews['C']] if disagreement else [])[0]
                require(decided['label'] == decision['label'] and decided['counts_as_preserved'] == decision['P']
                        and decided['review_status'] == decision['review_status'], 'Final intent adjudication differs.')
                counts[method][decision['label']] += 1
                if decision['P']:
                    outcomes[method]['P'].add(cid)

    for method in methods:
        root = campaign.method_root(method)
        require({f.parent.name for f in (root / 'tasks').glob('*/terminal.json')} == set(eligible),
                f'{method} does not cover exactly the common denominator.')
        rows = read(root / 'case_results.json')
        require(len(rows) == len(eligible) and {r['case_id'] for r in rows} == set(eligible), 'Final case table is incomplete.')
        for metric in ('S', 'P'):
            require({r['case_id'] for r in rows if r[metric]} == outcomes[method][metric], 'Final case table differs from evidence.')
        metrics = final['methods'][method]
        require(metrics['N'] == metrics['completed'] == len(eligible) and metrics['intent_reviews_pending'] == 0
                and metrics['S_over_N'] == len(outcomes[method]['S']) / len(eligible)
                and metrics['intent_labels'] == dict(counts[method]) and sum(counts[method].values()) == metrics['S'],
                'Final rates, review coverage or verdict counts differ.')
        for metric in ('S', 'P'):
            require(summary[method][metric] == metrics[metric] == len(outcomes[method][metric]), 'Published metric differs from evidence.')
    verification = {'verified': True, 'source_candidates': len(candidates), 'preflight': statuses,
                    'batches': batch_count, 'source_fixtures_checked': len(sources),
                    'case_terminals_checked': len(eligible) * len(methods),
                    'audit_responses_checked_by_context': dict(calls),
                    'methods': {m: {k: len(v) for k, v in metrics.items()} for m, metrics in outcomes.items()},
                    'comparison_sha256': sha(comparison_path)}
    if methods == METHODS:
        for metric in ('S', 'P'):
            craft, flash = (outcomes[method][metric] for method in methods)
            pair = {'both': len(craft & flash), 'craft_only': len(craft - flash), 'flash_only': len(flash - craft),
                    'neither': len(eligible) - len(craft | flash)}
            pair = {k: v for k, v in pair.items() if v}
            require(final['paired_outcomes'][metric] == pair, f'Published paired {metric} counts differ.')
    if 'crossprobe_flash' in methods:
        matching = campaign.method_root('crossprobe_flash') / 'matching'
        flash_map = read(matching / 'mapping.json')
        require(flash_map['model'] == campaign.protocol['flash_matching_model']
                and flash_map['documentation_sha256'] == prepared['public_docs_sha256']
                and set(flash_map['mapping']) == {r['source_api'] for r in sources}, 'Flash matching scope differs.')
        docs = read(campaign.docs_path)['apis']
        saved_client = RecordedModel(campaign.protocol)
        for api, decision in flash_map['mapping'].items():
            request_path = matching / 'requests' / f'{digest(api)[:16]}.json'
            require(flash_match(api, docs, campaign.protocol, saved_client, request_path) == decision,
                    f'Flash mapping differs from recorded evidence: {api}.')
        verification['flash_matching_responses_checked'] = saved_client.requests
    verification['verified_utc'] = utc_now()
    if persist:
        write(campaign.root / 'final_verification.json', verification)
    return verification


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', required=True)
    print(verify(Campaign(p.parse_args().run_name)))
