"""Reconcile physical requests across the invalid checker and corrected run."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805 import ROOT


def attempts(record):
    return max(1, len(record['transport']) + int(record['status'] == 'dispatched'))


def usage(records):
    totals = Counter()
    for record in records:
        totals['requests'] += attempts(record)
        if record['status'] == 'completed':
            totals['completed_requests'] += 1
            u = record['response']['usage']
            if u['total_tokens'] != u['prompt_tokens'] + u['completion_tokens']:
                raise ValueError('Inconsistent provider usage')
            for field in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                totals[field] += u[field]
        else:
            totals['unknown_usage_requests'] += 1
    return {key: totals[key] for key in ('requests', 'completed_requests', 'prompt_tokens',
            'completion_tokens', 'total_tokens', 'unknown_usage_requests')}


def reconcile(run: Path, *, write: bool = True):
    directory = ROOT / 'baselines/reports/fixed805/harness_v2'
    pool = load(directory / 'request_pool.json')['files']
    source_by_hash = {item['sha256']: item for item in pool.values()}
    if len(source_by_hash) != len(pool):
        raise ValueError('Duplicate request identity in prior evidence')
    formal, reused = [], {}
    for path in sorted(run.glob('cases/*/attempt_*/request.json')):
        record = load(path)
        formal.append(record)
        previous = record.get('reused_from')
        if previous:
            original = source_by_hash.get(previous['sha256'])
            if original is None or previous['sha256'] in reused:
                raise ValueError('Unknown or multiply counted reused request')
            old = load(Path(original['path']))
            if (digest(Path(original['path'])) != original['sha256']
                    or record['request_sha256'] != old['request_sha256']
                    or record['request'] != old['request']
                    or record.get('response') != old.get('response')
                    or attempts(record) != attempts(old)):
                raise ValueError('Request reuse changed payload, response, or physical count')
            reused[previous['sha256']] = str(path)
    extra, ledger, originals = [], [], []
    for name, item in pool.items():
        original = Path(item['path'])
        if digest(original) != item['sha256']:
            raise ValueError('Changed prior request')
        record = load(original)
        originals.append(record)
        accounted = item['sha256'] in reused
        if '/attempt_1/' in name and not accounted:
            raise ValueError('An original first attempt was discarded or resent')
        if not accounted:
            extra.append(record)
        ledger.append({'original_record': name, 'sha256': item['sha256'],
                       'request_sha256': record['request_sha256'], 'original_status': record['status'],
                       'formal_record': reused.get(item['sha256']),
                       'bucket': 'formal_campaign_reuse' if accounted else 'harness_error_overhead',
                       'usage': usage([record])})
    direct = [record for record in formal if 'reused_from' not in record]
    combined, physically_sent = usage(formal + extra), usage(originals + direct)
    if combined != physically_sent:
        raise ValueError('Physical request/token accounting is not conserved')
    result = {'kind': 'harness_correction_physical_request_accounting',
              'method': 'dllens', 'direction': 'tensorflow2pytorch',
              'original_request_records': len(pool), 'reused_request_records': len(reused),
              'new_request_records': len(direct), 'unused_original_records': len(extra),
              'formal_usage': usage(formal), 'extra_usage': usage(extra),
              'all_actual_generation_usage': combined,
              'initial_requests_discarded': 0, 'reused_requests_counted_twice': False,
              'unknown_replies_resent': False,
              'ledger': ledger, 'original_pool_sha256': digest(directory / 'request_pool.json'),
              'formal_run': str(run), 'extra_usage_is_not_a_performance_stage': True}
    if write:
        atomic_json(directory / 'accounting.json', result)
    return result
