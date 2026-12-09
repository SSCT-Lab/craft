"""Reconcile published baseline usage with immutable requests, without model calls."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from experiments.code.shared.checkpoints import atomic_json, digest, json_digest, load
from .fixed805_accounting import attempts, reconcile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'baselines/reports/task_usage/2026-12-09-audit'


def inspect_request(path: Path, manifest: dict, member: str, direction: str,
                    method: str, bucket: str) -> dict:
    record = load(path)
    sha = digest(path)
    if manifest['files'][member]['sha256'] != sha:
        raise ValueError('Request differs from published archive receipt: ' + str(path))
    if json_digest(record['request']) != record['request_sha256']:
        raise ValueError('Request payload fingerprint differs')
    previous = record.get('reused_from')
    physical_path = Path(previous['path']) if previous else path
    if previous and digest(physical_path) != previous['sha256']:
        raise ValueError('Reused original changed')
    row = {'direction': direction, 'method': method, 'bucket': bucket,
           'case_id': path.parent.parent.name, 'attempt': path.parent.name,
           'record_path': str(path), 'record_sha256': sha,
           'physical_record_path': str(physical_path),
           'physical_record_sha256': digest(physical_path),
           'request_payload_sha256': record['request_sha256'],
           'status': record['status'], 'dispatch_attempts': attempts(record),
           'http_statuses': [t.get('http_status') for t in record['transport']],
           'reused_without_new_request': bool(previous), 'usage': None,
           'provider_response_id_sha256': None}
    if record['status'] == 'completed':
        response = record['response']
        u = response['usage']
        if u['total_tokens'] != u['prompt_tokens'] + u['completion_tokens']:
            raise ValueError('Inconsistent provider token usage')
        row['usage'] = {key: u[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
        row['provider_response_id_sha256'] = hashlib.sha256(response['id'].encode()).hexdigest()
    return row


def unknown_detail(row: dict) -> dict:
    path = Path(row['record_path'])
    record = load(path)
    proof = {str(path): digest(path)}
    rec_path = path.parent.parent / 'transport_reconciliation.json'
    rec = load(rec_path) if rec_path.exists() else {}
    if rec:
        proof[str(rec_path)] = digest(rec_path)
        if rec['request_sha256'] != digest(path):
            raise ValueError('Interruption reconciliation request changed')
    reason = record.get('error_type') or rec.get('kind')
    if row['bucket'] == 'unused_harness_feedback':
        reason = 'harness_stop_unreplied'
    reasons = {
        'observed_read_timeout_no_replay': 'read_timeout_worker_exit',
        'observed_worker_tls_eof_no_replay': 'tls_eof_worker_exit',
        'observed_user_interruption_no_replay': 'user_interruption',
        'harness_stop_unreplied': 'harness_correction_stop',
        'HTTP429RetriesExhausted': 'http_429_exhausted',
        'ReadTimeout': 'read_timeout_recorded_per_request',
    }
    if reason not in reasons:
        raise ValueError('Unknown interruption category: ' + str(reason))
    evidence_text = rec.get('evidence', '')
    match = re.search(r'Log: (.*?); SHA256: ([a-f0-9]{64})', evidence_text)
    if match:
        log = Path(match[1])
        if digest(log) != match[2]:
            raise ValueError('Worker error log changed')
        expected = 'ReadTimeout' if 'read_timeout' in reason else 'SSLEOFError'
        if expected not in log.read_text():
            raise ValueError('Worker log does not support recorded failure category')
        proof[str(log)] = digest(log)
    if reason == 'observed_user_interruption_no_replay':
        note = ROOT / 'baselines/reports/fixed700/interruption.json'
        if not any(x['case_id'] == row['case_id'] and x['attempt'] == row['attempt']
                   and x['request_status'] == 'dispatched' for x in load(note)['unresolved_requests']):
            raise ValueError('User interruption note does not cover request')
        proof[str(note)] = digest(note)
    terminal = path.parent.parent / 'terminal.json'
    return {**row, 'reason': reasons[reason], 'reconciliation_note': rec or None,
            'cause_scope': ('worker_exit_context_not_individual_exception_proof'
                            if reasons[reason].endswith('worker_exit') else 'recorded_request_or_stop_event'),
            'response_body_saved': 'response' in record,
            'provider_request_id_saved': False,
            'final_S': load(terminal)['S'] if terminal.exists() else None,
            'evidence_sha256': proof}


def report() -> dict:
    rows, run_roots, sources = [], [], {}
    for direction in ('pytorch2tensorflow', 'tensorflow2pytorch'):
        for method in ('dllens', 'mirrorfuzz'):
            dest = ROOT / f'experiments/craft_vs_{method}/{direction}/results'
            proof = load(dest / 'verification.json')
            run = Path(proof['raw_evidence_directory'])
            run_roots.append(run)
            manifest = load(dest / 'evidence_manifest.json')
            before = len(rows)
            for path in sorted(run.glob('cases/*/attempt_*/request.json')):
                rows.append(inspect_request(path, manifest, 'run/' + path.relative_to(run).as_posix(),
                                            direction, method, 'formal_campaign'))
            summary = load(dest / 'summary.json')
            selected = rows[before:]
            actual = totals(selected)
            if any(summary['usage'][key] != value for key, value in actual.items()):
                raise ValueError('Published formal usage differs from raw records')
            for name in ('summary.json', 'verification.json', 'evidence_manifest.json'):
                sources[str((dest / name).relative_to(ROOT))] = digest(dest / name)
    correction_dir = ROOT / 'baselines/reports/fixed805/harness_v2'
    correction = reconcile(run_roots[2], write=False)
    if correction != load(correction_dir / 'accounting.json'):
        raise ValueError('Correction ledger changed')
    pool = load(correction_dir / 'request_pool.json')['files']
    manifest = load(correction_dir / 'evidence_manifest.json')
    for item in correction['ledger']:
        if item['bucket'] == 'harness_error_overhead':
            path = Path(pool[item['original_record']]['path'])
            rows.append(inspect_request(path, manifest, 'run/' + item['original_record'],
                                        'tensorflow2pytorch', 'dllens', 'unused_harness_feedback'))
    generation = totals(rows)
    setup = []
    for name in ('connection_probe', 'rate_limit_probe'):
        path = ROOT / f'baselines/reports/fixed805/preflight/{name}.json'
        data = load(path)
        row = {'bucket': 'setup_probe', 'record_path': str(path), 'record_sha256': digest(path),
               'physical_record_path': str(path), 'physical_record_sha256': digest(path),
               'dispatch_attempts': 1, 'status': 'completed', 'usage': data['response']['usage'],
               'provider_response_id_sha256': hashlib.sha256(data['response']['id'].encode()).hexdigest()}
        setup.append(row)
    physical = [r['physical_record_path'] for r in rows + setup]
    response_ids = [r['provider_response_id_sha256'] for r in rows + setup if r['usage'] is not None]
    if len(set(physical)) != len(physical) or len(set(response_ids)) != len(response_ids):
        raise ValueError('Physical request or provider response counted more than once')
    aggregate = totals(rows + setup)
    published = ROOT / 'baselines/reports/task_usage/2026-12-08/usage.json'
    if aggregate != load(published)['known_usage_lower_bound']:
        raise ValueError('Whole baseline API total differs from published report')
    unknown = [unknown_detail(row) for row in rows if row['usage'] is None]
    unknown_hashes = {row['request_payload_sha256'] for row in unknown}
    search_roots = sorted({r.parent for r in run_roots} |
                          {ROOT / 'baselines/runs/fixed805-20261208'})
    # Search both complete run trees, including prior checker and reconciliation
    # copies. Equal payloads alone are NOT proof that two physical calls are one.
    search_roots = sorted({p.parent for p in search_roots})
    searched, matches = Counter(), []
    for root in search_roots:
        for path in sorted(root.rglob('request*.json')):
            record = load(path)
            searched[record.get('status', 'other')] += 1
            if record.get('request_sha256') in unknown_hashes:
                matches.append({'path': str(path), 'sha256': digest(path),
                                'status': record['status'], 'usage_present': bool(record.get('response', {}).get('usage'))})
    if any(x['usage_present'] for x in matches):
        raise ValueError('Found a potentially recoverable response; inspect its physical identity before publishing')
    result = {'audit_date': '2026-12-09', 'new_model_requests': 0,
              'published_api_totals': aggregate, 'generation_totals': generation,
              'logical_generation_records': len(rows), 'logical_setup_records': len(setup),
              'unknown_logical_calls': len(unknown),
              'unknown_dispatch_attempts': sum(r['dispatch_attempts'] for r in unknown),
              'unknown_reason_counts': dict(Counter(r['reason'] for r in unknown)),
              'http_retry_dispatches': sum(max(0, r['dispatch_attempts'] - 1) for r in rows),
              'recorded_http_status_counts': dict(Counter(str(s) for r in rows for s in r['http_statuses'])),
              'duplicate_physical_records': 0, 'duplicate_completed_provider_response_ids': 0,
              'reused_records_already_counted_once': correction['reused_request_records'],
              'tokens_to_subtract_for_duplicate_counting': 0,
              'searched_roots': [str(p) for p in search_roots], 'searched_record_counts': dict(searched),
              'unknown_payload_matching_copies': matches, 'locally_recovered_usage_records': 0,
              'provider_audit_logs_obtained': False,
              'source_sha256': {**sources, str(published.relative_to(ROOT)): digest(published),
                                'baselines/reports/fixed805/harness_v2/accounting.json': digest(correction_dir / 'accounting.json')},
              'limitations': ['Worker exit categories do not prove the exact exception of each concurrent request.',
                              'HTTP 429 records lack response bodies and request IDs; no inferred token zeros.',
                              'Rerunning creates new requests and cannot recover original usage.'],
              'unknown_calls': unknown}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / 'audit.json', result)
    atomic_json(OUTPUT / 'request_ledger.json', {'generation': rows, 'setup': setup})
    fields = ['direction', 'method', 'bucket', 'case_id', 'attempt', 'reason',
              'dispatch_attempts', 'final_S', 'request_payload_sha256', 'record_path', 'record_sha256']
    with (OUTPUT / 'unknown_calls.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(unknown)
    return {k: result[k] for k in ('unknown_logical_calls', 'unknown_dispatch_attempts',
                                    'unknown_reason_counts', 'duplicate_physical_records',
                                    'duplicate_completed_provider_response_ids',
                                    'tokens_to_subtract_for_duplicate_counting')}


def totals(rows: list[dict]) -> dict:
    result = Counter()
    for row in rows:
        result['requests'] += row['dispatch_attempts']
        if row['usage'] is None:
            result['unknown_usage_requests'] += 1
        else:
            result['completed_requests'] += 1
            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                result[key] += row['usage'][key]
    return {key: result[key] for key in ('requests', 'completed_requests', 'prompt_tokens',
                                        'completion_tokens', 'total_tokens', 'unknown_usage_requests')}


if __name__ == '__main__':
    print(json.dumps(report(), ensure_ascii=False))
