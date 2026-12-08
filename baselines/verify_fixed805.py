"""Final acceptance checks for the 805-case directional publications."""
from __future__ import annotations

import csv
import ast
import hashlib
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805 import ROOT, cohort
from .fixed805_evidence import verify
from .fixed805_report import result_directory
from .fixed805_review_finalize import collect
from .fixed805_accounting import reconcile, usage


def verify_correction(directory, runs):
    original = directory / 'harness_v2'
    archived = load(original / 'evidence_manifest.json')
    old_hashes = load(directory / 'pre_run_code_sha256.json')
    for name, expected in old_hashes.items():
        if archived['files']['code/' + name]['sha256'] != expected:
            raise ValueError('Original frozen code differs from correction archive')
    correction_archive = verify(original / 'evidence.tar.gz', original / 'evidence_manifest.json')
    accounting = reconcile(runs / 'dllens', write=False)
    if accounting != load(original / 'accounting.json'):
        raise ValueError('Published correction accounting differs from physical request records')
    summary = load(result_directory('dllens') / 'summary.json')
    for key, value in accounting['formal_usage'].items():
        if summary['usage'][key] != value:
            raise ValueError('DLLens formal usage disagrees with conserved request ledger')
    if (summary['harness_correction']['extra_usage'] != accounting['extra_usage'] or
            summary['harness_correction']['accounting_sha256'] != digest(original / 'accounting.json')):
        raise ValueError('Harness overhead missing or changed')
    reference = load(original / 'source_reference.json')
    source = Path(reference['directory'])
    if set(reference['source_receipts']) != {r['case_id'] for r in cohort()[1]}:
        raise ValueError('Reference source cohort differs')
    for name in ['protocol', 'summary']:
        if digest(source / (name + '.json')) != reference[name + '_sha256']:
            raise ValueError('Original source protocol/summary changed')
    snapshot = Path(reference['source_execution_snapshot'])
    if digest(snapshot) != reference['source_execution_snapshot_sha256']:
        raise ValueError('Changed source execution snapshot')
    for path in [snapshot, ROOT / 'baselines/fixed805_execution.py']:
        function = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        sha = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
        if sha != reference['execute_ast_sha256']:
            raise ValueError('Source execute function changed')
    for name, expected in reference['execution_dependencies'].items():
        if digest(Path(name)) != expected:
            raise ValueError('Source execution dependency changed')
    if digest(ROOT / 'baselines/fixed805_worker.py') != reference['source_worker_sha256']:
        raise ValueError('Source worker changed')
    for case_id, expected in reference['source_receipts'].items():
        for base in [source, runs / 'source_replay']:
            receipt = base / case_id / 'receipt.json'
            if digest(receipt) != expected:
                raise ValueError('Copied/original source receipt changed')
            for name, sha in load(receipt)['sha256'].items():
                if digest(receipt.parent / name) != sha:
                    raise ValueError('Copied/original source output changed')
    controller = load(runs / 'controller/protocol.json')
    if controller != load(directory / 'batch_controller_protocol.json'):
        raise ValueError('Published controller protocol differs')
    if digest(ROOT / 'baselines/fixed805_continue.py') != controller['code_sha256']:
        raise ValueError('Batch controller changed since launch')
    for item in load(directory / 'rate_limit_reconciliations.json')['records']:
        old = Path(item['original_record'])
        current = old.with_name('request.json')
        if digest(old) != item['before_sha256'] or digest(current) != item['after_sha256']:
            raise ValueError('HTTP 429 reconciliation evidence changed')
        if (load(old)['request'] != load(current)['request'] or item['requests_resent'] != 0 or
                load(current)['status'] != 'transport_error'):
            raise ValueError('HTTP 429 request changed or resent')
    return {'archive': correction_archive,
            'reused_request_records': accounting['reused_request_records'],
            'extra_usage': accounting['extra_usage'], 'source_receipts_verified': 805,
            'request_usage_conserved': True, 'controller_code_sha256': controller['code_sha256']}


def verify_all() -> dict:
    directory = ROOT / 'baselines/reports/fixed805'
    for name, expected in load(directory / 'v3_pre_run_code_sha256.json').items():
        if digest(ROOT / name) != expected:
            raise ValueError('Frozen generation code/config changed: ' + name)
    _, source = cohort()
    ids = {r['case_id'] for r in source}
    from .output_policy_review import collect_effective
    entries, finalized, progress = collect_effective('fixed805')
    if progress['unresolved'] or any(v['count'] != len(entries) for v in progress['reviewers'].values()):
        raise ValueError('Incomplete independent reviews')
    final_by_id = {r['review_id']: r for r in finalized}
    audit_by_stage = {(e['method'], e['case_id'], stage): final_by_id[e['review_id']]
                      for e in entries for stage in e['stages']}
    marker = load(directory / 'intent_reviews/generation_complete.json')
    if marker['manifest_sha256'] != digest(directory / 'intent_reviews/manifest.json'):
        raise ValueError('Review manifest changed after generation completion')
    tables, methods = {}, {}
    for method in ['dllens', 'gandalf', 'mirrorfuzz']:
        dest = result_directory(method)
        summary, proof = load(dest / 'summary.json'), load(dest / 'verification.json')
        with (dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 805 or {r['case_id'] for r in rows} != ids:
            raise ValueError('Case identities or denominator changed')
        if summary['completed'] != 805 or not summary['intent_review_complete'] or proof['P_pending']:
            raise ValueError('Incomplete result presented as complete')
        for field in ['S', 'P', 'P_first']:
            if sum(int(r[field]) for r in rows) != summary[field]:
                raise ValueError('Summary differs from cases: ' + field)
        if method != 'gandalf' and sum(int(r['S_first']) for r in rows) != summary['S_first']:
            raise ValueError('First-attempt execution count differs')
        for row in rows:
            for suffix in ['', '_first']:
                p = int(row['P'+suffix]); s = int(row.get('S'+suffix, row['S']))
                if not 0 <= p <= s <= 1 or bool(p) != (row['intent_label'+suffix] == 'preserved'):
                    raise ValueError('Invalid case P or label')
                stage = 'first' if suffix and method != 'gandalf' else 'final'
                audit = audit_by_stage.get((method, row['case_id'], stage))
                if bool(audit) != bool(s):
                    raise ValueError('Review coverage differs from executable stage targets')
                if audit and (row['review_id'+suffix] != audit['review_id'] or
                              row['intent_label'+suffix] != audit['label'] or
                              bool(p) != audit['counts_as_preserved']):
                    raise ValueError('CSV P differs from independent adjudicated review')
        for name, expected in proof['files_sha256'].items():
            if digest(dest / name) != expected:
                raise ValueError('Changed publication receipt: ' + name)
        for receipt in load(dest / 'evidence_manifest.json')['files'].values():
            if digest(Path(receipt['original_path'])) != receipt['sha256']:
                raise ValueError('Original execution evidence changed')
        archive = verify(dest / 'evidence.tar.gz', dest / 'evidence_manifest.json')
        methods[method] = {'N': 805, 'S': summary['S'], 'P': summary['P'],
                           'P_first': summary['P_first'], 'archive': archive}
        tables[method] = {r['case_id']: r for r in rows}
        if method == 'dllens':
            allowed = load(directory / 'source_scope_audit.json')['case_eligibility']
            for field in ['S_first', 'S', 'P_first', 'P']:
                count = sum(int(r[field]) for r in rows if allowed[r['case_id']])
                if count != summary['official_discovery_scope_projection'][field]:
                    raise ValueError('Scope projection mismatch')
        if method != 'gandalf':
            run = ROOT / 'baselines/runs/fixed805-20261208-v3' / method
            raw_usage = usage([load(p) for p in run.glob('cases/*/attempt_*/request.json')])
            if any(summary['usage'][k] != v for k, v in raw_usage.items()):
                raise ValueError('Published usage differs from raw provider records')
    comparison = load(directory / 'comparison.json')
    if not comparison['new_P_reviews_complete'] or comparison['ranking_available']:
        raise ValueError('Incorrect comparison readiness or fairness claim')
    for row in comparison['rows']:
        if digest(ROOT / row['source']) != row['source_sha256']:
            raise ValueError('Comparison source changed')
        if row['P_over_N'] != row['P'] / row['N']:
            raise ValueError('Comparison ratio differs')
    with (directory / 'case_comparison.csv').open(encoding='utf-8-sig') as stream:
        matrix = list(csv.DictReader(stream))
    if len(matrix) != 805 or {r['case_id'] for r in matrix} != ids:
        raise ValueError('Case comparison matrix changed denominator')
    for row in matrix:
        for method, table in tables.items():
            for field in ['S', 'P', 'P_first']:
                if row[method+'_fixed_source_adaptation_'+field] != table[row['case_id']][field]:
                    raise ValueError('Case comparison matrix differs')
    runs = ROOT / 'baselines/runs/fixed805-20261208-v3'
    source_replay = load(runs / 'source_replay/summary.json')
    if source_replay['N'] != 805 or source_replay['completed'] != 805:
        raise ValueError('Incomplete source replay')
    for receipt in (runs / 'source_replay').glob('*/receipt.json'):
        for name, expected in load(receipt)['sha256'].items():
            if digest(receipt.parent / name) != expected:
                raise ValueError('Changed source replay evidence')
    for method in ['dllens', 'mirrorfuzz']:
        for name, expected in load(runs / method / 'campaign.json')['assets'].items():
            if digest(Path(name)) != expected:
                raise ValueError('Changed campaign asset')
    bundle = directory / 'intent_reviews/evidence_bundle'
    review_archive = verify(bundle / 'evidence.tar.gz', bundle / 'evidence_manifest.json')
    source_bundle = directory / 'source_replay'
    source_archive = verify(source_bundle / 'evidence.tar.gz', source_bundle / 'evidence_manifest.json')
    correction = verify_correction(directory, runs)
    bidirectional = load(ROOT / 'baselines/reports/directional_comparison/comparison.json')
    if bidirectional != load(ROOT / 'baselines/reports/task_usage/2026-12-08/usage.json'):
        raise ValueError('Directional and usage reports differ')
    if len(bidirectional['rows']) != 6:
        raise ValueError('Missing direction/method campaign')
    generation_rows = bidirectional['rows'] + bidirectional['additional_generation_usage']
    usage_rows = generation_rows + bidirectional['setup_api_usage']
    for row in usage_rows:
        if digest(ROOT / row['source']) != row['source_sha256']:
            raise ValueError('Changed bidirectional source')
    for key, total in bidirectional['known_usage_lower_bound'].items():
        if sum(r['usage'].get(key, 0) for r in usage_rows) != total:
            raise ValueError('Baseline token report totals differ')
    for key, total in bidirectional['known_generation_usage_lower_bound'].items():
        if sum(r['usage'].get(key, 0) for r in generation_rows) != total:
            raise ValueError('Generation token totals include unrelated setup activity')
    failures = load(directory / 'failure_analysis.json')
    for data in failures['methods'].values():
        if digest(ROOT / data['source']) != data['source_sha256']:
            raise ValueError('Failure report source changed')
        if sum(data['status_counts'].values()) != 805:
            raise ValueError('Failure report changed denominator')
        for item in data.get('static_gate_cases', []):
            if digest(Path(item['evidence'])) != item['sha256'] or load(Path(item['evidence']))['error'] != item['reason']:
                raise ValueError('Failure reason differs from observed checker result')
    assets = load(ROOT / 'baselines/release_assets.json')['assets']
    expected_assets = {'fixed805-' + name + '-evidence.tar.gz' for name in
                       ('dllens', 'gandalf', 'mirrorfuzz', 'source-replay', 'intent-review', 'harness-v2')}
    if {a['asset_name'] for a in assets if a['asset_name'].startswith('fixed805-')} != expected_assets:
        raise ValueError('TF-to-PT release artifact inventory is incomplete')
    for asset in assets:
        if asset['asset_name'].startswith('fixed805-'):
            path = ROOT / asset['restore_path']
            if digest(path) != asset['sha256'] or path.stat().st_size != asset['bytes']:
                raise ValueError('Release manifest differs from prepared evidence')
    replay_proofs = {}
    for method in ('dllens', 'mirrorfuzz'):
        replay = load(directory / 'offline_replays' / (method + '.json'))
        manifest = load(result_directory(method) / 'evidence_manifest.json')
        member = f'run/cases/{replay["case_id"]}/attempt_{replay["attempt"]}/target/target.py'
        if (replay['LLM_requests'] != 0 or replay['original_results_modified'] or
                not replay['execution']['executable'] or not replay['source_execution']['executable'] or
                replay['evidence_archive_sha256'] != manifest['archive_sha256'] or
                replay['replayed_code_sha256'] != manifest['files'][member]['sha256']):
            raise ValueError('Offline replay does not match archived native target')
        replay_proofs[method] = {'case_id': replay['case_id'], 'attempt': replay['attempt'],
                                 'LLM_requests': 0, 'archived_code_replayed': True}
    result = {'all_checks_passed': True, 'source_N': 805, 'methods': methods,
              'unique_reviewed_programs': len(entries), 'source_replay': source_replay,
              'comparison_rows': len(comparison['rows']), 'review_archive': review_archive,
              'source_archive': source_archive, 'correction_verification': correction,
              'known_baseline_usage': bidirectional['known_usage_lower_bound'],
              'offline_replay_spot_checks': replay_proofs,
              'raw_generation_evidence_modified': False, 'strict_ranking_claimed': False}
    atomic_json(directory / 'final_verification.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(verify_all(), ensure_ascii=False, indent=2))
