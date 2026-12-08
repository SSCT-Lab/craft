"""Final acceptance checks for the 805-case directional publications."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805 import ROOT, cohort
from .fixed805_evidence import verify
from .fixed805_report import result_directory
from .fixed805_review_finalize import collect


def verify_all() -> dict:
    directory = ROOT / 'baselines/reports/fixed805'
    for name, expected in load(directory / 'v3_pre_run_code_sha256.json').items():
        if digest(ROOT / name) != expected:
            raise ValueError('Frozen generation code/config changed: ' + name)
    _, source = cohort()
    ids = {r['case_id'] for r in source}
    entries, finalized, progress = collect(directory / 'intent_reviews')
    if progress['unresolved'] or any(v['count'] != len(entries) for v in progress['reviewers'].values()):
        raise ValueError('Incomplete independent reviews')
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
    result = {'all_checks_passed': True, 'source_N': 805, 'methods': methods,
              'unique_reviewed_programs': len(entries), 'source_replay': source_replay,
              'comparison_rows': len(comparison['rows']), 'review_archive': review_archive,
              'raw_generation_evidence_modified': False, 'strict_ranking_claimed': False}
    atomic_json(directory / 'final_verification.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(verify_all(), ensure_ascii=False, indent=2))
