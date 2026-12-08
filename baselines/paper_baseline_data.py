"""Export paper-ready baseline metrics directly from verified per-case publications."""
from __future__ import annotations

import csv
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805_report import result_directory

ROOT = Path(__file__).resolve().parents[1]


def export():
    metrics, sources = {}, {}
    for cohort, direction, n in [('fixed700', 'pytorch2tensorflow', 700),
                                 ('fixed805', 'tensorflow2pytorch', 805)]:
        comparison_path = ROOT / f'baselines/reports/{cohort}/comparison.json'
        comparison = load(comparison_path)
        sources[str(comparison_path.relative_to(ROOT))] = digest(comparison_path)
        metrics[direction] = {}
        for method in ['dllens', 'gandalf', 'mirrorfuzz']:
            dest = (ROOT / f'experiments/craft_vs_{method}/{direction}/results'
                    if cohort == 'fixed700' else result_directory(method))
            summary = load(dest / 'summary.json')
            with (dest / 'case_results.csv').open(encoding='utf-8-sig') as stream:
                cases = list(csv.DictReader(stream))
            for field in ['summary.json', 'case_results.csv', 'intent_review.json']:
                sources[str((dest / field).relative_to(ROOT))] = digest(dest / field)
            if len(cases) != n or sum(int(r['P']) for r in cases) != summary['P']:
                raise ValueError('Paper export differs from reviewed per-case P')
            stages = {}
            for stage, values in summary['intent_review_stages'].items():
                stage_id = 'native' if method == 'gandalf' else ('first' if stage == 'first' else 'with_feedback')
                row = next(r for r in comparison['rows'] if
                           r['method'] == method + '_fixed_source_adaptation' and r['stage'] == stage_id)
                if row['P'] != values['P'] or row['S'] != values['S']:
                    raise ValueError('Paper export and comparison disagree')
                stages[stage] = {'N': n, 'S': values['S'], 'P': values['P'],
                                 'P_over_N_percent': round(values['P'] * 100 / n, 2),
                                 'changed': values['labels'].get('changed', 0),
                                 'uncertain': values['labels'].get('uncertain', 0),
                                 'requests': row.get('requests', 0),
                                 'known_tokens': row.get('total_tokens', 0),
                                 'unknown_usage_calls': row.get('unknown_usage_requests', 0)}
            if method == 'gandalf':
                stages['first'] = stages['final']
            if method == 'dllens':
                allowed = load(ROOT / f'baselines/reports/{cohort}/source_scope_audit.json')['case_eligibility']
                scope = {}
                for stage, suffix in [('first', '_first'), ('final', '')]:
                    eligible = [r for r in cases if allowed[r['case_id']]]
                    count = sum(int(r['P' + suffix]) for r in eligible)
                    scope[stage] = {'N': n, 'S': sum(int(r['S' + suffix]) for r in eligible), 'P': count,
                                    'P_over_N_percent': round(count * 100 / n, 2),
                                    'uncertain': sum(r['intent_label' + suffix] == 'uncertain' for r in eligible)}
                stages['original_scope_projection'] = scope
            metrics[direction][method] = stages
    result = {'output_policy_id': 'craft_observable_output_v2_20261209', 'metrics': metrics,
              'source_sha256': sources, 'historical_CRAFT_labels_reaudited': False,
              'reviewer_kind': 'independent_agent', 'strict_equal_budget_comparison': False,
              'baseline_API_usage': load(ROOT / 'baselines/reports/directional_comparison/comparison.json')['known_usage_lower_bound']}
    atomic_json(ROOT / 'baselines/reports/output_policy_20261209/paper_data.json', result)
    return result


if __name__ == '__main__':
    export()
    print('Verified baseline metrics exported for the paper.')
