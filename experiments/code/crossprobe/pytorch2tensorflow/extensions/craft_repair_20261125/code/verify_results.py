"""Verify a completed failure replay and merge it with the original successes."""
from __future__ import annotations

import argparse
from collections import Counter

from experiments.pytorch2tensorflow_comparison.code.common import digest, read, sha, write
from experiments.pytorch2tensorflow_comparison.code.run_experiment import Campaign
from experiments.pytorch2tensorflow_comparison.tools.model_relay import utc_now
from experiments.pytorch2tensorflow_comparison.tools.verify_final import require, verify

from .run_suite import METHOD, METHODS, RepairCampaign, verify_setup


BASELINES = (
    ('CRAFT 原版', 'pt2tf_20261124', 'craft'),
    ('CrossProbe — Flash 自动匹配', 'pt2tf_20261124', 'crossprobe_flash'),
    ('TensorScope', 'pt2tf_tensorscope_20261125', 'tensorscope'),
    ('CrossProbe — 手动复现 BERT 匹配器', 'pt2tf_bert_20261125', 'crossprobe_bert'),
    ('XAMT', 'pt2tf_xamt_20261125', 'xamt'),
)


def verified_baselines(reference, expected):
    comparisons = {}
    for label, name, method in BASELINES:
        campaign = Campaign(name)
        path = campaign.root / 'final_comparison.json'
        verification_path = campaign.root / 'final_verification.json'
        verification = read(verification_path)
        require(verification['verified'] and verification['comparison_sha256'] == sha(path)
                and campaign.prepared() == reference and verification['source_fixtures_checked'] == len(reference)
                and verification['batches'] == expected
                and read(campaign.root / 'progress.json')['phase'] == 'execution_complete'
                and read(campaign.root / 'intent_review' / 'progress.json')['phase'] == 'complete',
                f'Original comparison is incomplete or uses different source evidence: {name}.')
        counts = read(path)['methods'][method]
        require(counts['N'] == counts['completed'] == len(reference)
                and counts['S_over_N'] == counts['S'] / len(reference)
                and counts['intent_reviews_pending'] == 0
                and {metric: counts[metric] for metric in ('S', 'P')} == verification['methods'][method],
                f'Original metric totals differ from their verification: {method}.')
        comparisons[label] = {'run': name, 'method': method, 'comparison': str(path),
                              'verification_sha256': sha(verification_path),
                              **{key: counts[key] for key in ('N', 'S', 'S_over_N', 'P')}}
    return comparisons


def verify_model_ledgers(campaign, sources):
    counts = Counter()
    for source in sources:
        folder = campaign.method_root(METHOD) / 'tasks' / source['case_id'] / 'requests'
        for path in folder.glob('*.json'):
            stage, _, round_number = path.stem.partition('_')
            bound = campaign.protocol.get(f'craft_{stage}_bound', 0)
            saved = read(path)
            require(stage in ('repair', 'fuzz') and round_number.isdigit() and 1 <= int(round_number) <= bound
                    and saved['status'] == 'completed' and saved['request_sha256'] == digest(saved['request'])
                    and saved['response_model'] == saved['request']['model'] == campaign.protocol['migration_model'],
                    f'Migration response differs from the fixed model or request budget: {path}.')
            counts[stage] += 1
    return dict(counts)


def merge(campaign):
    replay_sources = verify_setup(campaign)
    reference = campaign.reference
    replay = verify(campaign, METHODS, persist=False, reference_sources=reference.prepared())
    migration_responses = verify_model_ledgers(campaign, replay_sources)
    base_check = verify(reference, persist=False)
    all_sources = reference.prepared()
    baselines = verified_baselines(all_sources, base_check['batches'])
    base_path = campaign.original_cases
    base = {row['case_id']: row for row in read(base_path)}
    rerun_path = campaign.method_root(METHOD) / 'case_results.json'
    rerun = {row['case_id']: row for row in read(rerun_path)}
    scope = read(campaign.root / 'cohort_reference.json')
    ids = [source['case_id'] for source in all_sources]
    require(set(base) == set(ids) and digest(ids) == scope['ordered_source_ids_sha256']
            and set(rerun) == {source['case_id'] for source in replay_sources}
            and set(rerun) == {cid for cid, row in base.items() if not row['S']},
            'Replay rows must replace exactly the original migration failures.')
    old = scope['base_metrics']
    new = read(campaign.root / 'final_comparison.json')['methods'][METHOD]
    original_review = read(reference.root / 'intent_review' / 'protocol.json')
    current_review = read(campaign.root / 'intent_review' / 'protocol.json')
    require(current_review == {**original_review, 'run': campaign.name, 'methods': list(METHODS), 'source_N': len(rerun)},
            'The two runs did not use the same intent protocol.')

    merged, groups = [], {}
    stages = Counter()
    for cid in ids:
        original = base[cid]
        replacement = rerun.get(cid)
        record = {**(replacement or original), 'base_status': original['status'],
                  'base_terminal': original['terminal'], 'rerun': replacement is not None}
        merged.append(record)
        if replacement is None:
            continue
        group = groups.setdefault(original['status'], Counter())
        group.update(N=1, S=int(record['S']), P=int(record['P']))
        if record['S']:
            terminal = read(record['terminal'])
            index = terminal['selected']['index']
            stages['native' if index == 0 else 'repair'] += 1

    s, p = sum(r['S'] for r in merged), sum(r['P'] for r in merged)
    require(s == old['S'] + new['S'] and p == old['P'] + new['P']
            and len(merged) - len(rerun) == old['S'] and len(rerun) == new['N'],
            'Full-cohort counts do not equal retained successes plus verified recoveries.')
    n = len(merged)
    combined = {'N': n, 'S': s, 'S_over_N': s / n, 'P': p,
                'delta_S': new['S'], 'delta_P': new['P'],
                'delta_percentage_points': 100 * new['S'] / n,
                'lead_over_flash_percentage_points': 100 * (s - baselines['CrossProbe — Flash 自动匹配']['S']) / n}
    results = {'run_name': campaign.name, 'verified_utc': utc_now(), 'evaluation': 'failure_only_update',
               'baseline_methods': baselines, 'retained_original_successes': old['S'],
               'replay': new, 'replay_by_original_status': {k: dict(v) for k, v in groups.items()},
               'first_executable_stage': dict(stages), 'combined': combined}
    case_path = campaign.root / 'combined_cases.json'
    result_path = campaign.root / 'combined_comparison.json'
    write(case_path, merged)
    write(result_path, results)
    write(campaign.root / 'final_verification.json', {**replay,
          'base_comparison_sha256': base_check['comparison_sha256'], 'base_case_results_sha256': sha(base_path),
          'rerun_case_results_sha256': sha(rerun_path), 'merged_case_results_sha256': sha(case_path),
          'combined_comparison_sha256': sha(result_path), 'ordered_source_ids_sha256': digest(ids),
          'migration_model_responses_checked': migration_responses,
          'original_successes_reexecuted': 0, 'replay_by_original_status': results['replay_by_original_status'],
          'full_cohort': combined})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='r1')
    print(merge(RepairCampaign(parser.parse_args().run_name)))
