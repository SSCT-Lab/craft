"""Paired run-block intervals and API composition sensitivity; no p-values."""
from __future__ import annotations
import sys
import numpy as np
from m6_common import CFG, OUT, SOURCE, LABELS, read, write, inputs

FIELDS = {'construction_rate': 'construct', 'paired_execution_rate': 'pair_exec',
          'end_to_end_numerical_rate': 'reference_match'}


def interval(samples, estimate, unit):
    q = np.quantile(samples, [.025, .975], method=CFG['bootstrap']['quantile_method'])
    return {'estimate': float(estimate), 'low': float(q[0]), 'high': float(q[1]),
            'confidence_level': .95, 'method': 'percentile', 'resampling_unit': unit,
            'degenerate': bool(np.all(samples == samples[0]))}


def main():
    summary, rows, tasks = inputs()
    keys = {(r['rep'], r['case_id'], r['method']): r for r in rows}
    assert len(keys) == 900
    ops = sorted({t['abstract_op'] for t in tasks})
    masks = {op: np.array([t['abstract_op'] == op for t in tasks]) for op in ops}
    bootstrap = CFG['bootstrap']; b = bootstrap['n_resamples']
    run_indices = np.random.default_rng(bootstrap['run_seed']).integers(0, 10, size=(b, 10))
    api_indices = np.random.default_rng(bootstrap['api_seed']).integers(0, len(ops), size=(b, len(ops)))
    np.savez_compressed(OUT / 'resampling_indices.npz', run_indices=run_indices, api_indices=api_indices)
    values = {}; methods = {}; api_rows = []; task_rows = []; checks = {}
    boot_values = {}; api_values = {}
    for label in LABELS:
        method = 'gandalf' if label == 'gandalf_component' else 'craft'
        stage = 'initial' if label == 'craft_initial' else 'final'
        records = [[keys[rep, t['case_id'], method][stage] for t in tasks] for rep in range(1, 11)]
        data = {metric: np.array([[int(r[field]) for r in run] for run in records]) for metric, field in FIELDS.items()}
        data['pair_match'] = np.array([[int(r['pair_match']) for r in run] for run in records])
        values[label] = data; estimates = {}; boot_values[label] = {}; api_values[label] = {}
        for metric, matrix in data.items():
            if metric == 'pair_match':
                continue
            draws = matrix.mean(axis=1)[run_indices].mean(axis=1)
            boot_values[label][metric] = draws
            estimates[metric] = interval(draws, matrix.mean(), 'paired_complete_run')
            checks[label + '_' + metric + '_matches_M5'] = bool(np.isclose(matrix.mean(), summary['methods'][label]['pooled_counts'][metric]))
            per_api = np.array([matrix[:, masks[op]].mean() for op in ops])
            api_values[label][metric] = per_api
        match = data['pair_match'].sum(axis=1); comparable = data['paired_execution_rate'].sum(axis=1)
        draws = match[run_indices].sum(axis=1) / comparable[run_indices].sum(axis=1)
        estimates['conditional_numerical_agreement'] = interval(draws, match.sum() / comparable.sum(), 'paired_complete_run_ratio_of_totals')
        macro = {}
        for metric in ['paired_execution_rate', 'end_to_end_numerical_rate']:
            per_api = api_values[label][metric]
            per_run_macro = np.array([np.mean([values[label][metric][rep, masks[op]].mean() for op in ops]) for rep in range(10)])
            macro[metric] = {
                'estimate': float(per_api.mean()),
                'run_interval': interval(per_run_macro[run_indices].mean(axis=1), per_api.mean(), 'paired_complete_run_fixed_API_macro'),
                'api_composition_sensitivity': interval(per_api[api_indices].mean(axis=1), per_api.mean(), 'purposive_API_category_reweighting_not_population_CI')}
            name = 'api_macro_execution' if metric == 'paired_execution_rate' else 'api_macro_numerical'
            checks[label + '_' + name + '_matches_M5'] = bool(np.isclose(per_api.mean(), summary['methods'][label]['pooled_counts'][name]))
        methods[label] = {'N': 450, 'run_intervals': estimates, 'api_macro': macro,
                          'per_run': [{'rep': rep + 1, **{metric: int(matrix[rep].sum()) for metric, matrix in data.items()}, 'N': 45} for rep in range(10)]}
        for op in ops:
            mask = masks[op]
            api_rows.append({'method': label, 'operator': op, 'tasks': int(mask.sum()), 'N': int(mask.sum() * 10),
                             'tensorflow_apis': sorted({t['tensorflow_api'] for t in tasks if t['abstract_op'] == op}),
                             'target_apis': sorted({t['pytorch_api'] for t in tasks if t['abstract_op'] == op}),
                             **{metric: float(matrix[:, mask].mean()) for metric, matrix in data.items() if metric != 'pair_match'},
                             'reference_successes': int(data['end_to_end_numerical_rate'][:, mask].sum())})
        for index, task in enumerate(tasks):
            task_rows.append({'method': label, 'case_id': task['case_id'], 'operator': task['abstract_op'],
                              'seed_id': task['seed_id'], 'tensorflow_api': task['tensorflow_api'], 'pytorch_api': task['pytorch_api'],
                              'execution_successes': int(data['paired_execution_rate'][:, index].sum()),
                              'reference_successes': int(data['end_to_end_numerical_rate'][:, index].sum()), 'runs': 10})
    comparisons = {}
    for left, right in [('craft_repaired', 'gandalf_component'), ('craft_repaired', 'craft_initial')]:
        name = left + '_minus_' + right; result = {}
        for metric in FIELDS:
            observed = values[left][metric].mean() - values[right][metric].mean()
            result[metric] = interval(boot_values[left][metric] - boot_values[right][metric], observed, 'paired_complete_run_difference')
        result['api_macro'] = {}
        for metric in ['paired_execution_rate', 'end_to_end_numerical_rate']:
            delta = api_values[left][metric] - api_values[right][metric]
            result['api_macro'][metric] = interval(delta[api_indices].mean(axis=1), delta.mean(), 'paired_API_composition_sensitivity_not_population_CI')
        comparisons[name] = result
    leave_one = []
    for op in ops:
        mask = ~masks[op]
        for metric in ['paired_execution_rate', 'end_to_end_numerical_rate']:
            api_mask = np.array([o != op for o in ops])
            leave_one.append({'omitted_operator': op, 'metric': metric, 'remaining_tasks': int(mask.sum()),
                              'micro_difference': float(values['craft_repaired'][metric][:, mask].mean() - values['gandalf_component'][metric][:, mask].mean()),
                              'macro_difference': float(np.mean((api_values['craft_repaired'][metric] - api_values['gandalf_component'][metric])[api_mask]))})
    subgroups = []
    for name, indices in [('retained_groups_1_7', np.arange(7)), ('repeated_groups_8_10', np.arange(7, 10))]:
        for label in LABELS:
            subgroups.append({'group': name, 'method': label, 'runs': len(indices),
                              **{metric: float(matrix[indices].mean()) for metric, matrix in values[label].items() if metric != 'pair_match'}})
    # Preserve whole-run cost denominators, including startup, failure and request waits.
    cost = {}; cost_draws = {}
    for label, method in [('craft_repaired', 'craft'), ('gandalf_component', 'gandalf')]:
        runs = sorted([r for r in summary['runs'] if r['method'] == method], key=lambda r: r['rep'])
        costs = {}
        for field in ['suite_wall_seconds', 'startup_seconds', 'worker_process_cpu_seconds', 'controller_process_cpu_seconds',
                      'worker_peak_working_set_os_bytes', 'request_wait_seconds', 'llm_requests', 'known_total_tokens', 'unknown_usage_requests']:
            a = np.array([r['cost'][field] for r in runs], dtype=float)
            samples = a[run_indices].mean(axis=1)
            costs[field] = {**interval(samples, a.mean(), 'complete_run'), 'total': float(a.sum()), 'min': float(a.min()), 'max': float(a.max())}
        wall = np.array([r['cost']['suite_wall_seconds'] for r in runs]); success = values[label]['end_to_end_numerical_rate'].sum(axis=1)
        costs['wall_per_fixed_task_seconds'] = interval(wall[run_indices].sum(axis=1) / 450, wall.sum() / 450, 'ratio_of_run_totals')
        costs['wall_per_reference_success_seconds'] = interval(wall[run_indices].sum(axis=1) / success[run_indices].sum(axis=1), wall.sum() / success.sum(), 'ratio_of_run_totals')
        remaining = wall - np.array([r['cost']['startup_seconds'] + r['cost']['request_wait_seconds'] for r in runs])
        checks[label + '_wall_decomposition_nonnegative'] = bool(np.all(remaining >= 0))
        costs['remaining_elapsed_seconds_mean'] = float(remaining.mean())
        costs['request_wait_fraction'] = float(sum(r['cost']['request_wait_seconds'] for r in runs) / wall.sum())
        cost[label] = costs; cost_draws[label] = wall[run_indices].sum(axis=1)
    ratio = cost_draws['craft_repaired'] / cost_draws['gandalf_component']
    cost_ratio = interval(ratio, cost['craft_repaired']['suite_wall_seconds']['total'] / cost['gandalf_component']['suite_wall_seconds']['total'], 'paired_complete_run_ratio_of_totals')
    # Save actual CRAFT repair transitions, rather than treating attempts as new tasks.
    transitions = {}
    for metric, field in FIELDS.items():
        transitions[metric] = {key: sum(bool(r['initial'][field]) == before and bool(r['final'][field]) == after for r in rows if r['method'] == 'craft')
                               for key, before, after in [('both_success', True, True), ('recovered', False, True), ('regressed', True, False), ('both_failure', False, False)]}
    checks['all_23_operators_reported'] = len(ops) == 23 and len(api_rows) == 69
    checks['all_45_tasks_reported_each_view'] = len(task_rows) == 135
    checks['all_leave_one_API_analyses'] = len(leave_one) == 46
    checks['CRAFT_transition_denominators'] = all(sum(v.values()) == 450 for v in transitions.values())
    result = {'analysis_type': 'post_outcome_conditional_estimation_no_pvalues', 'bootstrap': bootstrap, 'methods': methods,
              'comparisons': comparisons, 'operators': ops, 'per_api': api_rows, 'per_task': task_rows,
              'leave_one_api_out': leave_one, 'resource_group_sensitivity': subgroups, 'cost': cost,
              'CRAFT_to_Gandalf_wall_ratio': cost_ratio, 'repair_transitions': transitions,
              'valid_ledger': summary['ledger'], 'all_M5_billing': summary['total_billing_ledger'],
              'checks': checks, 'all_checks_pass': all(checks.values()),
              'analysis_python': sys.version, 'numpy_version': np.__version__}
    write(OUT / 'statistics.json', result)
    assert result['all_checks_pass'], {k: v for k, v in checks.items() if not v}
    print({'statistics_complete': True, 'checks': len(checks), 'paired_reference_difference': comparisons['craft_repaired_minus_gandalf_component']['end_to_end_numerical_rate']}, flush=True)


if __name__ == '__main__':
    main()
