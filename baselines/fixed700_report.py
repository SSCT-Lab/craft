"""Validate and export full-cohort results; keep historical provenance distinct."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import subprocess
import hashlib
import ast
import os
import re

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed700 import ROOT, cohort


def sent_requests(request):
    # A dispatched request has an in-flight send beyond any recorded 429s.
    return max(1, len(request['transport']) + int(request['status'] == 'dispatched'))


def oracle_availability_audit(run):
    """Disclose the frozen v1 runner's feedback on an unavailable oracle.

    This audit never rewrites requests, selected programs, or measured outcomes.
    An executable first attempt already contributes one to both S columns.
    """
    missing = []
    for fixture in sorted((run / 'fixtures').iterdir()):
        if fixture.is_dir() and not (fixture / 'outputs.npz').exists():
            missing.append(fixture.name)
    affected = []
    for path in sorted(run.glob('cases/*/attempt_1/result.json')):
        first = load(path)
        if not first['execution']['executable'] or first['numeric_diagnostic'].get('agrees') is not None:
            continue
        case_dir = path.parent.parent
        second_request = case_dir / 'attempt_2/request.json'
        if not second_request.exists():
            continue
        terminal = load(case_dir / 'terminal.json')
        if terminal['S_first'] != 1 or terminal['S'] != 1:
            raise ValueError('Unknown-oracle feedback changed success retention')
        request = load(second_request)
        affected.append({'case_id': case_dir.name, 'source_api': terminal['source_api'],
                         'reason': first['numeric_diagnostic'].get('reason'),
                         'selected_attempt': terminal['selected_attempt'],
                         'S_first': 1, 'S': 1,
                         'extra_sent_requests': sent_requests(request),
                         'extra_known_tokens': (request['response']['usage']['total_tokens']
                                                if request['status'] == 'completed' else None),
                         'request_sha256': digest(second_request)})
    return {'kind': 'post_run_protocol_deviation_audit',
            'missing_reference_output_case_ids': missing,
            'feedback_on_unknown_oracle': affected,
            'affected_cases': len(affected), 'S_counts_affected': False,
            'selected_program_and_cost_may_be_affected': bool(affected),
            'explanation': ('Frozen v1 DLLens sent feedback when numeric.agrees was not True, '
                            'including None. The feedback incorrectly described unavailable comparison '
                            'as disagreement. These first attempts were already executable, so S_first/S '
                            'do not change; selected code and extra usage are disclosed without rewriting evidence.'),
            'raw_evidence_modified': False}


def dllens_scope_audit():
    """Run only the pinned author's pure discovery functions, not missing imports."""
    vendor = ROOT / 'baselines/vendor/dllens'
    upstream = load(ROOT / 'baselines/sources.lock.json')['tools']['dllens']
    inputs = ['utils/utils.py', 'codes/counterpart/counterpart_agent.py',
              'data/torch_api_list.txt', 'data/torch_skip_pref.json']
    for relative in inputs:
        raw = subprocess.check_output(['git', '-C', str(vendor), 'show', upstream['commit'] + ':' + relative])
        if raw != (vendor / relative).read_bytes():
            raise ValueError('Official discovery input changed')
    namespace = {'ast': ast, 're': re, 'json': json}
    for name, functions in [('utils/utils.py', {'get_api_name', 'get_pkg_name', 'get_args_list', 'string_startswith'}),
                            ('codes/counterpart/counterpart_agent.py', {'load_apis'})]:
        tree = ast.parse((vendor / name).read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        if {n.name for n in nodes} != functions: raise ValueError('Official discovery functions missing')
        exec(compile(ast.Module(body=nodes, type_ignores=[]), name, 'exec'), namespace)
    previous = Path.cwd()
    try:
        os.chdir(vendor)
        allowed = {namespace['get_api_name'](s) for s in namespace['load_apis'](package_name='', library_name='pytorch')}
    finally:
        os.chdir(previous)
    _, rows = cohort()
    classes = [r for r in rows if r['source_api'].rsplit('.', 1)[-1][0].isupper()]
    result = {'kind': 'source_only_method_scope_audit', 'source_N': 700,
              'class_api_cases': len(classes), 'class_apis': sorted({r['source_api'] for r in classes}),
              'official_dllens_filter_executed': True, 'official_discovery_api_count': len(allowed),
              'cohort_cases_within_official_discovery': sum(r['source_api'] in allowed for r in rows),
              'case_eligibility': {r['case_id']: r['source_api'] in allowed for r in rows},
              'official_api_names': sorted(allowed), 'commit': upstream['commit'],
              'policy': 'Use original load_apis with all packages. All 700 stay in denominator; scope projection does not rewrite actual executions.',
              'source_hashes': {str((vendor / name).relative_to(ROOT)): digest(vendor / name) for name in inputs}}
    atomic_json(ROOT / 'baselines/reports/fixed700/source_scope_audit.json', result)
    return result


def publish(method, run):
    summary = load(run / 'summary.json')
    if summary['completed'] != 700 or summary['N'] != 700:
        raise ValueError('Do not publish a partial campaign as full-cohort results')
    _, original = cohort()
    source_ids = {r['case_id'] for r in original}
    with (run / 'case_results.csv').open(encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    if len(records) != 700 or {r['case_id'] for r in records} != source_ids:
        raise ValueError('Published rows do not equal the original frozen cohort')
    if sum(int(r['S']) for r in records) != summary['S']:
        raise ValueError('Summary disagrees with per-case execution evidence')
    receipts_verified = 0
    verified_terminals = {}
    if method == 'gandalf':
        for p in run.glob('gandalf/tasks/*/terminal.json'):
            terminal = load(p)
            verified_terminals[terminal['case_id']] = terminal['record']
            for receipt in terminal['receipts']:
                if digest(Path(receipt['path'])) != receipt['sha256']:
                    raise ValueError('Changed native Gandalf evidence')
                receipts_verified += 1
    else:
        for p in run.glob('cases/*/terminal.json'):
            terminal = load(p)
            verified_terminals[terminal['case_id']] = terminal
            for name, expected in terminal['evidence_sha256'].items():
                if digest(p.parent / name) != expected:
                    raise ValueError('Changed target/request evidence')
                receipts_verified += 1
        if sum(int(r['S_first']) for r in records) != summary['S_first']:
            raise ValueError('First-attempt summary mismatch')
    if set(verified_terminals) != source_ids:
        raise ValueError('Missing authoritative case terminals')
    for row in records:
        terminal = verified_terminals[row['case_id']]
        if any(str(terminal[k]) != row[k] for k in ('S', 'status', 'source_api')):
            raise ValueError('CSV differs from authoritative terminal')
    destination = ROOT / f'experiments/craft_vs_{method}/pytorch2tensorflow/results'
    if (destination / 'intent_review.json').exists():
        raise ValueError('Reviewed publication already exists; refresh comparison without --method rather than replacing reviewed P with raw placeholders')
    destination.mkdir(parents=True, exist_ok=True)
    names = ['summary.json', 'case_results.csv', 'campaign.json', 'audits.json', 'review_template.csv']
    for name in names:
        shutil.copyfile(run / name, destination / name)
    # The frozen runner intentionally never repeats an ambiguous request. The
    # exporter includes reconciled timeouts in sent requests without inventing
    # token usage. The original summary remains untouched in the raw run.
    all_usage = Counter()
    unknown_usage = 0
    if method != 'gandalf':
        for path in run.glob('cases/*/attempt_*/request.json'):
            request = load(path)
            all_usage['requests'] += sent_requests(request)
            if request['status'] == 'completed':
                all_usage['completed_requests'] += 1
                for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    all_usage[key] += request['response']['usage'][key]
            else:
                unknown_usage += 1
        summary['usage'] = {**all_usage, 'accounting_unknown': bool(unknown_usage),
                            'unknown_usage_requests': unknown_usage,
                            'request_count_definition': 'Client dispatch attempts; delivery and provider usage of unreplied attempts are unknown.',
                            'token_totals_are_known_lower_bounds': bool(unknown_usage)}
        interrupted = [r for r in verified_terminals.values() if r.get('transport_usage_unknown')]
        summary['generation_interrupted_cases'] = len(interrupted)
        summary['interrupted_without_executable_target'] = sum(not r['S'] for r in interrupted)
        summary['completion_definition'] = 'All 700 cases have a terminal record; transport interruptions are not evidence of semantic failure.'
        if method == 'dllens':
            oracle_audit = oracle_availability_audit(run)
            atomic_json(destination / 'oracle_availability_audit.json', oracle_audit)
            names.append('oracle_availability_audit.json')
            summary['feedback_on_unknown_oracle_cases'] = oracle_audit['affected_cases']
            scope = dllens_scope_audit()
            included = [r for r in records if scope['case_eligibility'][r['case_id']]]
            summary['official_discovery_scope_projection'] = {
                'kind': 'source_only_gate_projection_not_separate_execution', 'N_unchanged': 700,
                'supported_source_cases': len(included), 'unsupported_source_cases': 700 - len(included),
                'S_first': sum(int(r['S_first']) for r in included), 'S': sum(int(r['S']) for r in included),
                'full_paper_fuzzer_reproduced': False,
                'scope_audit_sha256': digest(ROOT / 'baselines/reports/fixed700/source_scope_audit.json')}
        atomic_json(destination / 'summary.json', summary)
    if method == 'gandalf':
        diagnostics = [load(p) for p in run.rglob('numeric_diagnostic.json')]
        first = summary['S']
        numeric = sum(r.get('agrees') is True for r in diagnostics)
    else:
        first, numeric = summary['S_first'], summary['numeric_agrees']
    first_usage = Counter()
    first_unknown = 0
    if method != 'gandalf':
        for path in run.glob('cases/*/attempt_1/request.json'):
            request = load(path)
            first_usage['requests'] += sent_requests(request)
            if request['status'] == 'completed':
                first_usage['total_tokens'] += request['response']['usage']['total_tokens']
            else:
                first_unknown += 1
    pinned_source = None
    if method != 'gandalf':
        upstream = load(ROOT / 'baselines/sources.lock.json')['tools'][method]
        relative = ('codes/prompt_text/counterpart_collection_prefix.py' if method == 'dllens'
                    else 'MirrorFuzz/src/APIsMatcher/Mather.py')
        repository = ROOT / 'baselines/vendor' / method
        original = subprocess.check_output(['git', '-C', str(repository), 'show', upstream['commit'] + ':' + relative])
        expected = hashlib.sha256(original).hexdigest()
        if expected != digest(repository / relative):
            raise ValueError('Pinned upstream component was modified')
        pinned_source = {'repository': upstream['url'], 'commit': upstream['commit'], 'file': relative, 'sha256': expected}
    proof = {'kind': 'locally_executed_fixed_source_adaptation', 'source_commit': '1c1c5349edcad9910c15ea9e2511880324ad278d',
             'case_id_set_matches': True, 'receipts_verified': receipts_verified, 'raw_evidence_directory': str(run),
             'numerically_agreeing': numeric, 'numeric_diagnostic_is_P': False,
             'P_pending': True, 'full_paper_fuzzer_reproduced': False, 'first_attempt_usage': dict(first_usage),
             'unknown_usage_requests': unknown_usage,
             'first_attempt_unknown_usage_requests': first_unknown, 'pinned_upstream_component': pinned_source,
             'files_sha256': {name: digest(destination / name) for name in names}}
    atomic_json(destination / 'verification.json', proof)
    text = (f'# {method}：PT→TF 固定源输入适配实测\n\n'
            f'本次运行完成 700/700 例，源 case ID 与公开冻结数据完全一致。首轮 S={first}（{first / 700:.2%}），'
            f'最终 S={summary["S"]}（{summary["S"] / 700:.2%}）。P 未完成两份独立审核，保持 null。\n\n'
            f'数值诊断一致 {numeric} 例，不等价于语义保持 P。失败分类：`{json.dumps(summary["status_counts"], ensure_ascii=False)}`。\n\n'
            '这是本地固定源输入迁移适配，非原论文完整 fuzzing / DQN 实验。与 CRAFT 历史数据同样例、同框架版本，'
            '没有证明历史总 token/费用/时间相等；首轮与修复轮必须分开读。\n\n'
            '[完整协议、来源及差异](../../../../baselines/FIXED700.md) · [统一对照表](../../../../baselines/reports/fixed700/comparison.md)\n\n'
            '`case_results.csv` 为逐例结果，`campaign.json` 固定输入与实现，`audits.json` 和 `review_template.csv` 用于独立审核，'
            f'`verification.json` 保存导出哈希和证据位置。原始请求/响应/目标程序/执行日志保存在 `{run.relative_to(ROOT)}`，没有凭证。\n')
    text += ('\n`evidence.tar.gz` 和 `evidence_manifest.json` 提供可携带的原始证据；源 fixture 使用公开数据目录。'
             '用 `python -m baselines.fixed700_evidence verify --output 本结果目录` 验证包内每个文件。\n')
    if method != 'gandalf':
        text += (f'\n其中 {summary["generation_interrupted_cases"]} 例有未收到响应的请求，'
                 f'{summary["interrupted_without_executable_target"]} 例因此在中断时未保留可执行目标。'
                 '700/700 表示全部样例已有终态；不能把传输中断解释为方法的语义失败。未知 token 不估填。\n')
    if method == 'dllens':
        projected = summary['official_discovery_scope_projection']
        text += (f'\n官方 API 发现范围覆盖 {projected["supported_source_cases"]}/700 例。按这一源端门禁进行统计、'
                 f'分母仍为 700 时，首轮 S={projected["S_first"]}，反馈后 S={projected["S"]}。'
                 '这是同次运行的范围投影，不是另一次原版 fuzzing 实验；完整适配的额外能力不能归给原版。\n')
        text += (f'\n冻结 v1 实现对 {summary["feedback_on_unknown_oracle_cases"]} 个首轮已成功但数值比较不可用的样例也发送了反馈，'
                 '与协议中的“数值不一致”条件有偏差。S_first/S 不受影响；额外用量和最终代码选择可能受影响，'
                 '逐例记录见 `oracle_availability_audit.json`，原请求和程序均未改写。\n')
    (destination / 'README.md').write_text(text)
    return proof


def case_matrix(output):
    """Join original case IDs, never join by API name or select successful rows."""
    _, cases = cohort()
    expected_ids = {r['case_id'] for r in cases}
    sources = []
    for name in ['crossprobe', 'tensorscope', 'xamt', 'gandalf', 'dllens', 'mirrorfuzz']:
        path = ROOT / f'experiments/craft_vs_{name}/pytorch2tensorflow/results/case_results.csv'
        if not path.exists():
            return None
        with path.open(encoding='utf-8-sig') as stream:
            sources.append((name, path, list(csv.DictReader(stream))))
    by_method = {}
    for name, path, records in sources:
        if name in {'gandalf', 'dllens', 'mirrorfuzz'}:
            groups = {name + '_fixed_source_adaptation': records}
        else:
            groups = {method: [r for r in records if r['method'] == method]
                      for method in dict.fromkeys(r['method'] for r in records)}
        for method, group in groups.items():
            if len(group) != 700 or {r['case_id'] for r in group} != expected_ids:
                raise ValueError('Incomplete per-case matrix input')
            indexed = {r['case_id']: r for r in group}
            if method in by_method:
                old = by_method[method]
                if any((old[k]['S'], old[k]['P']) != (indexed[k]['S'], indexed[k]['P']) for k in expected_ids):
                    raise ValueError('Conflicting historical labels across comparisons')
                continue
            by_method[method] = indexed
    columns = ['case_id', 'source_api']
    for method, indexed in by_method.items():
        columns.extend(method + '_' + flag for flag in ('S_first', 'S', 'P_first', 'P')
                       if flag in next(iter(indexed.values())))
    with (output / 'case_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for case in cases:
            row = {key: case[key] for key in ('case_id', 'source_api')}
            for method, indexed in by_method.items():
                item = indexed[case['case_id']]
                if item['source_api'] != case['source_api']:
                    raise ValueError('Case API identity mismatch')
                row.update({method + '_' + key: item[key] for key in ('S_first', 'S', 'P_first', 'P') if key in item})
            writer.writerow(row)
    return {'rows': 700, 'methods': list(by_method),
            'sha256': digest(output / 'case_comparison.csv'),
            'interpretation': 'Historical P and independently agent-reviewed new P have separate provenance. Empty P means pending. Uncertain reviewed cases do not count as preserved. No ranking or significance test.'}


def compare():
    output = ROOT / 'baselines/reports/fixed700'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    review_complete = {}
    for comparison in ['crossprobe', 'tensorscope', 'xamt']:
        source = ROOT / f'experiments/craft_vs_{comparison}/pytorch2tensorflow/results/summary.json'
        for name, result in load(source)['methods'].items():
            if name in seen: continue
            seen.add(name)
            rows.append({'method': name, 'provenance': 'upstream_historical', 'stage': 'merged_targeted_retries' if name == 'craft_merged' else 'original',
                         'N': result['N'], 'S': result['S'], 'S_over_N': result['S_over_N'], 'P': result['P'],
                         'P_source': 'upstream_historical_labels',
                         'requests': None, 'total_tokens': None, 'source': str(source.relative_to(ROOT)), 'source_sha256': digest(source)})
    for name in ['gandalf', 'dllens', 'mirrorfuzz']:
        source = ROOT / f'experiments/craft_vs_{name}/pytorch2tensorflow/results/summary.json'
        if not source.exists():
            review_complete[name] = False
            rows.append({'method': name, 'provenance': 'not_completed', 'N': 700, 'S': None, 'P': None})
            continue
        result = load(source)
        review_complete[name] = result.get('intent_review_complete', False)
        verification = load(source.parent / 'verification.json')
        for stage in (['native'] if name == 'gandalf' else ['first', 'with_feedback']):
            s = result['S_first'] if stage == 'first' else result['S']
            rows.append({'method': name + '_fixed_source_adaptation', 'provenance': 'local_actual_execution',
                         'stage': stage, 'N': 700, 'S': s, 'S_over_N': s / 700,
                         'P': result.get('P_first') if stage == 'first' else result['P'],
                         'P_source': result.get('intent_review_kind', 'pending'),
                         'uncertain': result.get('intent_review_stages', {}).get(
                             'first' if stage == 'first' else 'final', {}).get('labels', {}).get('uncertain', 0)
                             if result.get('intent_review_complete') else None,
                         'requests': (0 if name == 'gandalf' else verification['first_attempt_usage'].get('requests', 0)
                                      if stage == 'first' else result['usage']['requests']),
                         'total_tokens': (0 if name == 'gandalf' else verification['first_attempt_usage'].get('total_tokens', 0)
                                          if stage == 'first' else result['usage']['total_tokens']),
                         'unknown_usage_requests': (verification.get('first_attempt_unknown_usage_requests', 0)
                                                    if stage == 'first' else verification['unknown_usage_requests']),
                         'source': str(source.relative_to(ROOT)), 'source_sha256': digest(source)})
    report = {'direction': 'pytorch2tensorflow', 'N': 700, 'rows': rows,
              'same_frozen_cohort': True, 'strict_common_total_budget_verified': False,
              'ranking_available': False, 'new_P_reviews_complete': all(review_complete.values()),
              'historical_P_reaudited_under_new_protocol': False,
              'known_historical_review_error': 'craft_merged retains torch.fmod pttf-e75f3f10a185bac8 adjudication error; original labels not rewritten'}
    report['case_matrix'] = case_matrix(output)
    for row in rows:
        row['P_over_N'] = row['P'] / row['N'] if row.get('P') is not None else None
        row['P_over_S'] = row['P'] / row['S'] if row.get('P') is not None and row.get('S') else None
    atomic_json(output / 'comparison.json', report)
    fields = ['method', 'provenance', 'stage', 'N', 'S', 'S_over_N', 'P', 'P_over_N', 'P_over_S', 'P_source', 'uncertain', 'requests', 'total_tokens', 'unknown_usage_requests', 'source', 'source_sha256']
    with (output / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    text = ['# PT→TF：700 例固定源输入对照', '',
            '新结果来自本机实际调用和执行，历史行从固定的 CRAFT 提交读取。新 baseline 为明确标记的迁移适配。'
            '新 P 的审核来源单列；未完成项以 — 表示，不填零。独立 agent 审核不是人工金标准，也未重新审核历史 P。', '',
            '| 方法 | 来源 / 阶段 | S / 700 | S/N | P | P/N | P/S | uncertain |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    show = lambda value: '—' if value is None else str(value)
    for r in rows:
        rate = f'{r["S_over_N"]:.2%}' if r.get('S_over_N') is not None else '—'
        pn = f'{r["P_over_N"]:.2%}' if r.get('P_over_N') is not None else '—'
        ps = f'{r["P_over_S"]:.2%}' if r.get('P_over_S') is not None else '—'
        text.append(f'| {r["method"]} | {r["provenance"]} / {r.get("stage", "")} | {show(r["S"])} | {rate} | {show(r["P"])} | {pn} | {ps} | {show(r.get("uncertain"))} |')
    text += ['', '| 方法 / 阶段 | P 来源 | 请求尝试 | 已知 token | 未知用量请求 |',
             '| --- | --- | ---: | ---: | ---: |']
    for r in rows:
        text.append(f'| {r["method"]} / {r.get("stage", "")} | {r.get("P_source", "pending")} | '
                    f'{show(r.get("requests"))} | {show(r.get("total_tokens"))} | {show(r.get("unknown_usage_requests"))} |')
    text += ['', '首轮和反馈后的 S 分别保留。请求数计客户端发起次数（包括无响应尝试，其是否到达服务端未知），修复行的 token 包括首轮和反馈；匹配/embedding 预处理另记。'
             'Gandalf 不用 LLM。响应未返回的请求仍计入发送数，其 token 无法补算；若各工具 summary.json 的 accounting_unknown=true，表中 token 只是已知下界。历史请求/token 未公开，不能从这张表得出同总预算的排名或显著性结论。', '',
             'CRAFT merged 是原始成功加对 210 个失败样例的定向重试，不能冒充首轮。其 P 沿用上游标签，包含已知 torch.fmod 裁决错误。', '',
             '[方法、假设和复跑命令](../../FIXED700.md)。每工具原始逐例结果、代码和请求由各结果目录的 verification.json 指向。', '']
    if report['case_matrix']:
        text += ['[700 例逐例对照 CSV](case_comparison.csv) 按原始 case ID 对齐全部方法，空白 P 表示尚未审核；'
                 '新工具失败样例的 P=0 来自执行失败，并非完成了语义审核。', '']
    if report['new_P_reviews_complete']:
        text += ['三项新 baseline 的首轮/最终 P 来自两份独立 agent 审核及后续裁决，'
                 '逐程序证据见各结果目录 intent_review.json。uncertain 不计入 preserved，具体数量另列；'
                 '同一模型体系的审查错误可能相关，路径也可能暴露方法。历史 P 没有按本轮重审，因此不作混合标签来源的严格排名。', '']
    text += ['[源端重放](source_replay/README.md)：700/700 均在本机执行成功；695 例数值一致，4 例没有可比较的存档输出，'
             '1 例未初始化内存值不同。该核查不改变目标端 S/P。', '']
    dllens_result = ROOT / 'experiments/craft_vs_dllens/pytorch2tensorflow/results/summary.json'
    if dllens_result.exists():
        projection = load(dllens_result)['official_discovery_scope_projection']
        text += [f'DLLens 官方发现范围只覆盖 {projection["supported_source_cases"]}/700 例。按原始发现范围门禁统计（分母不变），'
                 f'首轮 S={projection["S_first"]}，反馈后 S={projection["S"]}；上表完整适配还包含范围扩展，不能当作原版能力。', '']
        if 'P' in projection:
            text += [f'同一范围投影的 P：首轮 {projection["P_first"]}，反馈后 {projection["P"]}，分母均为 700。', '']
    if (ROOT / 'baselines/reports/output_policy_20261209/changes.json').exists():
        text += ['[2026-12-09 输出口径统一与独立复审](../output_policy_20261209/README.md)：'
                 '允许已执行的逆布局恢复及受限表示等价；原审核和生成记录保留，新标签逐例可追溯。', '']
    if any(r.get('P_source') == 'independent_agent_with_human_adjudication' for r in report['rows']):
        text += ['[2026-12-10 人工最终裁决](../human_adjudication_20261210/README.md)：93 份原 uncertain 程序由用户整体裁决，'
                 '第 88 例 preserved，其余 changed；逐项技术理由未提供，原判断保留。', '']
    (output / 'comparison.md').write_text('\n'.join(text))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['gandalf', 'dllens', 'mirrorfuzz'])
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.method:
        if not args.run: parser.error('--run is required with --method')
        publish(args.method, args.run.resolve())
    result = compare()
    print(json.dumps({'rows': len(result['rows']), 'strict_common_total_budget_verified': False}))


if __name__ == '__main__': main()
