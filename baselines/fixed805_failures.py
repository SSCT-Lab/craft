"""Describe observed failures without reclassifying benchmark S or semantic P."""
from __future__ import annotations

from collections import Counter
import json

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805 import ROOT
from .fixed805_report import result_directory


def report():
    methods = {}
    for method in ('dllens', 'gandalf', 'mirrorfuzz'):
        summary = load(result_directory(method) / 'summary.json')
        if summary['completed'] != 805:
            raise ValueError('Failure analysis requires the complete cohort')
        data = {'N': 805, 'S': summary['S'], 'status_counts': summary['status_counts'],
                'source': str((result_directory(method) / 'summary.json').relative_to(ROOT)),
                'source_sha256': digest(result_directory(method) / 'summary.json')}
        if method != 'gandalf':
            run = ROOT / 'baselines/runs/fixed805-20261208-v3' / method
            rejected, errors = [], Counter()
            for path in sorted(run.glob('cases/*/terminal.json')):
                terminal = load(path)
                if terminal['status'] != 'target_code_rejected':
                    continue
                execution = path.parent / f'attempt_{terminal["selected_attempt"]}/target/execution.json'
                reason = load(execution)['error']
                errors[reason] += 1
                rejected.append({'case_id': terminal['case_id'], 'source_api': terminal['source_api'],
                                 'selected_attempt': terminal['selected_attempt'],
                                 'reason': reason, 'evidence': str(execution),
                                 'sha256': digest(execution)})
            if len(rejected) != summary['status_counts'].get('target_code_rejected', 0):
                raise ValueError('Rejected target count differs from summary')
            data.update(static_gate_rejection_counts=dict(errors), static_gate_cases=rejected,
                        rejection_reason_is_first_reported_check=True,
                        transport_interrupted_cases=summary['generation_interrupted_cases'],
                        transport_without_executable_target=summary['interrupted_without_executable_target'])
        methods[method] = data
    directory = ROOT / 'baselines/reports/fixed805'
    result = {'kind': 'failure_descriptions_not_new_performance_measurement', 'methods': methods,
              'S_or_P_reclassified': False,
              'static_gate_rejection_does_not_establish_semantic_error': True,
              'historical_craft_used_identical_target_gate': False}
    atomic_json(directory / 'failure_analysis.json', result)
    lines = ['# TF→PT 失败分类与执行接口限制', '',
             '| 方法 | 终态 | 例数 |', '| --- | --- | ---: |']
    for method, data in methods.items():
        for status, count in data['status_counts'].items():
            lines.append(f'| {method} | {status} | {count} |')
    lines += ['', '下面是被本地静态门禁拒绝的最终候选；每例只列检查器首先报告的原因，'
              '不表示已枚举所有代码问题。它们仍保留在 805 分母中，但不能解释为语义审核证明失败。', '',
              '| 方法 | 检查器原因 | 例数 |', '| --- | --- | ---: |']
    for method, data in methods.items():
        for reason, count in data.get('static_gate_rejection_counts', {}).items():
            lines.append(f'| {method} | {reason.replace(chr(10), " ").replace("|", "/")} | {count} |')
    lines += ['', '本地生成接口要求 `tensor(key)` 读取冻结输入，并限制导入、外部文件读取和私有属性。'
              '例如照搬源程序的 Path/np.load 可能在实际运算前被拒绝；这反映迁移提示词与执行接口的适配能力。'
              'CRAFT 历史结果没有通过该门禁重跑，因而不能把全部 S 差异归因于原论文算法。', '',
              '传输中断保留终态和未知用量，没有据此补发请求；执行失败的 P=0 不意味着对其完成了语义审核。'
              '可执行样例的 changed/uncertain 见独立审核结果，未与这里的失败类型混为一类。', '',
              '[逐例原因、来源及哈希](failure_analysis.json) · [协议与假设](../../FIXED805.md)', '']
    (directory / 'failure_analysis.md').write_text('\n'.join(lines))
    return {method: {'S': data['S'], 'static_gate_rejections': len(data.get('static_gate_cases', []))}
            for method, data in methods.items()}


if __name__ == '__main__':
    print(json.dumps(report()))
