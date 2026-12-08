"""Summarize completed bidirectional adaptations and baseline-only API usage."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from experiments.code.shared.checkpoints import atomic_json, digest, load
from .fixed805_report import result_directory

ROOT = Path(__file__).resolve().parents[1]


def report() -> dict:
    rows = []
    methods = ['dllens', 'gandalf', 'mirrorfuzz']
    for direction, n in [('pytorch2tensorflow', 700), ('tensorflow2pytorch', 805)]:
        for method in methods:
            directory = (ROOT / f'experiments/craft_vs_{method}/{direction}/results'
                         if direction == 'pytorch2tensorflow' else result_directory(method))
            path = directory / 'summary.json'
            result = load(path)
            if result['N'] != n or result['completed'] != n or not result.get('intent_review_complete'):
                raise ValueError('Only completed and independently reviewed campaigns belong in final comparison')
            usage = (result['usage'] if method != 'gandalf' else
                     dict(requests=0, completed_requests=0, prompt_tokens=0,
                          completion_tokens=0, total_tokens=0, unknown_usage_requests=0))
            if usage['total_tokens'] != usage['prompt_tokens'] + usage['completion_tokens']:
                raise ValueError('Inconsistent provider usage')
            rows.append({'direction': direction, 'method': method, 'N': n,
                         'S_first': result.get('S_first', result['S']), 'S': result['S'],
                         'P_first': result['P_first'], 'P': result['P'],
                         'uncertain': result['intent_review_stages']['final']['labels'].get('uncertain', 0),
                         'P_source': 'independent_agent', 'usage': usage,
                         'source': path.relative_to(ROOT).as_posix(), 'source_sha256': digest(path)})
    fields = ['requests', 'completed_requests', 'prompt_tokens', 'completion_tokens',
              'total_tokens', 'unknown_usage_requests']
    totals = {k: sum(r['usage'].get(k, 0) for r in rows) for k in fields}
    value = {'schema_version': 3, 'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'scope': 'Completed baseline fixed-source generation campaigns, first plus feedback cumulative usage.',
             'model': 'qwen-plus-2025-12-01', 'rows': rows, 'known_usage_lower_bound': totals,
             'strict_equal_total_budget_verified': False, 'full_original_fuzzers_reproduced': False,
             'currency_cost': None,
             'limitations': ['Unreplied request usage is unknown and not zero.',
                            'Historical CRAFT P is not re-audited; historical total usage is incomplete.',
                            'TF-to-PT v2 fixes unavailable numeric feedback; PT-to-TF v1 evidence is unchanged.',
                            'Preprocessing, connectivity probes and other experiments are outside API generation usage.']}
    output = ROOT / 'baselines/reports/directional_comparison'
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'comparison.json', value)
    lines = ['# 双方向固定源 baseline 结果', '',
             '| 方向 | 本地适配 | N | 首轮 S/P | 最终 S/P | uncertain |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        label = 'PT→TF' if r['direction'] == 'pytorch2tensorflow' else 'TF→PT'
        lines.append(f'| {label} | {r["method"]} | {r["N"]} | {r["S_first"]}/{r["P_first"]} | {r["S"]}/{r["P"]} | {r["uncertain"]} |')
    lines += ['', 'P 为两位独立 agent 审核及必要裁决后的 preserved 数量，不是人工金标准。uncertain 不计入 P，也不视为已经证明 changed。各方向保留完整分母；原生 Gandalf 只有一次执行，不使用 LLM。', '',
              '三项均为固定源迁移适配，非完整原始 fuzzing/DQN 复现。两方向的源 API 范围和 v1/v2 反馈条件存在已披露差异；历史 CRAFT P 和用量来源不同，不作严格等预算排名。', '',
              '[PT→TF 历史与新增对照](../fixed700/comparison.md) · [TF→PT 历史与新增对照](../fixed805/comparison.md)', '']
    (output / 'README.md').write_text('\n'.join(lines))
    usage_dir = ROOT / 'baselines/reports/task_usage/2026-12-08'
    usage_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(usage_dir / 'usage.json', value)
    lines = ['# Baseline 实验 token 用量', '',
             '累计各方向首轮及最多一次反馈生成。输入/输出 token 来自服务商响应；分方向、分方法保留来源摘要哈希。Gandalf 不调用 LLM。', '',
             '| 方向 | 方法 | 请求尝试 | 已知输入 | 已知输出 | 已知总 token | 用量未知请求 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        u = r['usage']; label = 'PT→TF' if r['direction'] == 'pytorch2tensorflow' else 'TF→PT'
        lines.append(f'| {label} | {r["method"]} | {u["requests"]:,} | {u["prompt_tokens"]:,} | {u["completion_tokens"]:,} | {u["total_tokens"]:,} | {u.get("unknown_usage_requests", 0)} |')
    lines += [f'| 合计 | | {totals["requests"]:,} | {totals["prompt_tokens"]:,} | {totals["completion_tokens"]:,} | {totals["total_tokens"]:,} | {totals["unknown_usage_requests"]} |', '',
              '未知用量不能填零；已知总量为下界。请求尝试包含未回复请求，其是否到达服务商未知。首轮与反馈累计结果只相加一次；不将首轮重复计入总量。没有账单依据，不推算金额。', '',
              '[结构化结果与来源](usage.json) · [双方向结果](../../directional_comparison/README.md)', '']
    (usage_dir / 'README.md').write_text('\n'.join(lines))
    return {'campaigns': len(rows), 'known_generation_tokens': totals['total_tokens']}


if __name__ == '__main__':
    print(json.dumps(report()))
