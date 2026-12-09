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
    additional = []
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
                         'P_source': result['intent_review_kind'], 'usage': usage,
                         'source': path.relative_to(ROOT).as_posix(), 'source_sha256': digest(path)})
            if result.get('harness_correction'):
                correction = result['harness_correction']
                source = ROOT / correction['accounting_source']
                if digest(source) != correction['accounting_sha256']:
                    raise ValueError('Changed harness-correction accounting')
                additional.append({'direction': direction, 'method': method,
                                   'kind': 'unused_harness_error_requests',
                                   'usage': correction['extra_usage'],
                                   'source': correction['accounting_source'],
                                   'source_sha256': correction['accounting_sha256'],
                                   'included_in_S_or_P': False})
    fields = ['requests', 'completed_requests', 'prompt_tokens', 'completion_tokens',
              'total_tokens', 'unknown_usage_requests']
    setup = []
    for name in ('connection_probe', 'rate_limit_probe'):
        path = ROOT / f'baselines/reports/fixed805/preflight/{name}.json'
        probe = load(path)
        if (probe['status'] not in ('completed', 200) or
                (name == 'connection_probe' and len(probe['transport']) != 1)):
            raise ValueError('Probe request-count assumption changed')
        u = probe['response']['usage']
        if probe['response']['model'] != 'qwen-plus-2025-12-01' or u['total_tokens'] != u['prompt_tokens'] + u['completion_tokens']:
            raise ValueError('Probe model or usage differs')
        setup.append({'direction': 'tensorflow2pytorch', 'method': 'shared_setup', 'kind': name,
                      'usage': {**u, 'requests': 1, 'completed_requests': 1, 'unknown_usage_requests': 0},
                      'source': path.relative_to(ROOT).as_posix(), 'source_sha256': digest(path),
                      'included_in_S_or_P': False})
    generation_totals = {k: sum(r['usage'].get(k, 0) for r in rows + additional) for k in fields}
    totals = {k: generation_totals[k] + sum(r['usage'].get(k, 0) for r in setup) for k in fields}
    value = {'schema_version': 3, 'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'scope': 'Recorded baseline generation, unused harness-error requests, and the two TF-to-PT service probes; identical reused requests counted once.',
             'model': 'qwen-plus-2025-12-01', 'rows': rows, 'known_usage_lower_bound': totals,
             'additional_generation_usage': additional,
             'setup_api_usage': setup, 'known_generation_usage_lower_bound': generation_totals,
             'strict_equal_total_budget_verified': False, 'full_original_fuzzers_reproduced': False,
             'currency_cost': None,
             'limitations': ['Unreplied request usage is unknown and not zero.',
                            'Historical CRAFT P is not re-audited; historical total usage is incomplete.',
                            'TF-to-PT v3 corrects a local target checker and reuses identical requests; unused prior requests are separate overhead.',
                            'TF-to-PT fixes unavailable numeric feedback; PT-to-TF v1 evidence is unchanged.',
                            'Local embedding makes no provider LLM request. Two recorded TF-to-PT probes are separate setup API usage; other historical setup activity is not reconstructed.']}
    output = ROOT / 'baselines/reports/directional_comparison'
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'comparison.json', value)
    lines = ['# 双方向固定源 baseline 结果', '',
             '| 方向 | 本地适配 | N | 首轮 S/P | 最终 S/P | uncertain |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        label = 'PT→TF' if r['direction'] == 'pytorch2tensorflow' else 'TF→PT'
        lines.append(f'| {label} | {r["method"]} | {r["N"]} | {r["S_first"]}/{r["P_first"]} | {r["S"]}/{r["P"]} | {r["uncertain"]} |')
    lines += ['', 'P 来自已归档的两位独立 agent 审核及后续裁决；后续人工裁决的来源另行记录。uncertain 不计入 P，也不视为已经证明 changed。各方向保留完整分母；原生 Gandalf 只有一次执行，不使用 LLM。', '',
              '三项均为固定源迁移适配，非完整原始 fuzzing/DQN 复现。两方向的源 API 范围、反馈条件和执行接口存在已披露差异；TF→PT v3 修正检查器错误并按完整请求哈希复用响应。历史 CRAFT P 和用量来源不同，不作严格等预算排名。', '',
              '[PT→TF 历史与新增对照](../fixed700/comparison.md) · [TF→PT 历史与新增对照](../fixed805/comparison.md)', '']
    if (ROOT / 'baselines/reports/output_policy_20261209/changes.json').exists():
        lines += ['[当前输出口径与50份独立复审](../output_policy_20261209/README.md)：'
                  '新判断保留原记录，S、生成预算和token台账不变。', '']
    (output / 'README.md').write_text('\n'.join(lines))
    if any(r['P_source'] == 'independent_agent_with_human_adjudication' for r in rows):
        with (output / 'README.md').open('a') as stream:
            stream.write('\n[2026-12-10 人工最终裁决](../human_adjudication_20261210/README.md)：93 份原 uncertain 程序中，'
                         '第 88 例 preserved，其余 92 例 changed；单人整体裁决，未提供逐项技术理由，原 agent 判断保留。\n')
    usage_dir = ROOT / 'baselines/reports/task_usage/2026-12-08'
    usage_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(usage_dir / 'usage.json', value)
    lines = ['# Baseline 实验 token 用量', '',
             '累计各方向首轮及最多一次反馈生成，并单列检查器错误引发的额外请求和本轮两次连接探针。输入/输出 token 来自服务商响应；相同请求的复用响应只计一次。Gandalf 不调用 LLM。', '',
             '| 方向 | 方法 | 请求尝试 | 已知输入 | 已知输出 | 已知总 token | 用量未知请求 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        u = r['usage']; label = 'PT→TF' if r['direction'] == 'pytorch2tensorflow' else 'TF→PT'
        lines.append(f'| {label} | {r["method"]} | {u["requests"]:,} | {u["prompt_tokens"]:,} | {u["completion_tokens"]:,} | {u["total_tokens"]:,} | {u.get("unknown_usage_requests", 0)} |')
    for extra in additional:
        u = extra['usage']
        lines.append(f'| TF→PT 额外开销 | {extra["method"]} 检查器错误请求 | {u["requests"]:,} | {u["prompt_tokens"]:,} | {u["completion_tokens"]:,} | {u["total_tokens"]:,} | {u.get("unknown_usage_requests", 0)} |')
    for probe in setup:
        u = probe['usage']
        lines.append(f'| TF→PT 环境检查 | {probe["kind"]} | {u["requests"]:,} | {u["prompt_tokens"]:,} | {u["completion_tokens"]:,} | {u["total_tokens"]:,} | 0 |')
    lines += [f'| 合计 | | {totals["requests"]:,} | {totals["prompt_tokens"]:,} | {totals["completion_tokens"]:,} | {totals["total_tokens"]:,} | {totals["unknown_usage_requests"]} |', '',
              '未知用量不能填零；已知总量为下界。请求尝试包含 HTTP 重试和未回复请求，未知用量列按逻辑生成调用计数，两个计数单位不同。未回复请求是否到达服务商未知，HTTP 429 的响应也没有 token usage。首轮与反馈累计结果只相加一次；不将首轮重复计入总量。没有账单依据，不推算金额。', '',
              '检查器更正前的同一首轮请求全部保留；未采用的旧反馈不计入正式成绩，但保留在总用量中。未知响应没有重发。', '',
              f'生成活动已知用量为 {generation_totals["total_tokens"]:,} token；另有两次本轮服务探针共 {sum(p["usage"]["total_tokens"] for p in setup)} token，不属于成绩阶段。本地 BGE embedding 不调用 LLM API；其他历史前置调用未重建。', '',
              '[结构化结果与来源](usage.json) · [双方向结果](../../directional_comparison/README.md)', '']
    if (ROOT / 'baselines/reports/task_usage/2026-12-09-audit/audit.json').exists():
        lines += ['[逐请求去重与 42 次未知用量核查](../2026-12-09-audit/README.md)：'
                  '已核对原始请求、响应 ID 和复用关系；实际重试与重复计数分别统计。', '']
    (usage_dir / 'README.md').write_text('\n'.join(lines))
    return {'campaigns': len(rows), 'known_generation_tokens': generation_totals['total_tokens'],
            'known_baseline_api_tokens_including_setup': totals['total_tokens']}


if __name__ == '__main__':
    print(json.dumps(report()))
