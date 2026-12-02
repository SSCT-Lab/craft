"""Publish final accounting only after all native tasks and final intent reviews finish."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import summarize_full

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from checkpoint_store import atomic_json, digest, load, utc_now


def main():
    review_progress = load(OUT / 'intent_review_progress_final.json')
    assert review_progress['review_complete'] and review_progress['pending'] == 0
    assert review_progress['audit_protocol_version'] == 'v4_1_rationale_before_verdict'
    assert load(OUT / 'intent_review_progress.json')['review_complete'], 'Preliminary worker must stop before promoting final results'
    batches = [load(p) for p in sorted((OUT / 'intent_batches_final').glob('batch_*.json')) if not p.name.endswith('_worker.json')]
    assert all(b['state'] in {'completed', 'interrupted'} for b in batches)
    gate = load(OUT / 'validation/intent_final_format_gate.json')
    for r in gate['reviews']:
        assert digest(OUT / 'intent_reviews_final' / r['case_id'] / 'finalized.json') == r['finalized_sha256']
    all_new = [r['case_id'] for r in gate['reviews']] + [cid for b in batches for cid in b['newly_completed_case_ids']]
    assert len(all_new) == len(set(all_new)) == 245
    assert set(all_new) == {e['case_id'] for e in load(OUT / 'review_packet_manifest_v4.json')['cases']}
    accounting = []
    for version in range(1, 6):
        folder = OUT / ('intent_reviews_final' if version == 5 else 'intent_reviews' if version == 1 else f'intent_reviews_v{version}')
        requests = list(folder.glob('*/review_*/attempt_*/request.json'))
        responses = [load(p) for p in folder.glob('*/review_*/attempt_*/response.json')]
        assert all(v['model'].startswith('qwen-plus') for v in responses)
        accounting.append({'version': 'v4.1_final' if version == 5 else version, 'included_in_final_P': version == 5,
            'http_attempts': len(requests), 'responses': len(responses),
            'known_total_tokens': sum((v.get('usage') or {}).get('total_tokens', 0) for v in responses),
            'reviewed_new_cases': len(list(folder.glob('*/finalized.json')))})
    account = {'provider': 'Alibaba DashScope', 'model': 'qwen-plus-2025-12-01',
        'versions': accounting, 'total_new_http_attempts': sum(a['http_attempts'] for a in accounting),
        'total_new_responses': sum(a['responses'] for a in accounting),
        'total_new_known_tokens': sum(a['known_total_tokens'] for a in accounting),
        'reused_pilot_http_requests_not_resent': 12, 'CRAFT_requests_in_this_run': 0,
        'credential_values_recorded': False}
    assert account['total_new_http_attempts'] <= 1470
    assert account['total_new_http_attempts'] == review_progress['total_http_attempts_including_superseded']
    atomic_json(OUT / 'intent_request_accounting.json', account)
    if not (OUT / 'audits_preliminary_v4.json').exists():
        atomic_json(OUT / 'audits_preliminary_v4.json', load(OUT / 'audits_finalized.json'))
        atomic_json(OUT / 'intent_review_progress_preliminary_v4.json', load(OUT / 'intent_review_progress.json'))
    atomic_json(OUT / 'audits_finalized.json', load(OUT / 'audits_finalized_final.json'))
    atomic_json(OUT / 'intent_review_progress.json', review_progress)
    summarize_full.main()
    summary = load(OUT / 'summary.json')
    summary['intent_request_accounting'] = account
    summary['intent_protocol'] = {'version': review_progress['audit_protocol_version'],
        'current_new_case_audits': 'intent_reviews_final/', 'preliminary_rounds_excluded': [1, 2, 3, 4],
        'independence_scope': 'separate contexts of the same Qwen Plus model; not different models or human reviewers',
        'source_reference': 'actual shared executable frozen source, not unrealized prose descriptions',
        'CRAFT_P_source': 'existing external independent-agent audits; no CRAFT re-review in this run'}
    atomic_json(OUT / 'summary.json', summary)
    x = summary['XAMT']; c = summary['CRAFT_read_only']
    assert x['intent_review_complete'] and c['intent_review_complete']
    native = load(OUT / 'progress.json')
    if not (OUT / 'native_progress_at_execution_end.json').exists():
        atomic_json(OUT / 'native_progress_at_execution_end.json', native)
    native.update(state='completed', finalized_utc=utc_now(), P=x['P'],
        P_confirmed_lower_bound=x['P'], intent_reviews_pending=0, intent_review_complete=True,
        intent_model_requests_this_run=account['total_new_http_attempts'],
        model_request_count_note='remote_model_requests=0 refers only to the original native execution worker')
    atomic_json(OUT / 'progress.json', native)
    campaign = load(OUT / 'campaign.json')
    records = {r['case_id']: r for r in load(OUT / 'records.json')}
    audits = {a['case_id']: a for a in load(OUT / 'audits_finalized.json')}
    cf_records = {r['case_id']: r for r in load(OUT / 'external_CRAFT_snapshot/records.json')}
    cf_audits = {a['case_id']: a for a in load(OUT / 'external_CRAFT_snapshot/audits.json')}
    cases = {r['case_id']: r for r in load(ROOT / 'data/eligible_cases.source_only.json')}
    paired = []; by_api = defaultdict(Counter)
    for cid in campaign['case_ids']:
        r = records[cid]; a = audits.get(cid, {}); ca = cf_audits.get(cid, {})
        row = {'case_id': cid, 'source_api': cases[cid]['tf_api'],
            'xamt_status': r['status'], 'xamt_target_api': (r.get('execution') or {}).get('expected_api'),
            'xamt_S': bool(r['executable']), 'xamt_P': bool(a.get('counts_as_preserved')),
            'xamt_intent_label': a.get('label') if r['executable'] else None,
            'xamt_review_id': a.get('review_id'), 'pilot_reused': bool(r.get('reused_pilot')),
            'CRAFT_S': bool(cf_records[cid]['executable']), 'CRAFT_P': bool(ca.get('counts_as_preserved')),
            'CRAFT_intent_label': ca.get('label') if cf_records[cid]['executable'] else None}
        paired.append(row); b = by_api[row['source_api']]; b['N'] += 1
        for key in ['xamt_S', 'xamt_P', 'CRAFT_S', 'CRAFT_P']:
            b[key] += row[key]
    atomic_json(OUT / 'paired_case_results.json', paired)
    atomic_json(OUT / 'by_source_api.json', {api: dict(v) for api, v in sorted(by_api.items())})
    statuses = Counter(a.get('review_status') for a in audits.values())
    final_round = accounting[-1]
    preliminary_requests = account['total_new_http_attempts'] - final_round['http_attempts']
    text = f'''# TensorFlow→PyTorch全量对比记录（2026-11-17）

本次XAMT全量及意图审查均已完成。CRAFT完整方法只读复用其他实验的既有全量执行和独立审查记录，本次没有启动CRAFT，也没有重跑已有12条XAMT小批量。

## 三个主指标

共同分母N=805。S要求生成目标在PyTorch原生环境实际可运行；P仅统计S中经过独立审查、保留冻结源用例核心测试意图的数量。

对XAMT，S具体表示利用其固定跨框架API对应关系与参数对齐机制，为同一冻结源用例构造的可运行目标调用数量。这是既有测试复用场景的统一适配评价，不是原论文的API匹配准确率或缺陷发现率。

| 方法 | 成功适配/迁移数量S | 成功率S/N | 保留核心测试意图数量P |
| --- | ---: | ---: | ---: |
| CRAFT完整方法（既有结果只读复用） | {c['S']} | {c['migration_success_rate_percent']:.2f}% | {c['P']} |
| XAMT 2025论文机制补齐的固定源用例适配 | {x['S']} | {x['migration_success_rate_percent']:.2f}% | {x['P']} |

该协议下CRAFT的S多{c['S']-x['S']}条，成功率高{c['migration_success_rate_percent']-x['migration_success_rate_percent']:.2f}个百分点；P多{c['P']-x['P']}条。结论限于当前冻结语料、版本与补齐适配实现，不能推广为原论文所有任务上的优劣。

XAMT的251条可运行结果中：preserved={x['P']}、changed={x['changed']}、uncertain={x['uncertain']}，待审0条。CRAFT既有586条可运行结果中：preserved=524、changed=61、uncertain=1，待审0条。uncertain不计入P；程序可运行本身不等于意图保留，也未将输出数值一致设为S的要求。

## 范围、配置与复用

原始1053条中，预先冻结的源端正常可执行805条进入共同主分母；源运行失败199条、预期源错误14条、fixture错误35条共248条单列。两方法805个ID以及源用例、种子、结构化输入和四类fixture哈希逐条一致。没有按XAMT是否找到映射缩小分母。

XAMT固定2025官方v1.0.0、提交`273327b8667519f5af4b2340a43320b52e634476`。原始上游工件未改，新版Xamt++亦未动。公开仓库缺失模块按论文补齐，故应使用表中的完整方法名称，不能表述为作者原工件端到端精确复现。重实现选择见[补齐说明](XAMT_RECONSTRUCTION.md)。

全量与pilot使用相同方法、匹配/模型工件和输入；10项方法文件、24项运行设施文件、19项数据/模型工件均保留锁。本地SBERT为`all-MiniLM-L6-v2`，修订`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`；匹配和转换不调用生成式模型。PyTorch 2.7.1+cpu、TensorFlow 2.20.0、NumPy 1.26.4；CPU、单线程、单次目标执行超时60秒、种子20261116。固定输入主指标不运行会改变输入分布的反馈fuzzing。

12条pilot逐条核对源身份、fixture、匹配及生成代码哈希后复用。新增处理793条：253条实际调用目标框架；其余无匹配/绑定不支持也保存失败终态。连同pilot既有6条目标执行，共259条进入执行，其中251条可运行、8条运行失败；另有542条no_match、4条unsupported_binding。所有805条均记账。

## 意图审查口径与质量控制

P以共同的实际冻结源程序及输入为参照，核对核心运算、张量数据/结构、语义参数、实际边界条件、已编码属性断言和未绕过执行六项。部分源文字描述与实际fixture不一致，例如描述“输入0”但冻结值为1.5777；此类迁移前已有的数据质量问题不能归因于目标方法。未编码在源程序中的断言、GPU/梯度要求及未实现的文字条件，不推定已被保留。

新增245条可运行XAMT均采用同一最终v4.1协议：每条两个独立Qwen Plus上下文，标签不同时由只读原始证据的第三上下文仲裁。模型为`qwen-plus-2025-12-01`。既有6条pilot可运行审查直接复用。最终251条中，双份一致{statuses['agreed']}条、第三份仲裁{statuses['adjudicated']}条。

前三个首50条诊断轮次暴露内部ATen辅助输出/公开返回混读、输入/输出形状误引，以及把源描述/fixture差异误归因为迁移。v4初审进一步发现少量合法JSON先写错误标签、理由末尾又自我修正的输出问题。所有初审材料、响应和标签保留，但不进入主P；未跨版本挑选有利标签。最终v4.1沿用v4的证据和六维标准，只调整输出为“简洁最终理由→checklist→最终标签”，限制理由长度、提高响应上限至4000 token以避免截断。两条格式诊断通过后，对全部245条统一取得两份新的最终审查；诊断的两条也直接复用，没有重复请求。迁移方法、源输入、S和CRAFT结果始终不变。

用户明确授权发送245条最小材料。请求只含结构化输入/参数、数组摘要、实际公开调用轨迹和公开API文档；无完整程序、密钥、本地项目路径或CRAFT答案。原始批准清单与更小视图的逐条推导及哈希均可核验。密钥只从运行环境读取。

本次新发Qwen请求合计{account['total_new_http_attempts']}次，获得{account['total_new_responses']}份响应，已知总token {account['total_new_known_tokens']:,}；其中最终v4.1为{final_round['http_attempts']}次/{final_round['known_total_tokens']:,} token，其余{preliminary_requests}次为保留但不计入P的初审/质量诊断。既有pilot的12次请求没有重发。完整核算见运行目录`intent_request_accounting.json`。

两份独立上下文来自同一模型，不代表不同模型或人工金标。CRAFT的P沿用外部既有independent_agent审查，本次未重审；两方法沿用相同六维指标口径，但审查人员/上下文和材料形式不完全相同。P仍受模型误判和证据范围限制，不是全域语义等价证明。

## 断点、记录与核验

原生执行按50条划分17批（最后5条），每条原子提交终态、每10秒更新心跳，日志逐事件flush/fsync。确实先停在首批断点后恢复，首批58份终态在后续执行后保持相同哈希，说明已完成用例未被重跑。最终审查也逐份请求/响应/审定结果原子落盘，两条格式诊断后余243条以至多50条一批完成。发生中断时直接复用已完成审查和已保存响应。

最终审查曾在最后4条暂停：模型返回裸布尔值而非审查对象，解析器缺少顶层类型校验。修复后用8种非法JSON形状及6份已有有效响应验证，保留原代码快照和哈希修订记录，仅恢复这4条。已完成的241条新增审查、6条pilot及已有的部分单份有效审查均复用。第5审查批次的中断和第6批次的4条恢复记录均保留；这是响应解析修复，未改变材料、六维标准或已有审定标签。

记录目录：`../results/full_v1_20261117/`。

- `summary.json`、`paired_case_results.json`、`by_source_api.json`：最终主指标、805条配对明细和按源API汇总。
- `campaign.json`、`tasks/<id>/terminal.json`、`batches/`、`events.jsonl`：固定配置、唯一终态、17批摘要及执行日志。
- `intent_reviews_final/`、`intent_batches_final/`、`intent_review_progress_final.json`、`audits_finalized.json`：最终审查原件、批次及审定覆盖层；不改写执行终态。
- `full_review_approval*.json`、`review_packet_manifest*.json`、`full_review_protocol_final.json`：授权、材料清单、派生关系和最终审查协议。
- `external_CRAFT_snapshot/`：只读导入的CRAFT结果；原来源及哈希见`summary.json`。
- `validation/final_integrity.json`：805条唯一覆盖、3220份fixture、1325份证据回执、版本锁、首58条及最终审查断点哈希、模型请求范围的最终核验。

新增恢复检查与原有合成检查共43项通过。结果核验命令（不会执行目标或调用模型）：

```powershell
& 'D:/anaconda3/python.exe' -B -X utf8 experiments/craft_vs_xamt/tensorflow2pytorch/results/full_v1_20261117/verify_full.py --require-intent-complete
```

恢复命令和细节见[全量运行说明](FULL_EXECUTION.md)。
'''
    report = ROOT / 'docs/FULL_REPORT_20261117.md'
    report.write_text(text, encoding='utf-8')
    atomic_json(OUT / 'final_artifact_manifest.json', {
        'created_utc': utc_now(), 'N': 805,
        'files': {str(p.relative_to(ROOT)): digest(p) for p in [report, OUT / 'summary.json',
            OUT / 'paired_case_results.json', OUT / 'by_source_api.json', OUT / 'audits_finalized.json',
            OUT / 'intent_request_accounting.json', OUT / 'full_review_protocol_final.json']},
        'terminal_hashes': {cid: digest(OUT / 'tasks' / cid / 'terminal.json') for cid in campaign['case_ids']},
        'final_intent_audit_hashes': {cid: digest(OUT / 'intent_reviews_final' / cid / 'finalized.json') for cid in all_new}})
    print(json.dumps({'report': str(report), 'N': 805, 'XAMT_S': x['S'], 'XAMT_P': x['P'],
        'CRAFT_S': c['S'], 'CRAFT_P': c['P'], 'CRAFT_executed': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()
