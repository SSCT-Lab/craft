"""Render final three-metric report from complete evidence/audit records only."""
from pathlib import Path
import argparse
import csv
import json
import sys
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import read_json,write_json,sha256


def render(run_name):
    if Path(run_name).name!=run_name or run_name in {'.','..'}:raise ValueError('Invalid run name')
    run=ROOT/'results'/run_name
    summary=read_json(run/'summary.json')
    engineering=read_json(run/'engineering_verification.json')
    accounting=read_json(run/'qwen_intent_review/accounting.json')
    if not summary['comparison_complete'] or not engineering['passed'] or accounting['unresolved_review_ids']:
        raise ValueError('Comparison engineering/intent review incomplete')
    cases=read_json(ROOT/'data/pilot_cases.json')
    ts={r['case_id']:r for r in read_json(run/'records.json')}
    reference=summary.get('craft_reference',{})
    craft={r['case_id']:r for r in read_json(reference.get('records_path',ROOT/'data/craft_reuse/records.json'))}
    ts_audits={r['case_id']:r for r in read_json(run/'audits_finalized.json')}
    craft_audits={r['case_id']:r for r in read_json(reference.get('audits_path',ROOT/'data/craft_reuse/audits.json'))}
    rows=[]
    for case in cases:
        cid=case['case_id']
        row={'case_id':cid,'tensorflow_api':case['tf_api']}
        for method,records,audits in [('craft',craft,craft_audits),('tensorscope',ts,ts_audits)]:
            row[method+'_S']=int(bool(records[cid]['executable']))
            row[method+'_P']=int(bool(audits[cid].get('counts_as_preserved')))
            row[method+'_intent_label']=audits[cid]['label'] if records[cid]['executable'] else 'not_applicable_nonexecutable'
        row['tensorscope_status']=ts[cid]['status']
        rows.append(row)
    for method in ['craft','tensorscope']:
        m=summary['metrics'][method]
        assert m['N']==len(cases) and m['S']==sum(r[method+'_S'] for r in rows)
        assert m['P_final']==sum(r[method+'_P'] for r in rows)
    with (run/'per_case_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# CRAFT 与 TensorScope：TF→PyTorch 小批量结果','',
           '日期：2026-11-17。最终有效运行：`'+run_name+'`。相同冻结分母 N='+str(len(cases))+'；TensorScope沿用已完成运行，CRAFT按用户指定采用映射补齐版既有记录。此次比较口径更新不执行任何方法或模型请求。全量未启动。','',
           '| 方法 | 可执行迁移数量 S | 可执行迁移成功率 S/N | 保留核心测试意图数量 P |',
           '|---|---:|---:|---:|']
    for method,label in [('craft',reference.get('display_name','CRAFT完整方法（既有记录）')),('tensorscope','TensorScope（论文机制补齐的固定种子迁移适配）')]:
        m=summary['metrics'][method]
        lines.append(f"| {label} | {m['S']} | {m['migration_success_rate']*100:.2f}% | {m['P_final']} |")
    lines += ['', '## 逐条结果','', '| TF API | CRAFT S | CRAFT P | TensorScope S | TensorScope P | TensorScope意图标签 |','|---|---:|---:|---:|---:|---|']
    for r in rows:lines.append(f"| {r['tensorflow_api']} | {r['craft_S']} | {r['craft_P']} | {r['tensorscope_S']} | {r['tensorscope_P']} | {r['tensorscope_intent_label']} |")
    lines += ['', '## 失败与工程修订','',
      '- `tf.nn.conv2d`：当前onnx2torch1.5.15的Conv转换要求权重为initializer，冻结filter作为图输入时转换失败。该构图与TensorScope公开TF→PT包装路线一致；没有通过改变原输入绑定策略来提高成功数。',
      '- `tf.bitcast`：tf2onnx未支持该算子，保留的Bitcast节点无法通过ONNX opset17校验。',
      '- 首轮pilot_v1发现本实验补齐代码的TF OpDef可变参数端口编号错误，误拒绝concat；该轮已整体作废。修复后39项验收全部通过，再对原12条TensorScope完整重跑为本轮。没有从两轮中选择性拼接结果，也没有重跑CRAFT。','',
      '## 意图审查及结论边界','',
      '- P与S分别计算。输出一致仅作数值诊断，不能替代核心运算、输入、参数、边界和无绕过等证据。',
      '- TensorScope P由Qwen Plus同一快照模型的两个独立无历史上下文辅助核验；分歧可由第三独立上下文裁决。这不是独立人类审查，模型系统性错误可能相关。',
      '- CRAFT P沿用既有审查标签，审查者来源与本次Qwen辅助核验不同；使用相同六项标准，但存在审查来源差异。',
      '- 当前CRAFT对照为用户指定的映射补齐版本，源记录属于观察既有小批量后开展的扩展；原版CRAFT比较保留在comparison_history/original_craft，不与新版逐条拼接。',
      '- TensorScope为受限论文重实现与固定种子迁移适配；实际框架实现谓词抽取覆盖边界见补齐说明，不能把本表当作者历史完整工具的精确复现或六框架缺陷发现结论。',
      '- N=12是复用的既有小批量，仅用于此次流程及结果核验，不能外推全部1053条用例。当前没有同口径CRAFT全量历史记录，全量继续保持关闭。','',
      '## 复核入口','',
      '- [机器可读汇总](summary.json)、[逐条指标](per_case_metrics.csv)。',
      '- [工程证据校验](engineering_verification.json)、[意图审查结果](audits_finalized.json)。',
      '- [模型核验协议与请求账本](qwen_intent_review/protocol.json)、[请求及token统计](qwen_intent_review/accounting.json)。',
      '- [执行代码与核验工具快照](implementation_snapshot/manifest.json)。',
      '- CRAFT复用来源：`'+reference.get('source_run','pilot_v4_20261117_v3_run')+'`，方法键`'+reference.get('source_method','craft')+'`；无本轮CRAFT执行。',
      '- [CRAFT参照切换与源输入一致性](comparison_revision.json)；复算使用`tools/recompute_comparison.py --run-name '+run_name+'`。','']
    report=run/'PILOT_REPORT.md';report.write_text('\n'.join(lines),encoding='utf-8')
    write_json(run/'report_provenance.json',{'report_tool_sha256':sha256(__file__),
        'summary_sha256':sha256(run/'summary.json'),'engineering_sha256':sha256(run/'engineering_verification.json'),
        'audit_accounting_sha256':sha256(run/'qwen_intent_review/accounting.json'),
        'per_case_csv_sha256':sha256(run/'per_case_metrics.csv'),'report_sha256':sha256(report),
        'craft_reference':reference})
    return str(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',required=True)
    print(render(p.parse_args().run_name))
