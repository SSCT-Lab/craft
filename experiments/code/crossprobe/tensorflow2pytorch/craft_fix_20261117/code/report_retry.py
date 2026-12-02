"""Summarize actual failed-only observations without rerunning any program."""
import argparse,csv,io,json
from collections import Counter,defaultdict
from fix_common import ROOT,OLD,read,atomic,sha,full,fixture_ok
from run_retry import summarize

def report(name='r1'):
 run=ROOT/'runs'/name;summary=summarize(run);campaign=read(run/'campaign.json')
 full.assert_lock(read(ROOT/'READY.json')['artifact_lock'])
 cs=campaign['cases'];assert len(cs)==219 and all(fixture_ok(c) for c in cs)
 old=[r for r in read(OLD/'records_all.json') if r['group']=='craft_completed_map'];prior={r['case_id']:r for r in old}
 assert all(not prior[c['case_id']]['executable'] for c in cs)
 records={r['case_id']:r for r in read(run/'records_all.json')};audits={a['case_id']:a for a in read(run/'audits_finalized.json')}
 byapi=defaultdict(lambda:Counter());rows=[];locks={};ledger=Counter();tokens=0
 for i,c in enumerate(cs):
  r=records.get(c['case_id'],{});a=audits.get(c['case_id'],{});api=c['tf_api']
  row={'case_id':c['case_id'],'original_case_index':c['original_case_index'],'source_api':api,
    'old_status':prior[c['case_id']]['status'],'new_target_api':c.get('pytorch_api'),'new_status':r.get('status','pending'),
    'S':r.get('executable'),'intent_label':a.get('label') if r.get('executable') else None,'review_status':a.get('review_status'),
    'target_code_path':r.get('target_code_path'),'trace_path':r.get('execution',{}).get('trace_path')}
  rows.append(row);byapi[api]['N']+=1;byapi[api]['completed']+=bool(r);byapi[api]['S']+=bool(r.get('executable'))
  if r.get('executable') and a.get('review_status') in {'agreed','adjudicated'}:byapi[api][a['label']]+=1
  task=run/'t'/f'{i:04d}'
  if full.terminal_valid(task):locks.update(read(task/'terminal.json')['artifact_lock'])
  for p in task.glob('a/*/requests/*.json'):
   q=read(p);ledger[q['status']]+=1;tokens+=(q.get('usage') or {}).get('total_tokens',0);locks[str(p.resolve())]=sha(p)
  for p in task.glob('a/*/art/*/input_binding_receipts.json'):locks[str(p.resolve())]=sha(p)
 atomic(run/'case_comparison.json',rows)
 buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (run/'case_comparison.csv').write_text('\ufeff'+buf.getvalue(),encoding='utf-8',newline='')
 atomic(run/'per_api_results.json',{k:dict(v) for k,v in sorted(byapi.items())})
 check={'passed':len(records)==219 and summary['pending']==0 and not ledger['dispatched_outcome_unknown'] and not ledger['transport_outcome_unknown'],
   'source_count':219,'previous_successes_executed':0,'crossprobe_executed':False,'source_fixture_hashes_verified':True,
   'ready_sha256':sha(ROOT/'READY.json'),'terminal_count':len(records),'request_statuses':dict(ledger),'known_total_tokens':tokens,
   'artifact_lock':locks,'summary':summary}
 atomic(run/'final_verification.json',check)
 mapping=read(ROOT/'inputs/mapping_v2.json')
 text=f'''# CRAFT 失败用例修复重试记录

本次只运行旧 F1 中 CRAFT 未成功迁移的219条原始用例（135条旧未映射、84条已映射但运行失败）。旧586条成功结果保持原样，未重跑全805条，也未运行任何CrossProbe组。冻结源文件、数据、种子及源用例集合均不变。

## 修复与映射

- 冻结数组按参数语义绑定；对未知、歧义或会重新采样的数据描述显式拒绝；保留准备和导出阶段的绑定收据。
- 为数值算子以及卷积/池化等布局提供源语义适配，处理参数含义、返回结构、SAME padding、转置卷积输出尺寸等差异。
- 映射表共210行，启用{mapping['enabled_mapping_count']}项，新增7项：{', '.join(mapping['newly_mapped'])}。每项记录共享输入域和限制；不将不支持域伪报为可迁移。
- Qwen模型、修复/fuzz预算和CPU配置沿用F1；每50条一批，两条并发，单例和逐请求记录持续落盘，已完成付费回复可重放，未知结果不自动重发。

## 本次观察

- 已完成 {summary['completed']}/219，待完成 {summary['pending']}。
- 新增可运行迁移 S={summary['S']}，失败用例恢复比例 {summary['S']/219:.2%}。
- 独立意图审查 P={summary['P']}，待审 {summary['intent_pending']}。P只统计实际成功重试且完成两位独立审查或第三方裁决的目标。
- 保留历史成功结果后的跨版本累计可运行覆盖为586+{summary['S']}={586+summary['S']}。这不是修复版在全部805条上重新验证的成功率。
- 本轮请求状态 {dict(ledger)}，已知token数 {tokens:,}。

逐条结果见 `runs/{name}/case_comparison.csv`；逐API结果见 `runs/{name}/per_api_results.json`；模型请求、目标程序、执行trace、绑定收据、审查证据及最终哈希清单保存在本次run内。
'''
 (ROOT/'REPORT.md').write_text(text,encoding='utf-8');return check

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run-name',default='r1');a=p.parse_args();r=report(a.run_name)
 print(json.dumps({k:v for k,v in r.items() if k!='artifact_lock'},ensure_ascii=False))
