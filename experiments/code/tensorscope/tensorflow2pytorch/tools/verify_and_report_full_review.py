"""Recompute full TensorScope metrics and verify every Qwen evidence/response link.

This checks provenance, completeness, schemas and counting; semantic verdicts
remain Qwen-assisted judgments, not independent human ground truth.
"""
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import argparse
import copy
import io
import csv
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import full_intent_review as R


def verify_and_report(name):
    run=R.F.run_path(name);directory=run/'intent_review'
    m=R.verify_manifest(run)
    with R.F.FileLock(directory/'controller.lock'):
        reviews=R.verified_completions(run)
        if set(reviews)!=set(m['case_ids']):raise ValueError('Intent review is not complete')
        execution=R.F.load_checkpoints(run,verify=True)
        if len(execution)!=1053:raise ValueError('Original task universe is incomplete')
        all_ledgers=[];review_statuses=Counter();adjudications=0
        for cid in m['case_ids']:
            packet=R.F.read(directory/'packets'/f'{cid}.json')
            without_hash={k:v for k,v in packet.items() if k!='packet_sha256'}
            if R.canonical_hash(without_hash)!=packet['packet_sha256']:raise ValueError('Packet self-hash mismatch')
            for key,path in packet['evidence_paths'].items():
                if key!='source_contract' and R.F.sha(path)!=packet['evidence_sha256'][key]:raise ValueError('Packet evidence changed')
            ledger_by_session={};parsed={}
            for session in ['A','B','C']:
                ledgers=[]
                for p in sorted((directory/'sessions'/session/cid).glob('attempt_*.json')):
                    row=R.F.read(p);all_ledgers.append(row);ledgers.append(row)
                    expected=R.Q.request_for(packet,session)
                    if row['request']!=expected or row['request_sha256']!=R.canonical_hash(expected):raise ValueError('Request prompt/body differs from frozen protocol')
                    if row['packet_sha256']!=packet['packet_sha256']:raise ValueError('Ledger packet mismatch')
                    if R.Q.SECRET.search(p.read_text(encoding='utf-8')):raise ValueError('Credential-like data found in ledger')
                    if row['status']=='completed_validated':
                        if row['response_model']!=R.Q.MODEL:raise ValueError('Returned model differs from pinned snapshot')
                        result=R.Q.parsed_review(row['response']['choices'][0]['message']['content'],packet,session)
                        if result!=row['review']:raise ValueError('Saved review differs from raw model response')
                        parsed[session]=result
                ledger_by_session[session]=ledgers
            if not {'A','B'}<=set(parsed):raise ValueError('Missing independent initial reviews')
            disagreement=parsed['A']['label']!=parsed['B']['label']
            if disagreement!=('C' in parsed):raise ValueError('Third review must exactly follow the disagreement rule')
            base_audit=R.F.read(execution[cid]['audit_path'])
            expected=R.finalize_audits([base_audit],[parsed['A'],parsed['B']],
                adjudications=[parsed['C']] if disagreement else [])[0]
            saved=R.F.read(reviews[cid]['audit_path'])
            if expected!=saved:raise ValueError('Final label does not follow frozen agreement/adjudication rules')
            review_statuses[saved['review_status']]+=1;adjudications+=disagreement
        for i,ids in enumerate(m['batch_plans'],1):
            batch=R.F.read(directory/'batches'/f'batch_{i:03d}.complete.json')
            if batch['case_ids']!=ids:raise ValueError('Audit batch membership changed')
            for cid in ids:
                if R.F.sha(directory/'checkpoints'/f'{cid}.json')!=batch['checkpoint_sha256'][cid]:raise ValueError('Audit batch checkpoint hash mismatch')
        all_audits=[];cases=[];flags=[];joined=[]
        for cid,row in execution.items():
            source=R.F.read(row['source_case_path'])
            full_row={'case_id':cid,'tf_api':source['tf_api'],'origin':row['origin'],'state':row['state'],
                      'source_eligible':row['source_eligible'],'source_status':row.get('source_status'),
                      'executable':row['executable'],'intent_label':'not_applicable_source_excluded',
                      'review_status':'not_required','counts_as_preserved':False,
                      'source_case_path':row['source_case_path'],'record_path':row.get('record_path',''),
                      'audit_path':'','execution_checkpoint':str(run/'checkpoints'/f'{cid}.json')}
            joined.append(full_row)
            if not row['source_eligible']:continue
            audit=R.F.read(reviews[cid]['audit_path']) if cid in reviews else R.F.read(row['audit_path'])
            all_audits.append(audit)
            full_row.update(intent_label=audit['label'] if row['executable'] else 'not_applicable_nonexecutable',
                            review_status=audit['review_status'],counts_as_preserved=bool(audit.get('counts_as_preserved')),
                            audit_path=reviews[cid]['audit_path'] if cid in reviews else row['audit_path'])
            cases.append({'case_id':cid,'tf_api':source['tf_api'],'executable':row['executable'],
                          'intent_label':audit['label'] if row['executable'] else 'not_applicable_nonexecutable',
                          'review_status':audit['review_status'],'counts_as_preserved':bool(audit.get('counts_as_preserved')),
                          'audit_path':reviews[cid]['audit_path'] if cid in reviews else row['audit_path']})
            if row['executable'] and audit['label']!='preserved':
                flags.append({'case_id':cid,'tf_api':source['tf_api'],'label':audit['label'],
                              'review_status':audit['review_status'],'checklist':audit['checklist'],
                              'rationale':audit['rationale'],'evidence_paths':audit['evidence_paths'],
                              'all_reviewer_rationales':[r['rationale'] for r in audit['reviewers']],
                              'audit_path':reviews[cid]['audit_path'] if cid in reviews else row['audit_path']})
        N=len(cases);S=sum(c['executable'] for c in cases);P=sum(c['counts_as_preserved'] for c in cases)
        if len(joined)!=1053 or len({c['case_id'] for c in joined})!=1053 or sum(c['source_eligible'] for c in joined)!=N or sum(c['executable'] for c in joined)!=S or sum(c['counts_as_preserved'] for c in joined)!=P:
            raise ValueError('Joined execution/review index differs from the final metrics')
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(joined[0]));writer.writeheader();writer.writerows(joined)
        R.F.atomic_text(run/'case_index.reviewed.csv','\ufeff'+buf.getvalue())
        labels=Counter(a['label'] for a in all_audits if a['executable'])
        if N!=805 or S!=375 or labels['preserved']!=P or sum(labels.values())!=S:raise ValueError('Full metric count mismatch')
        summary=R.F.read(run/'summary.json')['metrics']['tensorscope']
        if (summary['N'],summary['S'],summary['P_final'])!=(N,S,P) or not summary['intent_review_complete']:
            raise ValueError('Published summary differs from evidence')
        usages=[r['usage'] for r in all_ledgers if r.get('usage')]
        accounting=R.F.read(directory/'accounting.json')
        if accounting['http_attempts']!=len(all_ledgers) or accounting['known_total_tokens']!=sum(u.get('total_tokens',0) for u in usages):
            raise ValueError('Model request accounting mismatch')
        verification={'verified_at':R.F.now(),'passed':True,'original_task_count':len(execution),
            'source_eligible_N':N,'S':S,'P':P,'migration_success_rate':S/N,
            'intent_labels_among_executable':dict(labels),'new_reviews_completed':len(reviews),
            'pilot_audits_reused':12,'new_initial_reviews':2*len(reviews),'new_third_reviews':adjudications,
            'review_status_counts_new':dict(review_statuses),'new_http_attempts':len(all_ledgers),
            'known_total_tokens_new':accounting['known_total_tokens'],
            'checks':{'all_1053_execution_artifact_hashes':True,'original_execution_checkpoints_unchanged':True,
                      'all_365_packet_hashes_and_evidence_paths':True,'all_requests_match_frozen_prompts_and_snapshot':True,
                      'all_raw_responses_reparsed_and_schema_valid':True,'agreement_and_blind_third_review_rules':True,
                      'all_8_audit_batch_checkpoint_hashes':True,'metrics_and_usage_recomputed':True,
                      'joined_1053_case_index_counts_match_final_metrics':True,
                      'no_credential_like_content_in_new_request_ledgers':True},
            'limitation':'Verifies provenance, completeness and arithmetic. Intent labels are assisted judgments of stateless contexts of the same Qwen model, not independent human ground truth.',
            'craft_executed':False,'verification_tool_sha256':R.F.sha(__file__)}
        R.save(directory/'final_verification.json',verification)
        R.save(directory/'nonpreserved_or_uncertain_cases.json',flags)
        rows=[]
        for row in flags:
            rows.append({**{k:row[k] for k in ['case_id','tf_api','label','review_status','audit_path']},
                         'nonpass_checks':','.join(k for k,v in row['checklist'].items() if v in {'fail','uncertain'}),
                         'rationale':row['rationale']})
        if rows:
            buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            R.F.atomic_text(directory/'nonpreserved_or_uncertain_cases.csv','\ufeff'+buf.getvalue())
        by_api={}
        for c in cases:
            a=by_api.setdefault(c['tf_api'],{'N':0,'S':0,'P':0,'changed':0,'uncertain':0})
            a['N']+=1;a['S']+=bool(c['executable']);a['P']+=bool(c['counts_as_preserved'])
            for label in ['changed','uncertain']:a[label]+=c['executable'] and c['intent_label']==label
        R.save(run/'per_api_metrics.json',by_api)
        lines=['# TensorScope全量 TensorFlow→PyTorch 实验结果','',
               '日期：'+datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d')+'。本报告只汇总TensorScope，CRAFT由其他项目运行，本项目没有重新执行CRAFT。',
               '', '| 范围 | 数量 |','|---|---:|','| 原始源用例全部归档 | 1053 |',
               '| 复用小批量终态（含成功与失败） | 12 |','| 新处理原始用例 | 1041 |',
               '| 当前源端规则下的有效分母N | 805 |','| 源端排除，单独保存 | 248 |','',
               '| 方法 | 成功迁移数S | 成功率S/N | 经既定Qwen辅助协议确认的意图保持数P |',
               '|---|---:|---:|---:|',f'| TensorScope：论文机制补齐的固定种子迁移适配 | {S} | {100*S/N:.2f}% | {P} |','',
               '## 意图核验结果','',
               f'- 375条可执行目标均有终态：preserved={labels["preserved"]}，changed={labels["changed"]}，uncertain={labels["uncertain"]}，待审=0。',
               f'- 复用小批量10条可执行目标的既有审核，新增365条全部完成A/B；其中{adjudications}条A/B标签分歧，由C仅看原始证据独立核验。',
               f'- 新审核共{len(all_ledgers)}次有账本的HTTP尝试；已知总tokens={accounting["known_total_tokens"]:,}，缺少usage的尝试={accounting["usage_missing_attempts"]}。小批量历史调用不重复计入。',
               '- 六项标准：核心计算、输入数据及结构、参数、边界、原测试表达的检查性质、无绕过；数值相等或仅能运行均不自动决定P。',
               '- 明确uncertain为已审核但证据不足，不计入P；不将它描述为已证实意图改变。',
               '', '## 审核与比较限制','',
               '- 审核为同一Qwen Plus快照的两个独立无历史上下文，分歧由第三上下文核验，不是独立人类双审；系统性误判可能相关。P是既定Qwen辅助协议下确认的数量，不能当作人工确认的语义真值。',
               '- 程序校验覆盖完整性、提示/证据指纹、模型响应格式、裁决规则和计数，并不独立证明每个语义理由都正确。changed与uncertain的全部理由另行导出，便于人工复核。',
               '- 源端排除包括source_failed=199、expected_source_error=14、fixture_error=35；这些属于源任务资格或准备能力边界，未混为目标迁移失败。不得将805条有效分母与原始1053条混用。',
               '- 本实现为受限论文机制重实现和固定种子迁移适配，不声称精确复现作者六框架历史完整工具。',
               '- CRAFT比较版本仍是用户指定的映射补齐版。全量两方法对比需只读取得其他项目CRAFT记录，核对case_id、种子、实际输入和共同源端分母后汇总；本报告不把12条CRAFT小批量与805条TensorScope全量直接比较。','',
               '## 复核入口','',
               '- [机器汇总](summary.json)、[805条有效用例逐条指标](per_case_metrics.csv)、[按API指标](per_api_metrics.json)。',
               '- [1053条处置与审核联合索引](case_index.reviewed.csv)、[源端及迁移执行校验](execution_verification.json)。原执行索引`case_index.csv`保留为审前快照，其中P字段不代表最新审核结果。',
               '- [完整意图审核记录](audits_finalized.json)、[最终审核完整性校验](intent_review/final_verification.json)。',
               '- [changed/uncertain的逐条理由](intent_review/nonpreserved_or_uncertain_cases.json)。',
               '- [审核协议](intent_review/protocol.json)、[请求/响应与usage统计](intent_review/accounting.json)、[明确外发授权](intent_review/external_transfer_authorization.json)。',
               '- [调用节流与网络等待修订](intent_review/transport_revision_v2.json)、[当前调用配置](intent_review/effective_protocol.json)：保留所有已完成审核，只修改调用节奏，模型请求正文和判定规则不变。',
               '- 原始请求/响应在`intent_review/sessions/`；原迁移证据和审核分别保存，均有指纹关联。','']
        R.F.atomic_text(run/'FULL_REPORT.md','\n'.join(lines))
        R.save(directory/'report_provenance.json',{'created_at':R.F.now(),'report_sha256':R.F.sha(run/'FULL_REPORT.md'),
              'summary_sha256':R.F.sha(run/'summary.json'),'audits_sha256':R.F.sha(run/'audits_finalized.json'),
              'reviewed_index_sha256':R.F.sha(run/'case_index.reviewed.csv'),
              'verification_sha256':R.F.sha(directory/'final_verification.json'),
              'report_tool_sha256':R.F.sha(__file__)})
        print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-name',default=R.F.DEFAULT_RUN)
    verify_and_report(parser.parse_args().run_name)
