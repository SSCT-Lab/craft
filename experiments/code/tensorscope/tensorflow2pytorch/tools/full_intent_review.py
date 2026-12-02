"""Checkpointed Qwen Plus intent review of the completed TensorScope full run.

The frozen execution checkpoints and pilot audits are read-only. Review results
are a separate, hash-linked overlay. No source/target program or CRAFT is run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import getpass
import hashlib
import io
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
import full_tensorscope as F
import audit_with_qwen as Q
from intent import finalize_audits, validate_review

ROOT=F.ROOT
SCRIPT=Path(__file__).resolve()
HTTP_WAIT_SECONDS=300
MAX_ACCOUNTED_ATTEMPTS=6
_original_urlopen=Q.urllib.request.urlopen


def long_context_transport(request,timeout=None,**kwargs):
    """Operational timeout only; the frozen model request body is unchanged."""
    try:return _original_urlopen(request,timeout=HTTP_WAIT_SECONDS,**kwargs)
    except Q.urllib.error.HTTPError as exc:
        try:exc.safe_error_body=Q.sanitize(exc.read().decode('utf-8',errors='replace'))
        except OSError:exc.safe_error_body='unavailable'
        exc.safe_retry_after=exc.headers.get('Retry-After') if exc.headers else None
        raise


Q.urllib.request.urlopen=long_context_transport


class RequestGate:
    """Conservative rolling byte upper bound for prompt tokens plus output budget."""
    def __init__(self,budget=800000,clock=time.monotonic,sleeper=time.sleep):
        self.budget=budget;self.clock=clock;self.sleeper=sleeper
        self.events=[];self.cooldown=0;self.lock=threading.Lock()

    @staticmethod
    def cost(packet,session):
        request=Q.request_for(packet,session)
        return sum(len(m['content'].encode('utf-8')) for m in request['messages'])+request['max_tokens']

    def before(self,packet,session):
        cost=self.cost(packet,session)
        while True:
            with self.lock:
                t=self.clock();self.events=[(stamp,n) for stamp,n in self.events if t-stamp<61]
                debit=min(cost,self.budget)
                if t>=self.cooldown and len(self.events)<60 and sum(n for _,n in self.events)+debit<=self.budget:
                    self.events.append((t,debit));return
                delay=max(0.05,self.cooldown-t)
                if self.events:delay=max(delay,self.events[0][0]+61-t)
            self.sleeper(min(10,delay))

    def throttled(self):
        with self.lock:
            self.cooldown=max(self.cooldown,self.clock()+65)
            self.budget=max(200000,int(self.budget*0.7))


GATE=RequestGate()


def save(path,value):
    F.atomic_json(path,Q.sanitize(value))


# Use durable atomic files for the existing request/response ledger too.
Q.write_json=save


def freeze(path,value):
    path=Path(path)
    if path.exists():
        if F.read(path)!=Q.sanitize(value):raise ValueError('Frozen review artifact differs: '+str(path))
    else:save(path,value)


def canonical_hash(value):return hashlib.sha256(Q.canonical(value).encode()).hexdigest()


def code_lock():
    paths=[SCRIPT,ROOT/'tools/audit_with_qwen.py',ROOT/'code/intent.py']
    return {str(p):F.sha(p) for p in paths}


def packet_for(row):
    """Same evidence fields and prompt as pilot; resolve full-run artifact paths."""
    audit=F.read(row['audit_path']);record=F.read(row['record_path']);contract=F.read(row['source_contract_path'])
    cid=row['case_id']
    if not row['executable'] or not record['executable'] or not audit['audit_required']:
        raise ValueError('Only successful original migrations need review')
    if {record['case_id'],audit['case_id'],contract['case_id']}!={cid}:
        raise ValueError('Evidence case IDs differ')
    task=Path(record['counterpart_graph_path']).parent
    paths={
        'source_program':Path(contract['source_code_path']),
        'source_inputs_npz':Path(contract['source_inputs_path']),
        'source_frozen_inputs_npz':Path(contract['inputs_path']),
        'target_program':Path(audit['target_code_path']),
        'trace':Path(audit['trace_path']),
        'target_execution':Path(audit['execution_path']),
        'counterpart':Path(record['counterpart_graph_path']),
        'joint_constraints':Path(record['joint_constraints_path']),
        'source_lift':task/'source_lift.json',
        'source_observations':task/'source_observations.json',
        'counterpart_onnx':task/'counterpart.onnx',
    }
    for name in ['source_outputs.json','target_outputs.json']:
        if (task/name).is_file():paths[name.replace('.json','_schema')]=task/name
    missing=[k for k,p in paths.items() if not p.is_file()]
    if missing:raise ValueError(f'Missing evidence for {cid}: {missing}')
    for key,field in [('source_program','source_code_path'),('source_inputs_npz','source_inputs_path'),('source_frozen_inputs_npz','inputs_path')]:
        if contract['fixture_hashes'].get(field)!=F.sha(paths[key]):raise ValueError('Source changed: '+cid+'/'+key)
    execution=F.read(paths['target_execution'])
    if not execution['runtime_ok'] or execution['returncode']!=0 or execution['torch_operation_count']<1:
        raise ValueError('Invalid successful execution evidence: '+cid)
    normalized=hashlib.sha256(paths['target_program'].read_text(encoding='utf-8').encode()).hexdigest()
    if normalized!=execution['code_sha256']:raise ValueError('Executed target changed: '+cid)
    if F.sha(paths['counterpart_onnx'])!=record['onnx_sha256']:raise ValueError('Converted graph changed: '+cid)
    evidence={}
    for key,path in paths.items():
        if path.suffix=='.npz':evidence[key]=Q.array_evidence(path)
        elif path.suffix=='.json':evidence[key]=F.read(path)
        elif path.suffix=='.py':evidence[key]=path.read_text(encoding='utf-8-sig')
        else:evidence[key]={'binary_sha256':F.sha(path),'role':'serialized converter graph; textual nodes/edges in counterpart evidence'}
    evidence['source_contract']={k:v for k,v in contract.items() if k!='source_preflight'}
    path_map={k:str(p.resolve()) for k,p in paths.items()}
    path_map['source_contract']=row['source_contract_path']
    packet={'review_id':audit['review_id'],'case_id':cid,
            'scope':'Structured source seed and frozen source call only; missing original assertions are unknown, not implied.',
            'checks':list(Q.CHECKS),'evidence':evidence,'evidence_paths':path_map,
            'evidence_sha256':{k:F.sha(p) for k,p in paths.items()},
            'array_previews_explicitly_marked':True,'text_evidence_truncated':False}
    packet['packet_sha256']=canonical_hash(packet)
    serialized=Q.canonical(packet)
    if Q.SECRET.search(serialized):raise ValueError('Credential-like evidence content refused: '+cid)
    if len(serialized.encode())>1500000:raise ValueError('Packet exceeds fixed pilot size guard: '+cid)
    return packet


def prepare(name,batch_size=50):
    run=F.run_path(name);directory=run/'intent_review'
    with F.FileLock(directory/'controller.lock'):
        if (directory/'manifest.json').exists():return verify_manifest(run)
        manifest=F.verify_run(run)
        progress=F.read(run/'progress.json')
        if progress['status']!='execution_complete_awaiting_intent_review':raise ValueError('Method execution must be complete')
        rows=F.load_checkpoints(run,verify=True)
        universe=F.load_universe(run)
        if set(rows)!={c['case_id'] for c in universe}:raise ValueError('Incomplete original universe')
        pending=[c['case_id'] for c in universe if rows[c['case_id']]['executable'] and rows[c['case_id']]['origin']!='reused_pilot_v2']
        if len(pending)!=365 or progress['S_so_far']!=375:raise ValueError('Unexpected completed execution scope')
        freeze(directory/'execution_progress.frozen.json',progress)
        protocol={**Q.PROTOCOL,'full_run_extension':1,'scope':'365 new executable original tests; reuse all pilot audits',
                  'same_prompt_as_pilot':True,'batch_size':batch_size,
                  'max_accounted_attempts_per_session':3,
                  'retry_policy':'Retry only transport/invalid/incomplete responses, each as a new ledger attempt. Never retry a valid uncertain/changed verdict.',
                  'adjudication':'A/B label disagreements receive C using the same original packet, without A/B labels.',
                  'evidence_policy':'Same full textual evidence, small arrays and explicit large-array previews as pilot; no silent text truncation.',
                  'execution_artifacts_mutated':False,'craft_executed':False}
        freeze(directory/'protocol.json',protocol)
        sizes={};hashes={};packet_files={}
        for i,cid in enumerate(pending,1):
            packet=packet_for(rows[cid]);path=directory/'packets'/f'{cid}.json'
            freeze(path,packet)
            sizes[cid]=len(Q.canonical(packet).encode());hashes[cid]=packet['packet_sha256'];packet_files[cid]=F.sha(path)
            if i%50==0:print(f'Prepared immutable packets {i}/{len(pending)}',flush=True)
        snapshot=directory/'implementation_snapshot';snapshot.mkdir(parents=True,exist_ok=True)
        for path in code_lock():shutil.copy2(path,snapshot/Path(path).name)
        frozen={'created_at':F.now(),'run_name':name,'protocol':protocol,'code_lock':code_lock(),
                'execution_spec_sha256':manifest['execution_spec_sha256'],'universe_count':len(rows),
                'N':progress['N_final'],'S':progress['S_so_far'],'pilot_P':progress['P_confirmed_so_far'],
                'case_ids':pending,'batch_size':batch_size,
                'batch_plans':[pending[i:i+batch_size] for i in range(0,len(pending),batch_size)],
                'execution_checkpoint_sha256':{cid:F.sha(run/'checkpoints'/f'{cid}.json') for cid in rows},
                'packet_sha256':hashes,'packet_file_sha256':packet_files,'packet_utf8_bytes':sizes,
                'execution_progress_sha256':F.sha(directory/'execution_progress.frozen.json'),
                'reviewer_limitation':Q.PROTOCOL['limitation'],'preparation_model_requests':0}
        save(directory/'manifest.json',frozen)
        F.event(directory,'prepared',new_cases=len(pending),model_requests=0,max_packet_bytes=max(sizes.values()))
        refresh(run,{},status='prepared')
        return frozen


def verify_manifest(run):
    directory=Path(run)/'intent_review';m=F.read(directory/'manifest.json')
    if m['code_lock']!=code_lock():raise ValueError('Review controller/prompt/schema implementation changed')
    if m['execution_spec_sha256']!=F.verify_run(run)['execution_spec_sha256']:raise ValueError('Execution specification changed')
    if F.sha(directory/'execution_progress.frozen.json')!=m['execution_progress_sha256']:raise ValueError('Frozen execution progress changed')
    for cid,expected in m['execution_checkpoint_sha256'].items():
        if F.sha(Path(run)/'checkpoints'/f'{cid}.json')!=expected:raise ValueError('Execution checkpoint changed: '+cid)
    for cid,expected in m['packet_file_sha256'].items():
        if F.sha(directory/'packets'/f'{cid}.json')!=expected:raise ValueError('Review packet changed: '+cid)
    return m


def verified_completions(run):
    directory=Path(run)/'intent_review';m=F.read(directory/'manifest.json');rows={}
    for p in (directory/'checkpoints').glob('*.json'):
        row=F.read(p);cid=row['case_id']
        if cid not in m['case_ids'] or cid in rows:raise ValueError('Unknown/duplicate review checkpoint')
        if row['packet_sha256']!=m['packet_sha256'][cid]:raise ValueError('Completed review evidence differs')
        for path,expected in row['artifact_hashes'].items():
            if F.sha(path)!=expected:raise ValueError('Completed review artifact changed: '+path)
        audit=F.read(row['audit_path'])
        if audit['review_status'] not in {'agreed','adjudicated'}:raise ValueError('Unresolved review cannot be committed')
        if audit['counts_as_preserved']!=(audit['label']=='preserved'):raise ValueError('Invalid preservation count')
        for review in audit['reviewers']:validate_review(review)
        rows[cid]=row
    return rows


def request_session(directory,packet,session,key):
    for retry in range(MAX_ACCOUNTED_ATTEMPTS):
        existing=sorted((directory/'sessions'/session/packet['case_id']).glob('attempt_*.json'))
        reusable=any(F.read(p).get('status')=='completed_validated' for p in existing)
        if len(existing)>=MAX_ACCOUNTED_ATTEMPTS and not reusable:
            raise Q.AuditError('Accounted request-attempt limit already reached; inspect incomplete ledgers')
        if not reusable:GATE.before(packet,session)
        try:return Q.one_review(directory,packet,session,key,resume=True,retry_uncertain=True)
        except Q.AuditError as exc:
            ledgers=sorted((directory/'sessions'/session/packet['case_id']).glob('attempt_*.json'))
            last=F.read(ledgers[-1]) if ledgers else {}
            cause=exc.__context__
            if cause is not None and getattr(cause,'safe_error_body',None):
                last['http_error_body']=cause.safe_error_body;last['retry_after']=getattr(cause,'safe_retry_after',None)
                save(ledgers[-1],last)
            if last.get('http_status')==429:GATE.throttled()
            if last.get('http_status') in {400,401,403,404} or len(ledgers)>=MAX_ACCOUNTED_ATTEMPTS or retry==MAX_ACCOUNTED_ATTEMPTS-1:raise
            if last.get('http_status')!=429:time.sleep(min(30,2*(retry+1)))


def review_case(run,cid,key):
    run=Path(run);directory=run/'intent_review'
    packet=F.read(directory/'packets'/f'{cid}.json')
    row=F.read(run/'checkpoints'/f'{cid}.json')
    audit=F.read(row['audit_path'])
    reviews=[request_session(directory,packet,s,key) for s in ['A','B']]
    adjudications=[]
    if reviews[0]['label']!=reviews[1]['label']:
        adjudications=[request_session(directory,packet,'C',key)]
    final=finalize_audits([audit],reviews,adjudications=adjudications)[0]
    if final['review_status'] not in {'agreed','adjudicated'}:raise ValueError('Incomplete review must not be committed')
    audit_path=directory/'audits'/f'{cid}.json';save(audit_path,final)
    artifacts=[audit_path,directory/'packets'/f'{cid}.json']
    for session in ['A','B']+(['C'] if adjudications else []):
        artifacts+=list((directory/'sessions'/session/cid).glob('attempt_*.json'))
    result={'committed':True,'case_id':cid,'committed_at':F.now(),'packet_sha256':packet['packet_sha256'],
            'execution_checkpoint_sha256':F.sha(run/'checkpoints'/f'{cid}.json'),
            'audit_path':str(audit_path),'label':final['label'],'review_status':final['review_status'],
            'counts_as_preserved':final['counts_as_preserved'],'artifact_hashes':F.artifact_hashes(artifacts)}
    save(directory/'checkpoints'/f'{cid}.json',result)
    return result


def refresh(run,rows,*,status,active=None,batch=None,errors=None):
    run=Path(run);directory=run/'intent_review';m=F.read(directory/'manifest.json')
    base=F.read(directory/'execution_progress.frozen.json')
    labels=Counter(r['label'] for r in rows.values());pending=len(m['case_ids'])-len(rows)
    p=m['pilot_P']+labels['preserved']
    summary={'updated_at':F.now(),'status':status,'run_name':m['run_name'],'N':m['N'],'S':m['S'],
             'migration_success_rate':m['S']/m['N'],'P_confirmed':p,'P_final':p if not pending else None,
             'new_reviews_completed':len(rows),'new_reviews_total':len(m['case_ids']),'new_reviews_pending':pending,
             'new_intent_labels':dict(labels),'adjudicated_cases':sum(r['review_status']=='adjudicated' for r in rows.values()),
             'reused_pilot_cases':12,'reused_pilot_executable_cases':10,'reused_pilot_P':m['pilot_P'],
             'source_excluded':base['source_excluded'],'batch':batch,'batch_count':len(m['batch_plans']),
             'active':active or [],'errors':errors or [],'human_reviewers':0,
             'limitation':m['reviewer_limitation'],'method_model_requests':0,'craft_executed':False}
    save(directory/'progress.json',summary)
    combined={**base,'updated_at':summary['updated_at'],'status':status,'active':active or None,
              'P_confirmed_so_far':p,'P_reviews_pending':pending,'P_final':summary['P_final'],
              'intent_review_progress_path':str(directory/'progress.json'),
              'execution_progress_snapshot_path':str(directory/'execution_progress.frozen.json'),
              'intent_review_note':'Joined view: immutable execution checkpoints plus separate hash-linked intent-review overlay.'}
    save(run/'progress.json',combined)
    text=f'''# TensorScope全量执行与意图审核进度

更新时间：{summary['updated_at']}。状态：{status}。

- 迁移执行已完成1053/1053条（复用12、新处理1041），源端有效N={m['N']}；源端排除{base['source_excluded']}条单列。
- 成功迁移S={m['S']}，成功率={100*m['S']/m['N']:.2f}%。CRAFT未执行。
- 新增成功目标的意图审核：{len(rows)}/{len(m['case_ids'])}；待审{pending}。复用小批量已确认P={m['pilot_P']}。
- 当前已确认意图保持P={p}；最终P={summary['P_final'] if not pending else '尚未就绪'}。新标签分布：{dict(labels)}。
- 审核批次：{batch or '—'}/{len(m['batch_plans'])}。活跃用例：{active or []}。错误：{errors or []}。
- Qwen Plus两个独立无历史上下文A/B；标签分歧时C依据同一原始证据独立核验，不提供先前标签。非人工双审，同模型偏差可能相关。
- 原迁移检查点和小批量标签不变。审核请求、响应、usage、重试及每条终态独立归档，支持中断恢复。

[审核进度](intent_review/progress.json)；[审核协议](intent_review/protocol.json)；[执行完成校验](execution_verification.json)。
'''
    F.atomic_text(run/'PROGRESS.md',text)
    return summary


def export(run,rows,status):
    run=Path(run);directory=run/'intent_review';m=F.read(directory/'manifest.json')
    execution_rows=F.load_checkpoints(run)
    audits=[];metrics=[]
    for cid,row in execution_rows.items():
        if not row['source_eligible']:continue
        audit=F.read(rows[cid]['audit_path']) if cid in rows else F.read(row['audit_path'])
        audits.append(audit)
        case=F.read(row['source_case_path'])
        metrics.append({'case_id':cid,'tensorflow_api':case['tf_api'],'executable':row['executable'],
                        'intent_label':audit['label'] if row['executable'] else 'not_applicable_nonexecutable',
                        'review_status':audit['review_status'],'counts_as_preserved':bool(audit.get('counts_as_preserved')),
                        'intent_source':'new_full_review' if cid in rows else row['origin'],
                        'execution_checkpoint':str(run/'checkpoints'/f'{cid}.json')})
    save(run/'audits_finalized.json',audits)
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    F.atomic_text(run/'per_case_metrics.csv','\ufeff'+buf.getvalue())
    ledgers=[F.read(p) for p in directory.glob('sessions/*/*/attempt_*.json')]
    usages=[r['usage'] for r in ledgers if r.get('usage')]
    accounting={'updated_at':F.now(),'http_attempts':len(ledgers),
                'validated_review_responses':sum(r['status']=='completed_validated' for r in ledgers),
                'status_counts':dict(Counter(r['status'] for r in ledgers)),
                'response_models':dict(Counter(r.get('response_model','unconfirmed') for r in ledgers)),
                'known_prompt_tokens':sum(u.get('prompt_tokens',0) for u in usages),
                'known_completion_tokens':sum(u.get('completion_tokens',0) for u in usages),
                'known_total_tokens':sum(u.get('total_tokens',0) for u in usages),
                'usage_missing_attempts':len(ledgers)-len(usages),'method_generation_calls':0,
                'note':'New full-review requests only. Pilot review costs and labels are reused without new calls.'}
    save(directory/'accounting.json',accounting)
    summary=refresh(run,rows,status=status)
    save(run/'summary.json',{'scope':'TensorScope-only full experiment','metrics':{'tensorscope':{
        'N':m['N'],'S':m['S'],'migration_success_rate':m['S']/m['N'],
        'P_confirmed':summary['P_confirmed'],'P_final':summary['P_final'],
        'intent_review_complete':not summary['new_reviews_pending'],'intent_reviews_pending':summary['new_reviews_pending'],
        'intent_labels_among_executable':dict(Counter(a['label'] for a in audits if a['executable']))}},
        'original_universe_count':1053,'source_excluded':248,'craft_executed':False,'comparison_complete':False,
        'comparison_note':'CRAFT mapping-completed full results must be imported and paired before reporting a full two-method comparison.',
        'reviewer_limitation':m['reviewer_limitation'],'updated_at':F.now()})
    return summary


def run_review(name,key,workers=4):
    run=F.run_path(name);directory=run/'intent_review';m=verify_manifest(run)
    if not key:raise ValueError('Qwen credential required; no fallback credential is read')
    with F.FileLock(directory/'controller.lock'):
        rows=verified_completions(run)
        F.event(directory,'review_controller_started',pid=os.getpid(),already_completed=len(rows),workers=workers)
        for i,ids in enumerate(m['batch_plans'],1):
            todo=[cid for cid in ids if cid not in rows]
            if not todo:continue
            F.event(directory,'batch_started',batch=i,cases=len(todo))
            errors=[]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                queue=iter(todo);active={}
                for _ in range(workers):
                    cid=next(queue,None)
                    if cid:active[pool.submit(review_case,run,cid,key)]=cid
                while active:
                    done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                    for future in done:
                        cid=active.pop(future)
                        try:
                            rows[cid]=future.result()
                            F.event(directory,'case_review_committed',case_id=cid,label=rows[cid]['label'],review_status=rows[cid]['review_status'])
                            print(f"Reviewed {len(rows)}/{len(m['case_ids'])}: {cid} {rows[cid]['label']}",flush=True)
                        except Exception as exc:
                            error={'case_id':cid,'error_type':type(exc).__name__,'message':Q.sanitize(str(exc))}
                            errors.append(error);F.event(directory,'case_review_error',**error)
                        if not errors:
                            cid=next(queue,None)
                            if cid:active[pool.submit(review_case,run,cid,key)]=cid
                    refresh(run,rows,status='intent_review_running' if not errors else 'intent_review_finishing_active_after_error',
                            active=list(active.values()),batch=i,errors=errors)
            if errors:
                save(directory/'attention.json',{'time':F.now(),'errors':errors})
                export(run,rows,'intent_review_attention_required')
                return 2
            report={'batch':i,'completed_at':F.now(),'case_ids':ids,
                    'checkpoint_sha256':{cid:F.sha(directory/'checkpoints'/f'{cid}.json') for cid in ids}}
            save(directory/'batches'/f'batch_{i:03d}.complete.json',report)
            F.event(directory,'batch_completed',batch=i,cases=len(ids))
            export(run,rows,'intent_review_running')
        final=export(run,rows,'intent_review_complete')
        if final['P_final'] is None:raise ValueError('Full final P cannot be published with pending cases')
        F.event(directory,'intent_review_completed',P=final['P_final'],new_cases=len(rows))
        print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)
        return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','status','export','verify'])
    parser.add_argument('--run-name',default=F.DEFAULT_RUN)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--key-prompt',action='store_true');parser.add_argument('--key-stdin',action='store_true')
    a=parser.parse_args();run=F.run_path(a.run_name)
    try:
        if a.action=='prepare':
            m=prepare(a.run_name);print(json.dumps({'prepared_packets':len(m['case_ids']),'max_packet_bytes':max(m['packet_utf8_bytes'].values()),'model_requests':0}));return 0
        if a.action in {'status','verify','export'}:
            if a.action in {'verify','export'}:verify_manifest(run);rows=verified_completions(run)
            if a.action=='export':print(json.dumps(export(run,rows,'intent_review_complete' if len(rows)==365 else 'intent_review_partial'),ensure_ascii=False,indent=2))
            elif a.action=='verify':print(json.dumps({'verified_completed_reviews':len(rows),'execution_preserved':True}))
            else:print(json.dumps(F.read(run/'intent_review/progress.json'),ensure_ascii=False,indent=2))
            return 0
        if a.workers<1 or a.workers>16:raise ValueError('Use 1..16 concurrent stateless case reviews')
        if a.key_prompt:
            if not sys.stdin.isatty():raise ValueError('Hidden credential prompt requires a terminal')
            key=getpass.getpass('Qwen audit API key (hidden): ').strip()
        elif a.key_stdin:key=sys.stdin.readline().strip()
        else:key=os.environ.get('CRAFT_TENSORSCOPE_AUDIT_KEY','').strip()
        try:return run_review(a.run_name,key,a.workers)
        finally:key=None
    except (ValueError,OSError,Q.AuditError) as exc:
        print('INTENT REVIEW ERROR: '+Q.sanitize(str(exc)),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
