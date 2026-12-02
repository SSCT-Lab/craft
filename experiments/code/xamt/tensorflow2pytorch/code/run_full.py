"""Resumable XAMT-only full campaign. Never starts CRAFT or a remote model.

Method components and inputs must equal the audited pilot. Infrastructure has
its own lock so adding batching does not force unchanged pilot tests to rerun.
"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from checkpoint_store import Store,atomic_json,digest,json_digest,load,utc_now,worker_lock
import execution as execution_module
from intent import build_audit_record,export_audit_csv
from run_experiment import artifact_lock,implementation_lock
from xamt_adapter import render_target,UnsupportedAdaptation

ROOT=Path(__file__).resolve().parents[1]
METHOD_FILES=['code/'+name for name in ['xamt_adapter.py','xamt_matching.py','xamt_docs.py',
    'xamt_oracles.py','xamt_fuzzing.py','xamt_validation.py','prepare_matching.py','execution.py','intent.py']]+['configs/protocol.json']
FIXTURES=[('inputs_path','inputs_sha256'),('frozen_case_path','frozen_case_sha256'),
          ('source_code_path','source_sha256'),('source_inputs_path','source_inputs_sha256')]


def normalized(lock): return {k.replace('\\','/'):v for k,v in lock.items()}
def method_lock(root=ROOT): return {name:digest(root/name) for name in METHOD_FILES}


def source_identity(case):
    return {key:case[key] for key in ['case_id','tf_api','seed','original_case']} | {
        key:case.get(key) for _,key in FIXTURES}


def verify_fixtures(case):
    if case.get('source_preflight',{}).get('status')!='eligible': raise ValueError('Noneligible case entered full denominator')
    for path_key,hash_key in FIXTURES:
        if digest(case[path_key])!=case[hash_key]: raise ValueError('Source fixture changed: '+case['case_id']+'/'+path_key)


def require_compatible_pilot(root=ROOT):
    if not load(root/'configs/authorization.json').get('full'): raise PermissionError('Full XAMT execution is not authorized')
    gate=load(root/'validation/pilot_gate.json')
    pilot=root/'results'/load(root/'configs/full_execution.json')['reuse_pilot_run']
    campaign=load(pilot/'campaign.json')
    if not gate.get('passed') or gate.get('run_name')!=pilot.name: raise ValueError('An audited compatible pilot is required')
    if gate['implementation_lock']!=campaign['implementation_lock'] or gate['artifact_lock']!=campaign['artifact_lock']:
        raise ValueError('Pilot gate does not belong to the retained campaign')
    historical=normalized(campaign['implementation_lock'])
    for name,current in method_lock(root).items():
        if historical.get(name)!=current: raise ValueError('Method changed since pilot: '+name)
    if campaign['artifact_lock']!=artifact_lock(): raise ValueError('Matching/model/source artifacts changed since pilot')
    summary=load(pilot/'summary.json')['metrics']['xamt']
    if not summary.get('intent_review_complete'): raise ValueError('Pilot intent reviews are incomplete')
    # Independent execution can proceed while another project finishes CRAFT P.
    from craft_reuse import validate_reuse
    validate_reuse(root)
    return pilot,campaign


def runtime_versions(config):
    # Wheel metadata may omit the +cpu suffix present in torch.__version__.
    # Compare exactly the same imported-version convention as pilot readiness.
    script='import json,torch,tensorflow as tf,numpy as np; print(json.dumps({"torch":torch.__version__,"tensorflow":tf.__version__,"numpy":np.__version__}))'
    result=subprocess.run([config['method_python'],'-B','-X','utf8','-c',script],capture_output=True,text=True,encoding='utf-8',timeout=30,
                          env=execution_module.child_environment(config['seed']))
    if result.returncode: raise RuntimeError('Target Python package metadata unavailable')
    return json.loads(result.stdout.strip().splitlines()[-1])


def fingerprint(case,choices,method):
    return json_digest({'source':source_identity(case),'selected_mapping':choices[0] if choices else None,'method':method})


@contextmanager
def record_worker_process(attempt):
    """Record only our native target PID, not environment variables or credentials."""
    import psutil
    original=execution_module.subprocess.Popen
    def tracked(*args,**kwargs):
        proc=original(*args,**kwargs)
        command=args[0] if args else kwargs.get('args',[])
        if isinstance(command,(list,tuple)) and any(str(x).endswith('_execute.py') for x in command):
            try:
                atomic_json(attempt/'child_process.json',{'pid':proc.pid,'create_time':psutil.Process(proc.pid).create_time(),
                    'command':[str(x) for x in command],'recorded_utc':utc_now()})
            except psutil.NoSuchProcess: pass
        return proc
    execution_module.subprocess.Popen=tracked
    try: yield
    finally: execution_module.subprocess.Popen=original


def settle_owned_orphan(attempt,store):
    """Never kill by PID alone: creation time and this attempt's worker path must match."""
    path=attempt/'child_process.json'
    if not path.exists(): return
    import psutil
    meta=load(path)
    try:
        proc=psutil.Process(meta['pid'])
        if abs(proc.create_time()-meta['create_time'])>.01: return
        expected=str(attempt/'execution'/'_execute.py').lower()
        if not any(str(arg).lower()==expected for arg in proc.cmdline()):
            raise RuntimeError('Process identity differs; refusing to terminate an unrelated process')
        children=proc.children(recursive=True)
        for child in children:
            try: child.terminate()
            except psutil.NoSuchProcess: pass
        proc.terminate()
        _,alive=psutil.wait_procs(children+[proc],timeout=3)
        for item in alive:
            try: item.kill()
            except psutil.NoSuchProcess: pass
        store.event('orphan_stopped',case_id=attempt.parents[1].name,pid=meta['pid'])
    except psutil.NoSuchProcess: return


def complete_execution(attempt,expected_code):
    p=attempt/'execution'/'execution.json'
    if not p.exists(): return None
    try: value=load(p)
    except (json.JSONDecodeError,UnicodeDecodeError): return None
    required={'executable','runtime_ok','reason','code_sha256','target_code_path'}
    if not required.issubset(value): return None
    if value['code_sha256']!=hashlib.sha256(expected_code.encode()).hexdigest(): raise ValueError('Recovered execution has different target code')
    if Path(value['target_code_path']).read_text(encoding='utf-8')!=expected_code: raise ValueError('Recovered target text changed')
    if value.get('runner_error'): return None
    if value['executable'] and not Path(value['trace_path']).exists(): return None
    return value


class Campaign:
    def __init__(self,root,out,cases,mapping,config,manifest,executor=None):
        self.root,self.out=Path(root),Path(out)
        self.cases,self.mapping,self.config,self.manifest=cases,mapping,config,manifest
        self.store=Store(out);self.rows={};self.mutex=threading.RLock();self.running=None
        self.executor=executor or execution_module.execute_target
        self.started=time.monotonic();self.state='prepared';self.stop=threading.Event()
        self.identities={c['case_id']:fingerprint(c,mapping.get(c['tf_api'],[]),manifest['method_lock']) for c in cases}
        for case in cases:
            old=self.store.read(case['case_id'],self.identities[case['case_id']])
            if old: self.rows[case['case_id']]=old

    def progress(self):
        with self.mutex:
            records=[x['record'] for x in self.rows.values()]
            executable=[x for x in self.rows.values() if x['record']['executable']]
            final=lambda a: bool(a and a.get('review_status') in {'agreed','adjudicated'} and len({r.get('reviewer') for r in a.get('reviewers',[]) if r.get('reviewer')})>=2)
            overlay={}
            if (self.out/'audits_finalized.json').exists():
                overlay={a['review_id']:a for a in load(self.out/'audits_finalized.json')}
                known={v['audit']['review_id'] for v in self.rows.values() if v.get('audit')}
                if set(overlay)-known: raise ValueError('Intent review outside committed campaign')
            reviewed=lambda x: overlay.get((x.get('audit') or {}).get('review_id'),x.get('audit'))
            pending=sum(not final(reviewed(x)) for x in executable)
            preserved=sum(final(reviewed(x)) and reviewed(x).get('counts_as_preserved',False) for x in executable)
            complete=len(records)==len(self.cases)
            status=Counter(x['status'] for x in records)
            value={'time_utc':utc_now(),'state':self.state,'N':len(self.cases),'completed':len(records),
                'pending_cases':len(self.cases)-len(records),'S_completed':len(executable),
                'migration_success_rate':len(executable)/len(self.cases) if complete else None,
                'P':preserved if complete and not pending else None,'P_confirmed_lower_bound':preserved,
                'intent_reviews_pending':pending,'intent_review_complete':complete and not pending,
                'status_counts':dict(status),'reused_pilot_cases':sum(bool(r.get('reused_pilot')) for r in records),
                'new_processed_cases':sum(not r.get('reused_pilot',False) for r in records),
                'native_target_executions_new':sum(bool(r.get('native_execution_in_full')) for r in records),
                'running_case_id':self.running,'batch_size':self.manifest['batch_size'],
                'total_batches':math.ceil(len(self.cases)/self.manifest['batch_size']),
                'elapsed_seconds_this_worker':round(time.monotonic()-self.started,2),'worker_pid':os.getpid(),
                'CRAFT_executed':False,'remote_model_requests':0,'execution_complete':complete}
            atomic_json(self.out/'progress.json',value)
            return value

    def heartbeat(self):
        while not self.stop.wait(self.manifest.get('heartbeat_seconds',10)):
            value=self.progress()
            self.store.event('heartbeat',completed=value['completed'],running_case_id=value['running_case_id'],S_completed=value['S_completed'])

    def commit(self,case,record,audit=None,receipts=()):
        cid=case['case_id'];record=dict(record,terminal=True)
        value=self.store.commit(cid,self.identities[cid],record,audit,receipts)
        with self.mutex: self.rows[cid]=value;self.running=None
        self.store.event('case_committed',case_id=cid,status=record['status'],executable=record['executable'],reused_pilot=record.get('reused_pilot',False))
        self.progress()

    def import_pilot(self,pilot):
        records=load(pilot/'records.json');old_cases={c['case_id']:c for c in load(self.root/'data/pilot_cases.json')}
        audits={a['case_id']:a for a in load(pilot/'audits_finalized.json')}
        by_id={c['case_id']:c for c in self.cases}
        for record in records:
            cid=record['case_id']
            if cid not in by_id or source_identity(by_id[cid])!=source_identity(old_cases[cid]): raise ValueError('Pilot/full source mismatch: '+cid)
            if cid in self.rows: continue
            case=by_id[cid];verify_fixtures(case)
            choices=self.mapping.get(case['tf_api'],[])
            receipts=[]
            if record['status']=='no_match':
                if choices: raise ValueError('An old unmatched case now has a mapping')
            else:
                old_choice=load(pilot/'tasks'/cid/'matching.json')
                if not choices or old_choice!=choices[0]: raise ValueError('Pilot/full mapping mismatch: '+cid)
                if record.get('execution'):
                    code=render_target(case,choices[0]['reference'],choices[0]['canonical_parameter_alignment'])
                    if hashlib.sha256(code.encode()).hexdigest()!=record['execution']['code_sha256']: raise ValueError('Pilot target would change: '+cid)
                    ex=record['execution']
                    for key in ['target_code_path','trace_path','stdout_path','stderr_path']:
                        if ex.get(key) and Path(ex[key]).exists(): receipts.append(self.store.receipt(ex[key]))
            for p in [pilot/'tasks'/cid/'record.json',pilot/'audits_finalized.json',pilot/'reviews.csv']:
                if p.exists(): receipts.append(self.store.receipt(p))
            origin={'run':str(pilot),'record_path':str(pilot/'tasks'/cid/'record.json'),'record_sha256':digest(pilot/'tasks'/cid/'record.json')}
            self.commit(case,{**record,'reused_pilot':True,'reuse_origin':origin,'native_execution_in_full':False},audits.get(cid),receipts)
        self.store.event('pilot_reused',count=len(records),native_target_executions=0)

    def process(self,case):
        cid=case['case_id']
        if cid in self.rows: return
        verify_fixtures(case)
        with self.mutex: self.running=cid
        self.store.event('case_started',case_id=cid,source_api=case['tf_api']);self.progress()
        choices=self.mapping.get(case['tf_api'],[])
        record={'case_id':cid,'method':'xamt','executable':False,'status':'no_match','reused_pilot':False,'native_execution_in_full':False}
        if not choices: self.commit(case,record);return
        choice=choices[0];task=self.store.task_dir(cid)
        try: code=render_target(case,choice['reference'],choice['canonical_parameter_alignment'])
        except UnsupportedAdaptation as exc:
            self.commit(case,{**record,'status':'unsupported_binding','reason':str(exc)});return
        recovered=None;used=None
        attempts=sorted((task/'attempts').glob('[0-9][0-9][0-9][0-9]')) if (task/'attempts').exists() else []
        for old in reversed(attempts):
            recovered=complete_execution(old,code)
            if recovered is not None: used=old;break
            settle_owned_orphan(old,self.store)
        was_recovered=recovered is not None
        if recovered is None:
            index=max([int(p.name) for p in attempts] or [0])+1
            used=task/'attempts'/f'{index:04d}';used.mkdir(parents=True,exist_ok=False)
            atomic_json(used/'attempt.json',{'case_id':cid,'case_fingerprint':self.identities[cid],'state':'running','started_utc':utc_now()})
            atomic_json(used/'case.json',case);atomic_json(used/'matching.json',choice)
            with record_worker_process(used):
                recovered=self.executor(code,used/'execution',python_executable=self.config['method_python'],
                    timeout_seconds=self.config['execution_timeout_seconds'],seed=case['seed'],
                    expected_api=None if choice['reference'].get('kind')=='class' else choice['target_api'])
            if recovered.get('runner_error'):
                atomic_json(used/'attempt.json',{'state':'infrastructure_error','error_type':'target_process_start_failure','case_id':cid})
                raise RuntimeError('Target runner infrastructure failed; incomplete task retained: '+cid)
            atomic_json(used/'attempt.json',{'case_id':cid,'state':'execution_completed','finished_utc':utc_now()})
        else: self.store.event('execution_recovered_without_rerun',case_id=cid,attempt=str(used))
        audit=build_audit_record(case,'xamt',recovered);audit['method_target_api']=choice['target_api']
        record.update(status='completed',executable=recovered['executable'],execution=recovered,native_execution_in_full=True,
                      attempt_path=str(used),execution_recovered=was_recovered)
        receipts=[]
        for name in ['execution.json','target.py','trace.json','stdout.txt','stderr.txt']:
            p=used/'execution'/name
            if p.exists(): receipts.append(self.store.receipt(p))
        self.commit(case,record,audit,receipts)

    def aggregates(self):
        ordered=[self.rows[c['case_id']] for c in self.cases if c['case_id'] in self.rows]
        atomic_json(self.out/'records.json',[x['record'] for x in ordered])
        audits=[x['audit'] for x in ordered if x.get('audit')]
        atomic_json(self.out/'audits.json',audits)
        export_audit_csv([a for a in audits if a.get('review_status') not in {'agreed','adjudicated'}],self.out/'reviews_template.csv')
        return self.progress()

    def run(self,max_batches=None):
        self.state='running';self.stop.clear()
        thread=threading.Thread(target=self.heartbeat,daemon=True);thread.start()
        self.store.event('worker_started',pid=os.getpid(),already_committed=len(self.rows))
        handled=0;size=self.manifest['batch_size']
        try:
            for offset in range(0,len(self.cases),size):
                group=self.cases[offset:offset+size];number=offset//size+1
                if all(c['case_id'] in self.rows for c in group): continue
                self.store.event('batch_started',batch=number,case_ids=[c['case_id'] for c in group])
                for case in group: self.process(case)
                summary={'batch':number,'N':len(group),'case_ids':[c['case_id'] for c in group],
                    'S':sum(self.rows[c['case_id']]['record']['executable'] for c in group),
                    'reused_pilot':sum(bool(self.rows[c['case_id']]['record'].get('reused_pilot')) for c in group),'completed_utc':utc_now()}
                atomic_json(self.out/'batches'/f'batch_{number:03d}.json',summary)
                progress=self.aggregates();self.store.event('batch_completed',**summary)
                print(f'Batch {number}: {progress["completed"]}/{len(self.cases)} committed; S={progress["S_completed"]}; pilot reused={progress["reused_pilot_cases"]}',flush=True)
                handled+=1
                if max_batches and handled>=max_batches: break
            self.state='execution_completed' if len(self.rows)==len(self.cases) else 'batch_checkpointed'
            self.aggregates();self.store.event(self.state,completed=len(self.rows))
        except BaseException as exc:
            self.state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'infrastructure_blocked'
            self.aggregates();self.store.event(self.state,error_type=type(exc).__name__,case_id=self.running)
            raise
        finally: self.stop.set();thread.join(timeout=2)


def setup(run_name,batch_size=None,root=ROOT):
    if not run_name or Path(run_name).name!=run_name or run_name in {'.','..'}: raise ValueError('Simple run name required')
    print('Checking frozen pilot method/data and imported runtime versions...',flush=True)
    pilot,pcampaign=require_compatible_pilot(root)
    settings=load(root/'configs/full_execution.json');config=load(root/'configs/protocol.json')
    cases=load(root/'data/eligible_cases.source_only.json');mapping=load(root/'data/xamt_matching.json')['mapping']
    ids=[c['case_id'] for c in cases]
    if len(ids)!=len(set(ids)) or len(ids)!=config['source_eligible']: raise ValueError('Full frozen denominator mismatch')
    actual_runtime=runtime_versions(config)
    if actual_runtime!=load(root/'validation/readiness.json')['runtime']: raise ValueError('Target runtime versions differ from pilot')
    out=root/'results'/run_name
    with worker_lock(out):
        path=out/'campaign.json'
        if path.exists():
            manifest=load(path)
            if manifest['implementation_lock']!=implementation_lock() or manifest['artifact_lock']!=artifact_lock(): raise ValueError('Changed campaign infrastructure or artifacts; resume refused')
            if manifest['case_ids']!=ids or manifest['method_lock']!=method_lock(root): raise ValueError('Changed campaign tasks/method')
            if batch_size and batch_size!=manifest['batch_size']: raise ValueError('Do not change batch boundaries on resume')
        else:
            manifest={'schema_version':1,'phase':'full','created_utc':utc_now(),'case_ids':ids,
                'source_universe':config['source_universe'],'N':len(ids),'batch_size':batch_size or settings['batch_size'],
                'heartbeat_seconds':settings['heartbeat_seconds'],'method_lock':method_lock(root),
                'implementation_lock':implementation_lock(),'artifact_lock':artifact_lock(),'protocol':config,
                'pilot_run':str(pilot),'pilot_campaign_sha256':digest(pilot/'campaign.json'),
                'CRAFT_executed':False,'remote_models_started':False,'paired_CRAFT_summary_required_for_final_comparison_only':True}
            if manifest['batch_size']<1: raise ValueError('Positive batch size required')
            for relative in list(manifest['implementation_lock'])+['data/eligible_cases.source_only.json','data/pilot_cases.json','data/xamt_matching.json']:
                source=root/relative;target=out/'snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            atomic_json(path,manifest)
        campaign=Campaign(root,out,cases,mapping,config,manifest)
        campaign.import_pilot(pilot)
        campaign.aggregates()
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['init','run','status'])
    parser.add_argument('--run-name',required=True);parser.add_argument('--batch-size',type=int);parser.add_argument('--max-batches',type=int)
    args=parser.parse_args()
    if args.phase=='status':
        print(json.dumps(load(ROOT/'results'/args.run_name/'progress.json'),ensure_ascii=False,indent=2));return
    out=setup(args.run_name,args.batch_size)
    if args.phase=='init': print('Prepared full campaign; reused 12 pilot terminals; no new target cases executed.');return
    with worker_lock(out):
        manifest=load(out/'campaign.json')
        campaign=Campaign(ROOT,out,load(ROOT/'data/eligible_cases.source_only.json'),load(ROOT/'data/xamt_matching.json')['mapping'],load(ROOT/'configs/protocol.json'),manifest)
        campaign.run(args.max_batches)

if __name__=='__main__':main()
