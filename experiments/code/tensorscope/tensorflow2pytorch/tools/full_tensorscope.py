"""Checkpointed TensorScope-only full run. No CRAFT method or model calls.

Each terminal original case has an atomic checkpoint. Incomplete attempts are
retained; resume skips every valid completed case, including method failures.
Frozen pilot records/audits are reused. The controller is intentionally light;
source preparation and the method run in child processes with clean environments.
"""
from __future__ import annotations
import argparse
import ast
import copy
import csv
import hashlib
import importlib.util
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[2]
sys.path.insert(0,str(ROOT/'code'))
from execution import child_environment, _terminate_tree

DEFAULT_RUN='full_tensorscope_v1_20261117'
PILOT='pilot_v2_20261117'
SCRIPT=Path(__file__).resolve()
SOURCE_FIELDS=('source_code_path','source_inputs_path','inputs_path','frozen_case_path')
SOURCE_HASHES=('source_sha256','source_inputs_sha256','inputs_sha256','frozen_case_sha256')


def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temporary.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def atomic_text(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        f.write(value);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def event(run,kind,**fields):
    # Only the controller writes this journal. Checkpoints are the recovery truth.
    path=Path(run)/'events.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('ab+') as f:
        f.seek(0,2)
        if f.tell():
            f.seek(-1,2)
            if f.read(1)!=b'\n':
                f.write(b'\n');fields['previous_partial_line_retained']=True
        f.write((json.dumps({'time':now(),'event':kind,**fields},ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
        f.flush();os.fsync(f.fileno())


class FileLock:
    """OS lock releases even after a crash; stale PID text is never authority."""
    def __init__(self,path):self.path=Path(path);self.file=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file=self.path.open('a+b');self.file.seek(0,2)
        if self.file.tell()==0:self.file.write(b'0');self.file.flush()
        self.file.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.file.close();self.file=None;raise RuntimeError('Already running: '+str(self.path)) from None
        return self
    def __exit__(self,*args):
        if self.file:
            self.file.seek(0)
            if os.name=='nt':
                import msvcrt;msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl;fcntl.flock(self.file.fileno(),fcntl.LOCK_UN)
            self.file.close()


def lock_busy(path):
    try:
        with FileLock(path):pass
        return False
    except RuntimeError:return True


def run_path(name):
    if not name or Path(name).name!=name or name in {'.','..'}:raise ValueError('Use a simple run name')
    return ROOT/'results'/name


def load_universe(run):
    return [json.loads(line) for line in (Path(run)/'universe.source_only.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]


def validate_source(case):
    for field,hashed in zip(SOURCE_FIELDS,SOURCE_HASHES):
        if not case.get(field) or sha(case[field])!=case.get(hashed):raise ValueError('Source artifact changed: '+case['case_id']+'/'+field)


def artifact_hashes(paths):
    return {str(Path(p).resolve()):sha(p) for p in dict.fromkeys(str(x) for x in paths) if p and Path(p).is_file()}


def verify_checkpoint(path,spec_sha=None):
    c=read(path)
    if spec_sha and c['execution_spec_sha256']!=spec_sha:raise ValueError('Checkpoint protocol mismatch')
    if c.get('committed') is not True:raise ValueError('Incomplete checkpoint')
    for p,expected in c['artifact_hashes'].items():
        if sha(p)!=expected:raise ValueError('Completed evidence changed: '+p)
    return c


def method_lock():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'code').glob('*.py'))}


def verify_run(run):
    m=read(Path(run)/'campaign.json')
    if 'execution_spec' in m:
        calculated=hashlib.sha256(json.dumps(m['execution_spec'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        if calculated!=m['execution_spec_sha256']:raise ValueError('Execution specification changed')
        if m['protocol']!=m['execution_spec']['method_protocol'] or m['method_code_lock']!=m['execution_spec']['method_code_lock']:raise ValueError('Run parameters differ from frozen specification')
    if method_lock()!=m['method_code_lock']:raise ValueError('Method code changed; do not mix implementations in this run')
    if sha(SCRIPT)!=m['controller_sha256']:raise ValueError('Controller changed; restore snapshot or explicitly revise run')
    if sha(Path(run)/'universe.source_only.jsonl')!=m['universe_sha256']:raise ValueError('Frozen universe changed')
    for p,expected in m['support_hashes'].items():
        if sha(p)!=expected:raise ValueError('Frozen source helper changed')
    actual={n:version(n) for n in m['runtime']['packages']}
    if actual!=m['runtime']['packages']:raise ValueError('Dependency versions changed')
    return m


def init(name,batch_size=50):
    if batch_size<1:raise ValueError('Positive batch size required')
    run=run_path(name)
    authorization=read(ROOT/'configs/authorization.json')
    if not authorization.get('full',{}).get('approved'):raise ValueError('TensorScope full run is not authorized')
    if (run/'campaign.json').exists():
        m=verify_run(run)
        if m['batch_size']!=batch_size:raise ValueError('Frozen batch size differs')
        for i,ids in enumerate(m['batch_plans'],1):
            plan=run/'batches'/f'batch_{i:03d}.plan.json'
            if not plan.exists():atomic_json(plan,{'batch':i,'case_ids':ids})
        reuse_pilot(run)
        return m
    from craft_reuse import validate_reuse
    validate_reuse(ROOT)
    acceptance=read(ROOT/'results/preparation/pilot_acceptance.json')
    if not acceptance.get('accepted') or not acceptance.get('intent_review_complete'):raise ValueError('Pilot acceptance missing')
    pilot=ROOT/'results'/PILOT
    pilot_campaign=read(pilot/'campaign.json')
    for rel,expected in pilot_campaign['code_lock'].items():
        if sha(ROOT/rel)!=expected:raise ValueError('Pilot implementation/protocol changed: '+rel)
    raw=ROOT/'data/all_cases.source_only.jsonl'
    universe=[json.loads(s) for s in raw.read_text(encoding='utf-8').splitlines() if s.strip()]
    ids=[c['case_id'] for c in universe]
    if len(ids)!=1053 or len(set(ids))!=len(ids):raise ValueError('Expected the original unique 1053-case universe')
    if any('pytorch_api' in c for c in universe):raise ValueError('Target mapping must not enter source preparation')
    run.mkdir(parents=True,exist_ok=True)
    shutil.copy2(raw,run/'universe.source_only.jsonl')
    support=run/'source_support';(support/'snapshots').mkdir(parents=True,exist_ok=True)
    helper=ROOT.parents[1]/'craft_vs_crossprobe/tensorflow2pytorch/code/prepare_data.py'
    native=ROOT.parents[1]/'craft_vs_crossprobe/tensorflow2pytorch/data/snapshots/llm_enhanced_compare.py'
    for src,dst in [(helper,support/'prepare_data.py'),(native,support/'snapshots/llm_enhanced_compare.py')]:shutil.copy2(src,dst)
    (run/'implementation_snapshot').mkdir(exist_ok=True)
    for rel in method_lock():
        dest=run/'implementation_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    shutil.copy2(SCRIPT,run/'implementation_snapshot/full_tensorscope.py')
    protocol=read(ROOT/'configs/protocol.json')
    spec={'method_code_lock':method_lock(),'method_protocol':protocol,
          'source_helper_sha256':sha(support/'prepare_data.py'),'source_native_sha256':sha(support/'snapshots/llm_enhanced_compare.py'),
          'source_policy':'source-only neutral materialization; no CRAFT target mapping/repair/method execution'}
    spec_sha=hashlib.sha256(json.dumps(spec,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    pilot_cases=read(ROOT/'data/pilot_cases.json')
    records={r['case_id']:r for r in read(pilot/'records.json')}
    audits={a['case_id']:a for a in read(pilot/'audits_finalized.json')}
    contracts={a['case_id']:a for a in read(pilot/'source_intent_contracts.json')}
    by_id={c['case_id']:c for c in universe}
    for case in pilot_cases:
        cid=case['case_id'];validate_source(case)
        for key in ['tf_api','seed_index','seed','original_case']:
            if case[key]!=by_id[cid][key]:raise ValueError('Pilot source differs from universe')
        if cid not in records or cid not in audits:raise ValueError('Incomplete pilot record')
        if records[cid]['executable'] and audits[cid]['review_status'] not in {'agreed','adjudicated'}:raise ValueError('Pilot intent audit incomplete')
    if len(pilot_cases)!=12 or set(records)!={c['case_id'] for c in pilot_cases}:raise ValueError('Pilot must reuse all 12, including failures')
    pending=[cid for cid in ids if cid not in records]
    batches=[pending[i:i+batch_size] for i in range(0,len(pending),batch_size)]
    manifest={'schema_version':1,'run_name':name,'created_at':now(),'scope':'tensorscope_only_full_execution',
              'universe_count':len(ids),'api_count':len({c['tf_api'] for c in universe}),'universe_sha256':sha(run/'universe.source_only.jsonl'),
              'batch_size':batch_size,'batch_count':len(batches),'pilot_reused_count':12,'new_tasks_planned':len(pending),
              'execution_spec_sha256':spec_sha,'execution_spec':spec,'method_code_lock':method_lock(),
              'controller_sha256':sha(SCRIPT),'support_hashes':artifact_hashes([support/'prepare_data.py',support/'snapshots/llm_enhanced_compare.py']),
              'python':protocol['python'],'runtime':read(ROOT/'configs/runtime.json'),'protocol':protocol,
              'case_worker_timeout_seconds':420,'source_worker_timeout_seconds':180,'heartbeat_seconds':10,
              'craft_executed':False,'craft_results_required_to_run':False,'model_calls_by_method':0,
              'pilot_source':str(pilot),'craft_reference':read(ROOT/'configs/comparison_reference.json'),
              'batch_plans':batches,'status':'initialized'}
    atomic_json(run/'campaign.json',manifest)
    for i,case_ids in enumerate(batches,1):atomic_json(run/'batches'/f'batch_{i:03d}.plan.json',{'batch':i,'case_ids':case_ids})
    reuse_pilot(run)
    event(run,'initialized',universe_count=len(ids),pilot_reused=12,new_tasks=len(pending),batch_size=batch_size)
    refresh(run,status='initialized')
    return manifest


def reuse_pilot(run):
    """Idempotently finish pilot import even after an interruption during init."""
    run=Path(run);m=read(run/'campaign.json');spec_sha=m['execution_spec_sha256']
    pilot=ROOT/'results'/PILOT
    pilot_cases=read(ROOT/'data/pilot_cases.json')
    records={r['case_id']:r for r in read(pilot/'records.json')}
    audits={a['case_id']:a for a in read(pilot/'audits_finalized.json')}
    contracts={a['case_id']:a for a in read(pilot/'source_intent_contracts.json')}
    universe={c['case_id']:c for c in load_universe(run)}
    if len(pilot_cases)!=12 or set(records)!={c['case_id'] for c in pilot_cases}:raise ValueError('Incomplete pilot reuse')
    for case in pilot_cases:
        cid=case['case_id'];validate_source(case)
        for key in ['tf_api','seed','seed_index','original_case']:
            if case[key]!=universe[cid][key]:raise ValueError('Pilot case changed')
        cp_path=run/'checkpoints'/f'{cid}.json'
        if cp_path.exists():
            cp=verify_checkpoint(cp_path,spec_sha)
            if cp['origin']!='reused_pilot_v2':raise ValueError('Pilot case was executed instead of reused')
            continue
        cid=case['case_id'];dest=run/'reused_pilot'/cid;dest.mkdir(parents=True,exist_ok=True)
        for name2,value in [('case.json',case),('record.json',records[cid]),('audit.json',audits[cid]),('source_contract.json',contracts[cid])]:atomic_json(dest/name2,value)
        extra=[];record=records[cid]
        if record.get('execution'):
            extra += [record['execution'].get(k) for k in ['target_code_path','trace_path','stdout_path','stderr_path']]
        for key in ['counterpart_graph_path','joint_constraints_path']:
            if record.get(key):extra.append(record[key])
        extra += list((pilot/'tasks'/cid).glob('*.json'))+list((pilot/'tasks'/cid).glob('*.onnx'))
        proof=artifact_hashes([dest/'case.json',dest/'record.json',dest/'audit.json',dest/'source_contract.json',*[case[f] for f in SOURCE_FIELDS],pilot/'records.json',pilot/'audits_finalized.json',*extra])
        cp={'committed':True,'case_id':cid,'execution_spec_sha256':spec_sha,'origin':'reused_pilot_v2',
            'committed_at':now(),'state':'eligible_completed','source_eligible':True,'executable':bool(records[cid]['executable']),
            'method_status':records[cid]['status'],'intent_label':audits[cid]['label'],'intent_review_status':audits[cid]['review_status'],
            'counts_as_preserved':bool(audits[cid].get('counts_as_preserved')),'source_case_path':str(dest/'case.json'),
            'record_path':str(dest/'record.json'),'audit_path':str(dest/'audit.json'),'source_contract_path':str(dest/'source_contract.json'),
            'artifact_hashes':proof}
        atomic_json(run/'checkpoints'/f'{cid}.json',cp)


def source_semantics(case):
    """Path-independent pairing evidence for future CRAFT full result imports."""
    import numpy as np
    tree=ast.parse(Path(case['source_code_path']).read_text(encoding='utf-8-sig'))
    result=[ast.dump(n.value,include_attributes=False) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets)]
    arrays=[]
    with np.load(case['source_inputs_path'],allow_pickle=False) as data:
        for key in data.files:
            a=data[key];arrays.append({'key':key,'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(a.tobytes()).hexdigest()})
    return {'source_call_ast_sha256':hashlib.sha256(json.dumps(result).encode()).hexdigest(),'source_arrays':arrays,
            'note':'Pair future CRAFT records by logical call and array values; absolute source.py paths may differ.'}


def stage(case_root,name,**fields):atomic_json(Path(case_root)/'stage.json',{'stage':name,'pid':os.getpid(),'time':now(),**fields})


def source_worker(run,cid,source_attempt):
    run=Path(run);verify_run(run);case_root=run/'cases'/cid;stage(case_root,'source_materialization')
    with FileLock(case_root/'source.lock'):
        case=next(c for c in load_universe(run) if c['case_id']==cid)
        directory=Path(source_attempt);directory.mkdir(parents=True,exist_ok=True)
        support=run/'source_support'
        spec=importlib.util.spec_from_file_location('neutral_full_source_helpers',support/'prepare_data.py')
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        helper.ROOT=REPO;helper.DATA=support;helper._native=None
        try:
            prepared=helper.materialize_case(case,output_dir=directory,preflight=False)
            if prepared.get('source_preflight',{}).get('status')=='not_run':
                stage(case_root,'source_preflight',source_code_path=prepared['source_code_path'])
                prepared=helper.preflight_source(prepared,timeout=60)
            if prepared.get('source_preflight',{}).get('status')=='eligible':
                validate_source(prepared);prepared['semantic_pairing']=source_semantics(prepared)
            atomic_json(case_root/'source_ready.json',prepared)
        except Exception as exc:
            (directory/'preparation_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
            case['source_preflight']={'status':'preparation_exception','error_type':type(exc).__name__,'message':str(exc)}
            atomic_json(case_root/'source_ready.json',case)


def next_attempt(directory,prefix):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    i=1
    while (directory/f'{prefix}_{i:03d}').exists():i+=1
    path=directory/f'{prefix}_{i:03d}';path.mkdir();return path


def checkpoint(run,case,record=None,audit=None,contract=None,state='eligible_completed',origin='new_execution'):
    cid=case['case_id'];case_root=Path(run)/'cases'/cid;m=read(Path(run)/'campaign.json')
    atomic_json(case_root/'case.json',case)
    paths=[case_root/'case.json'];out={'committed':True,'case_id':cid,'execution_spec_sha256':m['execution_spec_sha256'],
        'origin':origin,'committed_at':now(),'state':state,'source_eligible':state=='eligible_completed',
        'source_case_path':str(case_root/'case.json'),'source_status':case.get('source_preflight',{}).get('status'),
        'executable':False,'counts_as_preserved':False,'intent_label':'not_applicable','intent_review_status':'not_required'}
    if record is not None:
        if record['executable']:
            e=record['execution']
            if not e.get('runtime_ok') or e.get('returncode')!=0 or e.get('torch_operation_count',0)<1:raise ValueError('Invalid executable proof')
            for key in ['target_code_path','trace_path']:
                if not Path(e[key]).is_file():raise ValueError('Required execution evidence missing')
            if hashlib.sha256(Path(e['target_code_path']).read_text(encoding='utf-8').encode()).hexdigest()!=e['code_sha256']:raise ValueError('Executed target changed')
        for name,value in [('record.json',record),('audit.json',audit),('source_contract.json',contract)]:
            atomic_json(case_root/name,value);paths.append(case_root/name)
        out.update(executable=bool(record['executable']),method_status=record['status'],
            record_path=str(case_root/'record.json'),audit_path=str(case_root/'audit.json'),
            source_contract_path=str(case_root/'source_contract.json'),
            intent_label=audit['label'],intent_review_status=audit['review_status'])
        if record.get('execution'):
            e=record['execution'];paths += [e.get(k) for k in ['target_code_path','trace_path','stdout_path','stderr_path']]
        if record.get('target_code_path'):paths.append(record['target_code_path'])
        for key in ['counterpart_graph_path','joint_constraints_path']:
            if record.get(key):paths.append(record[key])
        if record.get('counterpart_graph_path'):
            artifacts=Path(record['counterpart_graph_path']).parent
            paths += list(artifacts.glob('*.json'))+list(artifacts.glob('*.onnx'))+list(artifacts.glob('*outputs.npz'))
            # Constraint rejection can precede the success-path model fingerprint.
            # The actual model is still included in artifact_hashes for every verdict.
            if record.get('onnx_sha256') is not None and record['onnx_sha256']!=sha(artifacts/'counterpart.onnx'):
                raise ValueError('Converted model changed before checkpoint')
    paths += [case[f] for f in SOURCE_FIELDS if case.get(f)]
    out['artifact_hashes']=artifact_hashes(paths)
    atomic_json(Path(run)/'checkpoints'/f'{cid}.json',out)
    return out


def case_worker(run,cid):
    run=Path(run);m=verify_run(run);case_root=run/'cases'/cid;case_root.mkdir(parents=True,exist_ok=True)
    with FileLock(case_root/'worker.lock'):
        dest=run/'checkpoints'/f'{cid}.json'
        if dest.exists():verify_checkpoint(dest,m['execution_spec_sha256']);return
        source_file=case_root/'source_ready.json'
        if not source_file.exists():
            # An orphaned source worker can finish its checkpoint after a controller interruption.
            waited=time.monotonic()
            while lock_busy(case_root/'source.lock') and not source_file.exists():
                if time.monotonic()-waited>m['source_worker_timeout_seconds']+30:raise RuntimeError('Existing source worker did not finish')
                time.sleep(2)
            if not source_file.exists():
                attempt=next_attempt(case_root,'source_attempt')
                args=[m['python'],'-B','-X','utf8',str(SCRIPT),'_source','--run-name',m['run_name'],'--case-id',cid,'--source-attempt',str(attempt)]
                options={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
                with (attempt/'worker_stdout.log').open('wb') as out,(attempt/'worker_stderr.log').open('wb') as err:
                    proc=subprocess.Popen(args,cwd=ROOT,env=child_environment(20261116,{'PYTHONDONTWRITEBYTECODE':'1'}),stdin=subprocess.DEVNULL,stdout=out,stderr=err,**options)
                    try:proc.wait(timeout=m['source_worker_timeout_seconds'])
                    except subprocess.TimeoutExpired:_terminate_tree(proc);proc.wait(timeout=10)
                if not source_file.exists():
                    case=next(c for c in load_universe(run) if c['case_id']==cid)
                    case['source_preflight']={'status':'source_worker_abnormal','returncode':proc.returncode,'attempt_path':str(attempt)}
                    atomic_json(source_file,case)
        case=read(source_file);source_status=case.get('source_preflight',{}).get('status')
        original=next(c for c in load_universe(run) if c['case_id']==cid)
        for key in ['case_id','tf_api','seed','seed_index','original_case']:
            if case[key]!=original[key]:raise ValueError('Cached source does not match original task')
        if 'pytorch_api' in case:raise ValueError('Target mapping leaked into source input')
        if source_status!='eligible':
            known_exclusions={'source_failed','source_timeout','expected_source_error','fixture_error'}
            state='source_excluded' if source_status in known_exclusions else 'preparation_unresolved'
            checkpoint(run,case,state=state);stage(case_root,'committed',state=state);return
        validate_source(case)
        from tensorscope_adapter import TensorScopeAdapter
        from intent import build_source_intent_contract,build_audit_record
        stage(case_root,'tensorscope')
        attempt=next_attempt(case_root,'method_attempt')
        protocol=m['protocol'];contract=build_source_intent_contract(case)
        adapter=TensorScopeAdapter(attempt/'artifacts',python_executable=m['python'],
            timeout=protocol['conversion_timeout_seconds'],execution_timeout=protocol['execution_timeout_seconds'],
            max_repairs=protocol['max_repairs'],opset=protocol['onnx_opset'])
        record=adapter.run(case)
        atomic_json(attempt/'method_record.json',record)
        if record.get('method')!='tensorscope' or record.get('case_id')!=cid:raise ValueError('Malformed TensorScope record')
        e=record.get('execution',{})
        if bool(record.get('executable'))!=bool(e.get('executable')):raise ValueError('Missing target execution evidence')
        audit=build_audit_record(case,'tensorscope',e,record.get('target_code_path'))
        checkpoint(run,case,record,audit,contract);stage(case_root,'committed',state='eligible_completed')


def load_checkpoints(run,verify=False):
    m=read(Path(run)/'campaign.json');rows={}
    for p in sorted((Path(run)/'checkpoints').glob('*.json')):
        row=verify_checkpoint(p,m['execution_spec_sha256']) if verify else read(p)
        if row['case_id'] in rows:raise ValueError('Duplicate checkpoint')
        rows[row['case_id']]=row
    return rows


def refresh(run,*,status,active=None,rows=None,batch=None):
    run=Path(run);m=read(run/'campaign.json');rows=load_checkpoints(run) if rows is None else rows
    eligible=[r for r in rows.values() if r['source_eligible']]
    s=sum(bool(r['executable']) for r in eligible)
    pending=sum(r['executable'] and r['intent_review_status'] in {'pending','disagreement'} for r in eligible)
    exclusions=Counter(r.get('source_status','unknown') for r in rows.values() if r['state']=='source_excluded')
    preparation=sum(r['state']=='preparation_unresolved' for r in rows.values())
    p=sum(bool(r.get('counts_as_preserved')) for r in eligible)
    progress={'updated_at':now(),'status':status,'controller_pid':os.getpid(),'run_name':m['run_name'],
        'universe_total':m['universe_count'],'processed_original_cases':len(rows),'remaining_original_cases':m['universe_count']-len(rows),
        'reused_pilot_cases':sum(r['origin']=='reused_pilot_v2' for r in rows.values()),
        'new_cases_processed':sum(r['origin']!='reused_pilot_v2' for r in rows.values()),
        'source_eligible_processed':len(eligible),'source_excluded':sum(exclusions.values()),'source_exclusion_reasons':dict(exclusions),
        'preparation_unresolved':preparation,'S_so_far':s,'migration_success_rate_so_far':s/len(eligible) if eligible else None,
        'N_final':len(eligible) if len(rows)==m['universe_count'] and not preparation else None,
        'P_confirmed_so_far':p,'P_reviews_pending':pending,'P_final':p if len(rows)==m['universe_count'] and not preparation and not pending else None,
        'batch':batch,'batch_size':m['batch_size'],'batch_count':m['batch_count'],'active':active,
        'craft_executed':False,'CRAFT_full_results_required_for_execution':False,'method_model_requests':0,
        'intent_review_note':'Pilot P reused; new executable targets remain pending Qwen-assisted review, never counted as zero final P.'}
    atomic_json(run/'progress.json',progress)
    rate=f'{100*s/len(eligible):.2f}%' if eligible else '—'
    text=f'''# TensorScope全量运行进度

更新时间：{progress['updated_at']}。状态：{status}。批次：{batch or '—'}/{m['batch_count']}。

- 原始任务：{len(rows)}/{m['universe_count']}；其中复用小批量{progress['reused_pilot_cases']}条，新处理{progress['new_cases_processed']}条。
- 当前已处理的源端有效任务：{len(eligible)}；可执行迁移S={s}，暂态成功率={rate}。
- 源端排除：{sum(exclusions.values())}；准备待复核：{preparation}。
- 已确认意图保留P={p}；新增可执行目标待审={pending}。全量最终P尚未就绪时为null，不报告为0。
- 当前任务：{json.dumps(active,ensure_ascii=False) if active else '无'}。
- 每条完成后原子保存checkpoint，含输入/代码/日志/结果指纹；50条一批另有批次报告。中断恢复跳过所有有效完成项（成功与失败均跳过）。
- 本进程不运行CRAFT，不调用模型；不等待CRAFT全量即可继续TensorScope。后续对比按相同case_id与输入语义指纹配对。

机器记录：[progress.json](progress.json)；逐条事件：[events.jsonl](events.jsonl)；逐条索引：[case_index.csv](case_index.csv)。
'''
    atomic_text(run/'PROGRESS.md',text)
    fields=['case_id','origin','state','source_eligible','executable','method_status','source_status','counts_as_preserved','intent_review_status','source_case_path','record_path','audit_path']
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows.values())
    atomic_text(run/'case_index.csv','\ufeff'+buf.getvalue())
    return progress


def run_campaign(name,*,max_batches=None,resume=False):
    run=run_path(name);m=verify_run(run)
    with FileLock(run/'controller.lock'):
        if not read(ROOT/'configs/authorization.json').get('full',{}).get('approved'):raise ValueError('Full authorization revoked')
        if resume:
            for filename in ['STOP_NOW','STOP_AFTER_BATCH']:
                p=run/filename
                if p.exists():p.unlink()
        rows=load_checkpoints(run,verify=True)
        if not set(rows)<={c['case_id'] for c in load_universe(run)}:raise ValueError('Checkpoint outside original universe')
        atomic_json(run/'controller.json',{'pid':os.getpid(),'started_at':now(),'controller_sha256':sha(SCRIPT)})
        event(run,'controller_started',pid=os.getpid(),resume=resume,already_complete=len(rows))
        completed_batches=0
        for i,ids in enumerate(m['batch_plans'],1):
            if all(cid in rows for cid in ids):continue
            event(run,'batch_started',batch=i,size=len(ids))
            for cid in ids:
                if cid in rows:continue
                if (run/'STOP_NOW').exists():
                    refresh(run,status='stopped_by_request',rows=rows,batch=i);event(run,'stopped');return
                case_root=run/'cases'/cid;case_root.mkdir(parents=True,exist_ok=True)
                active={'case_id':cid,'started_at':now()};event(run,'case_started',batch=i,case_id=cid)
                refresh(run,status='running',active=active,rows=rows,batch=i)
                # If a previous controller died, its worker may still own this case.
                waited=time.monotonic()
                while lock_busy(case_root/'worker.lock'):
                    refresh(run,status='waiting_existing_worker',active=active,rows=rows,batch=i)
                    if (run/'checkpoints'/f'{cid}.json').exists():break
                    if time.monotonic()-waited>m['case_worker_timeout_seconds']+60:raise RuntimeError('Existing worker exceeded budget; inspect before resuming')
                    time.sleep(m['heartbeat_seconds'])
                cp=run/'checkpoints'/f'{cid}.json'
                if not cp.exists():
                    outer=next_attempt(case_root,'controller_attempt')
                    options={'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}
                    with (outer/'stdout.log').open('wb') as out,(outer/'stderr.log').open('wb') as err:
                        proc=subprocess.Popen([m['python'],'-B','-X','utf8',str(SCRIPT),'_case','--run-name',name,'--case-id',cid],cwd=ROOT,
                            env=child_environment(20261116,{'PYTHONDONTWRITEBYTECODE':'1'}),stdin=subprocess.DEVNULL,stdout=out,stderr=err,**options)
                        atomic_json(outer/'worker.json',{'pid':proc.pid,'case_id':cid,'started_at':now()})
                        started=time.monotonic()
                        while proc.poll() is None:
                            current=read(case_root/'stage.json') if (case_root/'stage.json').exists() else {}
                            refresh(run,status='running',active={**active,'worker_pid':proc.pid,'worker_stage':current},rows=rows,batch=i)
                            if (run/'STOP_NOW').exists():
                                _terminate_tree(proc);proc.wait(timeout=10)
                                refresh(run,status='stopped_by_request',active=active,rows=rows,batch=i);event(run,'active_case_interrupted',case_id=cid);return
                            if time.monotonic()-started>m['case_worker_timeout_seconds']:
                                _terminate_tree(proc);proc.wait(timeout=10);break
                            time.sleep(m['heartbeat_seconds'])
                    if not cp.exists():
                        error={'status':'engineering_attention_required','case_id':cid,'returncode':proc.returncode,
                               'attempt_path':str(outer),'time':now(),'note':'No terminal checkpoint: completed earlier cases retained; resume retries this case only.'}
                        atomic_json(run/'attention.json',error);refresh(run,status='engineering_attention_required',active=error,rows=rows,batch=i)
                        event(run,'case_incomplete',**error);return
                rows[cid]=verify_checkpoint(cp,m['execution_spec_sha256'])
                event(run,'case_committed',batch=i,case_id=cid,state=rows[cid]['state'],executable=rows[cid]['executable'])
                refresh(run,status='running',rows=rows,batch=i)
            batch_rows=[rows[cid] for cid in ids]
            report={'batch':i,'finished_at':now(),'case_ids':ids,'processed':len(batch_rows),
                    'source_eligible':sum(r['source_eligible'] for r in batch_rows),'S':sum(r['executable'] for r in batch_rows),
                    'states':dict(Counter(r['state'] for r in batch_rows)),
                    'checkpoint_sha256':{cid:sha(run/'checkpoints'/f'{cid}.json') for cid in ids}}
            atomic_json(run/'batches'/f'batch_{i:03d}.complete.json',report);event(run,'batch_completed',batch=i,processed=len(ids))
            completed_batches+=1
            if (run/'STOP_AFTER_BATCH').exists() or (max_batches is not None and completed_batches>=max_batches):
                refresh(run,status='stopped_at_batch_boundary',rows=rows,batch=i);return
        final_status='execution_complete_with_preparation_issues' if any(r['state']=='preparation_unresolved' for r in rows.values()) else 'execution_complete_awaiting_intent_review'
        refresh(run,status=final_status,rows=rows,batch=len(m['batch_plans']))
        event(run,'execution_completed',processed=len(rows),craft_executed=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['init','run','status','stop','_case','_source'])
    p.add_argument('--run-name',default=DEFAULT_RUN);p.add_argument('--batch-size',type=int,default=50)
    p.add_argument('--max-batches',type=int);p.add_argument('--resume',action='store_true')
    p.add_argument('--verify',action='store_true');p.add_argument('--now',action='store_true')
    p.add_argument('--case-id');p.add_argument('--source-attempt')
    a=p.parse_args();run=run_path(a.run_name)
    try:
        if a.action=='init':
            m=init(a.run_name,a.batch_size);print(json.dumps({k:m[k] for k in ['run_name','universe_count','pilot_reused_count','new_tasks_planned','batch_count']},ensure_ascii=False))
        elif a.action=='run':run_campaign(a.run_name,max_batches=a.max_batches,resume=a.resume)
        elif a.action=='status':
            m=verify_run(run)
            if a.verify:load_checkpoints(run,verify=True)
            print(json.dumps(read(run/'progress.json'),ensure_ascii=False,indent=2))
        elif a.action=='stop':
            atomic_text(run/('STOP_NOW' if a.now else 'STOP_AFTER_BATCH'),'Requested at '+now()+'\n')
            print('Stop flag saved; completed checkpoints retained.')
        elif a.action=='_case':case_worker(run,a.case_id)
        elif a.action=='_source':source_worker(run,a.case_id,a.source_attempt)
        return 0
    except Exception as exc:
        if a.action=='run' and run.exists() and not str(exc).startswith('Already running:'):
            event(run,'controller_error',error_type=type(exc).__name__,message=str(exc))
            refresh(run,status='controller_error',active={'error_type':type(exc).__name__,'message':str(exc)})
        elif a.action in {'_case','_source'} and a.case_id:
            d=run/'cases'/a.case_id;d.mkdir(parents=True,exist_ok=True)
            (d/('worker_exception_'+uuid.uuid4().hex[:8]+'.txt')).write_text(traceback.format_exc(),encoding='utf-8')
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
