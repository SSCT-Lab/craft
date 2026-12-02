"""Durable failed-only CRAFT retry; no CrossProbe or successful-seed execution."""
import argparse,copy,csv,json,os,sys,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace
from fix_common import ROOT,EXP,OLD,read,sha,atomic,FileLock,event,full,fixture_ok,execute_target,child_environment,build_source_intent_contract,build_audit_record

def configuration():
 cfg=read(ROOT/'configs/retry.json');gen=read(EXP/cfg['base_protocol'])
 assert cfg['expected_cases']==219 and not cfg['crossprobe_execution_authorized'] and not cfg['previous_successful_cases_rerun']
 gen.update(model=cfg['model'],repair_bound=cfg['repair_bound'],fuzzing_bound=cfg['fuzzing_bound']);cfg['_generation']=gen
 return cfg

def cases():
 cs=read(ROOT/'inputs/retry_cases.json');assert len(cs)==219 and len({c['case_id'] for c in cs})==219
 old={r['case_id']:r for r in read(OLD/'records_all.json') if r['group']=='craft_completed_map'}
 assert all(not old[c['case_id']]['executable'] and fixture_ok(c) for c in cs)
 return cs

class FakeClient:
 def __init__(self):self.calls=0;self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
 def create(self,**kwargs):
  self.calls+=1
  return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"operation":"skip"}'))],model='offline-fake-no-network',usage=SimpleNamespace(model_dump=lambda:{'total_tokens':0}))
 def accounting(self):return {'http_attempts':0,'fake_calls':self.calls,'known_total_tokens':0}

class CumulativeResumeClient(full.ResumeClient):
 """Per-case protections include all previous attempts of this same case."""
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  rows=[r for _,r in full.request_rows(self.task)]
  self.local_http=len(rows)
  self.local_tokens=sum(r['reserved_accounted_tokens'] for r in rows)

def initialize_run_state(run,cs,cfg):
 """Recover publication interrupted between campaign, budget and source cards."""
 budget=run/'budget.json'
 if not budget.is_file():
  reservations={str(p.resolve()):read(p)['reserved_accounted_tokens'] for p in run.glob('t/*/a/*/requests/*.json')}
  atomic(budget,{'http_limit':cfg['campaign_max_http_attempts'],'token_limit':cfg['campaign_max_accounted_tokens'],
    'http_reserved':len(reservations),'tokens_reserved':sum(reservations.values()),'reservations':reservations})
 b=read(budget)
 assert b['http_limit']==cfg['campaign_max_http_attempts'] and b['token_limit']==cfg['campaign_max_accounted_tokens']
 if not (run/'source_intent_contracts.json').is_file():
  atomic(run/'source_intent_contracts.json',{c['case_id']:build_source_intent_contract(c) for c in cs})

def worker(case_file,output,run,offline=False):
 from fixed_adapter import create_adapter
 cfg=configuration();gen=cfg['_generation'];case=read(case_file);output=Path(output);task=output.parents[1]
 assert fixture_ok(case)
 if not offline:full.assert_lock(read(ROOT/'READY.json')['artifact_lock'])
 with FileLock(task/'.worker.lock'):
  if not case.get('pytorch_api'):
   result={'status':'unmapped','executable':False,'target_code_path':None,'accounting':{'http_attempts':0},'reason':case['craft_mapping'].get('reason')}
  else:
   client=FakeClient() if offline else CumulativeResumeClient(gen,output/'requests',task=task,run=run,
         max_http_attempts=cfg['per_task_http_attempts'],max_accounted_tokens=cfg['per_task_accounted_tokens'])
   adapter=create_adapter(client,model=gen['model'],output_root=output/'art',documents=read(ROOT/'inputs/documentation.json'),
       temperature=gen['temperature'],max_tokens=gen['max_output_tokens'],repair_rounds=gen['repair_bound'],fuzz_rounds=gen['fuzzing_bound'])
   adapter.mapping_details=read(ROOT/'inputs/mapping_v2.json')['details']
   result=adapter.run(case);result['accounting']=client.accounting()
  result.update(case_id=case['case_id'],group='craft_fixed_v2',algorithm='craft',method_target_api=case.get('pytorch_api'),
    generation_model=gen['model'],offline_engineering_validation=offline)
  atomic(output/'method_result.json',result);return result

def _environment(case,cfg):
 gen=cfg['_generation'];env=child_environment(case['seed'],{'PYTHONDONTWRITEBYTECODE':'1'})
 name=gen['key_environment']
 if not os.environ.get(name):raise RuntimeError('Missing experiment API key environment variable')
 env[name]=os.environ[name]
 for k in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY','http_proxy','https_proxy','no_proxy','SSL_CERT_FILE','SSL_CERT_DIR','REQUESTS_CA_BUNDLE'):
  if k in os.environ:env[k]=os.environ[k]
 return env

def one_case(cfg,run,index,case):
 task=run/'t'/f'{index:04d}';task.mkdir(parents=True,exist_ok=True)
 if full.terminal_valid(task):return 'reused_terminal'
 if (run/'provider_pause.json').exists():return 'pending_provider'
 if full.worker_active(task):return 'pending_live_worker'
 if full.unresolved_requests(task):return 'pending_unknown_request'
 completed=[p for p in sorted(task.glob('a/*/method_result.json'),reverse=True) if read(p).get('status') in full.TERMINAL]
 if completed:output=completed[0].parent
 else:
  output=task/'a'/f'{len(list(task.glob("a/*")))+1:03d}';output.mkdir(parents=True)
  atomic(output/'case.json',case);event(run,'task_started',case_id=case['case_id'],index=index,attempt=str(output))
  if not case.get('pytorch_api'):
   atomic(output/'method_result.json',{'case_id':case['case_id'],'status':'unmapped','executable':False,'target_code_path':None,'method_target_api':None,
      'reason':case['craft_mapping'].get('reason'),'accounting':{'http_attempts':0}})
  else:
   cmd=[cfg['_generation']['method_python'],'-B','-X','utf8',str(Path(__file__).resolve()),'--worker','--case',str(output/'case.json'),'--output',str(output),'--run',str(run)]
   state=full.launch_worker(cmd,output,_environment(case,cfg),cfg['method_timeout_seconds']);atomic(output/'worker_state.json',state)
 if (output/'record.json').is_file() and (output/'audit.json').is_file():
  full.finish_task(task,output/'record.json',output/'audit.json',extra_files=[output/'method_result.json']);return 'recovered_terminal'
 result=read(output/'method_result.json') if (output/'method_result.json').is_file() else {}
 state=read(output/'worker_state.json') if (output/'worker_state.json').is_file() else {}
 # A fully atomically published terminal method result survives a coordinator
 # timeout/exit after publication; worker exit metadata alone cannot erase it.
 if result.get('status') not in full.TERMINAL:
  reason='pending_unknown_request' if full.unresolved_requests(task) else 'pending_provider' if (run/'provider_pause.json').exists() else 'pending_infrastructure'
  atomic(task/'status.json',{'state':reason,'result_status':result.get('status'),'attempt':str(output)})
  event(run,'task_pending',case_id=case['case_id'],state=reason);return reason
 target=result.get('target_code_path');ep=output/'execution_result.json'
 if result.get('executable') and not target:
  atomic(task/'status.json',{'state':'pending_export_failure','attempt':str(output)})
  return 'pending_export_failure'
 ex=read(ep) if ep.is_file() else None
 if ex is None or ex.get('reason')=='not_started':
  # A crash after target execution but before the outer result is published is
  # recoverable without a model request. Never overwrite its execution folder.
  replay_index=len(list(output.glob('exec*')))
  ex=execute_target(Path(target).read_text(encoding='utf-8'),output/f'exec{replay_index}',python_executable=cfg['_generation']['method_python'],
     timeout_seconds=cfg['_generation']['execution_timeout_seconds'],seed=case['seed'],expected_api=case.get('pytorch_api')) if target else {'executable':False,'reason':result['status']}
  atomic(ep,ex)
 record={'case_id':case['case_id'],'group':'craft_fixed_v2','algorithm':'craft','status':result['status'],'terminal':True,
   'executable':bool(ex['executable']),'execution':ex,'target_code_path':target,'method_result_path':str(output/'method_result.json'),
   'generation_model':cfg['_generation']['model'],'original_case_index':case['original_case_index']}
 audit=build_audit_record(case,'craft_fixed_v2',ex,target);audit['group']='craft_fixed_v2'
 atomic(output/'record.json',record);atomic(output/'audit.json',audit)
 full.finish_task(task,output/'record.json',output/'audit.json',extra_files=[output/'method_result.json'])
 event(run,'task_terminal',case_id=case['case_id'],S=record['executable'],status=result['status']);return 'terminal'

def summarize(run):
 campaign=read(run/'campaign.json');records=[];audits=[]
 for i,c in enumerate(campaign['cases']):
  p=run/'t'/f'{i:04d}'
  if full.terminal_valid(p):
   t=read(p/'terminal.json');records.append(read(t['record_path']));audits.append(read(t['audit_path']))
 from intent import finalize_audits,read_review_csv
 reviews=read_review_csv(run/'reviews.csv') if (run/'reviews.csv').is_file() else []
 adjudications=read(run/'adjudications.json') if (run/'adjudications.json').is_file() else []
 final=finalize_audits(audits,reviews,adjudications=adjudications,minimum_reviewers=2)
 n=len(records);s=sum(r['executable'] for r in records);pending=sum(a['executable'] and a['review_status'] not in {'agreed','adjudicated'} for a in final)
 p=sum(a['executable'] and a['label']=='preserved' for a in final)
 summary={'N':219,'completed':n,'pending':219-n,'migration_complete':n==219,'S':s,'retry_success_rate':s/219,
    'P':p if pending==0 else None,'P_provisional':p,'intent_pending':pending,'previous_success_not_retested':586,
    'historical_mixed_version_observed_successes':586+s,'full_v2_all805_evaluated':False,'crossprobe_executed':False}
 atomic(run/'records_all.json',records);atomic(run/'audits_all.json',audits);atomic(run/'audits_finalized.json',final)
 atomic(run/'summary.json',summary);atomic(run/'progress.json',summary)
 return summary

def run_campaign(run_name='r1',resume=False,max_batches=None):
 cfg=configuration();ready=read(ROOT/'READY.json');full.assert_lock(ready['artifact_lock'])
 cs=cases();run=ROOT/'runs'/run_name;run.mkdir(parents=True,exist_ok=True)
 with FileLock(run/'.coordinator.lock',timeout=0):
  if (run/'campaign.json').exists():
   assert resume,'Use explicit --resume for an existing run'
   campaign=read(run/'campaign.json');assert campaign['ready_sha256']==sha(ROOT/'READY.json') and campaign['cases']==cs and campaign['generation']==cfg['_generation']
  else:
   assert not resume
   atomic(run/'campaign.json',{'cases':cs,'group':'craft_fixed_v2','N':219,'ready_sha256':sha(ROOT/'READY.json'),
    'generation':cfg['_generation'],'source_campaign_sha256':sha(OLD/'campaign.json'),'retry_only_previous_failures':True})
  initialize_run_state(run,cs,cfg)
  hb=full.Heartbeat(run);hb.start();processed=0
  try:
   for batch,start in enumerate(range(0,len(cs),cfg['batch_size'])):
    indices=list(range(start,min(start+cfg['batch_size'],len(cs))))
    if all(full.terminal_valid(run/'t'/f'{i:04d}') for i in indices):continue
    if (run/'provider_pause.json').exists():break
    full.assert_lock(ready['artifact_lock']);hb.batch(batch);outcomes=[]
    def task(i):
     hb.task(cs[i]['case_id'],'craft_fixed_v2',True)
     try:return one_case(cfg,run,i,cs[i])
     finally:hb.task(cs[i]['case_id'],'craft_fixed_v2',False)
    with ThreadPoolExecutor(max_workers=cfg['case_workers']) as pool:
     futures={pool.submit(task,i):i for i in indices}
     for f in as_completed(futures):
      outcomes.append(f.result())
      if len(outcomes)%5==0:summarize(run)
    report=summarize(run);atomic(run/'batches'/f'b{batch:03d}.json',{'batch':batch,'indices':indices,'outcomes':outcomes,'summary':report})
    event(run,'batch_complete',batch=batch,completed=report['completed'],S=report['S'])
    processed+=1
    if any(v.startswith('pending') for v in outcomes) or max_batches and processed>=max_batches:break
  finally:hb.finish()
  return summarize(run)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true');parser.add_argument('--offline',action='store_true')
 parser.add_argument('--case');parser.add_argument('--output');parser.add_argument('--run');parser.add_argument('--run-name',default='r1');parser.add_argument('--resume',action='store_true');parser.add_argument('--max-batches',type=int);parser.add_argument('--summarize',action='store_true')
 a=parser.parse_args()
 if a.worker:r=worker(a.case,a.output,Path(a.run),a.offline)
 elif a.summarize:r=summarize(ROOT/'runs'/a.run_name)
 else:r=run_campaign(a.run_name,a.resume,a.max_batches)
 print(json.dumps(r if not a.worker else {'case_id':r['case_id'],'status':r['status']},ensure_ascii=False))
