"""Offline production-path checks; never part of retry S/P counts."""
import os
for k,v in {'CUDA_VISIBLE_DEVICES':'-1','TF_CPP_MIN_LOG_LEVEL':'3','TF_ENABLE_ONEDNN_OPTS':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TF_NUM_INTRAOP_THREADS':'1','TF_NUM_INTEROP_THREADS':'1'}.items():os.environ[k]=v
import json,socket,uuid
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
from fix_common import ROOT,OLD,read,sha,atomic,fixture_ok,execute_target
from run_retry import configuration,FakeClient
from fixed_adapter import create_adapter

def main():
 cfg=configuration();gen=cfg['_generation'];cs=read(ROOT/'inputs/retry_cases.json')
 watched=list((ROOT/'code').glob('*.py'))+[ROOT/'mapping/mapping_v2.py',ROOT/'semantics/legacy_layout.py',ROOT/'binding/frozen_binding.py',ROOT/'binding/integration_audit.py']
 before={str(p):sha(p) for p in watched}
 out=ROOT/'validation/v'/uuid.uuid4().hex[:8];out.mkdir(parents=True)
 lookup=read(ROOT/'inputs/documentation.json');details=read(ROOT/'inputs/mapping_v2.json')['details']
 network=[]
 def no_network(*a,**kw):network.append(True);raise RuntimeError('Network forbidden during offline integration checks')
 rows=[];jobs=[]
 with patch('socket.socket.connect',no_network),patch('socket.create_connection',no_network):
  for i,c in enumerate(cs):
   row={'index':i,'case_id':c['case_id'],'source_api':c['tf_api'],'purpose':'engineering_validation_not_migration_result'}
   if not c.get('pytorch_api'):
    row.update(passed=fixture_ok(c),status='unsupported_mapping_record_verified',model_calls=0);rows.append(row);continue
   client=FakeClient();adapter=create_adapter(client,model=gen['model'],output_root=out/f'{i:04d}'/'art',documents=lookup,
       temperature=0,max_tokens=4096,repair_rounds=3,fuzz_rounds=3);adapter.mapping_details=details
   try:
    r=adapter.run(c);atomic(out/f'{i:04d}'/'method_result.json',r)
    row.update(status=r['status'],model_calls=0,fake_calls=client.calls,source_unchanged=fixture_ok(c))
    row['passed']=row['source_unchanged'] and r['status'] in {'completed','executable_candidate_inconsistency','migration_failed','invalid_model_output','operator_pair_changed','skipped','unmapped'}
    # An initial binding/descriptor failure is an integration defect, not a fake model mistake.
    if r.get('generation_failure',{}).get('round')==0:row['passed']=False
    if r.get('target_code_path'):jobs.append((i,c,r))
   except Exception as e:row.update(passed=False,error_type=type(e).__name__,error=str(e))
   rows.append(row)
  def replay(job):
   i,c,r=job
   e=execute_target(Path(r['target_code_path']).read_text(encoding='utf-8'),out/f'{i:04d}'/'replay',python_executable=gen['method_python'],
     timeout_seconds=60,seed=c['seed'],expected_api=c['pytorch_api'])
   return {'index':i,'case_id':c['case_id'],'passed':bool(e['executable']),'reason':e.get('reason'),'execution':e}
  replays=[]
  with ThreadPoolExecutor(max_workers=4) as pool:
   for f in as_completed([pool.submit(replay,j) for j in jobs]):replays.append(f.result())
 report={'passed':len(rows)==219 and all(r['passed'] for r in rows) and all(r['passed'] for r in replays) and not network and all(sha(p)==h for p,h in before.items()),
  'purpose':'Offline fake-client production-path validation; none of these executions are retry experiment results',
  'N':219,'real_http_requests':0,'network_attempts':len(network),'core_implementation_unchanged':all(sha(p)==h for p,h in before.items()),
  'code_hashes':before,'case_checks':rows,'artifact_replays':replays,'selected_target_export_count':len(jobs),'directory':str(out)}
 atomic(out/'verification.json',report);atomic(ROOT/'validation/integration_verification.json',report)
 print(json.dumps({'passed':report['passed'],'case_checks':len(rows),'artifact_replays':len(replays),'errors':[r for r in rows if not r['passed']],
   'failed_replays':[{k:v for k,v in r.items() if k!='execution'} for r in replays if not r['passed']],'directory':str(out)},ensure_ascii=False))
 return report['passed']
if __name__=='__main__':raise SystemExit(0 if main() else 1)
