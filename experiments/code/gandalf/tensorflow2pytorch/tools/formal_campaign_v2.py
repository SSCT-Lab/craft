"""Frozen M5 scheduler and exact replay. Does not implement any Gandalf algorithm."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import urllib.error
import re
import psutil
from fixed_common import BASE,SUITE,PYTHON,REPO,read,write,sha,env,digest,verify_sources
from formal_craft_v2 import prompt_comparator,prompt

ROOT=BASE/'results/fixed_formal_v2_20261107'
PREP=BASE/'results/formal_v2_preparation_20261107'
CONFIG=BASE/'configs/formal_protocol_v2_20261107.json'
SYSTEM='You are a deep learning framework testing expert. Based on execution results, decide whether to repair or mutate the test case and return strict JSON.'


def failed(job,reason):
    return {'job_id':job['job_id'],'case_id':job['case_id'],'construct':False,'tf_construct':False,'pt_construct':False,
            'tf_exec':False,'pt_exec':False,'pair_exec':False,'pair_match':False,'reference_match':False,
            'errors':{'scheduler':reason},'wall_seconds':0.,'cpu_seconds':0.,'terminal_failure':reason}


class Worker:
    def __init__(self,method,path,coverage=False,seed=81106):
        self.path=path;path.mkdir(parents=True,exist_ok=True);self.method=method;self.coverage=coverage
        if (path/'ready.json').exists():raise RuntimeError('Stale worker output; do not splice process restarts: '+str(path))
        self.log=open(path/'worker.log','w',encoding='utf-8');self.peak=0;self.os_peak=0;self.parent_peak=0
        self.started=time.perf_counter();self.controller_cpu=time.process_time();self.closed=False
        cmd=[str(PYTHON),'-B',str(BASE/'tools/formal_sut_worker_v2.py'),'--method',method,'--run-dir',str(path)]
        if coverage:cmd+=['--coverage']
        self.process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=self.log,stderr=subprocess.STDOUT,text=True,encoding='utf-8',
                                      env={**env(),'PYTHONHASHSEED':str(seed)},cwd=str(BASE))
        self.ps=psutil.Process(self.process.pid);self.parent=psutil.Process()
        if not self.wait(path/'ready.json',60):
            self.close();raise RuntimeError('Worker startup failed: '+str(path/'worker.log'))
        self.startup=time.perf_counter()-self.started

    def sample(self):
        try:
            mem=self.ps.memory_info();self.peak=max(self.peak,mem.rss)
            self.os_peak=max(self.os_peak,getattr(mem,'peak_wset',mem.rss))
            self.parent_peak=max(self.parent_peak,self.parent.memory_info().rss)
            if mem.rss>4*1024**3:
                self.process.kill();self.process.wait();return False
        except psutil.Error:pass
        return True

    def wait(self,path,seconds):
        start=time.perf_counter()
        while time.perf_counter()-start<seconds:
            if not self.sample():return False
            if path.exists():return True
            if self.process.poll() is not None:return False
            time.sleep(.02)
        self.process.kill();self.process.wait();return False

    def execute(self,job,seconds=30):
        path=self.path/(job['job_id']+'.json');output=path.with_suffix('.result.json')
        if path.exists():raise RuntimeError('Attempt must run once per process: '+str(path))
        write(path,job)
        if self.process.poll() is not None:
            result=failed(job,'worker_exited');write(output,result);return result
        self.process.stdin.write(str(path)+'\n');self.process.stdin.flush()
        if not self.wait(output,seconds):
            result=failed(job,'worker_timeout_RSS_or_exit');result['wall_seconds']=seconds
            write(output,result);return result
        return read(output)

    def close(self):
        if self.closed:return self.resources
        self.sample()
        if self.process.poll() is None:
            self.process.stdin.write('STOP\n');self.process.stdin.flush()
            try:self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        elapsed=time.perf_counter()-self.started
        stopped=read(self.path/'stopped.json') if (self.path/'stopped.json').exists() else {}
        self.resources={'suite_wall_seconds':elapsed,'startup_seconds':getattr(self,'startup',None),
            'worker_process_cpu_seconds':stopped.get('worker_process_cpu_seconds'),
            'worker_startup_cpu_seconds':stopped.get('startup_process_cpu_seconds'),
            'controller_process_cpu_seconds':time.process_time()-self.controller_cpu,
            'worker_peak_rss_sampled_bytes':self.peak,'worker_peak_working_set_os_bytes':self.os_peak,
            'controller_peak_rss_sampled_bytes':self.parent_peak,'exit_code':self.process.returncode,
            'clean_shutdown':stopped.get('clean_shutdown',False),'coverage_instrumented':self.coverage}
        write(self.path/'resources.json',self.resources);self.log.close();self.closed=True
        return self.resources


def preflight():
    if (PREP/'acceptance.json').exists():raise SystemExit('Acceptance already exists')
    suite=read(SUITE/'manifest.json');checks={};methods={}
    import numpy as np
    from formal_outputs import freeze_output,verify_tree,compare_output
    leaves={};tree=freeze_output((np.array([2.,3.],dtype='float32'),np.array([0,1],dtype='int64')),leaves,'structured')
    checks['structure_preserves_values_and_indices']=len(leaves)==2 and verify_tree(tree,leaves)
    checks['structure_vs_tensor_is_mismatch']=not compare_output(np.array([2.,3.]),(np.array([2.,3.]),np.array([0,1])))['match']
    changed=dict(leaves);changed['structured_1']=np.array([1,0],dtype='int64')
    checks['changed_index_leaf_detected']=not verify_tree(tree,changed)
    for method in ['craft','gandalf']:
        worker=Worker(method,PREP/('preflight_'+method));rows=[]
        for i,task in enumerate(suite['tasks']):
            record=worker.execute({'job_id':'preflight_%03d'%i,'case_id':task['case_id']});rows.append(record)
            original=read(BASE/'results/fixed_suite_preparation_20261106/runner_preflight'/method/('preflight_%03d.result.json'%i))
            checks[method+'_'+task['case_id']+'_same_outcome']=all(record[k]==original[k] for k in ['construct','pair_exec','pair_match','reference_match','errors'])
            output=worker.path/('preflight_%03d.outputs.npz'%i)
            if output.exists():
                with np.load(output,allow_pickle=False) as archive:
                    checks[method+'_'+task['case_id']+'_all_output_leaves']=all(verify_tree(record[f+'_output'],archive) for f in ['tf','pt'] if f+'_output' in record)
        if method=='craft':
            controls=read(BASE/'results/formal_gate_audit_20261107/summary.json')['examples']
            for control in controls:
                task=next(t for t in suite['tasks'] if t['case_id']==control['case_id'])
                job={'job_id':'valid_control_'+task['case_id']+'_a1','case_id':task['case_id'],
                     'tensorflow_test_case':{'api':task['tensorflow_api'],**task['source_inputs']},'pytorch_test_case':control['proposal']}
                checked=worker.execute(job);checks['valid_ceil_mode_'+task['case_id']]=checked['reference_match']
            task=next(t for t in suite['tasks'] if t['case_id']=='task_028')
            target={'api':task['pytorch_api'],'input':{'shape':[1,1,3,3,3],'dtype':'float32'},'kernel_size':[1,1,1],'stride':[2,2,2],'padding':0}
            checked=worker.execute({'job_id':'native_descriptor_control_a1','case_id':task['case_id'],
                 'tensorflow_test_case':{'api':task['tensorflow_api'],**task['source_inputs']},'pytorch_test_case':target})
            checks['native_descriptor_same_frozen_values']=checked['reference_match']
            task=next(t for t in suite['tasks'] if t['case_id']=='task_029')
            wrong={'api':task['pytorch_api'],'input':task['source_inputs']['input'],'kernel_size':[3,3],'stride':[2,2],'padding':1}
            checked=worker.execute({'job_id':'wrong_parameter_control_a1','case_id':task['case_id'],
                 'tensorflow_test_case':{'api':task['tensorflow_api'],**task['source_inputs']},'pytorch_test_case':wrong})
            checks['wrong_target_parameters_execute_but_fail_oracle']=checked['pair_exec'] and not checked['reference_match']
        resources=worker.close()
        checks[method+'_process_cpu_startup_included']=resources['worker_process_cpu_seconds']>=resources['worker_startup_cpu_seconds']>0
        checks[method+'_clean_shutdown']=resources['clean_shutdown']
        methods[method]={'N':len(rows),'construct':sum(r['construct'] for r in rows),'pair_exec':sum(r['pair_exec'] for r in rows),
                         'reference_match':sum(r['reference_match'] for r in rows),'resources':resources}
    checks['model_probe_dated_id']=read(PREP/'model_probe.json')['passed']
    checks['gandalf_native_hashes']=verify_sources()['all_hashes_match']
    checks['all_fixed_source_inputs_unchanged']=all(sha(SUITE/p)==h for p,h in read(SUITE/'lock.json')['files'].items())
    write(PREP/'acceptance.json',{'passed':all(checks.values()),'checks':checks,'methods':methods,'method_llm_requests':0,
                                 'model_availability_probe_requests_separate':1})
    if not all(checks.values()):raise RuntimeError([k for k,v in checks.items() if not v])
    print({'acceptance_checks':len(checks),'methods':methods},flush=True)


def source_files():
    return ['formal_campaign_v2.py','formal_sut_worker_v2.py','formal_craft_v2.py','formal_outputs.py','fixed_common.py','fixed_craft.py','fixed_contracts.py']


def smoke():
    target=PREP/'coverage_acceptance.json'
    if target.exists():raise SystemExit('Coverage acceptance already exists')
    suite=read(SUITE/'manifest.json');checks={};comparison=[]
    denominators=read(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json')['correct_static_denominators']
    for method in ['craft','gandalf']:
        worker=Worker(method,PREP/('coverage_smoke_'+method),coverage=True)
        for case_id in ['task_013','task_029']:
            row=worker.execute({'job_id':'smoke_'+case_id+'_a0','case_id':case_id})
            index=next(i for i,t in enumerate(suite['tasks']) if t['case_id']==case_id)
            expected=read(PREP/('preflight_'+method)/('preflight_%03d.result.json'%index))
            keys=['construct','pair_exec','pair_match','reference_match','errors','tf_output','pt_output']
            checks[method+'_'+case_id+'_exact_replay']=all(row.get(k)==expected.get(k) for k in keys)
        worker.close()
        report=read(worker.path/'coverage_summary.json')
        for view,groups in report['views'].items():
            for group,value in groups.items():
                checks[method+'_'+view+'_'+group+'_fixed_denominator']=value['lines']==sum(r['executable_lines'] for r in denominators[group]) and value['branch_exits']==sum(r['branch_exits'] for r in denominators[group])
        checks[method+'_scoped_hits_present']=sum(v['covered_lines'] for v in report['views']['all_attempts'].values())>0
    write(target,{'passed':all(checks.values()),'checks':checks,'new_llm_requests':0,'output_tree_elements_checked':True})
    assert all(checks.values()),checks
    print({'coverage_checks_passed':len(checks)},flush=True)


def freeze():
    if CONFIG.exists():raise SystemExit('Formal protocol already frozen')
    assert read(PREP/'acceptance.json')['passed']
    assert read(PREP/'coverage_acceptance.json')['passed']
    assert read(PREP/'contract_acceptance.json')['passed']
    suite=read(SUITE/'manifest.json')
    previous=read(BASE/'results/fixed_formal_20261106/disposition.json')['ledger_including_pending_interruption']
    config={'id':'tf_pt_fixed_formal_v2_20261107','stage':'M5','N':45,'operator_categories':23,'repetitions':10,
            'case_ids':[t['case_id'] for t in suite['tasks']],
            'case_order':'frozen task ID order, identical between methods and repetitions',
            'method_order':[['gandalf','craft'] if rep%2==0 else ['craft','gandalf'] for rep in range(10)],
            'mapping':'existing frozen target API; no model API reselection or output postprocessing',
            'craft':'unchanged frozen helpers/prompt, repair-only override, final attempt endpoint and initial lineage; stop at reference success',
            'gandalf':'normal imports of existing TF/PT interpreters and returned operators; no RL/environment/MR code',
            'model':{'id':'qwen-plus-2025-12-01','temperature':.1,'enable_thinking':False,'max_tokens':2048,'stream':False,
                     'endpoint':'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
                     'provider_dated_snapshot_not_weights_hash':True,'source_url':'https://help.aliyun.com/zh/model-studio/qwen-plus'},
            'limits':{'requests_per_case':3,'campaign_requests':1350-previous['requests'],'request_timeout_seconds':25,'framework_job_seconds':30,
                      'task_seconds':360,'suite_seconds':1200,'worker_startup_seconds':60,'worker_rss_bytes':4*1024**3,
                      'prompt_utf8_bytes':65536,'campaign_accounted_tokens':2000000-previous['accounted_tokens'],'unknown_usage_reservation_tokens':68608},
            'superseded_campaign_cost':previous,'combined_v1_v2_request_cap':1350,'combined_v1_v2_accounted_token_cap':2000000,
            'measurement_revision':'V1 target-parameter gate falsely rejected native ceil_mode pooling; v2 locks source/input/API/state, evaluates target parameters through the common numerical oracle; accepts canonical or native pooling descriptors for shared frozen bytes',
            'gate_audit_sha256':sha(BASE/'results/formal_gate_audit_20261107/summary.json'),
            'suite_manifest_sha256':sha(SUITE/'manifest.json'),'suite_lock_sha256':sha(SUITE/'lock.json'),
            'coverage_scope_sha256':sha(BASE/'configs/fixed_coverage_scope.json'),
            'static_coverage_denominator_reference_sha256':sha(BASE/'results/fixed_suite_preparation_20261106/measurement_verification.json'),
            'numerical_oracle':{'atol':1e-5,'rtol':1e-5,'scale':'max(abs(left),abs(right))','dtype_shape_structure_strict':True,'integer':'exact'},
            'auxiliary_sha256':{n:sha(BASE/'tools'/n) for n in source_files()},'gandalf_sources':verify_sources(),
            'acceptance_sha256':sha(PREP/'acceptance.json'),'model_probe_sha256':sha(PREP/'model_probe.json'),
            'coverage_acceptance_sha256':sha(PREP/'coverage_acceptance.json'),
            'contract_acceptance_sha256':sha(PREP/'contract_acceptance.json'),
            'cost':'uninstrumented wall/startup + worker/controller CPU + sampled RSS + OS worker peak + all requests/errors/tokens',
            'coverage':'separate exact saved attempt replay; full structured leaf fingerprints, no LLM',
            'resume_policy':'no splicing partially completed timed runs; completed runs immutable; interrupted run requires separately archived disposition',
            'budget_policy':'same N and limits; failures/skips/timeouts retained; unknown usage reserves conservative tokens; budget exhaustion stays a terminal failure'}
    assert len(config['case_ids'])==45
    write(CONFIG,config);write(PREP/'protocol_lock.json',{'config_sha256':sha(CONFIG),'auxiliary_sha256':config['auxiliary_sha256']})
    print({'formal_protocol':str(CONFIG),'N':45,'repetitions':10,'model':config['model']['id']},flush=True)


def verify_config():
    config=read(CONFIG);assert sha(CONFIG)==read(PREP/'protocol_lock.json')['config_sha256']
    assert all(sha(BASE/'tools'/n)==h for n,h in config['auxiliary_sha256'].items())
    assert sha(SUITE/'lock.json')==config['suite_lock_sha256']
    assert sha(BASE/'configs/fixed_coverage_scope.json')==config['coverage_scope_sha256']
    assert all(sha(SUITE/p)==h for p,h in read(SUITE/'lock.json')['files'].items())
    verify_sources();return config


def ledger():
    rows=[read(p) for p in ROOT.glob('rep_*/*.response.json')]
    return {'requests':len(rows),'accounted_tokens':sum(r['accounted_tokens'] for r in rows),'known_tokens':sum((r.get('usage') or {}).get('total_tokens',0) for r in rows),
            'unknown_usage_requests':sum(r.get('usage') is None for r in rows)}


def request(text,path,config):
    limits=config['limits'];state=ledger();reserve=limits['unknown_usage_reservation_tokens']
    if state['requests']>=limits['campaign_requests'] or state['accounted_tokens']+reserve>limits['campaign_accounted_tokens']:
        return None,'campaign_request_or_token_budget'
    if len(text.encode('utf-8'))>limits['prompt_utf8_bytes']:return None,'prompt_byte_limit'
    payload={k:v for k,v in config['model'].items() if k in ['temperature','enable_thinking','max_tokens','stream']}
    payload.update(model=config['model']['id'],messages=[{'role':'system','content':SYSTEM},{'role':'user','content':text}])
    write(path.with_suffix('.request.json'),payload)
    result={'request_sha256':digest(payload),'usage':None,'proposal':None,'requested_model':payload['model']};started=time.perf_counter()
    try:
        key=os.environ['DASHSCOPE_API_KEY'].strip()
        req=urllib.request.Request(config['model']['endpoint'],data=json.dumps(payload).encode(),
                                  headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
        with urllib.request.urlopen(req,timeout=limits['request_timeout_seconds']) as response:raw=json.loads(response.read().decode())
        result.update(response=raw,usage=raw.get('usage'),response_id=raw.get('id'),model=raw.get('model'),system_fingerprint=raw.get('system_fingerprint'))
        if raw.get('model')!=payload['model']:raise RuntimeError('Dated model ID mismatch')
        content=raw['choices'][0]['message']['content'].strip()
        try:result['proposal']=json.loads(content)
        except json.JSONDecodeError:
            match=re.search(r'\{.*\}',content,re.DOTALL)
            if not match:raise ValueError('No JSON object in response')
            result['proposal']=json.loads(match.group(0))
    except Exception as error:result['error']=type(error).__name__+': '+str(error)
    result['wall_seconds']=time.perf_counter()-started
    result['accounted_tokens']=result['usage'].get('total_tokens',reserve) if isinstance(result.get('usage'),dict) else reserve
    write(path.with_suffix('.response.json'),result)
    if '10013' in result.get('error','') or 'Dated model ID mismatch' in result.get('error',''):
        raise RuntimeError('Network/model infrastructure condition; timed run interrupted, do not splice on resume')
    return result,None


def run():
    config=verify_config()
    if (ROOT/'performance_completed.json').exists():raise SystemExit('Formal performance complete')
    ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'plan.json').exists():assert read(ROOT/'plan.json')['protocol_sha256']==sha(CONFIG)
    else:write(ROOT/'plan.json',{'protocol_sha256':sha(CONFIG),'config':config,'performance_start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    suite=read(SUITE/'manifest.json');tasks={t['case_id']:t for t in suite['tasks']};docs=read(SUITE/'api_docs.json');builder=prompt_comparator()
    for rep,order in enumerate(config['method_order'],1):
        for method in order:
            path=ROOT/f'rep_{rep:02d}_{method}'
            if (path/'completed.json').exists():continue
            if path.exists():raise RuntimeError('Partial timed run exists: '+str(path))
            worker=Worker(method,path,seed=81106+rep);rows=[]
            try:
                for n,case_id in enumerate(config['case_ids'],1):
                    task=tasks[case_id];task_start=time.perf_counter();attempts=[];responses=[]
                    job={'job_id':case_id+'_a0','case_id':case_id}
                    if time.perf_counter()-worker.started>=config['limits']['suite_seconds']:
                        result=failed(job,'suite_deadline');initial=copy.deepcopy(result)
                    else:
                        result=worker.execute(job);initial=copy.deepcopy(result);attempts.append(job['job_id'])
                    tf_case={'api':task['tensorflow_api'],**task['source_inputs']};pt_case={'api':task['pytorch_api'],**task['source_inputs']}
                    if method=='craft' and not result.get('terminal_failure'):
                        for attempt in range(1,config['limits']['requests_per_case']+1):
                            if result['reference_match'] or result.get('terminal_failure'):break
                            if time.perf_counter()-task_start>=config['limits']['task_seconds'] or time.perf_counter()-worker.started>=config['limits']['suite_seconds']:
                                result=failed({'job_id':case_id+'_deadline','case_id':case_id},'task_or_suite_deadline');break
                            response_path=path/(case_id+'_llm%d'%attempt)
                            response,budget_error=request(prompt(builder,result,task,tf_case,pt_case,docs),response_path,config)
                            if budget_error:
                                result=failed({'job_id':case_id+'_budget','case_id':case_id},budget_error);break
                            responses.append(response_path.with_suffix('.response.json').name)
                            proposal=response.get('proposal')
                            if not isinstance(proposal,dict):continue
                            if proposal.get('operation')=='skip':
                                result={**result,'llm_terminal_operation':'skip','llm_reason':proposal.get('reason')};break
                            if proposal.get('operation')!='repair':
                                result={**result,'errors':{'pt':'Fixed-source track permits repair or skip only'}};continue
                            if not isinstance(proposal.get('tensorflow_test_case'),dict) or not isinstance(proposal.get('pytorch_test_case'),dict):
                                result={**result,'errors':{'pt':'Response missing paired JSON test cases'}};continue
                            tf_case=proposal['tensorflow_test_case'];pt_case=proposal['pytorch_test_case']
                            job={'job_id':case_id+'_a%d'%attempt,'case_id':case_id,'tensorflow_test_case':tf_case,'pytorch_test_case':pt_case}
                            result=worker.execute(job,seconds=min(30,max(.1,config['limits']['task_seconds']-(time.perf_counter()-task_start))))
                            attempts.append(job['job_id'])
                    terminal={'case_id':case_id,'seed_id':task['seed_id'],'operator':task['abstract_op'],'rep':rep,'method':method,
                              'initial':initial,'final':result,'attempt_job_ids':attempts,'llm_response_files':responses,'task_wall_seconds':time.perf_counter()-task_start}
                    write(path/(case_id+'.terminal.json'),terminal);rows.append(terminal)
                    print(json.dumps({'rep':rep,'method':method,'completed':n,'N':45,'case':case_id,'final_exec':result['pair_exec'],
                                      'final_numeric':result['reference_match'],'requests':len(responses)}),flush=True)
                resources=worker.close()
                assert [r['case_id'] for r in rows]==config['case_ids']
                write(path/'completed.json',{'rep':rep,'method':method,'N':len(rows),'resources':resources,'terminal_files':[r['case_id']+'.terminal.json' for r in rows]})
                write(ROOT/'progress.json',{'runs_completed':len(list(ROOT.glob('rep_*/completed.json'))),'terminal_rows':len(list(ROOT.glob('rep_*/*.terminal.json'))),'ledger':ledger()})
            except Exception:
                worker.close();raise
    write(ROOT/'performance_completed.json',{'method_runs':20,'terminal_rows':900,'ledger':ledger(),'post_sources':verify_sources()})
    print('M5 PERFORMANCE COMPLETE',flush=True)


def replay():
    config=verify_config();assert (ROOT/'performance_completed.json').exists();reports=[]
    for rep,order in enumerate(config['method_order'],1):
        for method in order:
            source=ROOT/f'rep_{rep:02d}_{method}';dest=source/'coverage_replay'
            if (dest/'replay_verification.json').exists():reports.append(read(dest/'replay_verification.json'));continue
            worker=Worker(method,dest,coverage=True,seed=81106+rep);compared=[]
            try:
                for case_id in config['case_ids']:
                    terminal=read(source/(case_id+'.terminal.json'))
                    for job_id in terminal['attempt_job_ids']:
                        expected=read(source/(job_id+'.result.json'));actual=worker.execute(read(source/(job_id+'.json')))
                        keys=['construct','tf_construct','pt_construct','tf_exec','pt_exec','pair_exec','pair_match','reference_match','errors','tf_output','pt_output']
                        differences=[k for k in keys if actual.get(k)!=expected.get(k)]
                        compared.append({'job_id':job_id,'same':not differences,'different_keys':differences})
                worker.close()
            except Exception:
                worker.close();raise
            report={'rep':rep,'method':method,'attempts':len(compared),'all_match':all(c['same'] for c in compared),'comparisons':compared,
                    'new_llm_requests':0,'coverage_report_exists':(dest/'coverage_summary.json').exists()}
            write(dest/'replay_verification.json',report);reports.append(report)
            print(json.dumps({k:v for k,v in report.items() if k!='comparisons'}),flush=True)
    write(ROOT/'coverage_completed.json',{'runs':len(reports),'attempts':sum(r['attempts'] for r in reports),'all_match':all(r['all_match'] and r['coverage_report_exists'] for r in reports),'new_llm_requests':0})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',required=True,choices=['preflight','smoke','freeze','performance','coverage'])
    phase=parser.parse_args().phase
    {'preflight':preflight,'smoke':smoke,'freeze':freeze,'performance':run,'coverage':replay}[phase]()


if __name__=='__main__':main()
