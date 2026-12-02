"""M5 isolated worker; unchanged native calls, complete output trees and process CPU."""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
import tensorflow as tf
from fixed_common import BASE, EXPERIMENT, WORK, SUITE, read, write, sha, verify_sources, compare_arrays, array_record
from formal_craft_v2 import comparator, bind_case
from formal_outputs import freeze_output, compare_output

PROCESS_CPU_AT_IMPORT_END=time.process_time()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--method',choices=['craft','gandalf'],required=True)
    parser.add_argument('--run-dir',required=True); parser.add_argument('--coverage',action='store_true')
    args=parser.parse_args(); run=Path(args.run_dir); run.mkdir(parents=True,exist_ok=True)
    provenance=verify_sources(); obj=comparator()
    manifest=read(SUITE/'manifest.json'); tasks={t['case_id']:t for t in manifest['tasks']}
    lock=read(SUITE/'lock.json')
    if any(sha(SUITE/p)!=h for p,h in lock['files'].items()): raise ValueError('Frozen input changed')
    interpreters=None; dim_convert=None
    if args.method=='gandalf':
        sys.path.insert(0,str(WORK))
        from src.interpreter.interpreter.tf_interpreter import TFInterpreter
        from src.interpreter.interpreter.torch_interpreter import TorchInterpreter
        from src.model_json import ModelJSON
        interpreters={'tf':TFInterpreter(),'pt':TorchInterpreter()}; dim_convert=ModelJSON.dim_convert
    cov=None
    scope_path=Path(os.environ.get('CRAFT_GANDALF_COVERAGE_SCOPE', BASE/'configs/fixed_coverage_scope.json'))
    if args.coverage:
        sys.path.insert(0,str(EXPERIMENT/'.deps')); import coverage
        scope=read(scope_path)
        files=[r['path'] for rows in scope['groups'].values() for r in rows]
        for rows in scope['groups'].values():
            if any(sha(r['path'])!=r['sha256'] for r in rows): raise ValueError('Coverage scope changed')
        cov=coverage.Coverage(data_file=str(run/'.coverage'),branch=True,include=files,config_file=False)
    write(run/'ready.json',{'method':args.method,'provenance':provenance,'coverage':args.coverage,
                           'startup_process_cpu_seconds':time.process_time(),
                           'missing_environment_imported':any('preliminary_trials' in s for s in sys.modules),
                           'jittor_imported':any(s=='jittor' or s.startswith('jittor.') for s in sys.modules)})
    valid_contexts=[]; attempt_contexts=[]
    for line in sys.stdin:
        job_path=line.strip()
        if job_path=='STOP': break
        if not job_path: continue
        job=read(job_path); task=tasks[job['case_id']]; prefix=job['job_id']
        record={'job_id':prefix,'case_id':task['case_id'],'seed_id':task['seed_id'],'method':args.method,
                'construct':False,'pair_exec':False,'pair_match':False,'reference_match':False,
                'tf_construct':False,'pt_construct':False,'tf_exec':False,'pt_exec':False,'errors':{},'stages':{}}
        start=time.perf_counter(); cpu_start=time.process_time(); outputs={}; objects={}; leaves={}
        with np.load(SUITE/task['arrays_file'],allow_pickle=False) as data:
            array=data['input'].copy(); reference=data['reference'].copy()
        tf_case={'api':task['tensorflow_api'],**task['source_inputs']}
        pt_case=job.get('pytorch_test_case',{'api':task['pytorch_api'],**task['source_inputs']})
        tf_proposal=job.get('tensorflow_test_case',tf_case)
        @contextlib.contextmanager
        def stage(name):
            t=time.perf_counter(); c=time.process_time(); context=prefix+'|'+name
            if cov:
                cov.start(); cov.switch_context(context)
            try: yield
            finally:
                if cov: cov.stop()
                record['stages'][name]={'wall_seconds':time.perf_counter()-t,'cpu_seconds':time.process_time()-c}
                attempt_contexts.append(context)
        for framework in ['tf','pt']:
            name=framework+'_construct'
            try:
                with stage(name):
                    if args.method=='craft':
                        case=bind_case(tf_proposal if framework=='tf' else pt_case,task,array,'tf' if framework=='tf' else 'pt')
                        function=obj.get_operator_function(task['tensorflow_api'] if framework=='tf' else task['pytorch_api'],'tf' if framework=='tf' else 'torch')
                        if function is None: raise AttributeError('Mapped API unavailable')
                        positional,kwargs=obj.prepare_arguments(case,'tf' if framework=='tf' else 'torch')
                        objects[framework]=(function,positional,kwargs)
                    else:
                        # Schema values are frozen by source contract, not inferred from target results.
                        op, shape=interpreters[framework].get_op_and_shape(task['abstract_op'],task['gandalf_params'],task['gandalf_input_shape'])
                        value=array.copy()
                        if framework=='pt' and task['gandalf_channel_transport']:
                            value=np.transpose(value,dim_convert[value.ndim-3]).copy()
                        tensor=tf.convert_to_tensor(value) if framework=='tf' else torch.from_numpy(value)
                        objects[framework]=(op,tensor)
                        record[framework+'_native_output_shape_metadata']=list(shape)
                    record[name]=True
            except Exception as error:
                record['errors'][framework]=type(error).__name__+': '+str(error)
        record['construct']=record['tf_construct'] and record['pt_construct']
        for framework in ['tf','pt']:
            if not record[framework+'_construct']: continue
            if framework=='pt' and not record['tf_exec']:
                record['errors']['pt']='Skipped because TensorFlow execution failed'; continue
            try:
                with stage(framework+'_execute'):
                    if args.method=='craft':
                        function,positional,kwargs=objects[framework]
                        with torch.no_grad(): output=function(*positional,**kwargs)
                    else:
                        operator,tensor=objects[framework]
                        # An upstream interpreter can return [native padding, native pool]. Execute
                        # exactly that ordered list, matching the author's sequential model builder.
                        with torch.no_grad():
                            output=tensor
                            for layer in (operator if isinstance(operator,list) else [operator]): output=layer(output)
                record[framework+'_exec']=True
                if isinstance(output,(tuple,list,dict)):
                    # Preserve all leaves. Structure mismatch with a tensor reference remains
                    # a mismatch, never silently select values or discard returned indices.
                    tree=freeze_output(output,leaves,framework+'_output')
                else:
                    output=np.asarray(output.detach().cpu().numpy() if isinstance(output,torch.Tensor) else output.numpy())
                    if framework=='pt':
                        if args.method=='gandalf' and task['gandalf_channel_transport'] and output.ndim==array.ndim:
                            output=np.transpose(output,np.argsort(dim_convert[output.ndim-3])).copy()
                        elif args.method=='craft' and task['group']=='pooling' and output.ndim==array.ndim:
                            output=np.transpose(output,([0]+list(range(2,output.ndim))+[1])).copy()
                    tree=freeze_output(output,leaves,framework+'_output')
                outputs[framework]=output; record[framework+'_output']=tree
            except Exception as error:
                record['errors'][framework]=type(error).__name__+': '+str(error)
        record['pair_exec']=record['tf_exec'] and record['pt_exec']
        if record['pair_exec']:
            pair=compare_output(outputs['tf'],outputs['pt']); tf_ref=compare_output(outputs['tf'],reference); pt_ref=compare_output(outputs['pt'],reference)
            record['oracle']={'pair':pair,'tf_reference':tf_ref,'pt_reference':pt_ref}
            record['pair_match']=pair['match']; record['reference_match']=tf_ref['match'] and pt_ref['match']
            valid_contexts.extend(c for c in attempt_contexts if c.startswith(prefix+'|'))
        if leaves: np.savez(Path(job_path).with_suffix('.outputs.npz'),**leaves)
        record['output_archive_sha256']=sha(Path(job_path).with_suffix('.outputs.npz')) if leaves else None
        record['wall_seconds']=time.perf_counter()-start; record['cpu_seconds']=time.process_time()-cpu_start
        write(Path(job_path).with_suffix('.result.json'),record)
    if cov:
        cov.save(); scope=read(scope_path)
        import re
        views={}
        for view,contexts in [('all_attempts',None),('valid_pairs',valid_contexts),
                              ('initial_attempts',[c for c in attempt_contexts if '_a0|' in c]),
                              ('construction',[c for c in attempt_contexts if c.endswith('_construct')]),
                              ('execution',[c for c in attempt_contexts if c.endswith('_execute')])]:
            data=cov.get_data(); data.set_query_contexts(None if contexts is None else ['^(?:'+'|'.join(re.escape(c) for c in contexts)+')$'] if contexts else ['a^'])
            groups={}
            for group,rows in scope['groups'].items():
                totals={'lines':0,'covered_lines':0,'branch_exits':0,'covered_branch_exits':0}; detail=[]
                for row in rows:
                    analysis=cov._analyze(row['path']); stats=analysis.branch_stats()
                    values={'path':row['path'],'lines':len(analysis.statements),'covered_lines':len(analysis.statements-analysis.missing),
                            'branch_exits':sum(n for n,k in stats.values()),'covered_branch_exits':sum(k for n,k in stats.values())}
                    for key in totals: totals[key]+=values[key]
                    detail.append(values)
                groups[group]={**totals,'files':detail}
            views[view]=groups
        write(run/'coverage_summary.json',{'views':views,'scope_sha256':sha(scope_path),
                                           'valid_pair_contexts':valid_contexts,'all_contexts':attempt_contexts})
    write(run/'stopped.json',{'clean_shutdown':True,'worker_process_cpu_seconds':time.process_time(),
                              'startup_process_cpu_seconds':read(run/'ready.json')['startup_process_cpu_seconds']})


if __name__=='__main__':
    try: main()
    except Exception:
        traceback.print_exc(); raise
