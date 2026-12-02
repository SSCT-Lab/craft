"""Verify components with synthetic inputs only. Never calls a benchmark case."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from run_experiment import read,dump,sha,implementation_lock,artifact_lock

def main():
    validation=ROOT/'validation'; validation.mkdir(exist_ok=True)
    dump(validation/'readiness.json',{'pilot_ready':False,'full_ready':False,'verification_in_progress':True,'benchmark_cases_executed':0,'CRAFT_executed':False})
    test=subprocess.run([sys.executable,'-B','-X','utf8','-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],capture_output=True,text=True,encoding='utf-8')
    (validation/'unit_tests.txt').write_text(test.stdout+test.stderr,encoding='utf-8')
    if test.returncode: raise RuntimeError('Component tests failed; inspect validation/unit_tests.txt')
    from craft_reuse import validate_reuse
    reuse=validate_reuse(ROOT)
    upstream=read(ROOT.parent/'sources/version_lock.json')
    for item in read(ROOT.parent/'sources/upstream_file_manifest.json')['files']:
        if sha(Path(upstream['git']['checkout_path'])/item['path'])!=item['sha256']:
            raise RuntimeError('Pinned original XAMT source changed')
    config=read(ROOT/'configs/protocol.json')
    model=ROOT/'models/all-MiniLM-L6-v2'
    model_lock=read(model/'download_manifest.json')
    for entry in model_lock['files']:
        if sha(model/entry['path'])!=entry['sha256']: raise RuntimeError('SBERT weights changed')
    # Real trained SBERT, independent invented descriptions, not migration inputs.
    from xamt_matching import SentenceBertEncoder
    encoder=SentenceBertEncoder(model,backend='transformers')
    vectors=np.asarray(encoder.encode(['Returns the absolute value of a tensor.','Computes absolute tensor values.','Creates a network socket.']))
    if vectors.shape!=(3,384) or not np.isfinite(vectors).all(): raise RuntimeError('Invalid SBERT inference')
    if float(vectors[0]@vectors[1])<=float(vectors[0]@vectors[2]): raise RuntimeError('SBERT semantic component validation failed')
    runtime_script='import json,torch,tensorflow as tf,numpy as np;print(json.dumps({"torch":torch.__version__,"tensorflow":tf.__version__,"numpy":np.__version__}))'
    runtime=subprocess.run([config['method_python'],'-B','-X','utf8','-c',runtime_script],capture_output=True,text=True,encoding='utf-8',timeout=60)
    if runtime.returncode: raise RuntimeError('Method runtime imports unavailable')
    versions=json.loads(runtime.stdout.strip().splitlines()[-1])
    if versions['torch']!='2.7.1+cpu' or versions['tensorflow']!='2.20.0': raise RuntimeError('Runtime differs from reused CRAFT')
    from execution import execute_target
    from xamt_adapter import render_target
    with tempfile.TemporaryDirectory(prefix='xamt-component-') as folder:
        p=Path(folder); np.savez(p/'arrays.npz',v=np.array([[1.,-2.],[3.,4.]],dtype=np.float64),axis=np.array(1,dtype=np.int64))
        frozen={'x':{'__ndarray__':'v','declared_dtype':'float64'},'axis':{'__ndarray__':'axis','declared_dtype':'int64'},'keepdims':True,'api':'tf.synthetic_component_only'}
        dump(p/'frozen.json',frozen)
        case={'inputs_path':str(p/'arrays.npz'),'frozen_case_path':str(p/'frozen.json')}
        reference={'name':'torch.sum','kind':'function','parameters':[{'name':'input','type':'Tensor'},{'name':'dim','type':'int'},{'name':'keepdim','type':'bool','required':False}]}
        code=render_target(case,reference,{'input':'x','dim':'axis','keepdim':'keepdims'})
        result=execute_target(code,p/'execution',python_executable=config['method_python'],seed=20261116,expected_api='torch.sum',timeout_seconds=30)
        if not result['executable'] or not result['expected_api_call_count']: raise RuntimeError('Synthetic target adapter did not execute')
        # Preserve evidence, not temporary files with stale paths.
        component={'executable':True,'expected_api_call_count':result['expected_api_call_count'],'code_sha256':result['code_sha256'], 'fixture':'invented 2x2 float64 array, no evaluation case used'}
        dump(p/'frozen.json',{'x':frozen['x']})
        layer={'name':'torch.nn.Sigmoid','kind':'class','parameters':[{'name':'input','type':'Tensor','kind':'FORWARD'}]}
        layer_code=render_target(case,layer,{'input':'x'})
        layer_result=execute_target(layer_code,p/'layer_execution',python_executable=config['method_python'],seed=20261116,expected_api=None,timeout_seconds=30)
        if not layer_result['executable']: raise RuntimeError('Synthetic stateless class forward did not execute')
        component['stateless_class_forward_executable']=True
        dump(p/'frozen.json',{'x':{'__ndarray__':'scalar','declared_dtype':'int32'},'shape':[3,3]})
        np.savez(p/'broadcast.npz',scalar=np.array(2,dtype=np.int32))
        broadcast_case={'inputs_path':str(p/'broadcast.npz'),'frozen_case_path':str(p/'frozen.json')}
        broadcast={'name':'torch.broadcast_to','kind':'function','parameters':[{'name':'input','type':'Tensor'},{'name':'shape','type':'Shape'}]}
        broadcast_code=render_target(broadcast_case,broadcast,{'input':'x','shape':'shape'})
        broadcast_result=execute_target(broadcast_code,p/'broadcast_execution',python_executable=config['method_python'],seed=20261116,expected_api='torch.broadcast_to',timeout_seconds=30)
        if not broadcast_result['executable']: raise RuntimeError('Canonical positional builtin invocation failed')
        component['canonical_builtin_positionals_executable']=True
    dump(validation/'readiness.json',{'pilot_ready':True,'full_ready':False,'reason_full':'External compatible CRAFT full records and independent P audits must be complete',
        'implementation_lock':implementation_lock(),'artifact_lock':artifact_lock(),'unit_tests_passed':True,'craft_reuse':reuse,
        'sbert':{'repository':model_lock['repository'],'revision':model_lock['revision'],'dimensions':384,'real_inference':True},
        'runtime':versions,'synthetic_target_component':component,'pilot_authorized':False,'full_authorized':False,
        'CRAFT_executed':False,'benchmark_cases_executed':0,'generative_llm_requests':0})
    print('Preparation passed. No benchmark cases or CRAFT were executed. Pilot/full remain disabled.')

if __name__=='__main__': main()
