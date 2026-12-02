"""Read-only pilot integrity verification: never executes methods or targets."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import read_json,write_json,sha256,utc_now
from craft_reuse import validate_reuse,load_imported_cases
from run_experiment import code_lock


def verify(run_name):
    if Path(run_name).name!=run_name or run_name in {'.','..'}:raise ValueError('Invalid run name')
    run=ROOT/'results'/run_name
    campaign=read_json(run/'campaign.json')
    if campaign.get('valid_for_comparison') is False:raise ValueError('Invalidated campaign')
    if campaign['code_lock']!=code_lock(ROOT):raise ValueError('Campaign implementation changed')
    cases=load_imported_cases(ROOT,'pilot')
    records=read_json(run/'records.json')
    ids=[c['case_id'] for c in cases]
    if len(records)!=len(ids) or {r['case_id'] for r in records}!=set(ids):raise ValueError('Incomplete/duplicate records')
    if campaign['case_ids']!=ids:raise ValueError('Denominator differs from frozen pilot')
    by_id={c['case_id']:c for c in cases}
    source_files=0; details=[]
    for record in records:
        cid=record['case_id'];case=by_id[cid];task=run/'tasks'/cid
        assert record['method']=='tensorscope' and record['original_migration']
        assert record['llm_requests']==0 and not record['fuzz_attempts']
        assert 'pytorch_api' not in case
        for path,hashed in [('source_code_path','source_sha256'),('source_inputs_path','source_inputs_sha256'),
                            ('inputs_path','inputs_sha256'),('frozen_case_path','frozen_case_sha256')]:
            assert sha256(case[path])==case[hashed],(cid,path)
            source_files+=1
        row={'case_id':cid,'source_api':case['tf_api'],'executable':record['executable']}
        if record['executable']:
            execution=record['execution']
            assert execution['runtime_ok'] and execution['returncode']==0 and not execution['timed_out']
            assert execution['timeout_seconds']==60 and execution['torch_operation_count']>0
            assert execution['static_checks']['ok'] and not execution['static_checks']['tensorflow_calls']
            actual=hashlib.sha256(Path(execution['target_code_path']).read_text(encoding='utf-8').encode()).hexdigest()
            assert actual==execution['code_sha256']
            assert sha256(task/'counterpart.onnx')==record['onnx_sha256']
            assert record['source_code_sha256']==case['source_sha256']
            assert record['source_input_sha256']==case['source_inputs_sha256']
            constraints=read_json(record['joint_constraints_path'])
            assert constraints['seed_verdict']['satisfiable']
            assert not record['numeric_diagnostic']['used_for_S_or_P']
            row.update(target_operations=execution['torch_operation_count'],numeric_agreement=record['numeric_diagnostic']['agrees'])
        else:
            trace=(task/'failure_traceback.txt').read_text(encoding='utf-8').replace('\\','/')
            error=record.get('error','')
            if '/onnx2torch/node_converters/conv.py' in trace and 'KeyError' in error:
                row['failure_class']='upstream_converter_requires_initializer_convolution_weights'
            elif 'Bitcast' in error and 'No Op registered' in error:
                row['failure_class']='tf2onnx_unsupported_Bitcast_invalid_ONNX_node'
            else:raise ValueError(f'Unreviewed engineering/method failure: {cid}')
        details.append(row)
    reuse=validate_reuse(ROOT)
    result={'passed':True,'created_at':utc_now(),'run_name':run_name,'N':len(ids),
            'S':sum(r['executable'] for r in records),'source_files_verified':source_files,
            'craft_reuse':reuse,'craft_reexecuted':False,'target_reexecuted_by_verifier':False,
            'model_requests_by_verifier':0,'case_details':details,
            'independent_engineering_review':'pilot_engineering_review agent; no core-intent labels',
            'scope':'Engineering integrity only; P requires separate evidence review'}
    write_json(run/'engineering_verification.json',result)
    campaign['engineering_review']={'passed':True,'reviewer':'independent engineering review plus read-only verifier',
        'evidence_paths':[str(run/'engineering_verification.json')],'target_reexecution':False}
    write_json(run/'campaign.json',campaign)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-name',required=True)
    args=p.parse_args();r=verify(args.run_name)
    print(json.dumps({k:r[k] for k in ['passed','N','S','source_files_verified','craft_reexecuted']},ensure_ascii=False))
