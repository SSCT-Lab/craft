"""Diagnostic controls only: demonstrate old gate false negatives using native Torch calls."""
from __future__ import annotations
import numpy as np
from fixed_common import BASE,SUITE,read,write,compare_arrays,sha
from fixed_craft import comparator,bind_case,SourceContractError


def main():
    obj=comparator();suite=read(SUITE/'manifest.json');examples=[]
    destination=BASE/'results/formal_gate_audit_20261107';destination.mkdir(parents=True,exist_ok=True)
    for case_id in ['task_027','task_029','task_036','task_037']:
        task=next(t for t in suite['tasks'] if t['case_id']==case_id)
        with np.load(SUITE/task['arrays_file'],allow_pickle=False) as data:array=data['input'];reference=data['reference']
        proposed={'api':task['pytorch_api'],task['input_key']:task['source_inputs'][task['input_key']],
                  'kernel_size':task['gandalf_params']['pool_size'],'stride':task['gandalf_params']['stride'],
                  'padding':0,'ceil_mode':True,'data_format':task['source_inputs']['data_format']}
        if task['abstract_op'].startswith('Avg'):proposed['count_include_pad']=False
        rejected=False;reason=None
        try:bind_case(proposed,task,array,'pt')
        except SourceContractError as error:rejected=True;reason=str(error)
        concrete={**proposed,task['input_key']:array.copy()}
        args,kwargs=obj.prepare_arguments(concrete,'torch');function=obj.get_operator_function(task['pytorch_api'],'torch')
        raw=function(*args,**kwargs).detach().cpu().numpy()
        canonical=np.transpose(raw,[0]+list(range(2,raw.ndim))+[1]).copy()
        comparison=compare_arrays(reference,canonical)
        np.savez(destination/(case_id+'.npz'),input=array,reference=reference,target=canonical)
        examples.append({'case_id':case_id,'seed_id':task['seed_id'],'proposal':proposed,'old_gate_rejected':rejected,
                         'old_rejection':reason,'native_call_reference_check':comparison,'arrays_sha256':sha(destination/(case_id+'.npz'))})
    result={'kind':'measurement_bug_control_not_method_result','new_llm_requests':0,'gandalf_code_modified':False,
            'all_four_native_controls_match':all(r['native_call_reference_check']['match'] for r in examples),
            'old_gate_false_negatives':sum(r['old_gate_rejected'] and r['native_call_reference_check']['match'] for r in examples),
            'examples':examples,'conclusion':'Old target-padding gate ignored ceil_mode and falsely rejected valid native target representations. It must not support a main-method ranking.'}
    write(destination/'summary.json',result)
    print({k:v for k,v in result.items() if k!='examples'},flush=True)
    assert result['all_four_native_controls_match'] and result['old_gate_false_negatives']==4


if __name__=='__main__':main()
