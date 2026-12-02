"""Check fixed source/bytes/API invariants without pre-rejecting target parameter solutions."""
import copy
import numpy as np
from fixed_common import BASE,SUITE,read,write
from formal_craft_v2 import bind_case,SourceContractError


def main():
    suite=read(SUITE/'manifest.json');task=next(t for t in suite['tasks'] if t['case_id']=='task_029')
    with np.load(SUITE/task['arrays_file']) as archive:array=archive['input']
    source={'api':task['tensorflow_api'],**task['source_inputs']};target={**source,'api':task['pytorch_api']}
    checks={}
    checks['canonical_bytes_fixed']=np.array_equal(bind_case(target,task,array,'pt')['input'],array)
    native=copy.deepcopy(target);native['input']['shape']=[array.shape[0],array.shape[-1],*array.shape[1:-1]]
    checks['native_descriptor_binds_same_bytes']=np.array_equal(bind_case(native,task,array,'pt')['input'],array)
    proposal={**target,'padding':0,'ceil_mode':True}
    checks['ceil_mode_not_pre_rejected']=np.array_equal(bind_case(proposal,task,array,'pt')['input'],array)
    proposal={**target,'padding':1,'ceil_mode':False}
    checks['target_parameter_correctness_left_to_oracle']=np.array_equal(bind_case(proposal,task,array,'pt')['input'],array)
    changed=copy.deepcopy(source);changed['padding']='VALID'
    for name,proposal,framework in [('source_changed',changed,'tf'),('target_api_changed',{**target,'api':'torch.amax'},'pt'),
       ('inplace',{**target,'inplace':True},'pt'),('tensor_replaced',{**target,'input':{'shape':[8,8],'dtype':'float32'}},'pt'),
       ('dtype_changed',{**target,'input':{'shape':list(array.shape),'dtype':'float64'}},'pt')]:
        try:bind_case(proposal,task,array,framework);checks[name+'_rejected']=False
        except SourceContractError:checks[name+'_rejected']=True
    write(BASE/'results/formal_v2_preparation_20261107/contract_acceptance.json',{'passed':all(checks.values()),'checks':checks,'new_llm_requests':0})
    assert all(checks.values()),checks
    print({'v2_contract_checks_passed':len(checks)})


if __name__=='__main__':main()
