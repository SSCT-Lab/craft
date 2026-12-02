"""Frozen-source IO contract only. Target parameter correctness is measured by the oracle."""
from __future__ import annotations
import copy
import numpy as np
from fixed_craft import comparator,prompt_comparator,SourceContractError


def bind_case(proposal,task,array,framework):
    expected_api=task['tensorflow_api'] if framework=='tf' else task['pytorch_api']
    if not isinstance(proposal,dict) or proposal.get('api',expected_api)!=expected_api:
        raise SourceContractError('Mapped API is frozen: '+expected_api)
    source={'api':task['tensorflow_api'],**task['source_inputs']}
    if framework=='tf' and proposal!=source:
        raise SourceContractError('TensorFlow source parameters and descriptors are frozen exactly')
    canonical=list(array.shape);allowed=[canonical]
    if framework!='tf' and task['group']=='pooling':
        allowed.append([canonical[0],canonical[-1],*canonical[1:-1]])
    original=task['source_inputs'][task['input_key']];found=[]
    def bind(value,key=''):
        if isinstance(value,dict) and 'shape' in value:
            if set(value)-{'shape','dtype','range'}:raise SourceContractError('Replacement concrete input data is prohibited')
            dtype=str(value.get('dtype','float32'))
            for prefix in ['torch.','tf.','np.','numpy.']:dtype=dtype.removeprefix(prefix)
            if dtype=='float':dtype='float32'
            if list(value['shape']) not in allowed or dtype!=str(array.dtype):
                raise SourceContractError('Input descriptor must use frozen canonical or declared native pooling layout, with unchanged dtype')
            if value.get('range')!=original.get('range'):raise SourceContractError('Input range is frozen')
            found.append(key);return array.copy()
        if isinstance(value,dict):return {k:bind(v,k) for k,v in value.items()}
        if isinstance(value,list):return [bind(v,key) for v in value]
        return value
    case=bind(copy.deepcopy(proposal));case['api']=expected_api
    if len(found)!=1:raise SourceContractError('Exactly one frozen tensor descriptor is required')
    if framework!='tf':
        flat=case.get('kwargs',case)
        if flat.get('inplace',False):raise SourceContractError('Frozen-source stateless task prohibits inplace input mutation')
        if task['group']=='pooling':
            # Concrete bytes enter unchanged original CRAFT preparation in source order.
            # A native-layout descriptor refers to the prepared tensor, not another input.
            case['data_format']=task['source_inputs']['data_format']
    return case


def prompt(obj,result,task,tf_case,pt_case,docs):
    import json
    info={'tf_api':task['tensorflow_api'],'pytorch_api':task['pytorch_api'],
          'status':'consistent' if result.get('reference_match') else ('inconsistent' if result.get('pair_exec') else 'execution_error'),
          'tf_success':result.get('tf_exec',False),'pytorch_success':result.get('pt_exec',False),'results_match':result.get('reference_match',False),
          'tf_error':result.get('errors',{}).get('tf',''),'pytorch_error':result.get('errors',{}).get('pt',''),
          'comparison_error':json.dumps(result.get('oracle',result.get('errors',{})),ensure_ascii=False)}
    text=obj._build_llm_prompt(info,tf_case,pt_case,docs.get(task['tensorflow_api'],''),docs.get(task['pytorch_api'],''))
    return text+'\nFIXED-SOURCE EXPERIMENT OVERRIDE (takes precedence): Repair-only, never fuzz/mutate the source. ' \
      'Return repair or skip. Keep tensorflow_test_case EXACTLY as printed: same API, tensor descriptor, axis, ' \
      'shape, dtype, range and every scalar. The target API mapping is also frozen; no arbitrary Python code ' \
      'or output postprocessing. Target argument names and values may differ when needed to implement the ' \
      'same source computation. Numerical correctness is evaluated against the unchanged source reference; ' \
      'do not change source inputs to make outputs agree. All tensor descriptors bind the same saved input ' \
      'values. For spatial pooling, either canonical source shape or corresponding channel-first target shape ' \
      'may describe the same input: the shared IO layer binds canonical bytes and the original CRAFT helper ' \
      'performs the source NHWC/NDHWC to native NCHW/NCDHW transport exactly once. Do not generate new arrays ' \
      'or use inplace mutation. Comparison keeps exact structure/shape/dtype and fixed symmetric float ' \
      'atol=rtol=1e-5. Stop after reference numerical success.\n'
