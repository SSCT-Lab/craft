"""Deterministic fixed-source invocation alignment. No LLM, repair, or new seed."""
from __future__ import annotations
import json
from pathlib import Path
import re

class UnsupportedAdaptation(ValueError): pass

ALIASES = {'x':'input','values':'input','data':'input','inputs':'input','tensors':'input',
           'axis':'axis','axes':'axis','dim':'axis','dims':'axis',
           'keep_dims':'keepdim','keepdims':'keepdim','keepdim':'keepdim',
           'a':'operand1','tensor1':'operand1','b':'operand2','tensor2':'operand2'}
PRIVATE = {'name','_tf_api','api','description'}

def normalize(name):
    return ALIASES.get(name,name)

def plan_bindings(frozen, reference, alignment):
    """alignment is PyTorch canonical parameter -> TensorFlow parameter."""
    params = reference['parameters']
    source = {k:v for k,v in frozen.items() if k not in PRIVATE}
    bound, used = {}, set()
    for p in params:
        target = p['name']
        original = alignment.get(target)
        choices = [k for k in source if k==original] if original else []
        if not choices: choices = [k for k in source if k==target]
        if not choices: choices = [k for k in source if normalize(k)==normalize(target)]
        choices = [k for k in choices if k not in used]
        if len(choices)>1: raise UnsupportedAdaptation('ambiguous_parameter:' + target)
        if choices:
            key=choices[0]; bound[target]=source[key]; used.add(key)
        elif p.get('required',True):
            raise UnsupportedAdaptation('missing_required_parameter:' + target)
    remaining = set(source)-used
    # Explicit control values are never dropped just because the matcher filtered them.
    if remaining: raise UnsupportedAdaptation('unrepresented_source_parameters:' + ','.join(sorted(remaining)))
    return bound

def render_target(case, reference, alignment):
    target=reference['name']
    if not re.fullmatch(r'torch(?:\.[A-Za-z_]\w*)+',target):
        raise UnsupportedAdaptation('invalid_target_api')
    frozen=json.loads(Path(case['frozen_case_path']).read_text(encoding='utf-8'))
    bound=plan_bindings(frozen,reference,alignment)
    payload=json.dumps(bound,ensure_ascii=True,allow_nan=True)
    parameter_types={p['name']:p.get('type','unknown') for p in reference['parameters']}
    # Documented C-extension argument names need not be accepted as keywords
    # (e.g. broadcast_to documents shape while its keyword parser uses size).
    # Use the paper's canonical order for the contiguous bound positional prefix.
    # Do not shift later arguments across an omitted optional parameter.
    positional=[]
    prefix=True
    for p in reference['parameters']:
        if p.get('kind','POSITIONAL_OR_KEYWORD') in {'POSITIONAL_ONLY','POSITIONAL_OR_KEYWORD'}:
            if prefix and p['name'] in bound: positional.append(p['name'])
            else: prefix=False
        elif p.get('kind')=='KEYWORD_ONLY': prefix=False
    if reference.get('kind')=='class':
        forward=[p['name'] for p in reference['parameters'] if p.get('kind')=='FORWARD' and p['name'] in bound]
        if not forward: raise UnsupportedAdaptation('class_forward_input_not_aligned')
        invocation = 'forward_args = [kwargs.pop(k) for k in ' + repr(forward) + ']\n'
        invocation += 'module = ' + target + '(*args, **kwargs)\nresult = module(*forward_args)'
    else:
        invocation = 'result = ' + target + '(*args, **kwargs)'
    return f'''import json
import numpy as np
import torch
arrays = np.load({str(case['inputs_path'])!r}, allow_pickle=False)
parameter_types = {parameter_types!r}
def restore(v, name=""):
    if isinstance(v, dict) and "__ndarray__" in v:
        a = np.array(arrays[v["__ndarray__"]], copy=True)
        kind = parameter_types.get(name, "unknown").lower()
        if kind == "shape":
            if a.dtype.kind not in "iu" or a.ndim > 1: raise TypeError("Shape requires integral scalar/vector")
            return a.tolist()
        if kind in ("int", "bool", "float"):
            if a.size != 1: raise TypeError("Scalar argument has multiple values")
            if kind == "int" and a.dtype.kind not in "iu": raise TypeError("Integral parameter has nonintegral dtype")
            if kind == "bool" and a.dtype.kind != "b": raise TypeError("Boolean parameter has nonboolean dtype")
            return a.item()
        t = torch.from_numpy(a)
        dtype = v.get("declared_dtype", v.get("dtype", "")).split(".")[-1]
        if dtype and hasattr(torch, dtype): t = t.to(getattr(torch, dtype))
        return t
    if isinstance(v, list): return [restore(x, name) for x in v]
    if isinstance(v, dict): return {{k:restore(x,k) for k,x in v.items()}}
    if name in ("dtype", "output_dtype") and isinstance(v, str): return getattr(torch, v.split(".")[-1])
    return v
kwargs = {{k:restore(v,k) for k,v in json.loads({payload!r}).items()}}
positional_names = {positional!r}
args = [kwargs.pop(k) for k in positional_names]
{invocation}
'''
