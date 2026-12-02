"""Prepare/export checks for fixed_adapter, with no target execution or sampling."""
import ast
import hashlib
from collections import Counter

import numpy as np

if __package__:
    from .frozen_binding import (BindingError, BindingRule, _array_paths, _actual_array,
                                bind_target_operands, verify_prepared_operands)
else:
    from frozen_binding import (BindingError, BindingRule, _array_paths, _actual_array,
                                bind_target_operands, verify_prepared_operands)


def source_parameter_plan(source_case, prefix=('kwargs','params')):
    """A semantic dispatcher receives exactly the source's named parameters."""
    return {tuple(prefix)+path:BindingRule(path,reason='source-semantic dispatcher input')
            for path,_ in _array_paths(source_case)}


def audit_semantic_prepare(source_case,args,kwargs):
    return verify_prepared_operands(source_case,{'args':list(args),'kwargs':kwargs},
                                   bindings=source_parameter_plan(source_case))


def audit_native_prepare(source_case,args,kwargs,tf_api,target_api,*,bindings=None):
    """Check actual native prepared tensors by reviewed argument-role bindings.

    This intentionally rejects an unknown native normalization instead of
    reverse-matching hashes/shapes. Supply explicit reviewed bindings for a
    normalization not covered by the known target signature.
    """
    result=bind_target_operands(source_case,{'args':list(args),'kwargs':kwargs},
                               tf_api,target_api,bindings=bindings)
    return result.receipt


def _array_reference(expr):
    if (isinstance(expr,ast.Call) and isinstance(expr.func,ast.Attribute)
            and expr.func.attr=='copy' and not expr.args and not expr.keywords):
        expr=expr.func.value
    if (isinstance(expr,ast.Subscript) and isinstance(expr.value,ast.Name)
            and expr.value.id=='_arrays' and isinstance(expr.slice,ast.Constant)
            and isinstance(expr.slice.value,str)):
        return expr.slice.value
    return None


def audit_serialized_parameters(params,arrays,expression):
    """Verify trusted native.python_expression's NPZ storage and reconstruction.

    The caller must first verify prepared params against the frozen source.
    Every prepared tensor is serialized in depth-first dict/list order as
    input_N; BF16's actual prepared values use float32 storage and an explicit
    BF16 torch.as_tensor cast. AST verification guards that reconstruction too.
    """
    expected={};checks=[]
    for i,(path,value) in enumerate(_array_paths(params)):
        data,dtype=_actual_array(value)
        key=f'input_{i}'
        expected[key]=(data,dtype,path)
    if set(arrays)!=set(expected):
        raise BindingError('export_storage_keys_changed',f'Expected {sorted(expected)}, got {sorted(arrays)}')
    tree=ast.parse(expression,mode='eval');calls={};references=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name) and node.value.id=='_arrays':
            if not isinstance(node.slice,ast.Constant) or not isinstance(node.slice.value,str):
                raise BindingError('dynamic_export_array_key','Export array keys must be literal')
            references.append(node.slice.value)
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch'
                and node.func.attr=='as_tensor'):
            key=_array_reference(node.args[0]) if node.args else None
            dtype_node=next((v.value for v in node.keywords if v.arg=='dtype'),None)
            if (key is None or not isinstance(dtype_node,ast.Attribute)
                    or not isinstance(dtype_node.value,ast.Name) or dtype_node.value.id!='torch'):
                raise BindingError('invalid_export_tensor_reconstruction','Missing literal array/canonical dtype')
            if key in calls:raise BindingError('duplicated_export_tensor','NPZ operand is reconstructed multiple times')
            calls[key]=dtype_node.attr
    if Counter(references)!=Counter({key:1 for key in expected}) or set(calls)!=set(expected):
        raise BindingError('export_operand_reference_changed','Every prepared tensor must be reconstructed exactly once')
    for key,(expected_data,dtype,path) in expected.items():
        actual=np.asarray(arrays[key]);expected_data=np.asarray(expected_data)
        if (actual.shape!=expected_data.shape or actual.dtype!=expected_data.dtype
                or actual.tobytes()!=np.ascontiguousarray(expected_data).tobytes()):
            raise BindingError('exported_operand_changed','NPZ differs from actual verified prepared tensor',path=path)
        if calls[key]!=dtype:
            raise BindingError('export_reconstruction_dtype_changed',f'{calls[key]} != {dtype}',path=path)
        checks.append({'parameter_path':list(path),'npz_key':key,'storage_dtype':str(actual.dtype),
                       'declared_torch_dtype':dtype,'shape':list(actual.shape),
                       'sha256':hashlib.sha256(actual.tobytes()).hexdigest()})
    return {'passed':True,'array_count':len(checks),'checks':checks,'semantic_labels_produced':False}


def audit_semantic_export(source_case,params,arrays,expression):
    prepare=verify_prepared_operands(source_case,{'params':params},
                                     bindings=source_parameter_plan(source_case,prefix=('params',)))
    storage=audit_serialized_parameters(params,arrays,expression)
    return {'passed':True,'prepared_lineage':prepare,'serialized_lineage':storage,
            'model_api_calls':0,'target_programs_executed':False}
