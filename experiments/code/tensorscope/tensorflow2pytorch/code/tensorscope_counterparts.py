"""Converter-backed counterpart extraction for the registered TF -> ONNX -> PT route.

Inputs are the neutral, already-frozen source fixture. No CRAFT target mapping,
PyTorch argument adaptor, output shim, or repair prompt is imported. The installed
converter implementations are authoritative for this restricted reproduction.
Ordered ONNX nodes and the converted FX graph preserve one-to-many counterparts.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import re
from pathlib import Path

from tensorscope_constraints import ConstraintSet, ParameterDomain, DTYPES, extract_python_assertions


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lift_source(source_path):
    """Lift only the result expression, replacing frozen tensor constructors by inputs."""
    source_path = Path(source_path)
    tree = ast.parse(source_path.read_text(encoding='utf-8-sig'))
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            if all((item.name, item.asname) in {('tensorflow', 'tf'), ('numpy', 'np')} for item in statement.names): continue
        elif isinstance(statement, ast.ImportFrom):
            if statement.module == 'pathlib' and all(item.name == 'Path' for item in statement.names): continue
        elif isinstance(statement, ast.Assign):
            if len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id in {'_arrays', 'result'}: continue
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if isinstance(call.func, ast.Name) and call.func.id == 'print' and call.args and isinstance(call.args[0], ast.Constant) and call.args[0].value == 'CORE_EXECUTED': continue
        raise ValueError('Fixture has unsupported ignored statement: ' + ast.dump(statement)[:200])
    results = [node.value for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'result' for t in node.targets)]
    if len(results) != 1: raise ValueError('Expected exactly one frozen result assignment')
    expression, bindings = copy.deepcopy(results[0]), []
    class Lift(ast.NodeTransformer):
        def visit_Call(self, node):
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'tf' and node.func.attr in ('convert_to_tensor', 'constant')):
                if not node.args: raise ValueError('Tensor constructor without frozen value')
                value = node.args[0]
                if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == '_arrays':
                    if not isinstance(value.slice, ast.Constant) or not isinstance(value.slice.value, str):
                        raise ValueError('Nonliteral frozen array key')
                    dtype_node = next((k.value for k in node.keywords if k.arg == 'dtype'), None)
                    if dtype_node is not None and not (isinstance(dtype_node, ast.Attribute)
                                                      and isinstance(dtype_node.value, ast.Name) and dtype_node.value.id == 'tf'):
                        raise ValueError('Unsupported dtype expression')
                    dtype = dtype_node.attr if dtype_node else None
                    found = next((b for b in bindings if b['key'] == value.slice.value and b['dtype'] == dtype), None)
                    if found is None:
                        found = {'key': value.slice.value, 'dtype': dtype, 'name': f'p{len(bindings)}'}
                        bindings.append(found)
                    return ast.copy_location(ast.Name(id=found['name'], ctx=ast.Load()), node)
            return self.generic_visit(node)
    expression = Lift().visit(expression)
    ast.fix_missing_locations(expression)
    for node in ast.walk(expression):
        if isinstance(node, ast.Name) and node.id not in {'tf', 'float', 'int', 'complex', 'True', 'False', 'None'} | {b['name'] for b in bindings}:
            raise ValueError('Unsupported free name in frozen fixture: ' + node.id)
        if isinstance(node, ast.Attribute) and node.attr.startswith('__'):
            raise ValueError('Dunder expression rejected')
    args = ', '.join(b['name'] for b in bindings)
    code = f'def frozen_operator({args}):\n    return {ast.unparse(expression)}\n'
    return {'function_source': code, 'bindings': bindings, 'source_sha256': sha256(source_path),
            'source_code_path': str(source_path), 'source_inputs_path': str(source_path.with_suffix('.npz'))}


def build_tensorflow_function(lifted, npz_path=None):
    import tensorflow as tf
    import numpy as np
    namespace = {'tf': tf}
    exec(compile(lifted['function_source'], '<frozen_operator>', 'exec'), namespace)
    arrays = np.load(npz_path or lifted['source_inputs_path'], allow_pickle=False)
    specs, tensors, observations = [], [], {}
    try:
        for binding in lifted['bindings']:
            value = np.asarray(arrays[binding['key']])
            dtype = tf.as_dtype(binding['dtype'] or value.dtype)
            tensor = tf.convert_to_tensor(value, dtype=dtype)
            observed = tensor.numpy()
            if dtype.name == 'bfloat16': observed = observed.astype('float32')
            specs.append(tf.TensorSpec(tuple(value.shape), dtype, name=binding['name']))
            tensors.append(tensor)
            obs = {'kind': 'tensor', 'dtype': dtype.name, 'shape': list(value.shape)}
            obs['element_count'] = int(observed.size)
            if observed.dtype.kind in 'biuf':
                obs['nonfinite_count'] = int(np.count_nonzero(~np.isfinite(observed)))
                if observed.size and not obs['nonfinite_count']:
                    cast = int if observed.dtype.kind in 'biu' else float
                    obs.update(minimum=cast(observed.min()), maximum=cast(observed.max()))
                    if observed.size == 1: obs['value'] = cast(observed.reshape(-1)[0])
            observations[binding['name']] = obs
    finally:
        arrays.close()
    function = tf.function(namespace['frozen_operator'], input_signature=specs, autograph=False)
    concrete = function.get_concrete_function()
    return function, specs, tensors, observations, concrete


def _dtype_name(onnx_dtype):
    import onnx
    mapping = {getattr(onnx.TensorProto, n): d for n, d in [('BOOL', 'bool'), ('UINT8', 'uint8'),
        ('INT8', 'int8'), ('UINT16', 'uint16'), ('INT16', 'int16'), ('INT32', 'int32'), ('INT64', 'int64'),
        ('FLOAT16', 'float16'), ('BFLOAT16', 'bfloat16'), ('FLOAT', 'float32'), ('DOUBLE', 'float64'),
        ('COMPLEX64', 'complex64'), ('COMPLEX128', 'complex128'), ('STRING', 'string'), ('UINT32', 'uint32'), ('UINT64', 'uint64')]}
    return mapping.get(onnx_dtype)


def _schema_dtypes(type_str):
    names = {'float': 'float32', 'double': 'float64', 'bool': 'bool'}
    match = re.fullmatch(r'tensor\((\w+)\)', type_str)
    if not match: return None
    result = names.get(match[1], match[1])
    return result if result in DTYPES else None


def tf_input_ports(operation, definition):
    """Expand OpDef ArgDefs to actual tensor ports before assigning constraints.

    TF variadic ``values: N*T`` consumes N flat Operation.inputs entries, while
    a type-list argument consumes one entry per type. Treating an ArgDef index
    as a tensor-port index can otherwise assign ConcatV2's axis dtype to its
    second values tensor. A type-list has independent per-position types and
    does not imply the homogeneous equality relation of a shared type_attr.
    """
    ports = []
    for argument in definition.input_arg:
        type_list_attr = getattr(argument, 'type_list_attr', '')
        if type_list_attr:
            declared_types = list(operation.get_attr(type_list_attr))
            for position, dtype in enumerate(declared_types):
                ports.append({'argument': argument, 'list_position': position,
                              'declared_type': dtype})
        else:
            number_attr = getattr(argument, 'number_attr', '')
            count = int(operation.get_attr(number_attr)) if number_attr else 1
            if count < 0:
                raise ValueError('Negative TensorFlow variadic input count')
            ports.extend({'argument': argument, 'list_position': position if number_attr else None,
                          'declared_type': None} for position in range(count))
    if len(ports) != len(operation.inputs):
        raise ValueError(f'TensorFlow OpDef/input port count mismatch for {operation.type}: '
                         f'{len(ports)} declared, {len(operation.inputs)} actual')
    return ports


def collect_joint_constraints(concrete, onnx_model, observations):
    """Connect live TF OpDefs/ONNX schemas and supported PT predicates to seed inputs."""
    import tensorflow as tf
    import onnx
    from tensorflow.python.framework import op_def_registry
    source, target = [], []
    a_predicates, b_predicates, implementation_sources = [], [], []
    placeholders = {op.name: op for op in concrete.graph.get_operations() if op.type == 'Placeholder'}
    opsets = {op.domain: op.version for op in onnx_model.opset_import}
    for name, obs in observations.items():
        op = placeholders.get(name)
        if op is None: raise ValueError('Frozen input absent from TensorFlow graph: ' + name)
        allowed = set(DTYPES)
        for consumer in op.outputs[0].consumers():
            definition = op_def_registry.get(consumer.type)
            if definition is None: continue
            ports = tf_input_ports(consumer, definition)
            for input_index, tensor in enumerate(consumer.inputs):
                if tensor is not op.outputs[0]: continue
                port = ports[input_index]
                inp = port['argument']
                if inp.type:
                    allowed &= {tf.as_dtype(inp.type).name}
                elif inp.type_attr:
                    attr = next((a for a in definition.attr if a.name == inp.type_attr), None)
                    if attr and attr.allowed_values.list.type:
                        allowed &= {tf.as_dtype(n).name for n in attr.allowed_values.list.type}
                elif port['declared_type'] is not None:
                    allowed &= {tf.as_dtype(port['declared_type']).name}
        source.append(ParameterDomain(name, dtypes=tuple(sorted(allowed)), rank=(len(obs['shape']), len(obs['shape'])), shape=tuple(obs['shape']),
                                      provenance='TensorFlow input signature + registered consumer OpDefs'))
        input_info = next((v for v in onnx_model.graph.input if v.name == name or v.name.split(':')[0] == name), None)
        if input_info is None:
            # Constant folding may remove a source input; provenance remains
            # visible and intent review must decide whether it mattered.
            target.append(ParameterDomain(name, dtypes=(obs['dtype'],), rank=(len(obs['shape']), len(obs['shape'])), shape=tuple(obs['shape']),
                                          provenance='source input removed by converter; requires intent review'))
            continue
        target_allowed = set(DTYPES)
        for node in onnx_model.graph.node:
            for index, inp in enumerate(node.input):
                if inp != input_info.name: continue
                schema = onnx.defs.get_schema(node.op_type, opsets.get(node.domain, 1), node.domain)
                if index >= len(schema.inputs): continue
                type_name = schema.inputs[index].type_str
                constraint = next((v for v in schema.type_constraints if v.type_param_str == type_name), None)
                values = constraint.allowed_type_strs if constraint else [type_name]
                parsed = {_schema_dtypes(v) for v in values} - {None}
                if parsed: target_allowed &= parsed
        shape = tuple(d.dim_value if d.HasField('dim_value') else None for d in input_info.type.tensor_type.shape.dim)
        target.append(ParameterDomain(name, dtypes=tuple(sorted(target_allowed)), rank=(len(shape), len(shape)), shape=shape,
                                      provenance='ONNX registered schemas of input-consuming nodes + inferred graph shape'))
    # Registered TF type variables imply true multivariate dtype equalities.
    for op in concrete.graph.get_operations():
        definition = op_def_registry.get(op.type)
        if not definition: continue
        ports = tf_input_ports(op, definition)
        groups = {}
        for i, tensor in enumerate(op.inputs):
            if tensor.op.name in observations:
                attr = ports[i]['argument'].type_attr
                if attr: groups.setdefault(attr, []).append(tensor.op.name)
        for attr, names in groups.items():
            for name in names[1:]:
                a_predicates.append({'expression': f'{names[0]}.dtype == {name}.dtype', 'provenance': f'TF OpDef {op.type}.{attr}'})
    # PyTorch's real meta_mm implementation contains the shape/rank validation
    # predicates. Apply only when this actual converted graph has a rank-2
    # MatMul directly consuming two original inputs, not arbitrary descendants.
    for node in onnx_model.graph.node:
        names = [n.split(':')[0] for n in node.input]
        if node.op_type == 'MatMul' and len(names) == 2 and all(n in observations and len(observations[n]['shape']) == 2 for n in names):
            import torch._meta_registrations as meta
            raw = inspect.getsource(meta.meta_mm)
            tree = ast.parse(raw)
            expressions = [n.args[0] for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                           and n.func.attr in ('_check', '_assert') and n.args]
            rename = {'a': names[0], 'b': names[1]}
            local_shapes = {}
            for statement in ast.walk(tree):
                if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], (ast.Tuple, ast.List))
                        and isinstance(statement.value, ast.Attribute) and statement.value.attr == 'shape'):
                    for index, local in enumerate(statement.targets[0].elts):
                        if isinstance(local, ast.Name):
                            local_shapes[local.id] = ast.Subscript(value=copy.deepcopy(statement.value),
                                                                  slice=ast.Constant(index), ctx=ast.Load())
            class Rename(ast.NodeTransformer):
                def visit_Name(self, node):
                    if node.id in local_shapes:
                        return self.visit(copy.deepcopy(local_shapes[node.id]))
                    return ast.copy_location(ast.Name(id=rename.get(node.id, node.id), ctx=node.ctx), node)
            snippet = '\n'.join('assert ' + ast.unparse(Rename().visit(copy.deepcopy(v))) for v in expressions)
            accepted, rejected = extract_python_assertions(snippet, names)
            for item in accepted: item['provenance'] = 'torch._meta_registrations.meta_mm: ' + item['provenance']
            b_predicates += accepted
            implementation_sources.append({'callable': 'torch._meta_registrations.meta_mm', 'source': raw,
                                           'accepted': accepted, 'unsupported': rejected})
            if rejected:
                return ConstraintSet(source, a_predicates), ConstraintSet(target, b_predicates, rejected), implementation_sources
    return ConstraintSet(source, a_predicates), ConstraintSet(target, b_predicates), implementation_sources


def counterpart_record(concrete, onnx_model, torch_model, lifted):
    """Record ordered composition and graph-input correspondence, not guessed names."""
    import onnx2torch.node_converters.registry as registry
    import tf2onnx.handler as tf_registry
    opsets = {op.domain: op.version for op in onnx_model.opset_import}
    nodes = []
    for node in onnx_model.graph.node:
        converter = registry.get_converter(node.op_type, opsets.get(node.domain, 1), node.domain)
        file = inspect.getsourcefile(converter)
        nodes.append({'name': node.name, 'op_type': node.op_type, 'domain': node.domain,
                      'opset': opsets.get(node.domain, 1), 'inputs': list(node.input), 'outputs': list(node.output),
                      'converter': converter.__module__ + '.' + converter.__name__,
                      'converter_source': file, 'converter_sha256': sha256(file) if file else None})
    tf_handlers = []
    mapping = tf_registry.tf_op.create_mapping(opsets.get('', 17), [])
    for op in concrete.graph.get_operations():
        handler = mapping.get(op.type)
        if not handler: continue
        function = handler[0] if isinstance(handler, tuple) else handler
        file = inspect.getsourcefile(function)
        tf_handlers.append({'source_op_type': op.type, 'handler': getattr(function, '__module__', '') + '.' + getattr(function, '__qualname__', str(type(function))),
                            'source_file': file, 'sha256': sha256(file) if file else None})
    return {'route': 'TensorFlow -> tf2onnx -> ONNX -> onnx2torch -> PyTorch',
            'source_graph_operations': [{'name': op.name, 'type': op.type, 'inputs': [v.name for v in op.inputs]} for op in concrete.graph.get_operations()],
            'parameter_correspondence': lifted['bindings'], 'ordered_counterpart': nodes,
            'onnx_input_order': [v.name for v in onnx_model.graph.input],
            'torch_fx_graph': str(torch_model.graph), 'lifted_function': lifted['function_source'],
            'tf2onnx_handlers': tf_handlers}
