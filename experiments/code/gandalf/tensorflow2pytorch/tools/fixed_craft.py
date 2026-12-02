"""Reuse frozen CRAFT helpers verbatim; external fixed-source constraints are explicit."""
from __future__ import annotations
import ast
import copy
import json
import re
import numpy as np
from fixed_common import CRAFT_SOURCE, sha


def comparator():
    # CRAFT extraction only. Gandalf is imported through its normal package, never AST-extracted.
    import torch
    import tensorflow as tf
    parsed = ast.parse(CRAFT_SOURCE.read_text(encoding='utf-8-sig'))
    cls = next(c for c in parsed.body if isinstance(c, ast.ClassDef) and
               any(isinstance(n, ast.FunctionDef) and n.name == 'prepare_arguments' for n in c.body))
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    wanted = {'generate_numpy_data', 'prepare_arguments', 'get_operator_function', '_build_llm_prompt'}
    while True:
        dependencies = {n.func.attr for name in wanted for n in ast.walk(methods[name])
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
                        isinstance(n.func.value, ast.Name) and n.func.value.id == 'self' and n.func.attr in methods}
        if dependencies <= wanted:
            break
        wanted |= dependencies
    body = [n for n in cls.body if isinstance(n, (ast.Assign, ast.AnnAssign))] + [methods[n] for n in sorted(wanted)]
    extracted = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
                                ast.ClassDef(name='FrozenCRAFT', bases=[], keywords=[], body=body, decorator_list=[])], type_ignores=[])
    namespace = {'np': np, 'torch': torch, 'tf': tf, 'copy': copy, 'json': json, 're': re}
    exec(compile(ast.fix_missing_locations(extracted), str(CRAFT_SOURCE), 'exec'), namespace)
    obj = namespace['FrozenCRAFT']()
    obj.execution_device = 'cpu'; obj.torch_device = torch.device('cpu')
    obj.tensorflow_device = '/CPU:0'; obj.use_gpu = False
    obj.extraction_provenance = {'source_sha256': sha(CRAFT_SOURCE), 'methods': sorted(wanted),
                                 'method_asts_unchanged': True, 'original_constructor_not_called': True}
    return obj


class SourceContractError(ValueError):
    pass


def prompt_comparator():
    """Parent-side prompt builder only, so controller never loads framework runtimes."""
    parsed=ast.parse(CRAFT_SOURCE.read_text(encoding='utf-8-sig'))
    method=next(n for n in ast.walk(parsed) if isinstance(n,ast.FunctionDef) and n.name=='_build_llm_prompt')
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),
                         ast.ClassDef(name='PromptOnly',bases=[],keywords=[],body=[method],decorator_list=[])],type_ignores=[])
    namespace={'np':np,'json':json}
    exec(compile(ast.fix_missing_locations(tree),str(CRAFT_SOURCE),'exec'),namespace)
    return namespace['PromptOnly']()


def bind_case(proposal, task, array, framework):
    """Descriptors reference frozen bytes; never synthesize another tensor during repair."""
    case = copy.deepcopy(proposal)
    expected_api = task['tensorflow_api'] if framework == 'tf' else task['pytorch_api']
    if case.get('api', expected_api) != expected_api:
        raise SourceContractError('Mapped API is frozen: ' + expected_api)
    case['api'] = expected_api
    inputs = task['source_inputs']
    source_key = task['input_key']
    original = inputs[source_key]
    found = []
    def bind(value, key=''):
        if isinstance(value, dict) and 'shape' in value:
            if set(value) - {'shape', 'dtype', 'range'}:
                raise SourceContractError('Explicit replacement tensor data is prohibited')
            dtype = str(value.get('dtype', 'float32')).replace('torch.', '').replace('tf.', '')
            if list(value['shape']) != list(array.shape) or dtype != str(array.dtype):
                raise SourceContractError('Input shape/dtype must equal the frozen source descriptor')
            if value.get('range') != original.get('range'):
                raise SourceContractError('Input range is frozen')
            found.append(key)
            return array.copy()
        if isinstance(value, dict):
            return {k: bind(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [bind(v, key) for v in value]
        return value
    case = bind(case)
    if len(found) != 1:
        raise SourceContractError('Exactly one frozen tensor descriptor is required')
    if framework == 'tf':
        baseline = {'api': expected_api, **inputs}
        if proposal != baseline:
            raise SourceContractError('TensorFlow source parameters and descriptors are frozen exactly')
    else:
        # Reject changes to semantic scalar controls when supplied. Missing/unknown kwargs remain
        # actual construction/execution failures; they are never used to filter suite membership.
        flat = case.get('kwargs', case)
        if 'args' in case and (not isinstance(case['args'], list) or len(case['args']) != 1):
            raise SourceContractError('Explicit args may contain the single frozen input only; use named scalar controls')
        if flat.get('inplace', False):
            raise SourceContractError('First wave is stateless; inplace mutation is prohibited')
        for source, aliases, default in [('axis', ['axis', 'dim'], None), ('alpha', ['alpha', 'negative_slope'], .2),
                                        ('keepdims', ['keepdims', 'keepdim'], False)]:
            if source not in inputs and source != 'keepdims' and not (source == 'alpha' and task['abstract_op'] == 'ELU'):
                continue
            expected = inputs.get(source, 1.0 if source == 'alpha' and task['abstract_op'] == 'ELU' else default)
            if source in inputs and source != 'keepdims' and not any(alias in flat for alias in aliases):
                raise SourceContractError('Frozen scalar control must remain explicit: ' + source)
            for alias in aliases:
                if alias in flat and flat[alias] != expected:
                    # Positive and negative axes can name the same dimension.
                    if source == 'axis' and isinstance(expected, int) and isinstance(flat[alias], int) and flat[alias] % array.ndim == expected % array.ndim:
                        continue
                    raise SourceContractError('Frozen semantic parameter changed: ' + source)
        if task['group'] == 'pooling':
            fmt = str(inputs.get('data_format', 'NDHWC' if array.ndim == 5 else 'NHWC'))
            # Original helper performs transport; keep it in canonical descriptors to avoid double transpose.
            if case.get('data_format', fmt) != fmt:
                raise SourceContractError('Use canonical source layout descriptor; original CRAFT helper transports it')
            case['data_format'] = fmt
            for source, aliases in [('ksize', ['ksize', 'kernel_size']), ('strides', ['strides', 'stride'])]:
                expected = inputs[source][1:-1] if isinstance(inputs[source], list) else [inputs[source]] * (array.ndim - 2)
                for alias in aliases:
                    if alias not in flat:
                        continue
                    actual = flat[alias]
                    if isinstance(actual, int): actual = [actual] * len(expected)
                    elif len(actual) == array.ndim: actual = actual[1:-1]
                    if list(actual) != list(expected):
                        raise SourceContractError('Frozen spatial parameter changed: ' + source)
            padding = flat.get('padding', inputs['padding'])
            if isinstance(padding, str):
                if padding.upper() != inputs['padding'].upper():
                    raise SourceContractError('Frozen padding changed')
            else:
                # Numeric padding is equivalent only for a symmetric SAME contract or VALID=0.
                dims = array.shape[1:-1]
                kernel = task['gandalf_params']['pool_size']; stride = task['gandalf_params']['stride']
                pads = [max((int(np.ceil(n/s))-1)*s+k-n, 0) for n,k,s in zip(dims,kernel,stride)]
                expected = [0]*len(dims) if inputs['padding'].upper() == 'VALID' else [p//2 for p in pads]
                actual = [padding]*len(dims) if isinstance(padding, int) else list(padding)
                if (inputs['padding'].upper() == 'SAME' and any(p % 2 for p in pads)) or actual != expected:
                    raise SourceContractError('Numeric padding cannot express the frozen asymmetric SAME contract')
        if task['abstract_op'] == 'Tile':
            mult = flat.get('multiples', flat.get('dims'))
            if mult is not None and list(mult) != inputs['multiples']:
                raise SourceContractError('Frozen tile multiples changed')
    return case


def prompt(obj, result, task, tf_case, pt_case, docs):
    info = {'tf_api': task['tensorflow_api'], 'pytorch_api': task['pytorch_api'],
            'status': 'consistent' if result.get('reference_match') else ('inconsistent' if result.get('pair_exec') else 'execution_error'),
            'tf_success': result.get('tf_exec', False), 'pytorch_success': result.get('pt_exec', False),
            'results_match': result.get('reference_match', False),
            'tf_error': result.get('errors', {}).get('tf', ''), 'pytorch_error': result.get('errors', {}).get('pt', ''),
            'comparison_error': json.dumps(result.get('oracle', result.get('errors', {})), ensure_ascii=False)}
    original = obj._build_llm_prompt(info, tf_case, pt_case, docs.get(task['tensorflow_api'], ''), docs.get(task['pytorch_api'], ''))
    return original + '\nFIXED-SOURCE EXPERIMENT OVERRIDE (takes precedence): This is repair-only, not fuzzing. ' \
        'Return repair or skip. Keep tensorflow_test_case EXACTLY as printed. Preserve source API, every scalar, ' \
        'shape, dtype, range, axis, padding and concrete input values. Descriptor tensors bind to frozen bytes. ' \
        'Target API is also frozen. Only align target argument names/representation. Do not add Python code or ' \
        'postprocessing. Keep source layout/shape descriptors on the target: CRAFT automatically transports ' \
        'NHWC/NDHWC to NCHW/NCDHW. Do not lower precision or loosen tolerances. If one call cannot express the ' \
        'source semantics, return skip. Cases stop after reference success.\n'
