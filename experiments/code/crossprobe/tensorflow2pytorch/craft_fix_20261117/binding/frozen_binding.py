"""Freeze operand identity before native argument preparation.

This module never samples data. A proposed tensor descriptor is resolved from an
explicit source path or an API/parameter semantic role. Shape only validates an
already resolved binding; it is never used to find a source operand. Transform
plans must be supplied by reviewed adapter code, never inferred from LLM output.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Mapping

import numpy as np

Path = tuple[str, ...]


class BindingError(ValueError):
    def __init__(self, code: str, message: str, *, path: Path = ()):
        self.code = code
        self.path = path
        super().__init__(f'{code} at {path_text(path)}: {message}')


class FrozenArray(np.ndarray):
    def __array_finalize__(self, obj):
        self.declared_dtype = getattr(obj, 'declared_dtype', None)


@dataclass(frozen=True)
class BindingRule:
    source_path: str | tuple[str | int, ...]
    transforms: tuple[Mapping[str, Any], ...] = ()
    reason: str = 'reviewed source-operand binding'


@dataclass
class BindingResult:
    target_case: dict
    receipt: dict
    # Copies, not views into the caller's arrays. The source is never changed.
    source_case: dict = field(repr=False)


def path_tuple(path) -> Path:
    if isinstance(path, str):
        return tuple(path.split('.')) if path else ()
    return tuple(str(part) for part in path)


def path_text(path: Path) -> str:
    return '.'.join(map(str, path)) or '<root>'


def _dtype(value) -> str:
    value = str(value).replace('torch.', '').replace('tf.', '').replace('numpy.', '')
    aliases = {'float': 'float32', 'double': 'float64', 'long': 'int64',
               'int': 'int32', 'str': 'string', 'str_': 'string',
               'bool_': 'bool', 'half': 'float16'}
    return aliases.get(value, value)


def _effective_dtype(array: np.ndarray) -> str:
    declared = getattr(array, 'declared_dtype', None)
    if declared:
        return _dtype(declared)
    return 'string' if array.dtype.kind in 'SU' else str(array.dtype)


def _copy_array(value: np.ndarray, declared=None):
    result = np.array(value, copy=True, order='C', subok=False).view(FrozenArray)
    result.declared_dtype = declared or getattr(value, 'declared_dtype', None)
    return result


def _is_tensor(value):
    return isinstance(value, np.ndarray) or (
        type(value).__module__.startswith('torch') and hasattr(value, 'detach')
    )


def _is_descriptor(value):
    return isinstance(value, dict) and 'shape' in value


def _array_info(value: np.ndarray):
    return {'shape': list(value.shape), 'storage_dtype': str(value.dtype),
            'declared_dtype': _effective_dtype(value),
            'sha256': hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}


def _encode(value):
    if isinstance(value, np.ndarray):
        return {'array': _array_info(value)}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, complex):
        return {'complex': [value.real, value.imag]}
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise BindingError('unsupported_source_value', f'Unsupported value type {type(value).__name__}')


def source_fingerprint(source_case):
    encoded = json.dumps(_encode(source_case), sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def canonical_source_case(source_case, arrays=None):
    """Copy a materialized source, or restore a frozen-case JSON with NPZ arrays.

    A source containing unresolved tensor descriptors is rejected. Constructor
    parameters such as a top-level ones(shape=...) remain ordinary parameters.
    Declared bfloat16 is kept as metadata on float32 storage, matching the frozen
    CRAFT fixture format. There is no resampling or dtype fallback.
    """
    def visit(value, path):
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise BindingError('unsupported_object_array','Object arrays cannot provide stable frozen bytes',path=path)
            result=_copy_array(value)
            declared=_effective_dtype(result)
            if declared=='bfloat16' and result.dtype!=np.dtype('float32'):
                raise BindingError('invalid_bfloat_storage','Frozen bfloat16 requires float32 storage',path=path)
            return result
        if isinstance(value, dict):
            if '__ndarray__' in value:
                key = value['__ndarray__']
                if arrays is None or key not in arrays:
                    raise BindingError('missing_frozen_array', f'Missing NPZ entry {key!r}', path=path)
                result = _copy_array(arrays[key], value.get('declared_dtype'))
                if list(result.shape) != list(value['shape']) or str(result.dtype) != value['dtype']:
                    raise BindingError('frozen_descriptor_mismatch', 'NPZ shape/dtype differs from frozen JSON', path=path)
                return visit(result,path)
            if path and _is_descriptor(value):
                raise BindingError('unmaterialized_source', 'Source tensor has a descriptor but no frozen data', path=path)
            return {key: visit(item, path + (str(key),)) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item, path + (str(i),)) for i, item in enumerate(value)]
        if isinstance(value, tuple):
            return tuple(visit(item, path + (str(i),)) for i, item in enumerate(value))
        return copy.deepcopy(value)
    result = visit(source_case, ())
    source_fingerprint(result)  # Reject unsupported data rather than repr-coercing it.
    return result


def _get(tree, path):
    value = tree
    for part in path:
        value = value[int(part)] if isinstance(value, (list, tuple)) else value[part]
    return value


def _array_paths(value, path=()):
    if _is_tensor(value):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _array_paths(item, path + (str(key),))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _array_paths(item, path + (str(i),))


def _proposal_paths(value, path=()):
    if _is_tensor(value) or (path and _is_descriptor(value)):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _proposal_paths(item, path + (str(key),))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _proposal_paths(item, path + (str(i),))


def _set(tree, path, value):
    if not path:
        raise BindingError('root_operand', 'A target case must be a mapping')
    node = tree
    for part in path[:-1]:
        node = node[int(part)] if isinstance(node, (list, tuple)) else node[part]
    last = int(path[-1]) if isinstance(node, list) else path[-1]
    if isinstance(node, tuple):
        # Proposals serialized by the LLM are JSON lists; reject an unhandled
        # mutation instead of quietly changing tuple containers.
        raise BindingError('immutable_target_container', 'Use a list or explicit target wrapper', path=path)
    node[last] = value


_ROLE_ALIASES = {
    'input': {'input', 'x', 'tensor', 'a', 'A', 'matrix', 'value', 'features', 'data', 'params'},
    'other': {'other', 'y', 'b', 'B', 'rhs', 'mat2'},
    'weight': {'weight', 'weights', 'filters', 'filter'},
    'bias': {'bias', 'biases'},
    'index': {'index', 'indices', 'ids'},
    'updates': {'updates', 'src'},
    'condition': {'condition', 'cond'},
    'labels': {'labels', 'target'},
    'logits': {'logits'},
    'predictions': {'predictions'},
    'axis': {'axis', 'dim'},
    'shape': {'shape', 'size'},
    'minimum': {'clip_value_min', 'min'},
    'maximum': {'clip_value_max', 'max'},
    'sequence': {'values', 'tensors', 'inputs'},
    'k': {'k'},
}
_ALIAS_TO_ROLE = {alias: role for role, aliases in _ROLE_ALIASES.items() for alias in aliases}

# Explicit positional semantics, not source-array order or tensor shape. A
# proposed args descriptor outside these signatures needs a reviewed binding.
_POSITIONAL = {
    'torch.matmul': ('input', 'other'), 'torch.mm': ('input', 'other'),
    'torch.mv': ('input', 'other'), 'torch.dot': ('input', 'other'),
    'torch.outer': ('input', 'other'), 'torch.tensordot': ('input', 'other'),
    'torch.linalg.solve': ('input', 'other'),
    'torch.linalg.lstsq': ('input', 'other'),
    'torch.linalg.solve_triangular': ('input', 'other'),
    'torch.nn.functional.cross_entropy': ('logits', 'labels'),
    'torch.nn.functional.binary_cross_entropy_with_logits': ('logits', 'labels'),
    'torch.where': ('condition', 'input', 'other'),
    'torch.gather': ('input', 'axis', 'index'),
    'torch.index_select': ('input', 'axis', 'index'),
    'torch.scatter': ('input', 'axis', 'index', 'updates'),
    'torch.scatter_add': ('input', 'axis', 'index', 'updates'),
    'torch.nn.functional.embedding': ('index', 'weight'),
    'torch.nn.functional.one_hot': ('index',),
    'torch.stack': ('sequence',), 'torch.cat': ('sequence',),
}
for _dim in (1, 2, 3):
    _POSITIONAL[f'torch.nn.functional.conv{_dim}d'] = ('input', 'weight', 'bias')
    _POSITIONAL[f'torch.nn.functional.conv_transpose{_dim}d'] = ('input', 'weight', 'bias')

_UNARY_POSITIONAL = {
    'torch.abs', 'torch.acos', 'torch.acosh', 'torch.asin', 'torch.asinh',
    'torch.atan', 'torch.atanh', 'torch.ceil', 'torch.cos', 'torch.cosh',
    'torch.exp', 'torch.expm1', 'torch.floor', 'torch.frac', 'torch.log',
    'torch.log1p', 'torch.neg', 'torch.reciprocal', 'torch.round', 'torch.rsqrt',
    'torch.sigmoid', 'torch.sign', 'torch.sin', 'torch.sinh', 'torch.sqrt',
    'torch.square', 'torch.tan', 'torch.tanh', 'torch.sum', 'torch.mean',
    'torch.prod', 'torch.amax', 'torch.amin', 'torch.max', 'torch.min',
    'torch.argmax', 'torch.argmin', 'torch.cumsum', 'torch.cumprod',
    'torch.reshape', 'torch.permute', 'torch.transpose', 'torch.squeeze',
    'torch.unsqueeze', 'torch.roll', 'torch.flip', 'torch.tile', 'torch.clone',
    'torch.nn.functional.relu', 'torch.nn.functional.relu6',
    'torch.nn.functional.elu', 'torch.nn.functional.selu',
    'torch.nn.functional.leaky_relu', 'torch.nn.functional.softplus',
    'torch.nn.functional.softsign', 'torch.nn.functional.softmax',
    'torch.nn.functional.log_softmax', 'torch.nn.functional.normalize',
    'torch.nn.functional.pad', 'torch.nn.functional.avg_pool1d',
    'torch.nn.functional.avg_pool2d', 'torch.nn.functional.avg_pool3d',
    'torch.nn.functional.max_pool1d', 'torch.nn.functional.max_pool2d',
    'torch.nn.functional.max_pool3d', 'torch.nn.functional.pixel_shuffle',
    'torch.nn.functional.pixel_unshuffle', 'torch.linalg.norm',
    'torch.linalg.vector_norm', 'torch.linalg.matrix_norm', 'torch.linalg.det',
    'torch.linalg.slogdet', 'torch.linalg.eig', 'torch.linalg.eigh',
    'torch.linalg.eigvals', 'torch.linalg.eigvalsh', 'torch.linalg.inv',
    'torch.linalg.pinv', 'torch.linalg.svd', 'torch.linalg.qr',
    'torch.linalg.cholesky', 'torch.linalg.lu', 'torch.linalg.matrix_exp',
    'torch.fft.fft', 'torch.fft.ifft', 'torch.fft.rfft', 'torch.fft.irfft',
    'torch.quantize_per_tensor',
}


def _role_for_target(tf_api, target_api, path):
    # Native proposals sometimes place call arguments under kwargs.
    relative = path[1:] if path and path[0] == 'kwargs' else path
    if not relative:
        return None, ()
    head, *tail = relative
    if target_api == 'torch.nn.functional.one_hot' and head == 'input':
        return 'index', tuple(tail)
    if target_api == 'torch.nn.functional.embedding' and head == 'input':
        return 'index', tuple(tail)
    if head == 'args':
        if not tail:
            return None, ()
        number = int(tail[0]); rest = tuple(tail[1:])
        if target_api == 'torch.einsum' and tf_api == 'tf.tensordot':
            return ({1: 'input', 2: 'other'}.get(number), rest)
        signature = _POSITIONAL.get(target_api)
        if signature and number < len(signature):
            return signature[number], rest
        if target_api in _UNARY_POSITIONAL and number == 0:
            return 'input', rest
        return None, ()
    if tf_api in {'tf.nn.softmax_cross_entropy_with_logits',
                  'tf.nn.sparse_softmax_cross_entropy_with_logits',
                  'tf.nn.sigmoid_cross_entropy_with_logits'}:
        if head in {'input', 'logits'}:
            return 'logits', tuple(tail)
        if head in {'target', 'labels'}:
            return 'labels', tuple(tail)
    if target_api == 'torch.einsum' and tf_api == 'tf.tensordot':
        # Explicit keyword operand lists are positional after equation.
        if head in {'operands', 'tensors'} and tail:
            return ({0: 'input', 1: 'other'}.get(int(tail[0])), tuple(tail[1:]))
    return _ALIAS_TO_ROLE.get(head), tuple(tail)


def _source_role_paths(source_arrays, role, tail):
    matches = []
    aliases = _ROLE_ALIASES.get(role, set())
    for path in source_arrays:
        if path and path[0] in aliases and path[1:] == tail:
            matches.append(path)
    return matches


def _rule(rule):
    if isinstance(rule, BindingRule):
        return rule
    if isinstance(rule, str) or isinstance(rule, (list, tuple)):
        return BindingRule(rule)
    if isinstance(rule, dict):
        return BindingRule(rule['source_path'], tuple(rule.get('transforms', ())),
                           rule.get('reason', 'reviewed explicit binding'))
    raise BindingError('invalid_rule', 'Binding must be BindingRule, path or mapping')


def _bf16_as_float32(array):
    # TF/Eigen and Torch use IEEE round-to-nearest-ties-to-even for finite
    # float32 -> bfloat16. Preserve NaNs as NaNs with a nonzero payload.
    original_shape = np.asarray(array).shape
    value = np.ascontiguousarray(array, dtype=np.float32)
    bits = value.view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    nan = np.isnan(value)
    rounded = np.where(nan, (bits & np.uint32(0xffff0000)) | np.uint32(0x00400000), rounded).astype(np.uint32)
    return rounded.view(np.float32).reshape(original_shape)


def _apply_transforms(source, rule, path):
    value = _copy_array(source)
    for transform in rule.transforms:
        op = transform.get('op')
        if op == 'permute':
            axes = tuple(transform['axes'])
            if sorted(axes) != list(range(value.ndim)):
                raise BindingError('invalid_permutation', f'Not a permutation for rank{value.ndim}', path=path)
            value = _copy_array(np.transpose(value, axes), _effective_dtype(value))
        elif op == 'reshape':
            shape = tuple(transform['shape'])
            if any(type(n) is not int or n < -1 for n in shape) or shape.count(-1) > 1:
                raise BindingError('invalid_reshape', 'Invalid reviewed reshape dimensions', path=path)
            try:
                value = _copy_array(np.reshape(value, shape), _effective_dtype(value))
            except ValueError as exc:
                raise BindingError('invalid_reshape', str(exc), path=path) from exc
        elif op == 'take':
            value = _copy_array(np.take(value, transform['index'], axis=transform['axis']), _effective_dtype(value))
        elif op == 'conjugate':
            value = _copy_array(np.conjugate(value), _effective_dtype(value))
        elif op == 'cast':
            dtype = _dtype(transform['dtype'])
            if transform.get('role') != 'index':
                raise BindingError('unreviewed_dtype_change', 'Only explicit integer index binding casts are supported', path=path)
            destination = np.dtype(dtype)
            if value.dtype.kind not in 'iu' or destination.kind not in 'iu':
                raise BindingError('invalid_index_cast', 'Index casts must remain integer', path=path)
            lo, hi = np.iinfo(destination).min, np.iinfo(destination).max
            if value.size and (int(value.min()) < lo or int(value.max()) > hi):
                raise BindingError('lossy_index_cast', 'Original index does not fit target dtype', path=path)
            value = _copy_array(value.astype(destination), dtype)
        elif op == 'item':
            if value.ndim != 0:
                raise BindingError('invalid_scalar_binding', 'Only an original scalar can bind a scalar API parameter', path=path)
            value = value.item()
        else:
            raise BindingError('unknown_transform', f'Unsupported transform {op!r}', path=path)
    return value


def _validate_proposal(proposed, expected, path):
    if _is_descriptor(proposed):
        if not isinstance(expected, np.ndarray):
            raise BindingError('descriptor_scalar_mismatch', 'A descriptor cannot bind an item() scalar', path=path)
        if list(proposed['shape']) != list(expected.shape):
            raise BindingError('target_shape_changed', f"Proposed {proposed['shape']} != frozen {list(expected.shape)}", path=path)
        if 'dtype' in proposed and _dtype(proposed['dtype']) != _effective_dtype(expected):
            raise BindingError('target_dtype_changed', f"Proposed {proposed['dtype']} != frozen {_effective_dtype(expected)}", path=path)
        if any(key in proposed for key in ('values', 'value', 'data')):
            raise BindingError('model_values_not_allowed', 'Tensor proposals describe roles, not replacement values', path=path)
    elif _is_tensor(proposed):
        actual, dtype = _actual_array(proposed)
        if not _same_array(expected, actual, expected_dtype=_effective_dtype(expected), actual_dtype=dtype):
            raise BindingError('concrete_operand_changed', 'Concrete target operand differs from its declared source binding', path=path)
    else:
        # Explicit plans can bind scalar arguments too. Refuse value changes.
        if isinstance(expected, np.ndarray):
            raise BindingError('literal_operand_not_allowed', 'Use a tensor descriptor, not new literal values', path=path)
        if proposed != expected:
            raise BindingError('scalar_parameter_changed', 'Scalar differs from frozen binding', path=path)


def bind_target_operands(source_case, target_case, tf_api, target_api, *, bindings=None,
                         require_all_source_operands=True):
    """Bind every proposed tensor to frozen data, returning copies plus receipt.

    ``bindings`` maps target dotted paths or tuples to BindingRule. It is trusted
    reviewed adapter metadata; never pass model-authored binding/transform plans.
    Same-shaped operands remain distinct by semantic role/path. Unknown roles,
    ambiguous aliases, changed shape/dtype and concrete replacement data fail.
    """
    source = canonical_source_case(source_case)
    before = source_fingerprint(source)
    source_arrays = dict(_array_paths(source))
    target = copy.deepcopy(target_case)
    explicit = {path_tuple(k): _rule(v) for k, v in (bindings or {}).items()}
    proposed = dict(_proposal_paths(target))
    # A JSON numeric list at a known tensor-argument position is still a model
    # operand proposal. It cannot escape checking merely by avoiding {shape,...}.
    def collect_literal_operands(node, path=()):
        if path:
            role, tail = _role_for_target(tf_api, target_api, path)
            if _source_role_paths(source_arrays, role, tail):
                if not isinstance(node, dict) and not _is_tensor(node):
                    proposed.setdefault(path, node)
                    return
        if isinstance(node, dict):
            for k,v in node.items():
                collect_literal_operands(v,path+(str(k),))
        elif isinstance(node,(list,tuple)):
            for i,v in enumerate(node):
                collect_literal_operands(v,path+(str(i),))
    collect_literal_operands(target)
    for path in explicit:
        try:
            proposed.setdefault(path, _get(target, path))
        except (KeyError, IndexError, TypeError) as exc:
            raise BindingError('missing_target_operand', 'Explicit target path is absent', path=path) from exc
    entries = []
    for path, value in proposed.items():
        origin = 'explicit_reviewed_plan'
        if path in explicit:
            rule = explicit[path]
        elif path in source_arrays:
            rule = BindingRule(path)
            origin = 'exact_source_path'
        else:
            role, tail = _role_for_target(tf_api, target_api, path)
            matches = _source_role_paths(source_arrays, role, tail)
            if len(matches) != 1:
                raise BindingError('ambiguous_binding' if matches else 'unbound_operand',
                                   f'Role {role!r} resolved to {[path_text(p) for p in matches]}', path=path)
            rule = BindingRule(matches[0], reason=f'API semantic role {role}')
            origin = 'semantic_parameter_role'
        spath = path_tuple(rule.source_path)
        if spath not in source_arrays:
            raise BindingError('missing_source_operand', f'No frozen array at {path_text(spath)}', path=path)
        # Reviewed native integer-index APIs legitimately require int64 even
        # when TensorFlow used int32. This is semantic-role based, not a generic
        # permission to cast data tensors to make an operation run.
        role, _ = _role_for_target(tf_api, target_api, path)
        index_apis = {'torch.nn.functional.one_hot', 'torch.nn.functional.embedding',
                      'torch.gather', 'torch.index_select', 'torch.scatter',
                      'torch.scatter_add', 'torch.nn.functional.cross_entropy'}
        proposed_dtype=(_dtype(value.get('dtype','')) if _is_descriptor(value)
                        else _actual_array(value)[1] if _is_tensor(value) else None)
        if (not rule.transforms and target_api in index_apis
                and role in {'index', 'labels'} and proposed_dtype == 'int64'
                and source_arrays[spath].dtype.kind in 'iu'
                and _effective_dtype(source_arrays[spath]) != 'int64'):
            rule = BindingRule(rule.source_path, ({'op':'cast','dtype':'int64','role':'index'},),
                               rule.reason + '; reviewed native integer-index conversion')
        expected = _apply_transforms(source_arrays[spath], rule, path)
        _validate_proposal(value, expected, path)
        _set(target, path, expected)
        entries.append({'target_path': list(path), 'source_path': list(spath),
                        'origin': origin, 'reason': rule.reason,
                        'transforms': copy.deepcopy([dict(v) for v in rule.transforms]),
                        'source': _array_info(source_arrays[spath]),
                        'bound': _array_info(expected) if isinstance(expected, np.ndarray) else {'scalar': expected}})
    if source_fingerprint(source) != before:
        raise BindingError('source_mutated', 'Binding modified the source')
    used = {tuple(entry['source_path']) for entry in entries}
    if require_all_source_operands and set(source_arrays) - used:
        missing = [path_text(p) for p in sorted(set(source_arrays) - used)]
        raise BindingError('source_operand_dropped', f'Unbound original operands: {missing}')
    receipt = {'schema_version': 1, 'tf_api': tf_api, 'target_api': target_api,
               'source_fingerprint': before, 'binding_count': len(entries),
               'bindings': entries, 'random_generation_permitted': False,
               'shape_used_to_select_source': False,
               'require_all_source_operands': require_all_source_operands}
    verify_bound_target(source, target, receipt)
    return BindingResult(target_case=target, receipt=receipt, source_case=source)


def verify_bound_target(source_case, target_case, receipt):
    """Check that bound target arrays have not changed since binding."""
    source = canonical_source_case(source_case)
    if source_fingerprint(source) != receipt['source_fingerprint']:
        raise BindingError('source_mutated', 'Source no longer matches its receipt')
    expected_paths = set()
    for entry in receipt['bindings']:
        path = tuple(entry['target_path']);expected_paths.add(path)
        value = _get(target_case, path)
        info = _array_info(value) if isinstance(value, np.ndarray) else {'scalar': value}
        if info != entry['bound']:
            raise BindingError('bound_operand_mutated', 'Bound target differs from receipt', path=path)
    extra = set(dict(_array_paths(target_case))) - expected_paths
    if extra:
        raise BindingError('untracked_target_operand', f'New tensor paths {[path_text(p) for p in sorted(extra)]}')
    return True


def _actual_array(value):
    if isinstance(value, np.ndarray):
        return np.asarray(value), _effective_dtype(value)
    if _is_tensor(value):
        tensor = value.detach().cpu()
        dtype = _dtype(tensor.dtype)
        if dtype == 'bfloat16':
            tensor = tensor.float()
        return tensor.numpy(), dtype
    return np.asarray(value), _dtype(np.asarray(value).dtype)


def _same_array(expected, actual, *, expected_dtype, actual_dtype):
    if expected_dtype != actual_dtype or expected.shape != actual.shape:
        return False
    if expected_dtype == 'bfloat16':
        expected = _bf16_as_float32(expected)
        actual = _bf16_as_float32(actual)
    if expected_dtype == 'string':
        return bool(np.array_equal(expected, actual))
    # Exact operand identity matters: numerical equality would miss signed-zero
    # changes and NaN-payload changes relevant to bitcast/boundary tests.
    return expected.dtype == actual.dtype and np.ascontiguousarray(expected).tobytes() == np.ascontiguousarray(actual).tobytes()


def verify_prepared_operands(source_case, prepared_tree, *, bindings):
    """Verify normalized/export-ready operands against explicit lineage plans.

    Example tree: {'args': [...], 'kwargs': {...}}. Every array/Torch tensor in
    the tree needs a binding. Expected permutations/index casts are explicit.
    This is a byte/value lineage check, not output equality or semantic grading.
    """
    source = canonical_source_case(source_case)
    expected_paths = set();checks=[]
    for key, raw_rule in bindings.items():
        path=path_tuple(key);rule=_rule(raw_rule);spath=path_tuple(rule.source_path)
        try:
            original=_get(source, spath);actual=_get(prepared_tree, path)
        except (KeyError,IndexError,TypeError) as exc:
            raise BindingError('missing_lineage_path', 'Prepared or source path is absent', path=path) from exc
        if not isinstance(original,np.ndarray):
            raise BindingError('non_tensor_source_binding', 'Binding source must be a frozen array',path=path)
        expected=_apply_transforms(original,rule,path)
        actual_array,actual_dtype=_actual_array(actual)
        if isinstance(expected,np.ndarray):
            good=_same_array(expected,actual_array,expected_dtype=_effective_dtype(expected),actual_dtype=actual_dtype)
        else:
            good=actual_array.ndim==0 and actual_array.item()==expected
        if not good:
            raise BindingError('prepared_operand_changed','Prepared/exported data are not the declared source transformation',path=path)
        expected_paths.add(path);checks.append({'prepared_path':list(path),'source_path':list(spath),'transforms':copy.deepcopy([dict(v) for v in rule.transforms])})
    extra=set(dict(_array_paths(prepared_tree)))-expected_paths
    if extra:
        raise BindingError('untracked_prepared_operand',f'Untracked array paths {[path_text(p) for p in sorted(extra)]}')
    return {'passed':True,'checks':checks,'semantic_labels_produced':False}


def binding_plan_from_receipt(receipt, *, path_map=None):
    """Recover an explicit lineage plan, optionally with reviewed path renames.

    ``path_map`` maps prepared-tree paths to the original bound-target paths,
    e.g. {'args.0':'input', 'kwargs.B':'B'}. It is not inferred from values.
    Layout transforms added by native prepare_arguments still need to be added
    explicitly to the returned rules by the adapter that performs them.
    """
    entries={tuple(e['target_path']):e for e in receipt['bindings']}
    mapping={path_tuple(k):path_tuple(v) for k,v in path_map.items()} if path_map is not None else {p:p for p in entries}
    result={}
    for new,old in mapping.items():
        if old not in entries:
            raise BindingError('unknown_receipt_operand','Path is absent from original receipt',path=old)
        e=entries[old]
        result[new]=BindingRule(tuple(e['source_path']),tuple(copy.deepcopy(e['transforms'])),e['reason'])
    return result


def install_frozen_materializer(comparator, *, bindings_resolver=None):
    """Install strict binding on one comparator instance during frozen repair.

    When _fixed_source_case is None (fuzz stage), the original materializer is
    retained. Parent integration may instead prepare a separate frozen mutation
    and call bind_target_operands directly. No class/global monkeypatch occurs.
    """
    original=comparator._materialize_shared_tensors
    if getattr(comparator,'_strict_frozen_binding_installed',False):
        raise BindingError('already_installed','Refusing a duplicate binding hook')
    comparator._frozen_binding_receipts=[]
    def materialize(instance,tf_api,target_api,source_case,target_case):
        fixed=getattr(instance,'_fixed_source_case',None)
        if fixed is None:
            return original(tf_api,target_api,source_case,target_case)
        plan=bindings_resolver(tf_api,target_api,fixed,target_case) if bindings_resolver else None
        result=bind_target_operands(fixed,target_case,tf_api,target_api,bindings=plan)
        instance._frozen_binding_receipts.append(result.receipt)
        return result.source_case,result.target_case
    comparator._materialize_shared_tensors=MethodType(materialize,comparator)
    comparator._strict_frozen_binding_installed=True
    return comparator
