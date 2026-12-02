"""Preserve the full native output structure and evaluate the fixed-suite oracle."""
from __future__ import annotations

import hashlib
import numpy as np

from experiments.code.shared.checkpoints import json_digest


def array_record(array):
    digest = hashlib.sha256(array.dtype.str.encode() + repr(array.shape).encode() + array.tobytes())
    return {'shape': list(array.shape), 'dtype': str(array.dtype), 'fingerprint': digest.hexdigest()}


def freeze_output(value, leaves, key):
    type_name = f'{type(value).__module__}.{type(value).__name__}'
    if isinstance(value, dict):
        children = {str(name): freeze_output(item, leaves, f'{key}_{index}')
                    for index, (name, item) in enumerate(value.items())}
        return {'kind': 'mapping', 'type': type_name, 'items': children, 'fingerprint': json_digest(children)}
    if isinstance(value, (list, tuple)):
        children = [freeze_output(item, leaves, f'{key}_{index}') for index, item in enumerate(value)]
        return {'kind': 'sequence', 'type': type_name, 'items': children, 'fingerprint': json_digest(children)}
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    elif hasattr(value, 'numpy'):
        value = value.numpy()
    array = np.asarray(value)
    if array.dtype.kind == 'O':
        raise TypeError('Object arrays cannot be archived safely')
    leaves[key] = array.copy()
    return {'kind': 'array', 'npz_key': key, **array_record(array)}


def compare_arrays(a, b):
    if a.shape != b.shape:
        return {'match': False, 'reason': 'shape', 'left': list(a.shape), 'right': list(b.shape)}
    if a.dtype != b.dtype:
        return {'match': False, 'reason': 'dtype', 'left': str(a.dtype), 'right': str(b.dtype)}
    if a.dtype.kind in 'biu':
        return {'match': bool(np.array_equal(a, b)), 'reason': 'exact_integer_or_bool'}
    atol, rtol = (1e-8, 1e-7) if a.dtype.itemsize == 8 else (1e-5, 1e-5)
    left, right = a.astype('float64'), b.astype('float64')
    finite = np.isfinite(left) & np.isfinite(right)
    nonfinite = (~finite) & ((np.isnan(left) & np.isnan(right)) | (left == right))
    error = np.abs(left[finite] - right[finite])
    allowed = atol + rtol * np.maximum(np.abs(left[finite]), np.abs(right[finite]))
    return {'match': bool(np.all(error <= allowed) and np.all(finite | nonfinite)),
            'reason': 'symmetric_allclose', 'atol': atol, 'rtol': rtol,
            'max_abs_error': float(error.max()) if error.size else 0.0}


def compare_output(a, b):
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return compare_arrays(a, b)
    if type(a) is not type(b) or isinstance(a, np.ndarray):
        return {'match': False, 'reason': 'output_structure_mismatch'}
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return {'match': False, 'reason': 'output_structure_mismatch'}
        pairs = {key: (a[key], b[key]) for key in a}
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            return {'match': False, 'reason': 'output_structure_mismatch'}
        pairs = {str(index): items for index, items in enumerate(zip(a, b))}
    else:
        return compare_arrays(np.asarray(a), np.asarray(b))
    results = {key: compare_output(left, right) for key, (left, right) in pairs.items()}
    return {'match': all(result['match'] for result in results.values()), 'reason': 'recursive_output', 'items': results}
