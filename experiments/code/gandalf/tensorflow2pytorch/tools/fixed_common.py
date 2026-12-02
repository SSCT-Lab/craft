"""External experiment IO and read-only measurements; no Gandalf algorithm code."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parents[1]
EXPERIMENT = BASE.parent
REPO = EXPERIMENT.parents[1]
WORK = BASE / 'working/Gandalf-tf-pt'
SNAP = BASE / 'inputs/snapshot_20261105'
CRAFT_SOURCE = BASE / 'source/craft/llm_enhanced_compare.py'
PYTHON = Path(sys.executable)
SUITE = BASE / 'inputs/fixed_suite_20261106'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(.025 * (attempt + 1))
    raise PermissionError(str(path))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def env():
    return {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONDONTWRITEBYTECODE': '1',
            'CUDA_VISIBLE_DEVICES': '-1', 'TF_NUM_INTRAOP_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1',
            'TF_CPP_MIN_LOG_LEVEL': '2', 'OMP_NUM_THREADS': '1'}


def verify_sources():
    lock = read(BASE / 'patches/manifest.json')['all_working_file_hashes']
    bad = [p for p, expected in lock.items() if sha(WORK / p) != expected]
    if bad:
        raise ValueError('Unrecorded Gandalf changes: ' + repr(bad))
    return {'gandalf_working_files': len(lock), 'all_hashes_match': True,
            'craft_source_sha256': sha(CRAFT_SOURCE)}


def compare_arrays(a, b):
    """Strict output structure/dtype/shape; symmetric float tolerance."""
    import numpy as np
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        return {'match': False, 'reason': 'output_structure_mismatch'}
    if a.shape != b.shape:
        return {'match': False, 'reason': 'shape', 'left': list(a.shape), 'right': list(b.shape)}
    if a.dtype != b.dtype:
        return {'match': False, 'reason': 'dtype', 'left': str(a.dtype), 'right': str(b.dtype)}
    if a.dtype.kind in 'biu':
        return {'match': bool(np.array_equal(a, b)), 'reason': 'exact_integer_or_bool'}
    atol, rtol = (1e-8, 1e-7) if a.dtype.itemsize == 8 else (1e-5, 1e-5)
    af, bf = a.astype('float64'), b.astype('float64')
    finite = np.isfinite(af) & np.isfinite(bf)
    nonfinite = (~finite) & ((np.isnan(af) & np.isnan(bf)) | (af == bf))
    error = np.abs(af[finite] - bf[finite])
    allowed = atol + rtol * np.maximum(np.abs(af[finite]), np.abs(bf[finite]))
    ok = np.all(error <= allowed) and np.all(finite | nonfinite)
    return {'match': bool(ok), 'reason': 'symmetric_allclose', 'atol': atol, 'rtol': rtol,
            'max_abs_error': float(error.max()) if error.size else 0.0}


def array_record(a):
    import numpy as np
    if not isinstance(a, np.ndarray):
        return {'structure': type(a).__name__, 'fingerprint': digest(a)}
    h = hashlib.sha256(a.dtype.str.encode() + repr(a.shape).encode() + a.tobytes()).hexdigest()
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'fingerprint': h}
