from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent
REPO = EXPERIMENTS.parent
CP_FORWARD = EXPERIMENTS / 'craft_vs_crossprobe' / 'tensorflow2pytorch'
TS_FORWARD = EXPERIMENTS / 'craft_vs_tensorscope' / 'tensorflow2pytorch'
XA_FORWARD = EXPERIMENTS / 'craft_vs_xamt' / 'tensorflow2pytorch'
METHODS = ('craft', 'crossprobe_flash', 'crossprobe_bert', 'tensorscope', 'xamt')
METHOD_ROOT = {
    method: EXPERIMENTS / f'craft_vs_{baseline}' / 'pytorch2tensorflow'
    for method, baseline in zip(METHODS, ('crossprobe', 'crossprobe', 'crossprobe', 'tensorscope', 'xamt'))
}
API_NAME = re.compile(r'(?:torch|tf)(?:\.[A-Za-z][A-Za-z_0-9]*)+')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=path.parent,
                                    prefix=f'.{path.stem}.', suffix='.tmp', delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(encoded)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def run_name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}', value):
        raise ValueError('Run names must contain 1–48 letters, digits, underscores or hyphens.')
    return value


def literal(value):
    if isinstance(value, float):
        if value != value:
            return "float('nan')"
        if value in (float('inf'), float('-inf')):
            return f'float({str(value)!r})'
    return repr(value)


def tensor_ref(value):
    return isinstance(value, dict) and 'tensor' in value and 'dtype' in value


def expression(value, framework='tf', key=''):
    if tensor_ref(value):
        return f"tensor({value['tensor']!r})"
    if isinstance(value, list):
        return '[' + ', '.join(expression(v, framework, key) for v in value) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(f'{k!r}: {expression(v, framework, k)}' for k, v in value.items()) + '}'
    if isinstance(value, str) and key in ('dtype', 'out_dtype', 'output_dtype'):
        return f'getattr({framework}, {value.rsplit(".", 1)[-1]!r})'
    if isinstance(value, str) and key == 'layout' and framework == 'torch' and value.startswith('torch.'):
        return f'getattr(torch, {value.split(".", 1)[1]!r})'
    return literal(value)


def tf_call(api, args=(), kwargs=None):
    if not API_NAME.fullmatch(api) or not api.startswith('tf.'):
        raise ValueError(f'Invalid TensorFlow API: {api}')
    parts = [expression(v) for v in args]
    if kwargs:
        parts.append('**' + expression(kwargs))
    return f"{api}({', '.join(parts)})"
