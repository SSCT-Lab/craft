"""Materialize the legacy CRAFT argVS sampling rule once for every PT→TF method."""
from __future__ import annotations

import json
import math
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
from bson import json_util

from .common import API_NAME, ROOT, digest, expression, read, sha, write

SNAPSHOT = ROOT / 'data' / 'snapshots' / 'freefuzz-torch.argVS.jsonl'
UNSAFE_SOURCE = {
    'torch.load', 'torch.save', 'torch.from_file', 'torch.set_default_device',
    'torch.set_default_dtype', 'torch.set_default_tensor_type', 'torch.set_num_threads',
    'torch.set_num_interop_threads', 'torch.set_grad_enabled', 'torch.compile',
    'torch.seed', 'torch.manual_seed', 'torch.set_rng_state',
}
UNSAFE_PREFIXES = ('torch.cuda.', 'torch.distributed.', 'torch.hub.', 'torch.jit.',
                   'torch.multiprocessing.', 'torch.profiler.', 'torch.backends.', 'torch.onnx.')
DEFAULT_DTYPES = {'float': 'float32', 'double': 'float64', 'half': 'float16',
                  'long': 'int64', 'int': 'int32', 'short': 'int16', 'byte': 'uint8',
                  'char': 'int8', 'cfloat': 'complex64', 'cdouble': 'complex128', 'bool_': 'bool'}
SIZE_FACTORIES = {'torch.empty', 'torch.zeros', 'torch.ones', 'torch.rand', 'torch.randn',
                  'torch.full', 'torch.eye', 'torch.empty_strided', 'torch.randint'}


class FixtureError(ValueError):
    pass


def document_count(document):
    return max(1, max((len(v) for k, v in document.items()
                       if k not in ('api', '_id') and isinstance(v, list)), default=0))


def select_values(document, index):
    values = {}
    for key, value in document.items():
        if key in ('api', '_id'):
            continue
        if isinstance(value, list):
            if not value:
                continue
            value = value[min(index, len(value) - 1)]
        values[key] = value
    return values


def inventory(cases_per_api, ref=SNAPSHOT, picks=None, seed=20261116):
    if cases_per_api < 0:
        raise ValueError('cases-per-api must be zero (all) or positive.')
    if ref == SNAPSHOT and sha(ref) != read(ref.with_name('input_lock.json'))['snapshot_sha256']:
        raise ValueError('Original argVS snapshot failed its checksum.')
    pending = set(picks or ())
    with Path(ref).open(encoding='utf-8') as stream:
        for line in stream:
            doc = json_util.loads(line)
            api = doc['api']
            count = document_count(doc)
            for index in range(count if not cases_per_api else min(cases_per_api, count)):
                if picks is not None and (api, index) not in pending:
                    continue
                pending.discard((api, index))
                identity = digest([api, str(doc['_id']), index])
                yield {
                    'case_id': 'pttf-' + identity[:16], 'source_api': api, 'case_index': index,
                    'document_id': str(doc['_id']), 'seed': (seed + int(identity[:8], 16)) % (2**32),
                    'argument_values': select_values(doc, index),
                }
    if pending:
        raise ValueError(f'argVS does not contain requested API/index pairs: {sorted(pending)}')


def validate_api(api):
    if (not API_NAME.fullmatch(api) or not api.startswith('torch.') or api in UNSAFE_SOURCE
            or api.startswith(UNSAFE_PREFIXES)):
        raise FixtureError(f'API outside the CPU operator track: {api}')


def resolve(root, api):
    for part in api.split('.')[1:]:
        root = getattr(root, part)
    return root


def dtype_name(value):
    name = str(value).rsplit('.', 1)[-1]
    return DEFAULT_DTYPES.get(name, name)


def shape_tuple(shape):
    if not isinstance(shape, (list, tuple)) or any(not isinstance(n, Integral) or n < 0 for n in shape):
        raise FixtureError(f'Invalid tensor shape: {shape!r}')
    return tuple(int(n) for n in shape)


def generate_array(shape, dtype, rng):
    storage = np.dtype('float32' if dtype == 'bfloat16' else dtype)
    if storage.kind == 'b':
        return rng.integers(0, 2, size=shape).astype(storage)
    if storage.kind in 'iu':
        return rng.integers(0 if storage.kind == 'u' else -10, 10, size=shape).astype(storage)
    if storage.kind == 'c':
        return (rng.standard_normal(shape) + rng.standard_normal(shape) * 1j).astype(storage)
    if storage.kind == 'f':
        return rng.standard_normal(shape).astype(storage)
    raise FixtureError(f'Unsupported tensor dtype: {dtype}')


def class_input(api, arguments):
    name = api.rsplit('.', 1)[-1]
    if name in ('Linear', 'Bilinear'):
        if name == 'Bilinear':
            raise FixtureError('Bilinear needs two forward inputs absent from argVS')
        return {'shape': [2, arguments['in_features']], 'dtype': arguments.get('dtype') or 'float32'}
    if name == 'Embedding':
        return {'shape': [2, 3], 'dtype': 'int64', 'index_domain': arguments['num_embeddings']}
    if name.startswith(('GRU', 'LSTM', 'RNN', 'Transformer')) or name.endswith('Loss'):
        raise FixtureError(f'No reproducible forward argument recipe in argVS for {name}')
    for dims in (1, 2, 3):
        if name.endswith(f'{dims}d'):
            channels = arguments.get('in_channels', arguments.get('num_features', 3))
            kernel = arguments.get('kernel_size', 3)
            largest = max(kernel) if isinstance(kernel, (list, tuple)) else kernel
            # Documented batch/channel/spatial layout for these torch.nn layers.
            return {'shape': [2, channels] + [max(8, largest)] * dims,
                    'dtype': arguments.get('dtype') or 'float32'}
    if name == 'LayerNorm':
        shape = arguments['normalized_shape']
        return {'shape': [2, *([shape] if isinstance(shape, int) else shape)], 'dtype': 'float32'}
    return {'shape': [2, 3], 'dtype': arguments.get('dtype') or 'float32'}


def split_call(api, arguments):
    args, kwargs = [], {}
    for key, value in arguments.items():
        if key.startswith('**'):
            if value is not None and value != [] and value != {}:
                if not isinstance(value, dict) or set(value) & set(arguments):
                    raise FixtureError(f'Unrecoverable keyword expansion: {key}')
                kwargs.update(value)
        elif key.startswith('*'):
            if value is not None:
                if key == '*size' and isinstance(value, Integral):
                    value = [int(value)]
                if isinstance(value, dict) and {'shape', 'dtype'} <= value.keys():
                    value = [value]
                if not isinstance(value, (list, tuple)):
                    raise FixtureError(f'Invalid variadic argument bundle: {key}')
                args.extend(value)
        else:
            kwargs[key] = value
    if api == 'torch.einsum' and 'equation' in kwargs:
        args.insert(0, kwargs.pop('equation'))
    if api == 'torch.where' and {'condition', 'x', 'y'} <= kwargs.keys():
        args = [kwargs.pop(k) for k in ('condition', 'x', 'y')] + args
    return args, kwargs


def render_source(case):
    source_api = case['source_api']
    args, kwargs = case['call_args'], case['call_kwargs']
    body = [f'    args = {expression(args, "torch")}', f'    kwargs = {expression(kwargs, "torch")}']
    module_builder = ''
    if case.get('module'):
        constructor = ['    tensor = inputs.__getitem__', *body,
                       f'    module = {source_api}(*args, **kwargs)',
                       f'    module.load_state_dict({expression(case["module_state"], "torch")})',
                       '    return module']
        module_builder = '\ndef build_module(inputs):\n' + '\n'.join(constructor) + '\n'
        body = [f'    return build_module(inputs)({expression(case["forward_input"], "torch")})']
    else:
        body.append(f'    return {source_api}(*args, **kwargs)')
    metadata = {k: (v['dtype'], v.get('requires_grad', False)) for k, v in case['tensors'].items()}
    return f'''from pathlib import Path
import numpy as np
import torch

tensor_specs = {metadata!r}

def load_inputs(path=None):
    path = path or Path(__file__).with_name('inputs.npz')
    with np.load(path, allow_pickle=False) as arrays:
        return {{key: torch.tensor(arrays[key], dtype=getattr(torch, dtype), requires_grad=grad)
                 for key, (dtype, grad) in tensor_specs.items()}}
{module_builder}
def call(inputs):
    tensor = inputs.__getitem__
{chr(10).join(body)}

if __name__ == '__main__':
    torch.manual_seed({case['seed']})
    result = call(load_inputs(globals().get('fixture_path')))
'''


def materialize(row, folder, protocol):
    import torch

    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    api = row['source_api']
    validate_api(api)
    function = resolve(torch, api)
    if not callable(function):
        raise FixtureError(f'Source name is not callable: {api}')
    module = isinstance(function, type) and issubclass(function, torch.nn.Module)
    if isinstance(function, type) and not module and api != 'torch.Size':
        raise FixtureError(f'No tensor execution recipe for class {api}')

    rng = np.random.default_rng(row['seed'])
    largest = protocol['max_elements_per_tensor']
    budget = protocol['max_elements_per_case']
    tensors, arrays = {}, {}
    total = 0

    def freeze(array, dtype, location, grad=False):
        nonlocal total
        total += array.size
        if array.size > largest or total > budget:
            raise FixtureError(f'Frozen tensor resource bound exceeded at {location}')
        key = f'v{len(arrays)}'
        arrays[key] = array
        ref = {'tensor': key, 'shape': list(array.shape), 'dtype': dtype,
               'role': location, 'requires_grad': bool(grad)}
        tensors[key] = ref
        return ref

    def materialize_value(value, location):
        if isinstance(value, list):
            return [materialize_value(v, f'{location}.{i}') for i, v in enumerate(value)]
        if isinstance(value, dict) and {'shape', 'dtype'} <= value.keys():
            shape = shape_tuple(value['shape'])
            if math.prod(shape) > largest or math.prod(shape) + total > budget:
                raise FixtureError(f'Tensor shape {shape} exceeds the resource bound at {location}')
            dtype = dtype_name(value['dtype'])
            if not isinstance(getattr(torch, dtype, None), torch.dtype):
                raise FixtureError(f'Unknown PyTorch dtype {dtype!r}')
            if 'index_domain' in value:
                array = rng.integers(0, value['index_domain'], size=shape, dtype=np.int64)
            else:
                array = generate_array(shape, dtype, rng)
            return freeze(array, dtype, location, value.get('requires_grad', False))
        if isinstance(value, dict):
            return {k: materialize_value(v, f'{location}.{k}') for k, v in value.items()}
        if isinstance(value, float) and not math.isfinite(value):
            raise FixtureError(f'Nonfinite scalar lacks a portable JSON representation at {location}')
        return value

    values = dict(row['argument_values'])
    if values.get('device') not in (None, 'cpu', 'cpu:0', 'torch.device(cpu)'):
        raise FixtureError('Explicit non-CPU source device or unrecoverable device descriptor')
    if values.get('device') == 'torch.device(cpu)':
        values['device'] = 'cpu'
    if values.get('dtype') is not None:
        values['dtype'] = dtype_name(values['dtype'])
        if not isinstance(getattr(torch, values['dtype'], None), torch.dtype):
            raise FixtureError(f'Unknown explicit dtype {values["dtype"]!r}')
    forward = values.pop('input') if module and 'input' in values else None
    source_args, source_kwargs = split_call(api, values)
    if api in SIZE_FACTORIES:
        size = values.get('size', values.get('*size', source_args))
        if isinstance(size, (list, tuple)) and all(isinstance(x, Integral) for x in size):
            if math.prod(shape_tuple(size)) > largest:
                raise FixtureError('Factory output exceeds the configured size bound')

    args = materialize_value(source_args, 'args')
    kwargs = {k: materialize_value(v, k) for k, v in source_kwargs.items()}
    state = {}
    if module:
        if any(not isinstance(v, (str, int, float, bool, list, tuple, type(None))) for v in source_kwargs.values()):
            raise FixtureError('Class constructor needs non-literal arguments')
        constructor = dict(source_kwargs)
        if constructor.get('dtype') is not None:
            constructor['dtype'] = getattr(torch, constructor['dtype'])
        meta_kwargs = {**constructor}
        if 'device' in meta_kwargs:
            meta_kwargs['device'] = 'meta'
        with torch.device('meta'):
            meta_state = function(*source_args, **meta_kwargs).state_dict()
        if (any(v.numel() > largest for v in meta_state.values())
                or sum(v.numel() for v in meta_state.values()) + total > budget):
            raise FixtureError('Module state exceeds frozen tensor resource bounds')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(row['seed'])
            source_state = function(*source_args, **constructor).state_dict()
        for name, t in source_state.items():
            value = t.detach().cpu()
            state[name] = freeze((value.float() if value.dtype == torch.bfloat16 else value).numpy(),
                                 dtype_name(value.dtype), 'state.' + name)
        added_forward = forward is None
        if added_forward:
            forward = class_input(api, source_kwargs)
        forward = materialize_value(forward, 'forward.input')
    case = {**row, 'module': module, 'call_args': args, 'call_kwargs': kwargs, 'tensors': tensors,
            'module_state': state, 'forward_input': forward,
            'forward_input_inferred': bool(module and added_forward)}
    np.savez_compressed(folder / 'inputs.npz', **arrays)
    (folder / 'source.py').write_text(render_source(case), encoding='utf-8', newline='\n')
    case['source_sha256'] = sha(folder / 'source.py')
    case['inputs_sha256'] = sha(folder / 'inputs.npz')
    write(folder / 'frozen_case.json', case)
    return case
