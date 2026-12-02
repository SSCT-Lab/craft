"""Native argument and layout repairs for the fixed-input CRAFT rerun."""
from __future__ import annotations

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code.craft_adapter import HARMLESS, native_code
from experiments.pytorch2tensorflow_comparison.code.common import expression, tensor_ref


def arguments(case, names, defaults=None):
    positional = case['call_args']
    kwargs = case['call_kwargs']
    if len(positional) > len(names) or set(names[:len(positional)]).intersection(kwargs):
        raise ValueError('Cannot align these source positional arguments.')
    supplied = {**dict(zip(names, positional)), **kwargs}
    unrepresented = [name for name, value in supplied.items()
                     if name not in names and value not in HARMLESS.get(name, ())]
    if unrepresented:
        raise ValueError(f'Unrepresented source arguments: {sorted(unrepresented)}.')
    result = {**(defaults or {}), **{name: supplied[name] for name in names if name in supplied}}
    if set(names) - result.keys():
        raise ValueError('Required source arguments are missing.')
    return result


def same_dtype(*values):
    if not all(tensor_ref(value) for value in values):
        raise ValueError('The native rule needs frozen tensor operands.')
    dtype = values[0]['dtype']
    if any(value['dtype'] != dtype for value in values):
        raise ValueError('Mixed operand dtypes need a dedicated promotion rule.')
    return dtype


def primitive(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    if op in ('logaddexp', 'logaddexp2', 'gcd', 'copysign', 'fmod'):
        v = arguments(case, ('input', 'other'))
        x, y = v['input'], v['other']
        dtype = same_dtype(x, y) if tensor_ref(y) else same_dtype(x)
        left = expression(x)
        right = expression(y) if tensor_ref(y) else f'tf.constant({expression(y)}, dtype=tf.{dtype})'
        if op == 'copysign':
            bit_type, sign = sign_mask(dtype)
            return (f'a, b = tf.bitcast({left}, {bit_type}), tf.bitcast({right}, {bit_type})\n'
                    f'sign = tf.constant({sign}, dtype={bit_type})\n'
                    'magnitude = tf.bitwise.bitwise_and(a, tf.bitwise.invert(sign))\n'
                    f'result = tf.bitcast(tf.bitwise.bitwise_or(magnitude, tf.bitwise.bitwise_and(b, sign)), tf.{dtype})')
        if op == 'fmod':
            return f'result = {target}(x={left}, y={right})'
        return f'result = {target}({left}, {right})'

    x = arguments(case, ('input',))['input']
    value = expression(x)
    dtype = same_dtype(x)
    if op == 'numel':
        return f'result = int(tf.raw_ops.Size(input={value}, out_type=tf.int64).numpy())'
    if op == 'conj':
        return f'result = {target}({value})' if dtype.startswith('complex') else f'result = tf.identity({value})'
    if op == 'logical_not':
        return f'result = {target}(tf.cast({value}, tf.bool))'
    if op == 'is_nonzero':
        return f'result = bool(tf.not_equal(tf.reshape({value}, []), tf.zeros([], tf.{dtype})).numpy())'
    if op in ('isneginf', 'isposinf'):
        compare = '<' if op == 'isneginf' else '>'
        return f'x = {value}\nresult = tf.logical_and(tf.math.is_inf(x), x {compare} 0)'
    if op == 'signbit':
        if dtype.startswith(('int', 'uint')) or dtype == 'bool':
            return f'result = tf.experimental.numpy.signbit({value})'
        bit_type, sign = sign_mask(dtype)
        return (f'bits = tf.bitcast({value}, {bit_type})\n'
                f'result = tf.not_equal(tf.bitwise.bitwise_and(bits, tf.constant({sign}, {bit_type})), 0)')
    if op in ('trunc', 'frac'):
        if dtype.startswith(('int', 'uint')) and op == 'trunc':
            return f'result = tf.identity({value})'
        result = 'truncated' if op == 'trunc' else 'x - truncated'
        return f'x = {value}\ntruncated = tf.where(x < 0, tf.math.ceil(x), tf.math.floor(x))\nresult = {result}'
    if op == 'log10' and (dtype.startswith(('int', 'uint')) or dtype == 'bool'):
        value = f'tf.cast({value}, tf.float32)'
    return f'result = {target}({value})'


def sign_mask(dtype):
    bits = {'float16': 16, 'bfloat16': 16, 'float32': 32, 'float64': 64}.get(dtype)
    if bits is None:
        raise ValueError('The sign-bit rule needs a supported floating dtype.')
    return f'tf.uint{bits}', 1 << (bits - 1)


def logarithms(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    if op == 'logit':
        v = arguments(case, ('input', 'eps'), {'eps': None})
        lines = [f'x = {expression(v["input"])}']
        if v['eps'] is not None:
            e = expression(v['eps'])
            lines.append(f'x = tf.clip_by_value(x, tf.constant({e}, x.dtype), tf.constant(1 - {e}, x.dtype))')
        return '\n'.join([*lines, 'result = tf.math.log(x) - tf.math.log1p(-x)'])
    if op == 'polygamma':
        v = arguments(case, ('n', 'input'))
        return f'x = {expression(v["input"])}\nresult = {target}(tf.constant({expression(v["n"])}, x.dtype), x)'
    v = arguments(case, ('input', 'dim', 'keepdim'), {'keepdim': False})
    if op == 'logcumsumexp':
        return f'result = {target}({expression(v["input"])}, axis={v["dim"]!r})'
    x = v['input']
    axis, keepdims = (v['dim'], v['keepdim']) if x['shape'] else (None, False)
    return f'result = {target}({expression(x)}, axis={axis!r}, keepdims={keepdims!r})'


def linear(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    if op in ('ger', 'outer'):
        v = arguments(case, ('input', 'vec2'))
        same_dtype(v['input'], v['vec2'])
        return f'result = tf.multiply({expression(v["input"])}[:, None], {expression(v["vec2"])}[None, :])'
    if op == 'addcdiv':
        v = arguments(case, ('input', 'tensor1', 'tensor2', 'value'), {'value': 1})
        same_dtype(v['input'], v['tensor1'], v['tensor2'])
        return (f'x, y, z = {expression(v["input"])}, {expression(v["tensor1"])}, {expression(v["tensor2"])}\n'
                f'result = x + tf.constant({expression(v["value"])}, x.dtype) * tf.math.truediv(y, z)')
    if op == 'matrix_power':
        v = arguments(case, ('input', 'n'))
        n = v['n']
        require_int(n)
        lines = [f'base = {expression(v["input"])}']
        if n < 0:
            lines.append('base = tf.linalg.inv(base)')
        if n == -1 or n == 1:
            return '\n'.join([*lines, 'result = tf.identity(base)'])
        return '\n'.join([*lines, 'result = tf.eye(tf.shape(base)[-1], batch_shape=tf.shape(base)[:-2], dtype=base.dtype)',
                          f'exponent = {abs(n)}', 'while exponent:', '    if exponent % 2:',
                          '        result = tf.linalg.matmul(result, base)', '    exponent //= 2',
                          '    if exponent:', '        base = tf.linalg.matmul(base, base)'])
    a, b = {'addmm': ('mat1', 'mat2'), 'addbmm': ('batch1', 'batch2'),
            'addmv': ('mat', 'vec'), 'addr': ('vec1', 'vec2')}[op]
    v = arguments(case, ('input', a, b, 'beta', 'alpha'), {'beta': 1, 'alpha': 1})
    dtype = same_dtype(v['input'], v[a], v[b])
    product = {'addmm': 'tf.linalg.matmul(a, b)', 'addbmm': 'tf.reduce_sum(tf.linalg.matmul(a, b), axis=0)',
               'addmv': 'tf.linalg.matvec(a, b)', 'addr': 'tf.multiply(a[:, None], b[None, :])'}[op]
    lines = [f'a, b = {expression(v[a])}, {expression(v[b])}']
    # Widen low-bit integer kernels, then convert back after the same modular arithmetic.
    if dtype in ('uint8', 'int8', 'int16'):
        lines.append('a, b = tf.cast(a, tf.int32), tf.cast(b, tf.int32)')
    lines += [f'product = {product}', f'result = tf.constant({expression(v["alpha"])}, product.dtype) * product']
    if v['beta'] != 0:
        lines.append(f'result += tf.constant({expression(v["beta"])}, product.dtype) * tf.cast({expression(v["input"])}, product.dtype)')
    if dtype in ('uint8', 'int8', 'int16'):
        lines.append(f'result = tf.cast(result, tf.{dtype})')
    return '\n'.join(lines)


def require_int(value):
    if type(value) is not int:
        raise ValueError('This source argument must be a frozen integer.')


def index_or_shape(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    if op == 'broadcast_tensors':
        v = case['call_args']
        if case['call_kwargs'] or not v or not all(tensor_ref(x) for x in v):
            raise ValueError('Expected variadic frozen tensor inputs.')
        return (f'values = {expression(v)}\nshape = tf.shape(values[0])\n'
                'for x in values[1:]:\n    shape = tf.broadcast_dynamic_shape(shape, tf.shape(x))\n'
                'result = tuple(tf.broadcast_to(x, shape) for x in values)')
    if op == 'bucketize':
        v = arguments(case, ('input', 'boundaries', 'out_int32', 'right'), {'out_int32': False, 'right': False})
        boundaries = v['boundaries']
        x = v['input']
        dtype = same_dtype(x, boundaries) if tensor_ref(x) else same_dtype(boundaries)
        nodes = [f'limits = {expression(boundaries)}',
                 f'x = tf.convert_to_tensor({expression(x)}, dtype=tf.{dtype})']
        side = 'right' if v['right'] else 'left'
        indices = 'tf.int32' if v['out_int32'] else 'tf.int64'
        nodes.append(f'positions = {target}(limits, tf.reshape(x, [-1]), side={side!r}, out_type={indices})')
        return '\n'.join([*nodes, 'result = tf.reshape(positions, tf.shape(x))'])
    if op == 'take':
        v = arguments(case, ('input', 'index'))
        return (f'x = tf.reshape({expression(v["input"])}, [-1])\ni = {expression(v["index"])}\n'
                'i = tf.where(i < 0, i + tf.size(x, out_type=i.dtype), i)\nresult = tf.gather(x, i)')
    if op in ('tril_indices', 'triu_indices'):
        v = arguments(case, ('row', 'col', 'offset', 'dtype'), {'offset': 0, 'dtype': 'int64'})
        for key in ('row', 'col', 'offset'):
            require_int(v[key])
        dtype = str(v['dtype']).rsplit('.', 1)[-1]
        if dtype not in ('int32', 'int64'):
            raise ValueError('Unsupported triangular index dtype.')
        bound = f'tf.clip_by_value(r + {v["offset"]}, 0, {v["col"]})'
        if op == 'triu_indices':
            limits = [f'low = {bound}', f'high = tf.fill(tf.shape(r), tf.constant({v["col"]}, tf.int64))']
        else:
            limits = ['low = tf.zeros_like(r)', f'high = tf.clip_by_value(r + {v["offset"]} + 1, 0, {v["col"]})']
        return '\n'.join([f'r = tf.range({v["row"]}, dtype=tf.int64)', *limits,
                          'cols = tf.ragged.range(low, high).flat_values', 'rows = tf.repeat(r, high - low)',
                          f'result = tf.cast(tf.stack([rows, cols]), tf.{dtype})'])
    if op in ('view_as_complex', 'view_as_real'):
        x = arguments(case, ('input',))['input']
        if op == 'view_as_complex':
            if x['dtype'] not in ('float32', 'float64') or x['shape'][-1:] != [2]:
                raise ValueError('Complex view requires a float32/float64 tensor with a final pair axis.')
            return f'x = {expression(x)}\nresult = tf.complex(x[..., 0], x[..., 1])'
        return f'x = {expression(x)}\nresult = tf.stack([tf.math.real(x), tf.math.imag(x)], axis=-1)'
    x = arguments(case, ('input',))['input']
    value = expression(x)
    lines = [f'x = tf.reshape({value}, [-1])']
    if not x['dtype'].startswith(('float', 'bfloat')):
        return '\n'.join([*lines, 'result = tf.sort(x)[(tf.size(x) - 1) // 2]'])
    lines.append('valid = tf.logical_not(tf.math.is_nan(x))')
    if op == 'nanmedian':
        lines.append('x = tf.boolean_mask(x, valid)')
        condition = 'tf.size(x) > 0'
    else:
        condition = 'tf.logical_and(tf.size(x) > 0, tf.reduce_all(valid))'
    return '\n'.join([*lines, f'result = tf.cond({condition}, lambda: tf.sort(x)[(tf.size(x) - 1) // 2],',
                      '                 lambda: tf.constant(float("nan"), dtype=x.dtype))'])


def loss_or_norm(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    if op == 'layer_norm':
        v = arguments(case, ('input', 'normalized_shape', 'weight', 'bias', 'eps'),
                      {'weight': None, 'bias': None, 'eps': 1e-5})
        x, shape = v['input'], v['normalized_shape']
        shape = [shape] if isinstance(shape, int) else shape
        if not shape or x['shape'][-len(shape):] != shape:
            raise ValueError('Layer normalization shape differs from the frozen tensor suffix.')
        axes = list(range(-len(shape), 0))
        return (f'x = {expression(x)}\nmean, variance = tf.nn.moments(x, axes={axes!r}, keepdims=True)\n'
                f'result = tf.nn.batch_normalization(x, mean, variance, {expression(v["bias"])}, '
                f'{expression(v["weight"])}, {expression(v["eps"])})')
    v = arguments(case, ('input', 'target', 'size_average', 'reduce', 'reduction'),
                  {'size_average': None, 'reduce': None, 'reduction': 'mean'})
    same_dtype(v['input'], v['target'])
    a, b = expression(v['input']), expression(v['target'])
    reduction = v['reduction']
    if v['size_average'] is not None or v['reduce'] is not None:
        reduction = 'none' if v['reduce'] is False else 'sum' if v['size_average'] is False else 'mean'
    if reduction not in ('none', 'sum', 'mean'):
        raise ValueError('Unsupported loss reduction.')
    error = f'tf.math.squared_difference({a}, {b})' if op == 'mse_loss' else f'tf.math.abs({a} - {b})'
    return f'result = {error}' if reduction == 'none' else f'result = tf.reduce_{reduction}({error})'


def module(case, target):
    op = case['source_api'].rsplit('.', 1)[-1]
    x = case['forward_input']
    same_dtype(x)
    value = expression(x)
    state = case['module_state']
    if op == 'Embedding':
        v = arguments(case, ('num_embeddings', 'embedding_dim', 'padding_idx', 'max_norm'),
                      {'padding_idx': None, 'max_norm': None})
        weight = state.get('weight')
        if (v['max_norm'] is not None or set(state) != {'weight'}
                or weight['shape'] != [v['num_embeddings'], v['embedding_dim']]):
            raise ValueError('Embedding needs the frozen weight with an unmodified forward lookup.')
        return f'result = tf.gather({expression(weight)}, {value})'
    if state:
        raise ValueError('The stateless rule does not cover a frozen module state.')
    if op == 'Flatten':
        v = arguments(case, ('start_dim', 'end_dim'), {'start_dim': 1, 'end_dim': -1})
        rank = len(x['shape'])
        if not rank:
            return f'result = tf.reshape({value}, [1])'
        start, end = v['start_dim'], v['end_dim']
        if not (-rank <= start < rank and -rank <= end < rank and start % rank <= end % rank):
            raise ValueError('Flatten axes are outside the frozen rank.')
        start, end = start % rank, end % rank + 1
        return (f'x = {value}\nshape = tf.shape(x)\ncollapsed = tf.reduce_prod(shape[{start}:{end}])\n'
                f'result = tf.reshape(x, tf.concat([shape[:{start}], [collapsed], shape[{end}:]], axis=0))')
    if op == 'GELU':
        v = arguments(case, ('approximate',), {'approximate': 'none'})
        if v['approximate'] not in ('none', 'tanh'):
            raise ValueError('Unsupported GELU approximation.')
        return f'result = {target}({value}, approximate={v["approximate"] == "tanh"})'
    if op == 'CELU':
        v = arguments(case, ('alpha', 'inplace'), {'alpha': 1.0, 'inplace': False})
        if v['inplace']:
            raise ValueError('Explicit in-place updates need a separate binding.')
        return f'result = {target}({value}, alpha={expression(v["alpha"])})'
    if op in ('Hardsigmoid', 'Hardswish'):
        v = arguments(case, ('inplace',), {'inplace': False})
        if v['inplace']:
            raise ValueError('Explicit in-place updates need a separate binding.')
    else:
        arguments(case, ())
    return f'result = {target}({value})'


def functional_celu(case, target):
    v = arguments(case, ('input', 'alpha', 'inplace'), {'alpha': 1.0, 'inplace': False})
    if v['inplace']:
        raise ValueError('Explicit in-place updates need a separate binding.')
    return f'result = {target}({expression(v["input"])}, alpha={expression(v["alpha"])})'


def register(prefix, targets, builder):
    return {prefix + source: (target, builder) for source, target in targets.items()}


RULES = {
    **register('torch.', {
        'logaddexp': 'tf.experimental.numpy.logaddexp', 'logaddexp2': 'tf.experimental.numpy.logaddexp2',
        'log10': 'tf.experimental.numpy.log10', 'gcd': 'tf.experimental.numpy.gcd', 'fmod': 'tf.raw_ops.TruncateMod',
        'copysign': 'tf.bitwise.bitwise_or', 'signbit': 'tf.bitwise.bitwise_and', 'sgn': 'tf.math.sign',
        'frac': 'tf.math.floor', 'trunc': 'tf.math.floor', 'conj': 'tf.math.conj', 'numel': 'tf.raw_ops.Size',
        'logical_not': 'tf.math.logical_not', 'is_nonzero': 'tf.not_equal',
        'isneginf': 'tf.math.is_inf', 'isposinf': 'tf.math.is_inf',
    }, primitive),
    **register('torch.', {
        'logit': 'tf.math.log', 'polygamma': 'tf.math.polygamma',
        'logsumexp': 'tf.math.reduce_logsumexp', 'logcumsumexp': 'tf.math.cumulative_logsumexp',
    }, logarithms),
    **register('torch.', {
        'matrix_power': 'tf.linalg.matmul', 'addmm': 'tf.linalg.matmul', 'addbmm': 'tf.linalg.matmul',
        'addmv': 'tf.linalg.matvec', 'addr': 'tf.multiply', 'ger': 'tf.multiply', 'outer': 'tf.multiply',
        'addcdiv': 'tf.math.truediv',
    }, linear),
    **register('torch.', {
        'broadcast_tensors': 'tf.broadcast_to', 'bucketize': 'tf.searchsorted', 'take': 'tf.gather',
        'triu_indices': 'tf.ragged.range', 'tril_indices': 'tf.ragged.range', 'view_as_complex': 'tf.complex',
        'view_as_real': 'tf.stack', 'median': 'tf.sort', 'nanmedian': 'tf.sort',
    }, index_or_shape),
    **register('torch.nn.', {
        'GELU': 'tf.nn.gelu', 'SiLU': 'tf.nn.silu', 'Sigmoid': 'tf.math.sigmoid', 'Tanh': 'tf.math.tanh',
        'Hardsigmoid': 'tf.keras.activations.hard_sigmoid', 'Hardswish': 'tf.keras.activations.hard_silu',
        'CELU': 'tf.keras.activations.celu', 'Flatten': 'tf.reshape', 'Embedding': 'tf.gather',
    }, module),
    **register('torch.nn.functional.', {
        'mse_loss': 'tf.math.squared_difference', 'l1_loss': 'tf.math.abs', 'layer_norm': 'tf.nn.moments',
    }, loss_or_norm),
    'torch.nn.functional.celu': ('tf.keras.activations.celu', functional_celu),
}


def overlay(mapping):
    return {**mapping, **{source: target for source, (target, _) in RULES.items()}}


def aligned_code(case, target, docs):
    rule = RULES.get(case['source_api'])
    if rule is None:
        return native_code(case, target, docs)
    expected, build = rule
    if expected != target:
        raise ValueError('The native rule does not match the frozen overlay target.')
    return build(case, target)

