"""CRAFT's legacy PT mapping with frozen bindings, native execution, repair and descendants."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from experiments.pytorch2tensorflow_comparison.code.common import (
    API_NAME, expression, sha, tensor_ref, tf_call, write,
)
from experiments.pytorch2tensorflow_comparison.code.execution import diagnostic, execute
from experiments.pytorch2tensorflow_comparison.code.llm import (
    ModelResponseError, object_response, python_response, translation_messages,
)

ALIASES = {
    'x': ('input', 'tensor', 'self', 'a'), 'y': ('other', 'b'),
    'input': ('x', 'tensor', 'self'), 'tensor': ('input', 'x', 'self'),
    'a': ('input', 'x', 'mat1'), 'b': ('other', 'y', 'mat2'),
    'values': ('tensors', 'input'), 'axis': ('dim', 'dims', 'axes'),
    'keepdims': ('keepdim', 'keep_dims'), 'shape': ('size', '*size'),
}
HARMLESS = {'out': (None,), 'requires_grad': (False, None), 'device': ('cpu', 'cpu:0', None),
            'layout': (None, 'torch.strided'), 'name': (None,)}


def read_mapping(path):
    mapping = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            source, target = row['pytorch-api'].strip(), row['tensorflow-api'].strip()
            mapping[source] = target if API_NAME.fullmatch(target) and target.startswith('tf.') else None
    return mapping


def bind(case, doc):
    import ast

    values = dict(case['call_kwargs'])
    try:
        signature = doc.get('signature', '')
        start = signature.index('(')
        # Runtime TF signatures are Python signatures. Strip the return annotation.
        signature = signature[start:].split(' ->', 1)[0]
        args = ast.parse('def f' + signature + ':\n    pass\n').body[0].args
    except (SyntaxError, ValueError):
        raise ValueError('TensorFlow signature is unavailable for native parameter alignment') from None
    if case['call_args'] or args.posonlyargs:
        raise ValueError('Non-keyword signature needs a specific CRAFT adaptation')
    bound, used = {}, set()
    optional = len(args.args) - len(args.defaults)
    parameters = [(a.arg, i < optional) for i, a in enumerate(args.args)]
    parameters += [(a.arg, default is None) for a, default in zip(args.kwonlyargs, args.kw_defaults)]
    for name, required in parameters:
        src = next((k for k in (name, *ALIASES.get(name, ())) if k in values and k not in used), None)
        if src is not None:
            bound[name] = values[src]
            used.add(src)
        elif required:
            if name == 'axis' and case['source_api'] == 'torch.cat':
                bound[name] = 0
            else:
                raise ValueError(f'Unbound TensorFlow parameter: {name}')
    for name in values.keys() - used:
        if values[name] not in HARMLESS.get(name, ()):
            raise ValueError(f'Unrepresented PyTorch parameter: {name}')
    return bound


def conv2d(case):
    v = case['call_kwargs']
    if set(v) - {'input', 'weight', 'bias', 'stride', 'padding', 'dilation', 'groups'}:
        raise ValueError('Convolution has unrepresented parameters')
    x, w = v['input'], v['weight']
    if not tensor_ref(x) or not tensor_ref(w) or len(x['shape']) not in (3, 4):
        raise ValueError('Convolution requires a frozen CHW or NCHW tensor and OIHW weights')
    rank3 = len(x['shape']) == 3

    def spatial(value):
        if isinstance(value, int):
            return [value, value]
        if isinstance(value, list) and len(value) == 2 and all(isinstance(i, int) for i in value):
            return value
        raise ValueError('Unsupported convolution spatial parameter')

    padding = v.get('padding', 0)
    lines = [f'x = {expression(x)}', f'w = tf.transpose({expression(w)}, [2, 3, 1, 0])']
    if rank3:
        lines.append('x = tf.expand_dims(x, 0)')
    lines.append('x = tf.transpose(x, [0, 2, 3, 1])')
    if padding in ('same', 'valid'):
        mode = padding.upper()
    else:
        ph, pw = spatial(padding)
        if ph or pw:
            lines.append(f'x = tf.pad(x, [[0, 0], [{ph}, {ph}], [{pw}, {pw}], [0, 0]])')
        mode = 'VALID'
    groups = v.get('groups', 1)
    strides, dilations = spatial(v.get('stride', 1)), spatial(v.get('dilation', 1))
    function = f'tf.nn.conv2d(a, b, strides={strides!r}, padding={mode!r}, dilations={dilations!r})'
    if groups == 1:
        lines += ['a, b = x, w', f'y = {function}']
    else:
        lines += [f'parts = zip(tf.split(x, {groups!r}, axis=-1), tf.split(w, {groups!r}, axis=-1))',
                  f'y = tf.concat([{function} for a, b in parts], axis=-1)']
    if v.get('bias') is not None:
        lines.append(f'y = tf.nn.bias_add(y, {expression(v["bias"])})')
    lines.append('result = tf.transpose(y, [0, 3, 1, 2])')
    if rank3:
        lines.append('result = tf.squeeze(result, axis=0)')
    return '\n'.join(lines)


def native_code(case, target, docs):
    api = case['source_api']
    if api in ('torch.conv2d', 'torch.nn.functional.conv2d') and target == 'tf.nn.conv2d':
        return conv2d(case)
    if case['module']:
        if api == 'torch.nn.ReLU' and target == 'tf.keras.layers.ReLU':
            if set(case['call_kwargs']) <= {'inplace'}:
                return f'result = {target}()({expression(case["forward_input"])})'
        if api == 'torch.nn.Linear' and target == 'tf.keras.layers.Dense':
            state = case['module_state']
            units = case['call_kwargs']['out_features']
            lines = [f'x = {expression(case["forward_input"])}',
                     f'layer = {target}({units!r}, use_bias={"bias" in state!r}, dtype=x.dtype)',
                     'layer.build(x.shape)', f'layer.kernel.assign(tf.transpose({expression(state["weight"])}))']
            if 'bias' in state:
                lines.append(f'layer.bias.assign({expression(state["bias"])})')
            return '\n'.join([*lines, 'result = layer(x)'])
        raise ValueError('Class migration requires aligning the frozen constructor, forward input and state')
    if api == 'torch.where' and target == 'tf.where' and len(case['call_args']) == 3:
        return 'result = ' + tf_call(target, case['call_args'], case['call_kwargs'])
    if api == 'torch.sum' and target == 'tf.reduce_sum':
        values = case['call_kwargs']
        if set(values) - {'input', 'dim', 'keepdim', 'dtype', 'out'} or values.get('out') is not None:
            raise ValueError('Unrepresented sum parameters')
        x = values['input']
        dtype = values.get('dtype')
        if dtype is None and (x['dtype'].startswith(('int', 'uint')) or x['dtype'] == 'bool'):
            dtype = 'int64'
        operand = expression(x)
        if dtype is not None:
            operand = f'tf.cast({operand}, tf.{dtype})'
        return f'result = tf.reduce_sum({operand}, axis={values.get("dim")!r}, keepdims={values.get("keepdim", False)!r})'
    if api == 'torch.add' and target == 'tf.add' and 'alpha' in case['call_kwargs']:
        rest = dict(case['call_kwargs'])
        alpha = rest.pop('alpha')
        bound = bind({**case, 'call_kwargs': rest}, docs.get(target, {}))
        x, y = expression(bound['x']), expression(bound['y'])
        return f'a, b = {x}, {y}\nresult = tf.add(a, tf.multiply(b, tf.cast({alpha!r}, b.dtype)))'
    return 'result = ' + tf_call(target, kwargs=bind(case, docs.get(target, {})))


def descendants(case, fixture, method_dir, source_code, selected, target, protocol, client, requests, count):
    evidence = []
    for i in range(count):
        if not case['tensors']:
            break
        dest = method_dir / f'fuzz_{i + 1:02d}'
        dest.mkdir()
        instructions = ('Propose one deterministic value mutation of a single listed frozen PyTorch '
                        'input tensor, keeping dtype and shape. Return JSON {"tensor":"v0",'
                        '"operation":"reverse"}. The operations are reverse and zero. '
                        'Select a non-state tensor. Metadata: ' + str(case['tensors']))
        raw = client.ask(protocol['migration_model'], [{'role': 'user', 'content': instructions}],
                         requests / f'fuzz_{i + 1:02d}.json')
        try:
            mutation = object_response(raw)
            key, operation = mutation.get('tensor'), mutation.get('operation')
            if (not isinstance(key, str) or key not in case['tensors'] or
                    case['tensors'][key]['role'].startswith('state.') or operation not in ('reverse', 'zero')):
                raise ModelResponseError('Expected a permitted mutation of a non-state frozen tensor.')
        except ModelResponseError as exc:
            evidence.append({'index': i + 1, 'status': 'invalid_mutation', 'reason': str(exc)})
            continue
        with np.load(fixture / 'inputs.npz', allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        a = arrays[key]
        arrays[key] = np.flip(a).copy() if operation == 'reverse' else np.zeros_like(a)
        np.savez_compressed(dest / 'inputs.npz', **arrays)
        (dest / 'source.py').write_text(source_code, encoding='utf-8')
        descendant = {**case, 'case_id': f"{case['case_id']}-fuzz-{i + 1:02d}", 'parent_case_id': case['case_id'],
                      'source_sha256': sha(dest / 'source.py'), 'inputs_sha256': sha(dest / 'inputs.npz')}
        write(dest / 'frozen_case.json', descendant)
        source_result = execute('torch', descendant, dest, dest / 'source', protocol['execution_timeout_seconds'])
        target_result = execute('tf', descendant, dest, dest / 'target', protocol['execution_timeout_seconds'],
                                body=Path(selected['execution']['code_path']).read_text(encoding='utf-8'))
        evidence.append({'index': i + 1, 'mutation': mutation, 'status': 'executed', 'target_api': target,
                         'source_executable': source_result['executable'], 'target_executable': target_result['executable'],
                         'numeric_diagnostic': diagnostic(dest / 'source', dest / 'target', protocol)})
    write(method_dir / 'descendants.json', evidence)
    return evidence


def run(case, fixture, source_directory, method_dir, protocol, mapping, docs, client, requests, *, fuzz=True):
    target = mapping.get(case['source_api'])
    if not target:
        return {'status': 'unmapped', 'executable': False}
    source = (fixture / 'source.py').read_text(encoding='utf-8')
    timeout = protocol['execution_timeout_seconds']
    feedback, selected, matching = None, None, None
    history = []
    for i in range((protocol['craft_repair_bound'] if client is not None else 0) + 1):
        try:
            if i == 0:
                body = native_code(case, target, docs)
            else:
                messages = translation_messages(case, source, target, docs,
                                                'CRAFT: repair the frozen target invocation using the evidence.', feedback)
                body = python_response(client.ask(protocol['migration_model'], messages, requests / f'repair_{i:02d}.json'))
        except (ValueError, KeyError, TypeError) as exc:
            feedback = {'status': 'candidate_unavailable', 'reason': str(exc)}
            history.append(feedback)
            continue
        directory = method_dir / f'migration_{i:02d}'
        execution = execute('tf', case, fixture, directory, timeout, body=body)
        compare = diagnostic(source_directory, directory, protocol)
        attempt = {'index': i, 'execution': execution, 'numeric_diagnostic': compare}
        history.append(attempt)
        if execution['executable'] and selected is None:
            selected = attempt
        if execution['executable'] and compare['agrees']:
            matching = attempt
            break
        feedback = {'target_error': execution.get('error'), 'diagnostic': compare, 'target_code': body}
    result = {'status': 'executed' if selected else 'migration_failed', 'executable': selected is not None,
              'target_api': target, 'selected': selected, 'attempts': history}
    if matching and fuzz and client is not None:
        result['descendants'] = descendants(case, fixture, method_dir, source, matching, target, protocol, client,
                                            requests, max(0, protocol['craft_fuzz_bound'] - matching['index']))
    return result
