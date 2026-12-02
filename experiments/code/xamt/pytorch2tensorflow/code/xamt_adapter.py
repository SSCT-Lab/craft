"""XAMT uses its canonical PyTorch→TensorFlow correspondence direction in this track."""
from __future__ import annotations

from experiments.pytorch2tensorflow_comparison.code.common import tensor_ref, tf_call
from experiments.pytorch2tensorflow_comparison.code.execution import diagnostic, execute


class UnsupportedBinding(ValueError):
    pass


TRANSPORT_DEFAULTS = {'out': (None,), 'device': (None, 'cpu', 'cpu:0'),
                      'layout': (None, 'torch.strided'), 'requires_grad': (None, False),
                      'dtype': (None,), 'inplace': (None, False)}


def bind(case, pair):
    reference, candidate = pair['reference'], pair['candidate']
    values = dict(case['call_kwargs'])
    remaining = list(case['call_args'])
    for parameter in reference['parameters']:
        name = parameter['name']
        if parameter['kind'] == 'FORWARD' and case['module']:
            values[name] = case['forward_input']
        if parameter['kind'] == 'VAR_POSITIONAL' and remaining:
            values[name], remaining = remaining, []
        elif remaining and name not in values and parameter['kind'] in ('POSITIONAL_ONLY', 'POSITIONAL_OR_KEYWORD'):
            values[name] = remaining.pop(0)
    if remaining:
        raise UnsupportedBinding('Unrepresented source positional arguments.')
    if case['module_state']:
        raise UnsupportedBinding('No matched target binding for the frozen PyTorch module state.')
    reverse = {target: source for source, target in pair['parameter_alignment'].items()}
    args, kwargs, used = [], {}, set()
    if candidate['kind'] == 'class':
        raise UnsupportedBinding('Target class has no explicit forward parameter binding in the public signature.')
    for p in candidate['parameters']:
        target = p['name']
        if p['kind'] in ('VAR_POSITIONAL', 'VAR_KEYWORD'):
            continue
        source = reverse.get(target, target)
        if source in values and source not in used:
            value = values[source]
            if p['kind'] == 'POSITIONAL_ONLY':
                args.append(value)
            else:
                kwargs[target] = value
            used.add(source)
        elif p.get('required', True):
            if target == 'axis' and case['source_api'] == 'torch.cat':
                kwargs[target] = 0
            else:
                raise UnsupportedBinding(f'Missing required target parameter {target!r}.')
        elif p['kind'] == 'POSITIONAL_ONLY':
            raise UnsupportedBinding(f'Cannot skip optional positional-only target parameter {target!r}.')
    unbound = [k for k in values.keys() - used if values[k] not in TRANSPORT_DEFAULTS.get(k, ())]
    if unbound:
        raise UnsupportedBinding(f'Unrepresented explicit source parameters: {sorted(unbound)}')
    return 'result = ' + tf_call(candidate['name'], args, kwargs)


def run(case, fixture, source_directory, method_dir, protocol, pairs):
    if not pairs:
        return {'status': 'no_match', 'executable': False}
    errors = []
    for pair in pairs:
        try:
            body = bind(case, pair)
        except UnsupportedBinding as exc:
            errors.append({'candidate': pair['candidate']['name'], 'error': str(exc)})
            continue
        target_directory = method_dir / 'invocation'
        result = execute('tf', case, fixture, target_directory, protocol['execution_timeout_seconds'], body=body)
        return {'status': result['status'], 'executable': result['executable'], 'execution': result,
                'target_api': pair['candidate']['name'], 'matching': pair, 'binding_rejections': errors,
                'numeric_diagnostic': diagnostic(source_directory, target_directory, protocol)}
    return {'status': 'unsupported_binding', 'executable': False, 'binding_rejections': errors}
