"""CRAFT's original scheduling with the refreshed native bindings and repair context."""
from __future__ import annotations

import ast

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code.craft_adapter import descendants
from experiments.pytorch2tensorflow_comparison.code.execution import diagnostic, execute
from experiments.pytorch2tensorflow_comparison.code.llm import python_response, translation_messages

from .bindings import aligned_code


def invocation_excerpt(source):
    """Show the actual PyTorch computation and module state setup without the loader."""
    excerpts = []
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef) or function.name not in ('call', 'build_module'):
            continue
        statements = []
        for node in function.body:
            if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'tensor' for x in node.targets):
                continue
            statements.append(ast.unparse(node))
        excerpts.append('\n'.join([f'# {function.name} (source evidence)', *statements]))
    return '\n\n'.join(excerpts)


def repair_messages(case, source, target, docs, feedback):
    task = (
        'CRAFT: repair this target invocation from the actual failure evidence. '
        'The TensorFlow 2.20 CPU harness runs the code at module level and supplies tensor(key). '
        'For example, assign x = tensor("v0") if the frozen manifest lists v0. '
        'Never redefine tensor or look up a frozen key in globals, locals, or an inputs dictionary. '
        'The source snippets are evidence of the invocation and state, and their return statements are inside the source functions. '
        'Assign result at module level in the target. '
        'For a missing API or unequal signatures, use documented TensorFlow primitives that implement the same computation. '
        'Honor frozen state, argument values, dtypes, dimensions and any explicit axis or layout conversion.'
    )
    messages = translation_messages(case, invocation_excerpt(source), target, docs, task, feedback)
    messages[0]['content'] += ' Return a top-level script that uses the supplied tensor(key).'
    return messages


def run(case, fixture, source_directory, method_dir, protocol, mapping, docs, client, requests):
    target = mapping.get(case['source_api'])
    if not target:
        return {'status': 'unmapped', 'executable': False}

    source = (fixture / 'source.py').read_text(encoding='utf-8')
    feedback, selected, matching = None, None, None
    history = []
    for index in range(protocol['craft_repair_bound'] + 1):
        try:
            if index == 0:
                body = aligned_code(case, target, docs)
            else:
                messages = repair_messages(case, source, target, docs, feedback)
                body = python_response(client.ask(protocol['migration_model'], messages,
                                                  requests / f'repair_{index:02d}.json'))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            feedback = {'status': 'candidate_unavailable', 'reason': str(exc)}
            history.append(feedback)
            continue
        directory = method_dir / f'migration_{index:02d}'
        execution = execute('tf', case, fixture, directory, protocol['execution_timeout_seconds'], body=body)
        compare = diagnostic(source_directory, directory, protocol)
        attempt = {'index': index, 'execution': execution, 'numeric_diagnostic': compare}
        history.append(attempt)
        if execution['executable'] and selected is None:
            selected = attempt
        if execution['executable'] and compare['agrees']:
            matching = attempt
            break
        feedback = {'target_error': execution.get('error'), 'diagnostic': compare, 'target_code': body}

    result = {'status': 'executed' if selected else 'migration_failed', 'executable': selected is not None,
              'target_api': target, 'selected': selected, 'attempts': history}
    if matching:
        result['descendants'] = descendants(case, fixture, method_dir, source, matching, target, protocol, client,
                                            requests, max(0, protocol['craft_fuzz_bound'] - matching['index']))
    return result

