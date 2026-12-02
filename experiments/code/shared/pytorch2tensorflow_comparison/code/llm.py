"""Recorded matching/translation calls. Validation injects an offline response provider."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.crossprobe import extract_python

from .common import digest, read, write


class ModelResponseError(ValueError):
    pass


class Qwen:
    def __init__(self, protocol):
        from openai import OpenAI

        self.protocol = protocol
        key = os.environ.get(protocol['key_environment'])
        if not key:
            raise RuntimeError(f"Set {protocol['key_environment']} for this run's authorized model calls.")
        self.client = OpenAI(api_key=key, base_url=protocol['base_url'], max_retries=0,
                             timeout=protocol['request_timeout_seconds'])

    def ask(self, model, messages, path):
        path = Path(path)
        options = {'model': model, 'messages': messages, 'temperature': self.protocol['temperature'],
                   'max_tokens': self.protocol['max_output_tokens'],
                   'extra_body': {'enable_thinking': False}}
        fingerprint = digest(options)
        if path.is_file():
            saved = read(path)
            if saved['request_sha256'] != fingerprint:
                raise ValueError(f'Model request changed in a frozen run: {path}')
            if saved['status'] == 'completed':
                return saved['content']
            if saved['status'] == 'dispatched':
                raise RuntimeError(f'Reconcile the incomplete recorded model request before retrying: {path}')
        record = {'request_sha256': fingerprint, 'request': options, 'status': 'dispatched'}
        for attempt in range(self.protocol['transport_retries'] + 1):
            write(path, {**record, 'attempt': attempt + 1})
            try:
                response = self.client.chat.completions.create(**options)
            except Exception as exc:
                status = getattr(exc, 'status_code', None)
                write(path, {**record, 'status': 'request_error', 'http_status': status,
                             'error_type': type(exc).__name__, 'attempt': attempt + 1})
                transient = status in (408, 429, 500, 502, 503, 504)
                if not transient or attempt == self.protocol['transport_retries']:
                    raise RuntimeError(f'Model request failed ({type(exc).__name__}, HTTP {status}).') from None
                time.sleep(1)
                continue
            content = response.choices[0].message.content or ''
            write(path, {**record, 'status': 'completed', 'content': content,
                         'response_model': response.model,
                         'usage': response.usage.model_dump() if response.usage else None})
            return content


def translation_messages(case, source, api, docs, task, feedback=None):
    docs = docs or {}
    public_docs = {name: {'signature': docs.get(name, {}).get('signature', ''),
                          'doc': docs.get(name, {}).get('doc', '')[:4200]}
                   for name in (case['source_api'], api)}
    context = {k: case[k] for k in ('source_api', 'call_args', 'call_kwargs', 'module_state',
                                  'forward_input', 'forward_input_inferred', 'tensors')}
    text = (f'{task}\nMigrate the actual frozen PyTorch invocation to TensorFlow CPU. '
            f'The selected target API for this attempt is {api}. Preserve shape, dtype, values, '
            'parameter defaults, layout, output structure and applied boundary semantics. '
            'Use tensor(key) for every frozen input and module state buffer. The harness provides tensor(key). '
            'Return Python code only, with result assigned. Use native TensorFlow and never resample frozen '
            'inputs, execute PyTorch, access files, or replace the tested operation with a constant.\n'
            f'Frozen invocation: {json.dumps(context, ensure_ascii=False)}\n'
            f'Public API documentation: {json.dumps(public_docs, ensure_ascii=False)}\n'
            f'Source program:\n{source}\n')
    if feedback is not None:
        text += 'Previous attempt evidence:\n' + json.dumps(feedback, ensure_ascii=False)
    return [{'role': 'system', 'content': 'Produce one runnable native TensorFlow test.'},
            {'role': 'user', 'content': text}]


def python_response(text):
    try:
        code = extract_python(text)
    except (SyntaxError, ValueError) as exc:
        raise ModelResponseError(str(exc)) from exc
    if not code.strip():
        raise ModelResponseError('No TensorFlow code in the response.')
    return code


def object_response(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```') and '\n' in text:
        text = text.split('\n', 1)[1][:-3].strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelResponseError('Expected a JSON object from the matcher.') from exc
    if not isinstance(value, dict):
        raise ModelResponseError('Expected a JSON object from the matcher.')
    return value
