"""CrossProbe reverse API retrieval and Flash matching."""

from __future__ import annotations

import json
import re

from .model import ModelResponseError, object_response
from .retrieval import functional_summary, tokens

API_NAME = re.compile(r'(?:torch|tf)(?:\.[A-Za-z][A-Za-z_0-9]*)+')


def candidates(source, docs, limit=12):
    source_doc = docs.get(source)
    if source_doc is None:
        return []
    source_words = set(tokens(functional_summary(source_doc.get('doc', ''))))
    source_name = source.rsplit('.', 1)[-1].lower()
    name_words = set(tokens(source_name.replace('_', ' ')))
    ranked = []
    for api, doc in docs.items():
        if not api.startswith('tf.') or not API_NAME.fullmatch(api):
            continue
        name = api.rsplit('.', 1)[-1].lower()
        lexical = set(tokens(functional_summary(doc.get('doc', ''))))
        name_overlap = name_words & set(tokens(name.replace('_', ' ')))
        overlap = source_words & lexical
        score = 4 * (name == source_name) + len(name_overlap) + len(overlap) / max(1, len(source_words | lexical))
        if score:
            ranked.append((score, api))
    return [api for _, api in sorted(ranked, key=lambda r: (-r[0], r[1]))[:limit]]


def flash_match(source, docs, protocol, client, path):
    choices = candidates(source, docs)
    if not choices:
        return {'target_api': None, 'status': 'no_documentation_candidate'}
    context = {api: {'signature': docs[api].get('signature', ''), 'doc': docs[api]['doc'][:1100]}
               for api in [source, *choices]}
    prompt = ('Match the PyTorch source API to one documented TensorFlow semantic counterpart. '
              'Choose only from the supplied targets, or mark unsupported. Return a JSON object with '
              'target_api (string or null) and reason (string). Consider parameter and return semantics.\n'
              f'Source: {source}\nTargets: {json.dumps(choices)}\nDocs: {json.dumps(context, ensure_ascii=False)}')
    raw = client.ask(protocol['flash_matching_model'], [{'role': 'user', 'content': prompt}], path)
    try:
        response = object_response(raw)
        target = response['target_api']
        reason = response['reason']
        if not isinstance(reason, str) or (target is not None and target not in choices):
            raise ModelResponseError('Flash returned a target outside the retrieval list.')
    except (KeyError, ModelResponseError) as exc:
        return {'target_api': None, 'status': 'match_validation_failed', 'reason': str(exc), 'candidates': choices}
    return {'target_api': target, 'status': 'matched' if target else 'unsupported',
            'reason': reason, 'candidates': choices}


