"""Direction-specific CrossProbe Flash matching, BERT scoring and single-shot translation."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.candidate_retrieval import functional_summary, tokens
from experiments.pytorch2tensorflow_comparison.code.common import API_NAME, CP_FORWARD, read, sha, write
from experiments.pytorch2tensorflow_comparison.code.execution import diagnostic, execute
from experiments.pytorch2tensorflow_comparison.code.llm import (
    ModelResponseError, object_response, python_response, translation_messages,
)

DOCS = CP_FORWARD / 'data' / 'crossprobe_public_docs_v2.json'
BERT = CP_FORWARD / 'data' / 'alignment_encoder_v3'
ANCHORS = CP_FORWARD / 'data' / 'anchor_reviewed_v2.json'


def runtime_record(root, api):
    from experiments.pytorch2tensorflow_comparison.code.prepare_data import resolve

    if not API_NAME.fullmatch(api):
        return None
    try:
        symbol = resolve(root, api)
        text = inspect.getdoc(symbol)
        if not callable(symbol) or not text:
            return None
        try:
            signature = str(inspect.signature(symbol))
        except (TypeError, ValueError):
            signature = text.splitlines()[0] if '(' in text.splitlines()[0] else ''
        return {'api': api, 'signature': signature, 'doc': text[:32000],
                'kind': 'class' if isinstance(symbol, type) else 'callable',
                'definition_module': getattr(symbol, '__module__', '')}
    except (AttributeError, ImportError):
        return None


def prepare_docs(apis):
    import torch

    if DOCS.is_file():
        docs, parent_sha = read(DOCS), sha(DOCS)
    else:
        collector = CP_FORWARD / 'code' / 'alignment.py'
        seeds = CP_FORWARD.parents[1] / 'data' / 'tensorflow' / 'tf_test_cases.json'
        with tempfile.TemporaryDirectory(prefix='craft-api-docs-') as workspace:
            collected = Path(workspace) / 'public_docs.json'
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(collector), 'collect',
                            '--tf-apis', str(seeds), '--output', str(collected)], check=True)
            docs, parent_sha = read(collected), sha(collected)
    supplied = []
    for api in sorted(set(apis)):
        if api not in docs['apis']:
            record = runtime_record(torch, api)
            if record:
                docs['apis'][api] = record
                supplied.append(api)
    docs.update(parent_documentation_sha256=parent_sha, runtime_supplemented_pytorch_apis=supplied)
    return docs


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


def bert_match(apis, docs, extra_pool=None):
    manifest = read(BERT / 'training_manifest.json')
    vectors_path = BERT / 'trained_embeddings.npz'
    if (not manifest['encoder_finetuned'] or manifest['documentation_sha256'] != sha(DOCS)
            or manifest['anchors_sha256'] != sha(ANCHORS)
            or manifest['trained_embeddings_sha256'] != sha(vectors_path)):
        raise ValueError('Frozen BERT assets do not match their training manifest.')
    with np.load(vectors_path, allow_pickle=False) as archive:
        embeddings = dict(zip(archive['names'].tolist(), archive['embeddings']))
    embeddings.update(extra_pool or {})
    targets = sorted(api for api in embeddings if api.startswith('tf.') and api in docs and API_NAME.fullmatch(api))
    matrix = np.stack([embeddings[api] for api in targets])
    anchors = {}
    for pair in read(ANCHORS)['pairs']:
        if pair.get('reviewed') and pair.get('approved') and pair['tf_api'] in targets:
            anchors.setdefault(pair['pytorch_api'], []).append(pair['tf_api'])
    threshold = manifest['calibration']['threshold']
    indices = {name: i for i, name in enumerate(targets)}
    results = {}
    for api in sorted(apis):
        if api not in embeddings:
            results[api] = {'target_api': None, 'status': 'no_documentation_embedding'}
            continue
        pool = [indices[name] for name in sorted(set(anchors[api]))] if api in anchors else list(range(len(targets)))
        scores = matrix[pool] @ embeddings[api]
        best = int(scores.argmax())
        score = float(scores[best])
        target = targets[pool[best]]
        accepted = api in anchors or score >= threshold
        results[api] = {'target_api': target if accepted else None, 'top_target': target,
                        'status': 'matched' if accepted else 'below_bert_threshold', 'score': score,
                        'rule': 'reviewed_same_name' if api in anchors else 'bert_cosine_v3'}
    return {'mapping': results, 'checkpoint': 'local_finetuned_bert_v3', 'calibrated_threshold': threshold,
            'forward_calibration_reused': True, 'trained_embeddings_sha256': sha(vectors_path),
            'target_documentation_count': len(targets), 'semantic_quality_passed': None}


def run(case, fixture, source_directory, method_dir, protocol, decision, docs, client, requests):
    api = decision['target_api']
    if not api:
        return {'status': 'screened_out', 'executable': False, 'matching': decision}
    source = (fixture / 'source.py').read_text(encoding='utf-8')
    messages = translation_messages(case, source, api, docs,
                                    'CrossProbe: use the screened API and documentation for one translation.')
    raw = client.ask(protocol['migration_model'], messages, requests / 'translation.json')
    try:
        body = python_response(raw)
    except ModelResponseError as exc:
        return {'status': 'invalid_model_output', 'executable': False, 'matching': decision, 'error': str(exc)}
    target_directory = method_dir / 'translation'
    execution = execute('tf', case, fixture, target_directory, protocol['execution_timeout_seconds'], body=body)
    return {'status': execution['status'], 'executable': execution['executable'], 'target_api': api,
            'execution': execution, 'matching': decision,
            'numeric_diagnostic': diagnostic(source_directory, target_directory, protocol)}
