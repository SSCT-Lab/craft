"""Build isolated PT→TF maps with the earlier, frozen BERT and XAMT models."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

from experiments.craft_vs_crossprobe.pytorch2tensorflow.code.crossprobe import BERT, bert_match

from .common import API_NAME, CP_FORWARD, XA_FORWARD, read, sha, write


def extra_bert_vectors(apis, docs):
    with np.load(BERT / 'trained_embeddings.npz', allow_pickle=False) as archive:
        missing = sorted(set(apis) & docs.keys() - set(archive['names'].tolist()))
    if not missing:
        return {}
    from transformers import AutoModel, AutoTokenizer

    sys.path.insert(0, str(CP_FORWARD / 'code'))
    try:
        from alignment import _description
        from alignment_encoder import _encode

        manifest = read(BERT / 'training_manifest.json')
        for name, expected in manifest['checkpoint_files'].items():
            if sha(BERT / name) != expected:
                raise ValueError(f'BERT checkpoint file changed: {name}')
        model_dir = BERT / 'encoder'
        model = AutoModel.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
        vectors = _encode(model, tokenizer, [_description(docs[name]) for name in missing],
                          batch_size=16, max_length=manifest['max_length'])
        return dict(zip(missing, vectors.numpy()))
    finally:
        sys.path.pop(0)


def xamt_matching(apis, documentation, verify_encoder=False):
    from experiments.craft_vs_xamt.tensorflow2pytorch.code.xamt_docs import build_catalog, parse_parameters
    from experiments.craft_vs_xamt.tensorflow2pytorch.code.xamt_matching import (
        MatchingConfig, SentenceBertEncoder, match_apis,
    )

    sys.path.insert(0, str(XA_FORWARD / 'code'))
    try:
        from prepare_matching import CachedEncoder, _hash_json, checkpoint_manifest
    finally:
        sys.path.pop(0)
    docs = read(documentation)['apis']
    catalog = build_catalog(documentation)
    references = [row for row in catalog['references'] if row['name'] in apis]
    known = {row['name'] for row in references}
    for name in sorted(apis - known):
        row = docs.get(name)
        if not row or row.get('kind') == 'class':
            continue
        for i, parameters in enumerate(parse_parameters(row)):
            references.append({'name': name, 'variant': i, 'description': row['doc'][:12000],
                               'parameters': parameters, 'framework': 'torch', 'kind': row['kind']})
    targets = [row for row in catalog['candidates'] if API_NAME.fullmatch(row['name'])]
    candidates = {(row['name'], row['variant']): row for row in targets}
    model_dir = XA_FORWARD / 'models' / 'all-MiniLM-L6-v2'
    model_files = checkpoint_manifest(model_dir)
    encoder = SentenceBertEncoder(model_dir, backend='transformers')
    cached = CachedEncoder(encoder, XA_FORWARD / 'data' / 'sbert_embeddings.json', _hash_json(model_files))
    proof = None
    if verify_encoder and references:
        description = references[0]['description']
        fresh = np.asarray(encoder.encode([description])[0])
        prior = np.asarray(cached.encode([description])[0])
        if not np.allclose(fresh, prior, rtol=1e-4, atol=1e-5):
            raise ValueError('Local SBERT reproduction does not agree with the frozen cached embedding.')
        proof = {'api': references[0]['name'], 'max_abs_delta': float(np.max(np.abs(fresh - prior)))}
    mapping, audits = {api: [] for api in sorted(apis)}, []
    for reference in references:
        result = match_apis(reference, targets, cached, MatchingConfig())
        for match in result['selected']:
            candidate = candidates[(match['target_name'], match['target_variant'])]
            mapping[reference['name']].append({'reference': reference, 'candidate': candidate,
                                              'parameter_alignment': match['parameter_alignment'],
                                              'name_similarity': match['name_similarity'],
                                              'description_similarity': match['description_similarity']})
        audits.append({**{k: v for k, v in result.items() if k != 'audit'},
                       'audit': [r for r in result['audit'] if r['stage'] != 'name_rejected']})
    for pairs in mapping.values():
        pairs.sort(key=lambda pair: (-pair['description_similarity'], -pair['name_similarity'],
                                     pair['candidate']['name'], pair['candidate']['variant']))
    return {'mapping': mapping, 'audit': audits, 'model': 'all-MiniLM-L6-v2', 'model_files': model_files,
            'documentation_sha256': sha(documentation), 'fresh_encoder_check': proof,
            'direction': 'pytorch2tensorflow', 'reference_signature_count': len(references)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['crossprobe_bert', 'xamt'])
    parser.add_argument('documentation', type=Path)
    parser.add_argument('source_apis', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify-encoder', action='store_true')
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0')
    import torch

    torch.set_num_threads(1)
    apis = set(read(args.source_apis))
    if args.method == 'crossprobe_bert':
        docs = read(args.documentation)['apis']
        result = bert_match(apis, docs, extra_bert_vectors(apis, docs))
    else:
        result = xamt_matching(apis, args.documentation, verify_encoder=args.verify_encoder)
    result['documentation_sha256'] = sha(args.documentation)
    write(args.output, result)


if __name__ == '__main__':
    main()
