"""Prepare/freeze XAMT 2025 document matching without executing source tests.

No CRAFT target mappings or migration outcomes are read. The only method data
is a frozen independent public documentation snapshot and a real local SBERT
checkpoint. PyTorch is canonical as in the 2025 paper; results are inverted
into TF->PyTorch lookup entries for this experiment's fixed-source task.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .signatures import build_catalog, parse_parameters
from .matching import MatchingConfig, SentenceBertEncoder, match_apis


API_NAME = re.compile(r"(?:tf|torch)(?:\.[A-Za-z][A-Za-z_0-9]*)+")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _write(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def checkpoint_manifest(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Frozen Sentence-BERT checkpoint is missing: {directory}")
    files = {p.relative_to(directory).as_posix(): _sha(p)
             for p in sorted(directory.rglob("*")) if p.is_file()
             and not any(part.startswith(".") for part in p.relative_to(directory).parts)}
    if not any(name.endswith((".bin", ".safetensors")) for name in files):
        raise FileNotFoundError("Sentence-BERT checkpoint has no real weight file")
    for name in ["modules.json", "1_Pooling/config.json", "sentence_bert_config.json"]:
        if name not in files:
            raise FileNotFoundError(f"Incomplete frozen Sentence-BERT checkpoint: {name}")
    return files


class CachedEncoder:
    """Document-hash cache bound to the actual frozen model's file hashes."""
    def __init__(self, encoder: SentenceBertEncoder, path: Path, model_hash: str):
        self.encoder, self.path, self.model_hash = encoder, path, model_hash
        self.vectors: dict[str, list[float]] = {}
        self.producer = None
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("model_manifest_sha256") != model_hash:
                raise ValueError("Existing embedding cache belongs to a different model; retain it under a different name")
            if saved.get("producer") != "real_local_sentence_bert_attention_mask_mean_l2":
                raise ValueError("Embedding cache has no accepted real Sentence-BERT provenance")
            self.vectors = saved["vectors_by_text_sha256"]
            self.producer = saved.get("encoder")
            dimensions = set()
            for key, vector in self.vectors.items():
                if len(key) != 64 or not vector or not all(math.isfinite(float(x)) for x in vector):
                    raise ValueError("Corrupt embedding cache")
                if sum(float(x) ** 2 for x in vector) == 0:
                    raise ValueError("Zero vector in embedding cache")
                dimensions.add(len(vector))
            if len(dimensions) > 1:
                raise ValueError("Embedding cache contains mixed dimensions")

    def save(self):
        _write(self.path, {"schema_version": 1,
                           "producer": "real_local_sentence_bert_attention_mask_mean_l2",
                           "model_manifest_sha256": self.model_hash,
                           "encoder": self.producer or self.encoder.describe(),
                           "vectors_by_text_sha256": self.vectors})

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        keyed = [(hashlib.sha256(text.encode("utf-8")).hexdigest(), text) for text in texts]
        missing = dict((key, text) for key, text in keyed if key not in self.vectors)
        if missing:
            keys, values = list(missing), list(missing.values())
            vectors = self.encoder.encode(values)
            if len(vectors) != len(keys):
                raise ValueError("Actual Sentence-BERT encoder returned incomplete embeddings")
            self.vectors.update(zip(keys, vectors))
            self.producer = self.encoder.describe()
        return [self.vectors[key] for key, _ in keyed]


def prepare_forward(snapshot: Path, model_dir: Path, output: Path,
                    *, batch_size: int = 32) -> dict[str, Any]:
    snapshot, model_dir, data = (Path(path).resolve() for path in (snapshot, model_dir, output))
    catalog = build_catalog(snapshot)
    config = MatchingConfig()
    model_files = checkpoint_manifest(model_dir)
    model_hash = _hash_json(model_files)
    encoder = SentenceBertEncoder(model_dir, backend="auto", batch_size=batch_size)
    cached = CachedEncoder(encoder, data / "sbert_embeddings.json", model_hash)
    # Precompute each unique document once, independent of source seed tasks.
    descriptions = list(dict.fromkeys(row["description"] for row in
                                     catalog["references"] + catalog["candidates"] if row["description"].strip()))
    for start in range(0, len(descriptions), batch_size):
        cached.encode(descriptions[start:start + batch_size])
        cached.save()
    candidates_by_key = {(row["name"], row["variant"]): row for row in catalog["candidates"]}
    mapping: dict[str, list[dict[str, Any]]] = {}
    audits = []
    for reference in catalog["references"]:
        matched = match_apis(reference, catalog["candidates"], cached, config)
        # The complete frozen catalog plus the edit-distance formula reproduces
        # name rejections; store their deterministic hash/count rather than
        # duplicating an O(N*M) name table in human-readable JSON.
        rejected = [row for row in matched["audit"] if row["stage"] == "name_rejected"]
        matched["name_rejected_count"] = len(rejected)
        matched["name_rejected_records_sha256"] = _hash_json(rejected)
        matched["audit"] = [row for row in matched["audit"] if row["stage"] != "name_rejected"]
        audits.append(matched)
        for selected in matched["selected"]:
            candidate = candidates_by_key[(selected["target_name"], selected["target_variant"])]
            canonical = selected["parameter_alignment"]
            pair = {
                "source_api": candidate["name"], "target_api": reference["name"],
                "source_variant": candidate["variant"], "target_variant": reference["variant"],
                "parameter_mapping": {value: key for key, value in canonical.items()},
                "canonical_parameter_alignment": canonical,
                "source_parameters": selected["target_parameters"],
                "target_parameters": selected["reference_parameters"],
                "source_filtered_controls": selected["target_filtered_controls"],
                "target_filtered_controls": selected["reference_filtered_controls"],
                "name_similarity": selected["name_similarity"],
                "description_similarity": selected["description_similarity"],
                "parameter_similarity": selected["parameter_similarity"],
                "reference": reference, "candidate": candidate,
                "origin": "xamt_2025_three_stage_document_match_reconstruction",
            }
            mapping.setdefault(candidate["name"], []).append(pair)
    for pairs in mapping.values():
        pairs.sort(key=lambda row: (-row["description_similarity"], -row["name_similarity"],
                                    row["target_api"], row["source_variant"], row["target_variant"]))
    provenance = {
        "snapshot_path": str(snapshot), "snapshot_sha256": _sha(snapshot),
        "model_dir": str(model_dir), "model_files_sha256": model_files,
        "model_manifest_sha256": model_hash, "encoder": cached.producer or encoder.describe(),
        "catalog_sha256": _hash_json(catalog),
        "implementation_sha256": {name: _sha(Path(__file__).parent / name)
                                   for name in ["signatures.py", "matching.py", "matching_assets.py"]},
        "configuration": {"name_threshold": config.name_threshold, "relative_margin_threshold": .3,
                          "relative_margin_formula": "(s1-s2)/max(abs(s2),1e-12)", "top_k_apis": config.top_k,
                          "control_parameters": sorted(config.control_parameters),
                          "parameter_aliases": dict(config.parameter_aliases),
                          "torch_is_canonical": True, "unknown_types_reject": True,
                          "overload_variants_do_not_consume_extra_semantic_top_k_slots": True},
        "framework_versions": {"torch": catalog["torch_version"], "tensorflow": catalog["tensorflow_version"]},
        "craft_target_mapping_read": False, "source_cases_executed": False,
        "migration_candidates_executed": False, "model_api_requests": 0,
    }
    result = {"schema_version": 1, "method": "XAMT 2025 paper-completed fixed-source adapter",
              "direction": "tensorflow2pytorch",
              "mapping": mapping, "provenance": provenance,
              "counts": {"reference_signature_variants": len(catalog["references"]),
                         "candidate_signature_variants": len(catalog["candidates"]),
                         "opaque_apis": len(catalog["opaque_apis"]),
                         "matched_tf_apis": len(mapping), "matched_variant_pairs": sum(map(len, mapping.values()))}}
    _write(data / "xamt_catalog.json", catalog)
    _write(data / "xamt_matching.json", result)
    _write(data / "xamt_matching_audit.json", {"provenance": provenance, "reference_audits": audits,
                                               "opaque_apis": catalog["opaque_apis"]})
    return {"matching_path": str(data / "xamt_matching.json"),
            "audit_path": str(data / "xamt_matching_audit.json"), "counts": result["counts"],
            "model_manifest_sha256": model_hash, "provenance": provenance}


def prepare_reverse(snapshot, apis, model_dir, output, *, batch_size=32, verify_encoder=False):
    """Keep PyTorch as the reference and extend the catalog for source APIs."""
    snapshot, model_dir, output = (Path(path).resolve() for path in (snapshot, model_dir, output))
    docs = json.loads(snapshot.read_text(encoding='utf-8'))['apis']
    catalog = build_catalog(snapshot)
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
    model_files = checkpoint_manifest(model_dir)
    encoder = SentenceBertEncoder(model_dir, backend='transformers', batch_size=batch_size)
    cached = CachedEncoder(encoder, output / 'sbert_embeddings.json', _hash_json(model_files))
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
    result = {'mapping': mapping, 'audit': audits, 'model': 'all-MiniLM-L6-v2', 'model_files': model_files,
              'documentation_sha256': _sha(snapshot), 'fresh_encoder_check': proof,
              'direction': 'pytorch2tensorflow', 'reference_signature_count': len(references)}
    cached.save()
    path = output / 'xamt_matching.json'
    _write(path, result)
    return {'matching_path': str(path), 'reference_signature_count': len(references),
            'matched_source_apis': sum(bool(pairs) for pairs in mapping.values())}
