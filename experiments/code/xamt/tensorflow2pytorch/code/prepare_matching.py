"""Prepare/freeze XAMT 2025 document matching without executing source tests.

No CRAFT target mappings or migration outcomes are read. The only method data
is a frozen independent public documentation snapshot and a real local SBERT
checkpoint. PyTorch is canonical as in the 2025 paper; results are inverted
into TF->PyTorch lookup entries for this experiment's fixed-source task.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

from xamt_docs import build_catalog
from xamt_matching import MatchingConfig, SentenceBertEncoder, match_apis


ROOT = Path(__file__).resolve().parents[1]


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


def prepare(root: Path | str = ROOT, model_dir: Path | str | None = None,
            *, batch_size: int = 32) -> dict[str, Any]:
    root = Path(root).resolve()
    model_dir = Path(model_dir or root / "models" / "all-MiniLM-L6-v2").resolve()
    snapshot = root / "data_public_docs.snapshot.json"
    if not snapshot.exists():
        raise FileNotFoundError(f"Frozen independent public documentation is missing: {snapshot}")
    data = root / "data"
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
                                   for name in ["xamt_docs.py", "xamt_matching.py", "prepare_matching.py"]},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    result = prepare(args.root, args.model_dir, batch_size=args.batch_size)
    print(json.dumps({key: value for key, value in result.items() if key != "provenance"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
