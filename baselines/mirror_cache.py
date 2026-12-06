"""Local MirrorFuzz field-wise dense-cosine cache reconstruction, not author data.

Paper: arXiv:2510.15690v1, III-B Eq. 4. Keeps the pinned Mather.py consumer
unchanged. CLI embeds only using a local BGE-M3 model; no network/downloads.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .runtime import read_json, write_json, sha256

FRAMEWORKS = ("pytorch", "tensorflow")
FIELDS = {"name": "name", "para": "params", "desc": "desc"}
PROFILE = "mirrorfuzz-cache-reimpl-v1"


def api_name(name: str) -> bool:
    return isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", name) is not None


def validate_catalog(catalog: dict) -> None:
    if catalog.get("status") not in ("candidate", "frozen", "synthetic_fixture"):
        raise ValueError("Catalog status must be candidate, frozen or synthetic_fixture")
    if set(catalog["apis"]) != set(FRAMEWORKS):
        raise ValueError("This profile requires the explicit PyTorch/TensorFlow scope")
    for fw, rows in catalog["apis"].items():
        if not rows or len({r["name"] for r in rows}) != len(rows):
            raise ValueError("Each framework needs nonempty unique API names")
        for row in rows:
            if not api_name(row["name"]) or any(not isinstance(row.get(f), str) for f in FIELDS.values()):
                raise ValueError("API fields must be strings with a safe fully-qualified name")
            if not row["name"].startswith("torch." if fw == "pytorch" else "tf."):
                raise ValueError("API name does not match its framework")


def make_catalog(scope_path: Path, metadata_root: Path, output: Path) -> dict:
    """Collapse identical field triples; conflicting duplicates require row selection.

    `metadata_row_indices[framework][name]` is an optional explicit, zero-based
    selection in the frozen scope file. Its source file is hashed in the catalog.
    """
    scope = read_json(scope_path)
    if scope.get("status") not in ("candidate", "frozen") or set(scope["frameworks"]) != set(FRAMEWORKS):
        raise ValueError("Supply an explicit candidate/frozen scope with both frameworks")
    catalog = {"schema_version": 1, "status": scope["status"], "scope_sha256": sha256(scope_path),
               "metadata_sha256": {}, "selected_rows": {}, "apis": {},
               "policy": "exact names; collapse identical name/params/desc; conflicting rows require explicit selection"}
    for fw in FRAMEWORKS:
        path = metadata_root / fw / f"{fw}_api_list_jsons.json"
        rows = read_json(path)
        catalog["metadata_sha256"][fw] = sha256(path)
        catalog["apis"][fw], catalog["selected_rows"][fw] = [], {}
        names = scope["frameworks"][fw]
        if not isinstance(names, list) or len(set(names)) != len(names):
            raise ValueError("Scope names must be an explicit unique list")
        for name in names:
            if not api_name(name): raise ValueError("Invalid API name in scope")
            matches = [(i, {"name": r["api_name"], "params": r["parameters"], "desc": r["api_description"]})
                       for i, r in enumerate(rows) if r["api_name"] == name]
            if not matches: raise ValueError("API absent from metadata: " + name)
            selected = scope.get("metadata_row_indices", {}).get(fw, {}).get(name)
            if selected is not None:
                chosen = [r for i, r in matches if type(selected) is int and i == selected]
                if not chosen: raise ValueError("Invalid metadata row selection: " + name)
                row = chosen[0]
            else:
                if any(row != matches[0][1] for _, row in matches):
                    raise ValueError("Conflicting metadata needs metadata_row_indices: " + name)
                selected, row = matches[0]
            catalog["apis"][fw].append(row)
            catalog["selected_rows"][fw][name] = selected
    validate_catalog(catalog)
    if output.exists(): raise ValueError("Refuse to overwrite a catalog")
    write_json(output, catalog)
    return catalog


def build_cache(catalog_path: Path, output: Path, encode: Callable, *, model: dict,
                name_policy: str, max_scores: int = 10_000_000, fixture: bool = True) -> dict:
    """All ordered framework pairs and all 3 fields, including same-framework.

    Injected encoders default to fixture-only. The production CLI sets fixture
    false only after hashing and loading an explicit local BGE-M3 checkpoint.
    Empty fields have zero cosine; nonempty fields must yield finite nonzero
    vectors. Name normalization must be chosen explicitly, never guessed.
    """
    started = time.monotonic()
    catalog = read_json(catalog_path)
    validate_catalog(catalog)
    if name_policy not in ("full", "leaf"): raise ValueError("Choose name policy: full or leaf")
    if not fixture and (catalog["status"] not in ("candidate", "frozen") or model.get("id") != "BAAI/bge-m3"
                        or not model.get("files_sha256") or not model.get("revision")):
        raise ValueError("Real caches require a catalog and hashed BGE-M3 model")
    n = sum(len(rows) for rows in catalog["apis"].values())
    scores = 3 * n * n
    if type(max_scores) is not int or scores > max_scores:
        raise ValueError(f"Cache needs {scores} scores; explicitly increase --max-scores after resource review")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(catalog_path, output / "catalog.json")
    results = output / "results"
    write_json(results / "target_filtered.json", catalog["apis"])
    vectors = {}
    for field, key in FIELDS.items():
        texts = [row[key].split(".")[-1] if field == "name" and name_policy == "leaf" else row[key]
                 for fw in FRAMEWORKS for row in catalog["apis"][fw]]
        indices = [i for i, text in enumerate(texts) if text.strip()]
        if indices:
            dense = np.asarray(encode([texts[i] for i in indices]), dtype=np.float64)
            if dense.ndim != 2 or dense.shape[0] != len(indices) or dense.shape[1] == 0 or not np.isfinite(dense).all():
                raise ValueError("Encoder must return finite dense vectors, one per nonempty field")
            if not fixture and dense.shape[1] != 1024:
                raise ValueError("BGE-M3 production dense vectors must have 1024 dimensions")
            norms = np.linalg.norm(dense, axis=1)
            if not np.isfinite(norms).all() or (norms == 0).any(): raise ValueError("Nonempty field has a zero/invalid embedding")
            normalized = np.zeros((n, dense.shape[1]), dtype=np.float64)
            normalized[indices] = dense / norms[:, None]
        else:
            normalized = np.zeros((n, 1), dtype=np.float64)
        (output / "vectors").mkdir(exist_ok=True)
        offset = 0
        for fw in FRAMEWORKS:
            count = len(catalog["apis"][fw])
            vectors[fw, field] = normalized[offset:offset + count]
            np.save(output / "vectors" / f"{fw}_{field}.npy", vectors[fw, field], allow_pickle=False)
            offset += count
    for src in FRAMEWORKS:
        for dst in FRAMEWORKS:
            targets = catalog["apis"][dst]
            for field in FIELDS:
                for i, row in enumerate(catalog["apis"][src]):
                    values = np.clip(vectors[src, field][i] @ vectors[dst, field].T, -1, 1)
                    write_json(results / f"{src}_{field}" / dst / f"{row['name']}.json",
                               [{"API": target["name"], "similarity": float(score)} for target, score in zip(targets, values)])
    kind = "locally_generated_paper_cache" if catalog["status"] == "frozen" else "candidate_real_embeddings"
    manifest = {"schema_version": 1, "profile": PROFILE, "complete": True,
                "kind": "synthetic_fixture_not_benchmark" if fixture else kind,
                "original_paper_snapshot": False, "catalog_sha256": sha256(catalog_path),
                "scope_sha256": catalog.get("scope_sha256"), "model": model,
                "policies": {"name": name_policy, "empty_field": "zero_cosine", "metric": "dense_cosine_float64",
                             "pairs": "all_ordered_including_same_framework", "consumer": "unmodified_pinned_Mather.py"},
                "producer_sha256": sha256(Path(__file__)), "score_count": scores,
                "elapsed_seconds": time.monotonic() - started,
                "files_sha256": {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}}
    # A failed or interrupted build has no completion manifest and cannot stage.
    write_json(output / "cache_manifest.json", manifest)
    return manifest


def validate_cache(output: Path, *, for_run: bool = True, scope_path: Path | None = None) -> dict:
    manifest = read_json(output / "cache_manifest.json")
    if manifest.get("profile") != PROFILE or manifest.get("complete") is not True:
        raise ValueError("Incomplete/unrecognized local cache")
    if for_run and manifest.get("kind") == "candidate_real_embeddings":
        raise ValueError("Candidate scope must be audited before an experiment")
    if for_run and manifest.get("kind") != "locally_generated_paper_cache":
        raise ValueError("Synthetic fixture caches cannot be used for baseline runs")
    if manifest.get("producer_sha256") != sha256(Path(__file__)):
        raise ValueError("Cache builder changed; rebuild or explicitly audit a versioned builder")
    if for_run and (scope_path is None or sha256(scope_path) != manifest.get("scope_sha256")):
        raise ValueError("Cache scope differs from the experiment's frozen scope")
    files = manifest["files_sha256"]
    actual = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file() and p.name != "cache_manifest.json"}
    if set(files) != actual: raise ValueError("Cache file inventory differs")
    for relative, expected in files.items():
        p = output / relative
        if p.is_symlink() or not p.resolve().is_relative_to(output.resolve()) or sha256(p) != expected:
            raise ValueError("Cache hash/path mismatch: " + relative)
    catalog = read_json(output / "catalog.json")
    validate_catalog(catalog)
    if scope_path is not None:
        scope = read_json(scope_path)
        names = {fw: [row["name"] for row in catalog["apis"][fw]] for fw in FRAMEWORKS}
        if (scope.get("status") != catalog["status"] or scope.get("frameworks") != names
                or sha256(scope_path) != catalog.get("scope_sha256")
                or manifest.get("scope_sha256") != catalog.get("scope_sha256")):
            raise ValueError("Catalog contents disagree with supplied scope")
    if sha256(output / "catalog.json") != manifest["catalog_sha256"]:
        raise ValueError("Catalog digest mismatch")
    if for_run and (catalog["status"] != "frozen" or manifest["model"].get("id") != "BAAI/bge-m3"
                    or not manifest["model"].get("files_sha256")):
        raise ValueError("Need frozen catalog and real model provenance")
    if read_json(output / "results/target_filtered.json") != catalog["apis"]:
        raise ValueError("Consumer catalog differs")
    n = sum(len(rows) for rows in catalog["apis"].values())
    if manifest["score_count"] != 3 * n * n: raise ValueError("Incorrect score count")
    for src in FRAMEWORKS:
        for dst in FRAMEWORKS:
            targets = [r["name"] for r in catalog["apis"][dst]]
            for field in FIELDS:
                for row in catalog["apis"][src]:
                    rows = read_json(output / "results" / f"{src}_{field}" / dst / f"{row['name']}.json")
                    if [r["API"] for r in rows] != targets or any(type(r["similarity"]) not in (int, float)
                        or not np.isfinite(r["similarity"]) or not -1 <= r["similarity"] <= 1 for r in rows):
                        raise ValueError("Incomplete or invalid similarity row")
    return manifest


def transformers_dense(path: Path, device: str, batch_size: int, max_length: int):
    """BGE-M3 dense head: last-layer first token, no retrieval instruction."""
    import torch
    from transformers import AutoTokenizer, XLMRobertaModel
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, loading = XLMRobertaModel.from_pretrained(
        path, local_files_only=True, add_pooling_layer=False, output_loading_info=True)
    if loading["missing_keys"] or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError("Incomplete XLM-R checkpoint")
    model.to(device).eval()

    @torch.inference_mode()
    def encode(texts):
        # Group similar lengths to reduce padding, restore catalog order below.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        for offset in range(0, len(order), batch_size):
            indices = order[offset:offset + batch_size]
            tokens = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(device)
            vectors[indices] = model(**tokens).last_hidden_state[:, 0].cpu().numpy()
        return vectors
    return encode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cat = sub.add_parser("catalog")
    cat.add_argument("--scope", type=Path, required=True)
    cat.add_argument("--metadata-root", type=Path, required=True)
    cat.add_argument("--output", type=Path, required=True)
    build = sub.add_parser("build")
    build.add_argument("--catalog", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--model-path", type=Path, required=True)
    build.add_argument("--model-revision", required=True)
    build.add_argument("--device", required=True, help="Explicit embedding device, e.g. cpu or cuda:0")
    build.add_argument("--name-policy", choices=("full", "leaf"), required=True)
    build.add_argument("--batch-size", type=int, default=12)
    build.add_argument("--backend", choices=("flagembedding", "transformers-cls"), default="flagembedding")
    build.add_argument("--max-length", type=int, default=8192)
    build.add_argument("--max-scores", type=int, default=10_000_000)
    check = sub.add_parser("validate")
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--scope", type=Path, required=True)
    check.add_argument("--candidate", action="store_true", help="Validate a candidate cache for analysis")
    args = parser.parse_args()
    if args.action == "catalog":
        result = make_catalog(args.scope, args.metadata_root, args.output)
        print(json.dumps({"status": result["status"], "counts": {fw: len(v) for fw, v in result["apis"].items()}}))
    elif args.action == "validate":
        result = validate_cache(args.output, scope_path=args.scope, for_run=not args.candidate)
        if args.candidate and result["kind"] != "candidate_real_embeddings":
            raise ValueError("Expected a candidate cache with real embeddings")
        print(json.dumps({"profile": result["profile"], "score_count": result["score_count"]}))
    else:
        if not args.model_path.is_dir() or not re.fullmatch(r"[a-f0-9]{40}", args.model_revision):
            raise ValueError("Require a local model directory and exact 40-character revision")
        if args.batch_size < 1 or not 1 <= args.max_length <= 8192:
            raise ValueError("Invalid batch size/max length")
        # Fail on scope/resource/output errors before loading a large model.
        catalog = read_json(args.catalog)
        validate_catalog(catalog)
        if catalog["status"] not in ("candidate", "frozen") or args.output.exists():
            raise ValueError("Need a candidate or frozen catalog and a new output directory")
        if 3 * sum(len(v) for v in catalog["apis"].values()) ** 2 > args.max_scores:
            raise ValueError("Requested cache exceeds --max-scores")
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        hashes = {str(p.relative_to(args.model_path)): sha256(p) for p in sorted(args.model_path.rglob("*")) if p.is_file()}
        if not hashes or not any(p.endswith((".safetensors", ".bin")) for p in hashes):
            raise ValueError("Model has no checkpoint weights")
        started = time.monotonic()
        packages = ["torch", "numpy", "transformers", "tokenizers"]
        if args.backend == "transformers-cls":
            encode = transformers_dense(args.model_path, args.device, args.batch_size, args.max_length)
        else:
            packages.extend(["FlagEmbedding", "sentence-transformers"])
            from FlagEmbedding import BGEM3FlagModel
            model = BGEM3FlagModel(str(args.model_path.resolve()), use_fp16=False, devices=[args.device])
            def encode(texts):
                return model.encode(texts, batch_size=args.batch_size, max_length=args.max_length,
                                    return_dense=True, return_sparse=False, return_colbert_vecs=False)["dense_vecs"]
        info = {"id": "BAAI/bge-m3", "revision": args.model_revision, "files_sha256": hashes,
                "backend": args.backend, "use_fp16": False, "load_seconds": time.monotonic() - started,
                "max_length": args.max_length, "batch_size": args.batch_size,
                "device": args.device,
                "packages": {name: importlib.metadata.version(name) for name in packages}}
        result = build_cache(args.catalog, args.output, encode, model=info,
                             name_policy=args.name_policy, max_scores=args.max_scores, fixture=False)
        print(json.dumps({"profile": result["profile"], "score_count": result["score_count"], "kind": result["kind"]}))


if __name__ == "__main__":
    main()
