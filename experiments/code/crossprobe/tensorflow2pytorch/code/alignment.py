"""Reconstruct CrossProbe API alignment independently of CRAFT mappings.

The paper specifies same-name anchors, BERT training on their descriptions, and
cosine-based discovery of differently named APIs. It does not publish weights,
training negatives, hyperparameters or thresholds. This implementation freezes
the BERT encoder and trains a shared projection; all choices are recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import random
import re
import sys
from pathlib import Path
from typing import Any


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve(root: Any, name: str) -> Any:
    obj = root
    for token in name.split(".")[1:]:
        obj = getattr(obj, token)
    return obj


def _record(name: str, obj: Any) -> dict[str, Any] | None:
    if not callable(obj):
        return None
    doc = inspect.getdoc(obj) or ""
    if len(doc) < 30:
        return None
    module = getattr(obj, "__module__", "") or ""
    objclass = getattr(obj, "__objclass__", None)
    if name.startswith("torch."):
        import torch
        if inspect.isclass(obj):
            if not issubclass(obj, torch.nn.Module):
                return None  # dtype/Size/typing aliases are not operator APIs.
        elif not (module.startswith("torch") or (objclass and getattr(objclass, "__module__", "").startswith("torch"))):
            return None  # imported Python helpers, not a framework callable.
        # Some torch.__all__ C++ parser helpers have only a type signature, no
        # functional API documentation. They cannot serve as DL counterparts.
        if "\n" not in doc and re.match(r"[\w.]+\(", doc):
            return None
    try:
        signature = str(inspect.signature(obj))
    except (TypeError, ValueError):
        signature = doc.splitlines()[0] if "(" in doc.splitlines()[0] else ""
    return {"api": name, "doc": doc, "signature": signature, "kind": "class" if inspect.isclass(obj) else "callable", "definition_module": module, "doc_sha256": hashlib.sha256(doc.encode()).hexdigest()}


def collect_runtime_docs(source_apis: list[str] | None = None) -> dict[str, Any]:
    """Collect actual public runtime documentation; never read CRAFT target maps."""
    import tensorflow as tf
    import torch
    from crossprobe import normalize_api

    records: dict[str, Any] = {}
    errors = []
    # Include all these public modules for independent alignment anchors, plus
    # every source API in the frozen seed collection (no target answer labels).
    tf_modules = ["tf", "tf.math", "tf.linalg", "tf.nn", "tf.random", "tf.signal", "tf.image", "tf.sparse", "tf.bitwise", "tf.keras.layers", "tf.keras.losses", "tf.keras.optimizers"]
    torch_modules = ["torch", "torch.nn", "torch.nn.functional", "torch.linalg", "torch.fft", "torch.special", "torch.optim", "torch.Tensor"]
    candidates: dict[str, Any] = {}
    for prefix in tf_modules + torch_modules:
        framework = tf if prefix.startswith("tf") else torch
        try:
            module = _resolve(framework, prefix)
            for name in dir(module):
                if name.startswith("_"):
                    continue
                try:
                    obj = getattr(module, name)
                    if callable(obj):
                        candidates[prefix + "." + name] = obj
                except Exception:
                    continue
        except Exception as exc:
            errors.append({"api": prefix, "error": type(exc).__name__})
    for raw in source_apis or []:
        name = normalize_api(raw)
        try:
            candidates[name] = _resolve(tf, name)
        except Exception as exc:
            errors.append({"api": name, "error": type(exc).__name__})
    for name, obj in sorted(candidates.items()):
        record = _record(name, obj)
        if record:
            records[name] = record
    return {"schema": 1, "mode": "runtime_public_documentation", "tensorflow_version": tf.__version__, "torch_version": torch.__version__, "apis": records, "collection_errors": errors, "source_apis_requested": source_apis or []}


def candidate_anchors(documentation: dict[str, Any]) -> dict[str, Any]:
    apis = documentation.get("apis", documentation)
    targets: dict[str, list[str]] = {}
    for name, doc in apis.items():
        if name.startswith("torch."):
            targets.setdefault(name.split(".")[-1], []).append(name)
    candidates = []
    for name, doc in sorted(apis.items()):
        if not name.startswith("tf."):
            continue
        for target in sorted(targets.get(name.split(".")[-1], [])):
            target_doc = apis[target]
            if doc["kind"] != target_doc["kind"]:
                continue
            # Exact case-sensitive final-name match; namespace differences are
            # visible in the audit artifact, never hidden by a target gold map.
            candidates.append({"tf_api": name, "pytorch_api": target, "reviewed": False, "approved": False, "reason": "same_final_name_candidate_requires_documentation_review", "tf_summary": doc["doc"][:600], "pytorch_summary": target_doc["doc"][:600]})
    return {"schema": 1, "pairing_rule": "exact_case_sensitive_final_component", "manual_verification_required": True, "pairs": candidates}


def _description(doc: dict[str, Any]) -> str:
    # Functional summary only: source/target manuals have different signatures,
    # RST/LaTeX templates and formatting that otherwise dominate BERT pooling.
    text = doc["doc"]
    text = re.split(r"(?im)^\s*(?:Args|Arguments|Parameters|Returns|Examples|Example|Keyword Args)\s*:?\s*$", text)[0]
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if not paragraph or paragraph.startswith(("..", ">>>", "```")):
            continue
        if re.match(r"^(?:torch\.)?[A-Za-z_][\w.]*\([^\n]*\)\s*(?:->|$)", paragraph):
            continue
        paragraph = re.sub(r":[a-z]+:`([^`]+)`", r"\1", paragraph)
        paragraph = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", paragraph)
        paragraph = re.sub(r"<[^>]+>", " ", paragraph)
        paragraph = paragraph.replace("`", "").replace("**", "")
        if re.search(r"\b(?:Computes?|Returns?|Appl(?:y|ies)|Constructs?|Creates?|Converts?|Counts?|Performs?|Generates?|Solves?|Finds?|Alias|Rotate|Roll|Broadcast|Repeat|Reshapes?|Concatenates?|Splits?|Sorts?|Stacks?)\b", paragraph, re.I):
            paragraphs.append(paragraph)
            break
    return (paragraphs[0] if paragraphs else " ".join(text.split()))[:600]


def bert_embeddings(documentation: dict[str, Any], encoder: str, cache_path: str | Path | None = None, batch_size: int = 16, max_length: int = 128, threads: int = 4):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    apis = documentation.get("apis", documentation)
    names = sorted(apis)
    corpus_hash = hashlib.sha256(json.dumps([(n, _description(apis[n])) for n in names], ensure_ascii=False).encode()).hexdigest()
    if cache_path and Path(cache_path).exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["corpus_hash"]) == corpus_hash and str(cached["encoder"]) == encoder and int(cached["max_length"]) == max_length:
            return names, torch.from_numpy(cached["embeddings"]), corpus_hash
    torch.set_num_threads(threads)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    model = AutoModel.from_pretrained(encoder, local_files_only=True)
    model.eval()
    vectors = []
    for start in range(0, len(names), batch_size):
        texts = [_description(apis[n]) for n in names[start:start + batch_size]]
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=1).cpu())
        if start % (batch_size * 10) == 0:
            print(f"BERT descriptions {start}/{len(names)}", flush=True)
    result = torch.cat(vectors)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, embeddings=result.numpy(), corpus_hash=corpus_hash, encoder=encoder, max_length=max_length)
    return names, result, corpus_hash


def train_alignment(documentation_path: str | Path, anchors_path: str | Path, output: str | Path, encoder: str, seed: int = 42, epochs: int = 300, projection_dim: int = 768, max_length: int = 128) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    docs = json.loads(Path(documentation_path).read_text(encoding="utf-8"))
    anchor_data = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    anchors = [p for p in anchor_data["pairs"] if p.get("reviewed") and p.get("approved")]
    if len(anchors) < 10:
        raise ValueError("At least 10 manually reviewed and approved same-name description pairs are required")
    names, embeddings, corpus_hash = bert_embeddings(docs, encoder, output / "embeddings.npz", max_length=max_length)
    index = {n: i for i, n in enumerate(names)}
    for p in anchors:
        if p["tf_api"].split(".")[-1] != p["pytorch_api"].split(".")[-1]:
            raise ValueError("Alignment training anchors must come from same-name pairs, not benchmark gold mappings")
        if p["tf_api"] not in index or p["pytorch_api"] not in index:
            raise ValueError("Anchor API missing from frozen documentation")
    rng = random.Random(seed)
    all_names = sorted({p["tf_api"].split(".")[-1] for p in anchors})
    parents = {name: name for name in all_names}
    def find(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name
    docs_by_api = docs.get("apis", docs)
    hashes_seen = {}
    for pair in anchors:
        name = pair["tf_api"].split(".")[-1]
        for api in [pair["tf_api"], pair["pytorch_api"]]:
            content_hash = docs_by_api[api]["doc_sha256"]
            if content_hash in hashes_seen:
                parents[find(name)] = find(hashes_seen[content_hash])
            else:
                hashes_seen[content_hash] = name
    groups = sorted({find(name) for name in all_names})
    rng.shuffle(groups)
    calibration_groups = set(groups[:max(2, len(groups) // 5)])
    calibration = [p for p in anchors if find(p["tf_api"].split(".")[-1]) in calibration_groups]
    training = [p for p in anchors if find(p["tf_api"].split(".")[-1]) not in calibration_groups]
    if len(training) < 5 or len(calibration) < 2:
        raise ValueError("Insufficient distinct names for name-disjoint training/calibration split")

    def pairs_with_negatives(rows):
        result = []
        for pair in rows:
            source, target = pair["tf_api"], pair["pytorch_api"]
            result.append((index[source], index[target], 1.0))
            negative_targets = sorted({p["pytorch_api"] for p in rows if p["pytorch_api"].split(".")[-1] != target.split(".")[-1]})
            for negative in rng.sample(negative_targets, min(3, len(negative_targets))):
                result.append((index[source], index[negative], 0.0))
        return result

    train_pairs, cal_pairs = pairs_with_negatives(training), pairs_with_negatives(calibration)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    projection_dim = embeddings.shape[1]
    residual_scale = 0.1
    projection = torch.nn.Linear(embeddings.shape[1], projection_dim, bias=False)
    torch.nn.init.zeros_(projection.weight)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-3, weight_decay=1e-4)
    a = torch.tensor([p[0] for p in train_pairs])
    b = torch.tensor([p[1] for p in train_pairs])
    y = torch.tensor([p[2] for p in train_pairs])
    used = torch.unique(torch.cat([a, b]))
    local_index = torch.full((embeddings.shape[0],), -1, dtype=torch.long)
    local_index[used] = torch.arange(len(used))
    la, lb = local_index[a], local_index[b]
    train_embeddings = embeddings[used]
    positive_targets = {p[0]: p[1] for p in train_pairs if p[2] == 1}
    reference_positive_targets = local_index[torch.tensor([positive_targets[p[0]] for p in train_pairs if p[2] == 0])]
    base_scores = F.cosine_similarity(embeddings[a], embeddings[b], dim=1)
    losses = []
    for epoch in range(epochs):
        projection.train()
        projected = F.normalize(train_embeddings + residual_scale * projection(train_embeddings), dim=1)
        scores = (projected[la] * projected[lb]).sum(1)
        positive_reference = (projected[la[y == 0]] * projected[reference_positive_targets]).sum(1)
        ranking = F.relu(0.05 + scores[y == 0] - positive_reference).mean()
        positive_alignment = 0.2 * (1 - scores[y == 1]).mean()
        preserve_geometry = 2 * (scores - base_scores).square().mean()
        regularization = 0.001 * projection.weight.square().sum()
        loss = ranking + positive_alignment + preserve_geometry + regularization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch in {0, epochs - 1} or epoch % 50 == 0:
            losses.append({"epoch": epoch + 1, "loss": float(loss.detach())})
    projection.eval()
    with torch.no_grad():
        all_projected = F.normalize(embeddings + residual_scale * projection(embeddings), dim=1)
        cal_scores = (all_projected[[p[0] for p in cal_pairs]] * all_projected[[p[1] for p in cal_pairs]]).sum(1).tolist()
    labels = [p[2] for p in cal_pairs]
    thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99] + cal_scores
    def stats(threshold):
        tp = sum(s >= threshold and y == 1 for s, y in zip(cal_scores, labels))
        tn = sum(s < threshold and y == 0 for s, y in zip(cal_scores, labels))
        positives, negatives = labels.count(1.0), labels.count(0.0)
        return {"threshold": threshold, "positive_acceptance": tp / positives, "negative_rejection": tn / negatives, "balanced_accuracy": (tp / positives + tn / negatives) / 2}
    # On ties prefer the higher threshold, to avoid admitting weak counterparts.
    calibrated = max((stats(t) for t in thresholds), key=lambda d: (d["balanced_accuracy"], d["threshold"]))
    target_names = [n for n in names if n.startswith("torch.")]
    target_vectors = all_projected[[index[n] for n in target_names]]
    retrieval = []
    for pair in calibration:
        scores = all_projected[index[pair["tf_api"]]] @ target_vectors.T
        ranking = scores.argsort(descending=True).tolist()
        gold_name = pair["pytorch_api"].split(".")[-1]
        rank = next((i + 1 for i, j in enumerate(ranking) if target_names[j].split(".")[-1] == gold_name), None)
        retrieval.append({"source_api": pair["tf_api"], "known_analogous_target": pair["pytorch_api"], "name_group_rank": rank, "top5": [{"api": target_names[j], "cosine": float(scores[j])} for j in ranking[:5]]})
    metadata = {
        "schema": 2, "mode": "paper_guided_reconstruction_frozen_bert_regularized_residual_v2", "trained": True,
        "training_checkpoint_verified": True, "original_checkpoint": False,
        "encoder": encoder, "encoder_frozen": True, "pooling": "attention_masked_mean", "max_length": max_length,
        "training_python": sys.executable, "training_torch_version": str(torch.__version__),
        "projection_dim": projection_dim, "residual_scale": residual_scale, "seed": seed, "epochs": epochs, "optimizer": "AdamW", "learning_rate": 0.001,
        "weight_decay": 0.0001, "loss": "margin0.05_ranking+0.2_positive_cosine+2.0_similarity_distillation+0.001_weight_sum_squares", "synthetic_negatives_per_positive": 3,
        "descriptor_preprocessing": "first_functional_summary_paragraph_signature_RST_markup_removed_max600chars",
        "documentation_sha256": sha256(documentation_path), "anchors_sha256": sha256(anchors_path), "corpus_sha256": corpus_hash,
        "embeddings_sha256": sha256(output / "embeddings.npz"),
        "anchor_pairs": len(anchors), "training_pairs": len(training), "calibration_pairs": len(calibration),
        "training_names": sorted(n for n in all_names if find(n) not in calibration_groups), "calibration_names": sorted(n for n in all_names if find(n) in calibration_groups),
        "split_grouping": "union_by_same_final_name_or_identical_source_or_target_docstring_sha256",
        "calibration": calibrated, "losses": losses,
        "heldout_name_retrieval_top1": sum(p["name_group_rank"] == 1 for p in retrieval) / len(retrieval),
        "heldout_name_retrieval_top5": sum(p["name_group_rank"] is not None and p["name_group_rank"] <= 5 for p in retrieval) / len(retrieval),
        "assumptions": "Paper does not disclose encoder fine-tuning, projection, negatives, split, hyperparameters or threshold. These are reconstruction choices; calibration accuracy is not a semantic-equivalence benchmark result.",
    }
    torch.save({"weight": projection.weight.detach().cpu(), "metadata": metadata}, output / "projection.pt")
    metadata["checkpoint_sha256"] = sha256(output / "projection.pt")
    save_json(output / "training_manifest.json", metadata)
    save_json(output / "calibration_predictions.json", [{"source_api": names[a], "target_api": names[b], "label": y, "cosine": score} for (a, b, y), score in zip(cal_pairs, cal_scores)])
    save_json(output / "heldout_name_retrieval.json", retrieval)
    return metadata


def build_alignment(documentation_path: str | Path, model_dir: str | Path, output: str | Path, anchors_path: str | Path, source_apis: list[str] | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    docs = json.loads(Path(documentation_path).read_text(encoding="utf-8"))
    apis = docs.get("apis", docs)
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "training_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("trained") or manifest["documentation_sha256"] != sha256(documentation_path) or manifest["checkpoint_sha256"] != sha256(model_dir / "projection.pt") or manifest["anchors_sha256"] != sha256(anchors_path) or manifest.get("embeddings_sha256") != sha256(model_dir / "embeddings.npz"):
        raise ValueError("Trained alignment checkpoint and frozen documentation/anchor hashes must match")
    names, embeddings, _ = bert_embeddings(docs, manifest["encoder"], model_dir / "embeddings.npz", max_length=manifest["max_length"])
    checkpoint = torch.load(model_dir / "projection.pt", map_location="cpu", weights_only=True)
    projected = F.normalize(embeddings + manifest["residual_scale"] * F.linear(embeddings, checkpoint["weight"]), dim=1)
    index = {n: i for i, n in enumerate(names)}
    targets = [n for n in names if n.startswith("torch.")]
    source = source_apis or [n for n in names if n.startswith("tf.")]
    reviewed = json.loads(Path(anchors_path).read_text(encoding="utf-8"))["pairs"]
    named: dict[str, list[str]] = {}
    for p in reviewed:
        if p.get("reviewed") and p.get("approved"):
            named.setdefault(p["tf_api"], []).append(p["pytorch_api"])
    threshold = manifest["calibration"]["threshold"]
    rows, rejected = [], []
    for name in sorted(set(source)):
        if name not in index:
            rejected.append({"tf_api": name, "reason": "source_documentation_unavailable"})
            continue
        candidates = named.get(name) or targets
        scores = projected[index[name]] @ projected[[index[n] for n in candidates]].T
        best_i = int(scores.argmax())
        target, score = candidates[best_i], float(scores[best_i])
        if not named.get(name) and score < threshold:
            rejected.append({"tf_api": name, "reason": "description_similarity_below_calibrated_threshold", "top_target": target, "similarity": score})
            continue
        rows.append({"tf_api": name, "tf_doc": apis[name]["doc"], "pytorch_api": target, "pytorch_doc": apis[target]["doc"], "similarity": score, "method": "reviewed_same_name" if named.get(name) else "trained_bert_projection_cosine"})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tf_api", "tf_doc", "pytorch_api", "pytorch_doc", "similarity", "method"])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"schema": 1, "mode": "paper_guided_reconstructed_alignment", "training_checkpoint_verified": True, "original_checkpoint": False, "training_manifest_sha256": sha256(model_dir / "training_manifest.json"), "documentation_sha256": sha256(documentation_path), "anchors_sha256": sha256(anchors_path), "csv_sha256": sha256(output), "accepted": len(rows), "rejected": len(rejected), "source_count": len(set(source)), "threshold": threshold, "no_craft_mapping_access": True}
    save_json(output.with_suffix(".meta.json"), metadata)
    save_json(output.with_suffix(".rejected.json"), rejected)
    return metadata


def read_source_apis(path: str | Path | None) -> list[str] | None:
    if path is None:
        return None
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, list):
        return sorted({v if isinstance(v, str) else v.get("tf_api", v.get("source_api", "")) for v in value} - {""})
    if "test_cases" in value:
        return sorted(value["test_cases"])
    if "cases" in value:
        return sorted({v.get("tf_api", v.get("source_api", "")) for v in value["cases"]} - {""})
    if "apis" in value and isinstance(value["apis"], list):
        return sorted({v.get("tf_api", v.get("source_api", "")) if isinstance(v, dict) else v for v in value["apis"]} - {""})
    raise ValueError("Source API input must be a string list, CRAFT seed JSON, or cases manifest")


def main() -> None:
    p = argparse.ArgumentParser(__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect")
    collect.add_argument("--tf-apis")
    collect.add_argument("--output", required=True)
    anchors = commands.add_parser("anchors")
    anchors.add_argument("--docs", required=True)
    anchors.add_argument("--output", required=True)
    train = commands.add_parser("train")
    train.add_argument("--docs", required=True)
    train.add_argument("--anchors", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--encoder", default="bert-base-uncased")
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-length", type=int, default=128)
    build = commands.add_parser("build")
    build.add_argument("--docs", required=True)
    build.add_argument("--anchors", required=True)
    build.add_argument("--model-dir", required=True)
    build.add_argument("--tf-apis")
    build.add_argument("--output", required=True)
    args = p.parse_args()
    if args.command == "collect":
        result = collect_runtime_docs(read_source_apis(args.tf_apis))
        save_json(args.output, result)
        print(json.dumps({"documentation_records": len(result["apis"]), "errors": len(result["collection_errors"])}))
    elif args.command == "anchors":
        result = candidate_anchors(json.loads(Path(args.docs).read_text(encoding="utf-8")))
        save_json(args.output, result)
        print(json.dumps({"candidate_pairs": len(result["pairs"]), "reviewed": False}))
    elif args.command == "train":
        print(json.dumps(train_alignment(args.docs, args.anchors, args.output, args.encoder, args.seed, args.epochs, max_length=args.max_length), ensure_ascii=False))
    elif args.command == "build":
        print(json.dumps(build_alignment(args.docs, args.model_dir, args.output, args.anchors, read_source_apis(args.tf_apis))))


if __name__ == "__main__":
    main()
