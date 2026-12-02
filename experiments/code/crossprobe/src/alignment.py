"""Documentation-derived alignment and base embeddings."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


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


