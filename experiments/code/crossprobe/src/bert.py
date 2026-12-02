"""CrossProbe reconstruction with full Siamese BERT fine-tuning.

This is an independently specified reconstruction of undisclosed training, not
the authors' checkpoint. Training and calibration use reviewed same-name pairs
only. No CRAFT target mappings, migration outcomes or LLM calls are consumed.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

from .alignment import _description, save_json, sha256


def split_anchors(docs, anchor_data, seed=42):
    apis = docs.get("apis", docs)
    pairs = [p for p in anchor_data["pairs"] if p.get("reviewed") and p.get("approved")]
    parents = {p["tf_api"].split(".")[-1]: p["tf_api"].split(".")[-1] for p in pairs}
    def find(name):
        while parents[name] != name:
            parents[name] = parents[parents[name]]
            name = parents[name]
        return name
    seen = {}
    for p in pairs:
        name = p["tf_api"].split(".")[-1]
        if name != p["pytorch_api"].split(".")[-1]:
            raise ValueError("BERT training must use reviewed same-name pairs only")
        for api in [p["tf_api"], p["pytorch_api"]]:
            if api not in apis:
                raise ValueError("Reviewed API absent from frozen documentation")
            h = apis[api]["doc_sha256"]
            if h in seen:
                parents[find(name)] = find(seen[h])
            else:
                seen[h] = name
    groups = sorted({find(n) for n in parents})
    random.Random(seed).shuffle(groups)
    heldout = set(groups[:max(2, len(groups) // 5)])
    training, calibration = [], []
    pair_hashes = set()
    for p in pairs:
        pair_key = (apis[p["tf_api"]]["doc_sha256"], apis[p["pytorch_api"]]["doc_sha256"])
        if pair_key in pair_hashes:
            continue
        pair_hashes.add(pair_key)
        (calibration if find(p["tf_api"].split(".")[-1]) in heldout else training).append(dict(p, group=find(p["tf_api"].split(".")[-1])))
    if len(training) < 10 or len(calibration) < 3:
        raise ValueError("Too few independently reviewed description groups")
    return training, calibration


def _pool(model, tokens):
    import torch.nn.functional as F
    hidden = model(**tokens).last_hidden_state
    mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1), dim=1)


def _encode(model, tokenizer, texts, batch_size, max_length):
    import torch
    model.eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            vectors.append(_pool(model, tokens).cpu())
        if start % (batch_size * 20) == 0:
            print(f"V3 encode {start}/{len(texts)}", flush=True)
    return torch.cat(vectors)


def train(docs_path, anchors_path, output, encoder="bert-base-uncased", initial_embeddings=None):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    docs = json.loads(Path(docs_path).read_text(encoding="utf-8"))
    apis = docs.get("apis", docs)
    anchor_data = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    output = Path(output)
    if (output / "training_manifest.json").exists():
        raise ValueError("Use a fresh V3 output directory; do not overwrite a frozen checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    config = {"schema": 3, "mode": "paper_guided_full_siamese_bert_encoder_v3", "encoder": encoder,
              "encoder_finetuned": True, "original_checkpoint": False, "seed": 42, "epochs": 3,
              "batch_triplets": 4, "max_length": 96, "optimizer": "AdamW", "learning_rate": 2e-5,
              "weight_decay": 0.01, "warmup_fraction": 0.1, "gradient_clip_norm": 1.0,
              "loss": "hard_negative_cosine_triplet_margin0.2+0.1_positive_cosine",
              "negative_mining": "top10_frozen_BERT_cosine_other_reviewed_training_name_groups_round_robin",
              "split": "name_or_identical_source_or_target_doc_sha_union_80_20_seed42_exactdocpair_deduplicated",
              "descriptor_preprocessing": "first_functional_summary_paragraph_signature_RST_markup_removed_max600chars",
              "documentation_sha256": sha256(docs_path), "anchors_sha256": sha256(anchors_path),
              "training_python": sys.executable, "training_torch_version": str(torch.__version__)}
    save_json(output / "predeclared_training_config.json", config)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    training, calibration = split_anchors(docs, anchor_data)
    save_json(output / "split_pairs.json", {"training": training, "calibration": calibration})
    tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True)
    model = AutoModel.from_pretrained(encoder, local_files_only=True)
    names = sorted(apis)
    index = {n: i for i, n in enumerate(names)}
    texts = {n: _description(apis[n]) for n in names}
    if initial_embeddings:
        cache = np.load(initial_embeddings, allow_pickle=False)
        expected_corpus = hashlib.sha256(json.dumps([(n, texts[n]) for n in names], ensure_ascii=False).encode()).hexdigest()
        if str(cache["corpus_hash"]) != expected_corpus:
            raise ValueError("Frozen negative-mining embeddings do not match the descriptor corpus")
        initial = torch.from_numpy(cache["embeddings"])
        config["initial_embeddings_sha256"] = sha256(initial_embeddings)
    else:
        initial = _encode(model, tokenizer, [texts[n] for n in names], 16, 96)
    candidate_targets = sorted({p["pytorch_api"] for p in training})
    target_groups = {p["pytorch_api"]: p["group"] for p in training}
    hard = []
    for p in training:
        candidates = [t for t in candidate_targets if target_groups[t] != p["group"]]
        scores = initial[index[p["tf_api"]]] @ initial[[index[n] for n in candidates]].T
        top = scores.argsort(descending=True).tolist()[:10]
        hard.append([candidates[j] for j in top])
    save_json(output / "training_hard_negatives.json", [{"source_api": p["tf_api"], "target_api": p["pytorch_api"], "other_name_hard_negative_pool": negatives} for p, negatives in zip(training, hard)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = math.ceil(len(training) / 4) * 3
    schedule = get_linear_schedule_with_warmup(optimizer, math.ceil(0.1 * steps), steps)
    initial_probe = model.encoder.layer[0].attention.self.query.weight.detach().clone()
    losses = []
    step = 0
    for epoch in range(3):
        order = list(range(len(training)))
        random.Random(42 + epoch).shuffle(order)
        model.train()
        for start in range(0, len(order), 4):
            selected = order[start:start + 4]
            source_texts = [texts[training[i]["tf_api"]] for i in selected]
            target_texts = [texts[training[i]["pytorch_api"]] for i in selected]
            negative_texts = [texts[hard[i][epoch % len(hard[i])]] for i in selected]
            tokens = tokenizer(source_texts + target_texts + negative_texts, padding=True, truncation=True, max_length=96, return_tensors="pt")
            vectors = _pool(model, tokens)
            count = len(selected)
            source, target, negative = vectors[:count], vectors[count:2 * count], vectors[2 * count:]
            positive_cosine = (source * target).sum(1)
            negative_cosine = (source * negative).sum(1)
            loss = F.relu(0.2 + negative_cosine - positive_cosine).mean() + 0.1 * (1 - positive_cosine).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            record = {"epoch": epoch + 1, "step": step, "loss": float(loss.detach()), "positive_cosine": float(positive_cosine.detach().mean()), "negative_cosine": float(negative_cosine.detach().mean())}
            losses.append(record)
            if step % 10 == 0 or step == steps:
                print(json.dumps(record), flush=True)
    update = float((model.encoder.layer[0].attention.self.query.weight.detach() - initial_probe).norm())
    if not update > 0:
        raise RuntimeError("Full BERT encoder parameter update was not observed")
    model.eval()
    model.save_pretrained(output / "encoder", safe_serialization=True)
    tokenizer.save_pretrained(output / "encoder")
    # The final corpus vectors are produced by the trained encoder, never the
    # initial embedding cache used to choose training negatives.
    vectors = _encode(model, tokenizer, [texts[n] for n in names], 16, 96)
    np.savez_compressed(output / "trained_embeddings.npz", names=np.asarray(names), embeddings=vectors.numpy(), documentation_sha256=sha256(docs_path))
    target_names = [n for n in names if n.startswith("torch.")]
    target_vectors = vectors[[index[n] for n in target_names]]
    retrieval, cal_scores, labels = [], [], []
    for pair in calibration:
        scores = vectors[index[pair["tf_api"]]] @ target_vectors.T
        ranking = scores.argsort(descending=True).tolist()
        gold_name = pair["pytorch_api"].split(".")[-1]
        gold_hash = apis[pair["pytorch_api"]]["doc_sha256"]
        is_gold = lambda n: n.split(".")[-1] == gold_name or apis[n]["doc_sha256"] == gold_hash
        rank = next((j + 1 for j, i in enumerate(ranking) if is_gold(target_names[i])), None)
        gold_score = float(scores[target_names.index(pair["pytorch_api"])] )
        negatives = [i for i in ranking if not is_gold(target_names[i])][:3]
        cal_scores.append(gold_score)
        labels.append(1)
        for i in negatives:
            cal_scores.append(float(scores[i]))
            labels.append(0)
        retrieval.append({"source_api": pair["tf_api"], "known_analogous_target": pair["pytorch_api"], "name_group_rank": rank, "positive_score": gold_score,
                          "top5": [{"api": target_names[i], "cosine": float(scores[i])} for i in ranking[:5]],
                          "hard_negative_scores": [{"api": target_names[i], "cosine": float(scores[i])} for i in negatives]})
    def stats(threshold):
        pos = sum(s >= threshold and y == 1 for s, y in zip(cal_scores, labels)) / labels.count(1)
        neg = sum(s < threshold and y == 0 for s, y in zip(cal_scores, labels)) / labels.count(0)
        return {"threshold": threshold, "positive_acceptance": pos, "hard_negative_rejection": neg, "balanced_accuracy": (pos + neg) / 2}
    calibrated = max((stats(t) for t in [1.000001, 0.0] + cal_scores), key=lambda x: (x["balanced_accuracy"], x["threshold"]))
    manifest = dict(config, trained=True, encoder_parameter_update_l2=update,
                    approved_anchor_pairs=sum(p.get("approved", False) and p.get("reviewed", False) for p in anchor_data["pairs"]),
                    deduplicated_training_pairs=len(training), deduplicated_calibration_pairs=len(calibration),
                    training_names=sorted({p["tf_api"].split(".")[-1] for p in training}), calibration_names=sorted({p["tf_api"].split(".")[-1] for p in calibration}),
                    steps=steps, calibration=calibrated,
                    heldout_name_retrieval_top1=sum(p["name_group_rank"] == 1 for p in retrieval) / len(retrieval),
                    heldout_name_retrieval_top5=sum(p["name_group_rank"] is not None and p["name_group_rank"] <= 5 for p in retrieval) / len(retrieval),
                    checkpoint_files={str(p.relative_to(output)).replace("\\", "/"): sha256(p) for p in sorted((output / "encoder").iterdir()) if p.is_file()},
                    trained_embeddings_sha256=sha256(output / "trained_embeddings.npz"),
                    assumptions="Paper does not disclose encoder training loss, negatives, epochs, split, or threshold. This implementation uses a full fine-tuned Siamese BERT; original checkpoint is unavailable. Synthetic negative labels and name-based retrieval may undercount functional aliases.")
    save_json(output / "training_losses.json", losses)
    save_json(output / "heldout_name_retrieval.json", retrieval)
    save_json(output / "training_manifest.json", manifest)
    return manifest
