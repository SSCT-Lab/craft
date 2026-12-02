"""Prepare checkpointed Flash or BERT matches for the selected direction."""

from pathlib import Path

from .alignment import _description, sha256
from .bert import _encode
from .flash import AlignmentResponseError, _record_name, propose
from .forward import normalize_api
from .io import read_json, write_json
from .retrieval import CandidateRetriever
from .reverse import API_NAME, flash_match


def flash_matches(apis, direction, docs, anchors, protocol, client, output):
    records = {}
    forward = direction == "tensorflow2pytorch"
    reviewed = {}
    if forward:
        for pair in anchors["pairs"]:
            if pair.get("reviewed") and pair.get("approved"):
                reviewed.setdefault(normalize_api(pair["tf_api"]), pair)
        retriever = CandidateRetriever(docs, anchors=anchors)
    for api in apis:
        path = output / "decisions" / _record_name(api)
        requests = output / "requests" / path.stem
        if path.is_file():
            records[api] = read_json(path)
            continue
        if forward:
            try:
                proposal = propose(api, retriever, docs["apis"], reviewed, client,
                                   protocol["flash_matching_model"], {}, requests)
            except AlignmentResponseError as exc:
                result = {"target_api": None, "status": "match_validation_failed", "reason": str(exc)}
            else:
                result = {"target_api": proposal["decision"]["principal_counterpart"],
                          "status": proposal["decision"]["status"], "proposal": proposal}
        else:
            result = flash_match(api, docs["apis"], protocol, client, requests / "proposal.json")
        write_json(path, result)
        records[api] = result
    return records


def bert_matches(apis, direction, docs, training_docs, anchors, model_dir):
    import numpy as np

    model_dir = Path(model_dir)
    manifest = read_json(model_dir / "training_manifest.json")
    checkpoint = manifest.get("checkpoint_files", {})
    vectors_path = model_dir / "trained_embeddings.npz"
    if (not checkpoint or not manifest.get("trained") or not manifest.get("encoder_finetuned")
            or manifest["documentation_sha256"] != sha256(training_docs)
            or manifest["anchors_sha256"] != sha256(anchors)
            or manifest["trained_embeddings_sha256"] != sha256(vectors_path)):
        raise ValueError("BERT model, documentation, and reviewed anchors must share one training manifest.")
    for name, digest in checkpoint.items():
        path = (model_dir / name).resolve()
        if not path.is_relative_to(model_dir.resolve()) or sha256(path) != digest:
            raise ValueError(f"BERT checkpoint file changed: {name}")
    docs = read_json(docs)["apis"]
    with np.load(vectors_path, allow_pickle=False) as archive:
        embeddings = dict(zip(archive["names"].tolist(), archive["embeddings"]))
    forward = direction == "tensorflow2pytorch"
    if not forward:
        missing = sorted(set(apis) & docs.keys() - embeddings.keys())
        if missing:
            import torch
            from transformers import AutoModel, AutoTokenizer

            torch.set_num_threads(1)
            encoder = model_dir / "encoder"
            model = AutoModel.from_pretrained(encoder, local_files_only=True, trust_remote_code=False)
            tokenizer = AutoTokenizer.from_pretrained(encoder, local_files_only=True, trust_remote_code=False)
            vectors = _encode(model, tokenizer, [_description(docs[name]) for name in missing],
                              batch_size=16, max_length=manifest["max_length"])
            embeddings.update(zip(missing, vectors.numpy()))
    prefix = "torch." if forward else "tf."
    targets = sorted(api for api in embeddings if api.startswith(prefix) and api in docs and API_NAME.fullmatch(api))
    if not targets:
        raise ValueError(f"No documented BERT target candidates under {prefix}")
    matrix = np.stack([embeddings[api] for api in targets])
    indices = {name: index for index, name in enumerate(targets)}
    source_field, target_field = ("tf_api", "pytorch_api") if forward else ("pytorch_api", "tf_api")
    reviewed = {}
    for pair in read_json(anchors)["pairs"]:
        if pair.get("reviewed") and pair.get("approved") and pair[target_field] in indices:
            preferred = reviewed.setdefault(pair[source_field], [])
            if pair[target_field] not in preferred:
                preferred.append(pair[target_field])
    threshold = manifest["calibration"]["threshold"]
    results = {}
    for api in apis:
        if api not in embeddings or api not in docs:
            results[api] = {"target_api": None, "status": "no_documentation_embedding"}
            continue
        preferred = reviewed.get(api)
        candidates = preferred if forward else sorted(preferred or ())
        pool = [indices[name] for name in candidates] if candidates else list(range(len(targets)))
        scores = matrix[pool] @ embeddings[api]
        best = int(scores.argmax())
        score = float(scores[best])
        target = targets[pool[best]]
        accepted = bool(preferred) or score >= threshold
        results[api] = {"target_api": target if accepted else None, "top_target": target,
                        "status": "matched" if accepted else "below_bert_threshold", "score": score,
                        "rule": "reviewed_same_name" if preferred else "bert_cosine"}
    return results, threshold
