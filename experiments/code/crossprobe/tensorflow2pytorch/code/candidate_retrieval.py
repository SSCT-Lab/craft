"""Documentation-only candidate retrieval for the approximate CrossProbe V4.

This is a candidate generator, not an equivalence oracle. It resolves alias
documentation, retains API names, ranks lexical operation evidence and optional
bounded BERT cosine, and returns evidence for a separate semantic decision. It
never reads CRAFT target mappings, execution logs or benchmark answers.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
from pathlib import Path


STOP = set("a an the is are be being been this that these those of to for from by as at on in with and or if it its into over which when where than also see note example examples args arguments returns return returned input inputs tensor tensors output outputs function operation optional specified following each given using used can must will has have whether more same new all along value values number numbers".split())
SYNONYMS = {
    "eq": "equal", "equality": "equal", "equals": "equal", "equalities": "equal",
    "ne": "unequal", "not_equal": "unequal", "neq": "unequal",
    "lt": "less", "le": "less", "gt": "greater", "ge": "greater",
    "dim": "axis", "dims": "axis", "dimension": "axis", "dimensions": "axis", "axes": "axis",
    "types": "dtype", "type": "dtype", "datatype": "dtype", "datatypes": "dtype", "dtypes": "dtype",
    "cast": "convert", "casts": "convert", "casting": "convert", "conversion": "convert", "converted": "convert", "converts": "convert",
    "concatenate": "concat", "concatenates": "concat", "concatenation": "concat", "cat": "concat",
    "reduces": "reduce", "reducing": "reduce", "reduction": "reduce",
    "summation": "sum", "sums": "sum", "summed": "sum", "addition": "add",
    "multiply": "mul", "multiplies": "mul", "multiplication": "mul", "multiplied": "mul",
    "maximum": "max", "maxima": "max", "minimum": "min", "minima": "min",
    "average": "mean", "averages": "mean", "averaging": "mean",
    "indices": "index", "indexes": "index", "indexing": "index", "indexed": "index",
    "gathers": "gather", "gathering": "gather", "selects": "select", "selection": "select",
    "repeat": "repeat", "repeats": "repeat", "repeated": "repeat", "repeating": "repeat", "repetition": "repeat",
    "elements": "element", "elementwise": "elementwise", "element-wise": "elementwise",
    "permutation": "permute", "permutes": "permute", "permuting": "permute", "transpose": "permute", "transposes": "permute", "transposed": "permute",
    "reshape": "reshape", "reshapes": "reshape", "reshaping": "reshape",
    "bitcast": "reinterpret", "reinterprets": "reinterpret", "reinterpretation": "reinterpret", "interpreting": "reinterpret",
    "pooling": "pool", "pools": "pool", "convolution": "conv", "convolutions": "conv",
    "magnitude": "abs", "absolute": "abs", "relu": "relu", "rectified": "relu",
    "clip": "clamp", "clips": "clamp", "clipping": "clamp", "clamps": "clamp", "clamped": "clamp",
    "softmax": "softmax", "normalization": "normalize", "normalized": "normalize", "normalizes": "normalize",
    "integers": "integer", "int": "integer", "long": "integer", "bool": "boolean", "booleans": "boolean",
    "arange": "range", "interleave": "interleave", "interleaves": "interleave",
    "string": "string", "strings": "string", "sparse": "sparse",
}
HELPER_NAMES = {
    "Module", "ModuleList", "ModuleDict", "Sequential", "Parameter", "ParameterList", "ParameterDict",
    "Optimizer", "RemovableHandle", "ArgumentSpec", "CompleteArgumentSpec", "ScriptClass", "ScriptModule",
    "device", "dtype", "Size", "TensorType", "Generator", "get_default_dtype", "set_default_dtype",
    "set_printoptions", "get_num_threads", "set_num_threads", "set_num_interop_threads", "set_default_device",
    "can_cast", "finfo", "iinfo", "typename", "is_storage",
    "module_load", "swap_tensors",
}


def _load(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text(encoding="utf-8-sig"))
    return value


def _clean(text):
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r":[\w:]+:`([^`]+)`", r" \1 ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r" \1 ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("element-wise", "elementwise")
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return text


def tokens(text):
    result = []
    for raw in re.findall(r"[A-Za-z]+\d*d?", _clean(text).lower()):
        if raw in {"tf", "tensorflow", "torch", "numpy", "np", "self", "attr", "func", "meth", "math", "rst", "class"}:
            continue
        token = SYNONYMS.get(raw, raw)
        if token not in STOP and len(token) > 1:
            result.append(token)
    return result


def _name_tokens(api):
    return set(tokens(api.split(".")[-1]))


def functional_summary(doc):
    """Keep operational paragraphs; skip overloaded signatures and boilerplate."""
    paragraphs = []
    for para in re.split(r"\n\s*\n", doc):
        para = " ".join(para.split())
        if not para or para.startswith((">>>", "..", "```")):
            continue
        if re.match(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\([^\n]*\)\s*(?:->|$)", para):
            continue
        if re.match(r"^(Args|Arguments|Parameters|Keyword Args|Example|Examples|Returns)\s*:", para, re.I):
            continue
        paragraphs.append(para)
        if len(" ".join(paragraphs)) >= 1200:
            break
    return " ".join(paragraphs)[:1600] or " ".join(doc.split())[:1600]


def first_description(doc):
    """The first actual operation paragraph, excluding signatures and examples."""
    for para in re.split(r"\n\s*\n", doc):
        para = " ".join(para.split())
        if not para or para.startswith((">>>", "..", "```")):
            continue
        if re.match(r"^(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*\([^\n]*\)\s*(?:->|$)", para):
            continue
        if re.match(r"^(Args|Arguments|Parameters|Keyword Args|Example|Examples|Returns)\s*:", para, re.I):
            continue
        return para
    return ""


def _alias_reference(doc, api, apis):
    match = re.search(r"\bAlias\s+(?:for|of)\s+(?::(?:func|meth|class):)?`?([~\w.]+)", doc, re.I)
    if not match:
        # Method docstrings often contain just a signature and 'See torch.foo',
        # not 'Alias of'. Resolve only these short forwarding descriptions.
        body = functional_summary(doc)
        if body.startswith("See ") and len(body) < 250:
            match = re.search(r"\bSee\s+(?::(?:func|meth|class):)?`?([~\w.]+)", body, re.I)
    if not match:
        return None
    name = match.group(1).lstrip("~").rstrip(".")
    candidates = [name, "torch." + name, api.rsplit(".", 1)[0] + "." + name]
    return next((candidate for candidate in candidates if candidate in apis and candidate != api), None)


def _operator_candidate(api, record):
    if not api.startswith("torch.") or any(part.startswith("_") for part in api.split(".")):
        return False
    if api.rsplit(".", 1)[-1] in HELPER_NAMES:
        return False
    if api.rsplit(".", 1)[-1].startswith("sym_"):
        return False  # symbolic shape/parser helpers, not tensor operator tests.
    doc = record.get("doc", record.get("documentation", ""))
    if len(doc) < 30:
        return False
    if "\n" not in doc and re.match(r"[\w.]+\(", doc):
        return False
    module = record.get("definition_module", "")
    if module and not module.startswith("torch"):
        return False
    if record.get("kind") == "class" and not api.startswith(("torch.nn.", "torch.optim.")):
        return False
    return True


def _domain(api, summary):
    text = " ".join(tokens(summary[:800]))
    name = api.lower()
    domains = set()
    if ".linalg." in name or re.search(r"\b(eigen|cholesky|determinant|singular|least.squares|pseudoinverse)\b", text):
        domains.add("linalg")
    if any(x in name for x in [".signal.", ".fft.", "fft", "window"]) or "fourier" in text:
        domains.add("signal")
    if ".sparse." in name or "sparse" in text:
        domains.add("sparse")
    if ".strings." in name or "string" in text:
        domains.add("string")
    if any(x in name for x in ["conv", "pool", "batch_norm", "layer_norm", "dropout"]) or "neural" in text:
        domains.add("neural")
    if re.search(r"\b(dtype|convert|reinterpret)\b", text) and ("convert" in text or "reinterpret" in text):
        domains.add("dtype")
    if any(x in name for x in ["random", "rand", "normal", "uniform", "bernoulli"]):
        domains.add("random")
    return domains


def _concepts(api, summary, doc):
    # Parameter notes and examples may discuss *other* operations. They must
    # not redefine the operation family (bitcast's docs contrast it with cast).
    primary = set(tokens(first_description(doc))) | _name_tokens(api)
    concepts = set()
    if {"convert", "dtype"} <= primary:
        concepts.add("dtype_conversion")
    dtype_only_overload = re.search(r"\b[A-Za-z_]+\(\s*dtype\s*\)", doc)
    if "reinterpret" in primary or (dtype_only_overload and re.search(r"same data.{0,100}different.{0,60}(?:dtype|data type)", _clean(doc).lower(), re.S)):
        concepts.add("dtype_reinterpretation")
    if {"equal", "elementwise"} <= primary:
        concepts.add("elementwise_equality")
    if "permute" in primary:
        concepts.add("axis_permutation")
    if "repeat" in primary and "element" in primary:
        concepts.add("element_repetition")
    return concepts


class CandidateRetriever:
    def __init__(self, docs, anchors=None, embeddings_path=None):
        data = _load(docs)
        self.apis = data.get("apis", data)
        self.documentation_sha256 = hashlib.sha256(json.dumps(self.apis, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        self.anchors = {}
        if anchors:
            for row in _load(anchors).get("pairs", []):
                if row.get("reviewed") and row.get("approved") and row["tf_api"] in self.apis and row["pytorch_api"] in self.apis:
                    self.anchors.setdefault(row["tf_api"], []).append(row)
        self.records = {}
        for api, record in self.apis.items():
            if not (api.startswith("tf.") or _operator_candidate(api, record)):
                continue
            doc = record.get("doc", record.get("documentation", ""))
            resolved, seen, current = [], {api}, api
            for _ in range(4):
                alias = _alias_reference(doc if current == api else self.apis[current].get("doc", ""), current, self.apis)
                if not alias or alias in seen:
                    break
                seen.add(alias)
                resolved.append(alias)
                current = alias
            resolved_doc = self.apis[current].get("doc", "") if resolved else doc
            summary = functional_summary(resolved_doc)
            counts = collections.Counter()
            for token in tokens(summary):
                counts[token] += 3.0
            # Full documentation is deliberately retained at low weight: e.g.
            # Tensor.view's dtype-reinterpretation overload follows shape examples.
            for token, count in collections.Counter(tokens(resolved_doc[:24000])).items():
                counts[token] += 0.15 * min(4, count)
            for token in _name_tokens(api):
                counts[token] += 5.0
            if resolved:
                for token in _name_tokens(resolved[-1]):
                    counts[token] += 4.0
            self.records[api] = {
                "api": api, "doc": doc, "resolved_doc": resolved_doc, "summary": summary,
                "aliases_resolved": resolved, "signature": record.get("signature", ""),
                "kind": record.get("kind", "callable"), "counts": counts,
                "names": _name_tokens(api) | (_name_tokens(resolved[-1]) if resolved else set()),
                "domain": _domain(api, first_description(resolved_doc)), "doc_sha256": record.get("doc_sha256"),
                "concepts": _concepts(api, summary, resolved_doc),
            }
        self.targets = sorted(api for api in self.records if api.startswith("torch."))
        frequency = collections.Counter(token for api in self.targets for token in self.records[api]["counts"])
        n = len(self.targets)
        self.idf = {term: math.log(1 + (n + 1) / (count + 1)) for term, count in frequency.items()}
        self.vectors = {}
        for api, record in self.records.items():
            vector = {term: math.log1p(count) * self.idf.get(term, math.log(n + 2)) for term, count in record["counts"].items()}
            norm = math.sqrt(sum(v*v for v in vector.values())) or 1.0
            self.vectors[api] = {term: v/norm for term, v in vector.items()}
        self.bert = None
        if embeddings_path is not None:
            import numpy as np
            cache = np.load(embeddings_path, allow_pickle=False)
            names = [str(name) for name in cache["names"]] if "names" in cache else sorted(self.apis)
            if "names" not in cache:
                # Old caches omitted API names. Verify their exact description
                # fingerprint before inferring their sorted-name order.
                from alignment import _description
                expected = hashlib.sha256(json.dumps([(n, _description(self.apis[n])) for n in names], ensure_ascii=False).encode()).hexdigest()
                if "corpus_hash" not in cache or str(cache["corpus_hash"]) != expected:
                    raise ValueError("BERT cache identity/order does not match frozen documentation")
            matrix = cache["embeddings"]
            if len(names) != len(matrix) or any(name not in self.apis for name in names):
                raise ValueError("BERT cache contains a different API universe")
            matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            self.bert = (dict(zip(names, range(len(names)))), matrix)

    def retrieve(self, source_api, limit=12):
        source_api = source_api.replace("tensorflow.", "tf.", 1)
        if source_api not in self.records or not source_api.startswith("tf."):
            return []
        source = self.records[source_api]
        source_vector = self.vectors[source_api]
        approved = {r["pytorch_api"]: r for r in self.anchors.get(source_api, [])}
        scores = []
        for api in self.targets:
            target = self.records[api]
            common = set(source_vector) & set(self.vectors[api])
            lexical = sum(source_vector[token] * self.vectors[api][token] for token in common)
            shared_names = source["names"] & target["names"]
            name = len(shared_names) / max(1, len(source["names"]))
            overlap_domains = source["domain"] & target["domain"]
            overlap_concepts = source["concepts"] & target["concepts"]
            domain = 1.0 if overlap_domains else (-0.8 if source["domain"] and target["domain"] else 0.0)
            same_kind = 1.0 if source["kind"] == target["kind"] else 0.0
            score = 0.72 * lexical + 0.22 * name + 0.08 * domain + 0.015 * same_kind
            score += 0.32 * len(overlap_concepts)
            penalties = []
            src_first, dst_first = source["summary"][:450].lower(), target["summary"][:450].lower()
            # Same spelling is not semantic proof: distinguish elementwise
            # predicates/repetition from scalar equality and block tiling.
            if "elementwise" in _clean(src_first).lower() and any(phrase in dst_first for phrase in ["true if two tensors", "equal if", "same size and elements"]):
                score -= 0.28
                penalties.append("elementwise source versus scalar whole-tensor predicate")
            if "repeat" in source["names"] and "element" in tokens(src_first) and "this tensor" in dst_first and "tile" in target["resolved_doc"][:1500].lower():
                score -= 0.20
                penalties.append("element repetition versus whole-tensor tiling")
            exclusive = bool(re.search(r"not including|excludes?|exclusive|\[[^\]\n]{0,40}\)", src_first))
            inclusive = bool(re.search(r"inclusive|including both|\[[^\]\n]{0,40}\]", dst_first))
            if "range" in target["names"] and ("\\lfloor" in dst_first or "\\left\\lfloor" in dst_first) and "+ 1" in dst_first:
                inclusive = True
            if "range" in source["names"] and exclusive and inclusive and "not including" not in dst_first:
                score -= 0.18
                penalties.append("exclusive source endpoint versus inclusive target range")
            if "unpool" in api.lower() and "pool" in source_api.lower() and "unpool" not in source_api.lower():
                score -= 0.20
                penalties.append("pooling versus inverse unpooling")
            if api.endswith("_") and not source_api.endswith("_") and "in-place" not in src_first:
                score -= 0.07
                penalties.append("in-place target for out-of-place source")
            bert_cosine = None
            if self.bert:
                indices, matrix = self.bert
                if source_api in indices and api in indices:
                    bert_cosine = float(matrix[indices[source_api]] @ matrix[indices[api]])
                    score += 0.035 * max(-1.0, min(1.0, bert_cosine))
            if api in approved:
                score += 1.0
            evidence_terms = sorted(common, key=lambda t: source_vector[t] * self.vectors[api][t], reverse=True)[:12]
            reason = ["documentation lexical evidence"]
            if shared_names:
                reason.append("shared normalized operation-name tokens: " + ",".join(sorted(shared_names)))
            if overlap_domains:
                reason.append("shared domain: " + ",".join(sorted(overlap_domains)))
            if overlap_concepts:
                reason.append("shared operation concept: " + ",".join(sorted(overlap_concepts)))
            if target["aliases_resolved"]:
                reason.append("alias docs resolved to " + target["aliases_resolved"][-1])
            if api in approved:
                reason.append("independently reviewed same-name operation-family anchor")
            reason.extend("penalty: " + item for item in penalties)
            scores.append({
                "api": api, "score": round(score, 6), "reason": "; ".join(reason),
                "reviewed_anchor": api in approved,
                "component_scores": {"lexical": round(lexical, 6), "name": round(name, 6), "domain": domain, "concepts": sorted(overlap_concepts), "same_kind": same_kind, "bert_cosine": bert_cosine, "penalties": penalties},
                "evidence": {"shared_terms": evidence_terms, "source_summary": source["summary"][:650], "target_summary": target["summary"][:650],
                             "source_doc_sha256": source["doc_sha256"], "target_doc_sha256": target["doc_sha256"], "aliases_resolved": target["aliases_resolved"],
                             "anchor_conditions": approved.get(api, {}).get("shared_domain_conditions", approved.get(api, {}).get("reason"))},
                "doc": target["resolved_doc"], "signature": target["signature"], "kind": target["kind"],
            })
        scores.sort(key=lambda row: (-row["score"], row["api"]))
        return scores[:max(0, int(limit))]


def candidate_retrieval(source_api, docs, limit=12, anchors=None, embeddings_path=None):
    return CandidateRetriever(docs, anchors=anchors, embeddings_path=embeddings_path).retrieve(source_api, limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--anchors")
    parser.add_argument("--source-api", action="append")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--embeddings")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    retriever = CandidateRetriever(args.docs, args.anchors, args.embeddings)
    sources = args.source_api or sorted(api for api in retriever.records if api.startswith("tf."))
    result = {"schema": 1, "method": "v4_documentation_lexical_name_domain_retrieval", "automatic_equivalence": False,
              "documentation_content_sha256": retriever.documentation_sha256, "bert_enabled": retriever.bert is not None,
              "candidates": {api: retriever.retrieve(api, args.limit) for api in sources}}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"sources": len(sources), "limit": args.limit, "output": str(output), "bert_enabled": result["bert_enabled"]}))


if __name__ == "__main__":
    main()
