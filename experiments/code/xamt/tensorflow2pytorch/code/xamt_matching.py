"""Explicit reconstruction of XAMT 2025 Sections II-A/B (not Xamt++).

The paper specifies name >= .5, SBERT cosine ranking, relative margin .3,
top-3 otherwise, and SIM_Param == 2. It does not name a SBERT checkpoint,
define the relative-margin denominator, or release its complete type/alias
tables. These implementation choices are exposed below and must be frozen.
Filtering a parameter for matching does NOT authorize dropping its value from
the actual migrated test. The returned audit preserves all such parameters.
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


# Representative keywords from XAMT 2025 Table I plus output-buffer control.
# Table I is illustrative, not exhaustive: out selects output storage rather
# than the core computation. The original released abs/cat groups require this
# distinction. Filtering here never discards an explicit value in the adapter.
CONTROL_PARAMETERS_2025 = frozenset({
    "name", "layer_name", "op_name", "device", "jit", "compile", "layout",
    "autocast", "dtype", "output_dtype", "input_shape", "output_shape",
    "validate_shape", "seed", "stable", "deterministic", "verbose", "debug",
    "log_level", "direction", "ascending", "descending", "out",
})
PARAMETER_ALIASES_2025 = {
    "dim": "axis", "axes": "axis", "axis": "axis",
    "x": "input", "values": "input", "input": "input",
}


class EncoderUnavailable(RuntimeError):
    """Real SBERT assets or its supported inference implementation are missing."""


@dataclass(frozen=True)
class Parameter:
    name: str
    type: str = "unknown"
    required: bool = True
    default: Any = None
    kind: str = "POSITIONAL_OR_KEYWORD"

    @classmethod
    def coerce(cls, value: Any) -> "Parameter":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise TypeError("Parameters must be Parameter instances or mappings")
        return cls(
            name=str(value["name"]),
            type=str(value.get("type", value.get("annotation", "unknown"))),
            required=bool(value.get("required", "default" not in value)),
            default=value.get("default"),
            kind=str(value.get("kind", "POSITIONAL_OR_KEYWORD")),
        )

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "required": self.required,
                "default": self.default, "kind": self.kind}


@dataclass(frozen=True)
class ApiSpec:
    name: str
    description: str
    parameters: Sequence[Parameter] = field(default_factory=tuple)
    framework: str = ""
    variant: int = 0

    @classmethod
    def coerce(cls, value: Any) -> "ApiSpec":
        if isinstance(value, cls):
            return cls(value.name, value.description,
                       tuple(Parameter.coerce(p) for p in value.parameters), value.framework, value.variant)
        if not isinstance(value, Mapping):
            raise TypeError("APIs must be ApiSpec instances or mappings")
        name = value.get("name", value.get("api"))
        if not name:
            raise ValueError("API metadata has no qualified name")
        return cls(str(name), str(value.get("description", value.get("doc", ""))),
                   tuple(Parameter.coerce(p) for p in value.get("parameters", ())),
                   str(value.get("framework", "")), int(value.get("variant", 0)))


@dataclass(frozen=True)
class MatchingConfig:
    name_threshold: float = 0.5
    relative_margin_threshold: float = 0.3
    top_k: int = 3
    control_parameters: frozenset[str] = CONTROL_PARAMETERS_2025
    parameter_aliases: Mapping[str, str] = field(default_factory=lambda: dict(PARAMETER_ALIASES_2025))

    def __post_init__(self):
        if not 0 <= self.name_threshold <= 1 or self.relative_margin_threshold < 0 or self.top_k < 1:
            raise ValueError("Invalid matching thresholds")


def normalize_api_name(name: str) -> str:
    """2025 lowercasing/namespace removal; intentionally no operation aliases."""
    return name.strip().split(".")[-1].lower()


def levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def name_similarity(left: str, right: str) -> float:
    a, b = normalize_api_name(left), normalize_api_name(right)
    return 1.0 - levenshtein(a, b) / max(len(a), len(b), 1)


def normalize_parameter_name(name: str, config: MatchingConfig | None = None) -> str:
    config = config or MatchingConfig()
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower().strip("_")
    name = re.sub(r"^(?:tensor|input)_?(\d+)$", r"input\1", name)
    return config.parameter_aliases.get(name, name)


def abstract_types(annotation: str) -> frozenset[str]:
    """Conservative explicit type abstraction; unknown types never prove a match."""
    value = str(annotation).lower().replace("_", " ")
    if value.strip() in {"", "unknown", "any", "typing.any", "<class 'inspect. empty'>"}:
        return frozenset()
    types: set[str] = set()
    tensor = any(x in value for x in ("tensor", "ndarray", "array", "variable"))
    sequence = any(x in value for x in ("list", "tuple", "sequence"))
    if tensor:
        types.add("tensor_sequence" if sequence else "tensor")
    if "shape" in value:
        types.add("shape")
    if "bool" in value:
        types.add("bool")
    if "int" in value or "integer" in value:
        types.add("int_sequence" if sequence else "int")
    if "float" in value or "double" in value or "real" in value:
        types.add("float_sequence" if sequence else "float")
    if "number" in value or "scalar" in value:
        types.update(("int", "float"))
    if "str" in value or "string" in value:
        types.add("str")
    # Canonical metadata may already use these names.
    if value in {"tensor sequence", "int sequence", "float sequence"}:
        types.add(value.replace(" ", "_"))
    return frozenset(types)


def functional_parameters(api: ApiSpec | Mapping[str, Any], config: MatchingConfig | None = None):
    config = config or MatchingConfig()
    api = ApiSpec.coerce(api)
    kept, filtered = [], []
    for p in api.parameters:
        if p.name in {"self", "cls"}:
            continue
        if p.name.lower() in config.control_parameters:
            filtered.append(p)
        else:
            kept.append(p)
    return kept, filtered


def parameter_similarity(reference: ApiSpec | Mapping[str, Any], target: ApiSpec | Mapping[str, Any],
                         config: MatchingConfig | None = None) -> dict[str, Any]:
    config = config or MatchingConfig()
    reference, target = ApiSpec.coerce(reference), ApiSpec.coerce(target)
    left, ignored_left = functional_parameters(reference, config)
    right, ignored_right = functional_parameters(target, config)
    denominator = max(len(left), len(right))
    count_score = 1.0 if denominator == 0 else 1.0 - abs(len(left) - len(right)) / denominator
    # Maximum bipartite type matching; prefer exact normalized names and then
    # closest positions. Unknown annotations are not treated as wildcards.
    edges: dict[int, list[int]] = {}
    for i, a in enumerate(left):
        compatible = [j for j, b in enumerate(right) if abstract_types(a.type) & abstract_types(b.type)]
        edges[i] = sorted(compatible, key=lambda j: (
            normalize_parameter_name(a.name, config) != normalize_parameter_name(right[j].name, config),
            abs(i - j), j))
    assigned: dict[int, int] = {}

    def augment(i: int, visited: set[int]) -> bool:
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assigned or augment(assigned[j], visited):
                assigned[j] = i
                return True
        return False

    for i in range(len(left)):
        augment(i, set())
    type_score = 1.0 if denominator == 0 else len(assigned) / denominator
    alignment = {left[i].name: right[j].name for j, i in sorted(assigned.items(), key=lambda item: item[1])}
    variadic = any(p.kind.upper() in {"VAR_POSITIONAL", "VAR_KEYWORD"} for p in left + right)
    return {
        "count_similarity": count_score, "type_similarity": type_score,
        "parameter_similarity": count_score + type_score,
        "accepted": count_score == 1.0 and type_score == 1.0 and not variadic,
        "variadic_unresolved": variadic,
        "parameter_alignment": alignment,
        "reference_parameters": [p.as_dict() for p in left],
        "target_parameters": [p.as_dict() for p in right],
        "reference_filtered_controls": [p.as_dict() for p in ignored_left],
        "target_filtered_controls": [p.as_dict() for p in ignored_right],
    }


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("SBERT embeddings have incompatible dimensions")
    if not all(math.isfinite(float(x)) for x in list(left) + list(right)):
        raise ValueError("SBERT embeddings must be finite")
    norm_left = math.sqrt(sum(float(x) ** 2 for x in left))
    norm_right = math.sqrt(sum(float(x) ** 2 for x in right))
    if norm_left == 0 or norm_right == 0:
        raise ValueError("Zero embedding is not valid semantic evidence")
    return max(-1.0, min(1.0, sum(float(a) * float(b) for a, b in zip(left, right)) / (norm_left * norm_right)))


def match_apis(reference: ApiSpec | Mapping[str, Any], candidates: Sequence[ApiSpec | Mapping[str, Any]],
               encoder: Any, config: MatchingConfig | None = None) -> dict[str, Any]:
    """Match one canonical API; encoder.encode(texts) must return real vectors.

    Tests may inject deterministic embeddings. Production must provide a real,
    frozen Sentence-BERT encoder (or a cache made by that encoder), not a lexical
    or random substitute. All candidate rejection stages are returned for audit.
    """
    config = config or MatchingConfig()
    reference = ApiSpec.coerce(reference)
    candidates = [ApiSpec.coerce(x) for x in candidates]
    names = [(x.name, x.variant) for x in candidates]
    if len(set(names)) != len(names):
        raise ValueError("Candidate (qualified API name, signature variant) pairs must be unique")
    audit = [{"target_name": c.name, "target_variant": c.variant,
              "name_similarity": name_similarity(reference.name, c.name),
              "stage": "name_rejected"} for c in candidates]
    result = {"reference_name": reference.name, "reference_variant": reference.variant,
              "selected": [], "audit": audit,
              "relative_margin": None, "relative_margin_formula": "(s1-s2)/max(abs(s2),1e-12)",
              "configuration": {"name_threshold": config.name_threshold,
                                "relative_margin_threshold": config.relative_margin_threshold,
                                "top_k": config.top_k,
                                "control_parameters": sorted(config.control_parameters)}}
    if not reference.description.strip():
        result["status"] = "reference_description_missing"
        return result
    eligible = []
    for i, candidate in enumerate(candidates):
        if audit[i]["name_similarity"] < config.name_threshold:
            continue
        audit[i]["stage"] = "description_missing" if not candidate.description.strip() else "semantic_candidate"
        if candidate.description.strip():
            eligible.append(i)
    if not eligible:
        result["status"] = "no_name_or_documentation_candidate"
        return result
    if encoder is None or not callable(getattr(encoder, "encode", None)):
        raise EncoderUnavailable("A real frozen SBERT encoder is required; there is no fallback matcher")
    vectors = encoder.encode([reference.description] + [candidates[i].description for i in eligible])
    if len(vectors) != len(eligible) + 1:
        raise ValueError("Encoder returned the wrong number of embeddings")
    for i, vector in zip(eligible, vectors[1:]):
        audit[i]["description_similarity"] = _cosine(vectors[0], vector)
    ranked = sorted(eligible, key=lambda i: (-audit[i]["description_similarity"], candidates[i].name, candidates[i].variant))
    # An overloaded API is one semantic candidate, not multiple top-k slots.
    ranked_names = list(dict.fromkeys(candidates[i].name for i in ranked))
    if len(ranked_names) == 1:
        retained_names = ranked_names
        result["semantic_selection_rule"] = "only_candidate"
    else:
        name_scores = {name: max(audit[i]["description_similarity"] for i in ranked if candidates[i].name == name)
                       for name in ranked_names}
        best, second = (name_scores[name] for name in ranked_names[:2])
        margin = (best - second) / max(abs(second), 1e-12)
        result["relative_margin"] = margin
        retained_names = ranked_names[:1] if margin >= config.relative_margin_threshold else ranked_names[:config.top_k]
        result["semantic_selection_rule"] = "clear_relative_margin" if len(retained_names) == 1 else "top_k_ambiguous"
    retained = [i for i in ranked if candidates[i].name in retained_names]
    for i in ranked:
        audit[i]["stage"] = "semantic_rejected"
    for i in retained:
        structural = parameter_similarity(reference, candidates[i], config)
        audit[i].update(structural)
        audit[i]["stage"] = "selected" if structural["accepted"] else "parameter_rejected"
        if structural["accepted"]:
            result["selected"].append(dict(audit[i]))
    result["status"] = "matched" if result["selected"] else "no_structurally_compatible_candidate"
    return result


class SentenceBertEncoder:
    """Offline SBERT inference with its actual Transformer + mean pooling.

    Supports a local SentenceTransformer package or an equivalent local
    Transformers implementation when that package is absent. Neither backend
    downloads a model, executes remote model code, or substitutes embeddings.
    The fallback here is an inference backend, not a different matching method.
    """
    def __init__(self, model_dir: str | Path, backend: str = "auto", batch_size: int = 32):
        if backend not in {"auto", "sentence_transformers", "transformers"}:
            raise ValueError("Unknown SBERT inference backend")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model_dir = Path(model_dir).resolve()
        self.backend = backend
        self.batch_size = batch_size
        self.implementation_backend: str | None = None
        self._model = self._tokenizer = self._torch = None
        self.max_seq_length = 256  # overwritten by the frozen checkpoint config

    def _load(self):
        if self._model is not None:
            return
        modules_path = self.model_dir / "modules.json"
        if not modules_path.is_file():
            raise EncoderUnavailable(f"Missing local SBERT modules.json: {modules_path}")
        modules = json.loads(modules_path.read_text(encoding="utf-8"))
        if any(m.get("type", "").rsplit(".", 1)[-1] not in {"Transformer", "Pooling", "Normalize"} for m in modules):
            raise EncoderUnavailable("Unsupported Sentence-BERT module; no implicit module omission")
        transformer = next((m for m in modules if m.get("type", "").endswith(".Transformer")), None)
        if transformer is None:
            raise EncoderUnavailable("Checkpoint has no declared Transformer module")
        transformer_dir = (self.model_dir / transformer["path"]).resolve()
        if transformer_dir != self.model_dir and self.model_dir not in transformer_dir.parents:
            raise EncoderUnavailable("Transformer module path escapes frozen checkpoint")
        pooling = next((m for m in modules if m.get("type", "").endswith(".Pooling")), None)
        if pooling is None:
            raise EncoderUnavailable("Checkpoint is not a declared Sentence-BERT pooling model")
        pooling_dir = (self.model_dir / pooling["path"]).resolve()
        if self.model_dir not in pooling_dir.parents:
            raise EncoderUnavailable("Pooling module path escapes frozen checkpoint")
        pooling_config = json.loads((pooling_dir / "config.json").read_text(encoding="utf-8"))
        modes = [k for k, enabled in pooling_config.items() if k.startswith("pooling_mode_") and enabled]
        if modes != ["pooling_mode_mean_tokens"]:
            raise EncoderUnavailable(f"Unsupported checkpoint pooling modes: {modes}; no implicit pooling substitution")
        seq_config = transformer_dir / "sentence_bert_config.json"
        if not seq_config.is_file():
            raise EncoderUnavailable("Frozen Sentence-BERT max_seq_length config is missing")
        self.max_seq_length = int(json.loads(seq_config.read_text(encoding="utf-8"))["max_seq_length"])
        backend = self.backend
        if backend == "auto":
            backend = "sentence_transformers" if importlib.util.find_spec("sentence_transformers") else "transformers"
        try:
            if backend == "sentence_transformers":
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(str(self.model_dir), device="cpu", local_files_only=True,
                                                  trust_remote_code=False)
                self._model.max_seq_length = self.max_seq_length
            else:
                import torch
                from transformers import AutoModel, AutoTokenizer
                self._torch = torch
                self._tokenizer = AutoTokenizer.from_pretrained(str(transformer_dir), local_files_only=True,
                                                                trust_remote_code=False)
                self._model = AutoModel.from_pretrained(str(transformer_dir), local_files_only=True,
                                                        trust_remote_code=False).to("cpu").eval()
        except (ImportError, OSError, TypeError) as exc:
            self._model = None
            raise EncoderUnavailable(f"Cannot load frozen SBERT using {backend}: {type(exc).__name__}: {exc}") from exc
        self.implementation_backend = backend

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        if self.implementation_backend == "sentence_transformers":
            return self._model.encode(list(texts), batch_size=self.batch_size, show_progress_bar=False,
                                      normalize_embeddings=True, convert_to_numpy=True).tolist()
        output = []
        for start in range(0, len(texts), self.batch_size):
            tokens = self._tokenizer(list(texts[start:start + self.batch_size]), padding=True, truncation=True,
                                     max_length=self.max_seq_length, return_tensors="pt")
            with self._torch.no_grad():
                embeddings = self._model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(embeddings.dtype)
                pooled = (embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
                output.extend(pooled.cpu().tolist())
        return output

    def describe(self) -> dict[str, Any]:
        return {"model_dir": str(self.model_dir), "requested_backend": self.backend,
                "implementation_backend": self.implementation_backend,
                "max_seq_length": self.max_seq_length, "local_files_only": True,
                "pooling": "attention_mask_mean_then_l2", "batch_size": self.batch_size}
