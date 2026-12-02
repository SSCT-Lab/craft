"""Callback-based XAMT 2025 variance search, separate from migration S/N/P.

500 evaluations, .001 improvement and 20 non-improving mutations follow III-B. The scalar mean
of elementwise population variance, perturbation scale, annealing parameters,
and output-to-input perturbation projection are explicit reconstruction choices
because the public 2025 artifact does not specify them. No framework, model,
or source-corpus execution occurs when importing this module.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np


@dataclass(frozen=True)
class FuzzConfig:
    max_evaluations: int = 500
    stagnation_limit: int = 20
    min_improvement: float = 0.001
    seed: int = 20261117
    mutation_scale: float = 0.1
    non_improving_acceptance: float = 0.05
    initial_temperature: float = 1.0
    cooling_rate: float = 0.99
    max_proposals_per_evaluation: int = 100
    edge_probability: float = 0.05

    def __post_init__(self):
        if self.max_evaluations < 1 or self.stagnation_limit < 1 or self.max_proposals_per_evaluation < 1:
            raise ValueError("Fuzzing budgets must be positive")
        if self.mutation_scale <= 0 or self.initial_temperature <= 0 or not 0 < self.cooling_rate <= 1:
            raise ValueError("Invalid perturbation or annealing configuration")
        if self.min_improvement < 0:
            raise ValueError("min_improvement cannot be negative")
        if not 0 <= self.non_improving_acceptance <= 1 or not 0 <= self.edge_probability <= 1:
            raise ValueError("Probabilities must be between zero and one")


@dataclass
class Observation:
    outputs: Mapping[str, Any]
    errors: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _flatten(value: Any):
    if isinstance(value, Mapping):
        keys = sorted(value)
        children = [_flatten(value[key]) for key in keys]
        signature = ("dict", tuple((key, child[1]) for key, child in zip(keys, children)))
        return np.concatenate([child[0] for child in children]) if children else np.empty(0), signature
    if isinstance(value, (tuple, list)):
        children = [_flatten(v) for v in value]
        signature = (type(value).__name__, tuple(child[1] for child in children))
        return np.concatenate([child[0] for child in children]) if children else np.empty(0), signature
    array = np.asarray(value)
    if array.dtype.kind not in "biufc":
        raise TypeError("Variance guidance requires numeric outputs")
    return array.astype(np.complex128 if array.dtype.kind == "c" else np.float64).reshape(-1), ("array", array.shape)


def variance_context(outputs: Mapping[str, Any]) -> dict[str, Any]:
    """No score for nonfinite/structurally incomparable outputs; oracle is separate."""
    if len(outputs) < 2:
        return {"score": None, "reason": "fewer_than_two_outputs", "deviations": []}
    try:
        flat = [_flatten(value) for value in outputs.values()]
    except (TypeError, ValueError):
        return {"score": None, "reason": "non_numeric_output", "deviations": []}
    if any(signature != flat[0][1] for _, signature in flat[1:]):
        return {"score": None, "reason": "structure_or_shape_mismatch", "deviations": []}
    values = np.stack([value for value, _ in flat])
    if not np.isfinite(values).all():
        return {"score": None, "reason": "nonfinite_output", "deviations": []}
    if values.shape[1] == 0:
        return {"score": 0.0, "reason": "empty_aligned_output", "deviations": values.tolist()}
    mean = values.mean(axis=0)
    deviations = values - mean
    with np.errstate(over="ignore", invalid="ignore"):
        score = float(np.mean(np.abs(deviations) ** 2))
    if not math.isfinite(score):
        return {"score": None, "reason": "variance_overflow", "deviations": []}
    return {"score": score, "reason": "finite_aligned_outputs", "deviations": deviations.tolist()}


def variance_score(outputs: Mapping[str, Any]) -> float | None:
    return variance_context(outputs)["score"]


def default_mutation(state: Any, rng: np.random.Generator, context: Mapping[str, Any],
                     *, scale: float = 0.1, edge_probability: float = 0.05) -> Any:
    """Change one leaf without changing its dtype/shape; caller enforces domains.

    Output deviations live in a different space from input values. Their signs
    are cyclically projected onto the mutated leaf as an explicit black-box
    heuristic, never presented as a gradient or the author's released formula.
    """
    if isinstance(state, dict):
        if not state:
            return {}
        result = copy.deepcopy(state)
        key = sorted(result)[int(rng.integers(len(result)))]
        result[key] = default_mutation(result[key], rng, context, scale=scale, edge_probability=edge_probability)
        return result
    if isinstance(state, (list, tuple)):
        if not state:
            return copy.deepcopy(state)
        result = list(copy.deepcopy(state))
        index = int(rng.integers(len(result)))
        result[index] = default_mutation(result[index], rng, context, scale=scale, edge_probability=edge_probability)
        return tuple(result) if isinstance(state, tuple) else result
    if isinstance(state, (bool, np.bool_)):
        return type(state)(not state)
    if isinstance(state, (int, np.integer)):
        value = int(state) + int(rng.choice([-1, 1]))
        if isinstance(state, np.integer):
            limits = np.iinfo(state.dtype)
            value = int(np.clip(value, limits.min, limits.max))
        return type(state)(value)
    if isinstance(state, (float, complex, np.floating, np.complexfloating)):
        result = default_mutation(np.asarray(state), rng, context, scale=scale, edge_probability=edge_probability)
        return type(state)(result.item())
    if not isinstance(state, np.ndarray):
        return copy.deepcopy(state)  # strings and other structural metadata stay fixed
    result = state.copy()
    if not result.size:
        return result
    index = int(rng.integers(result.size))
    flat = result.reshape(-1)
    if result.dtype.kind == "b":
        flat[index] = not flat[index]
    elif result.dtype.kind in "iu":
        limits = np.iinfo(result.dtype)
        flat[index] = max(limits.min, min(limits.max, int(flat[index]) + int(rng.choice([-1, 1]))))
    elif result.dtype.kind in "fc":
        if rng.random() < edge_probability and result.dtype.kind == "f":
            limits = np.finfo(result.dtype)
            flat[index] = rng.choice([0.0, -0.0, limits.tiny, limits.max, -limits.max, np.nan, np.inf, -np.inf])
        else:
            deviation = np.asarray(context.get("deviations", []), dtype=np.complex128).reshape(-1)
            sign = np.sign(deviation[index % len(deviation)].real) if len(deviation) else 0.0
            if sign == 0:
                sign = float(rng.choice([-1.0, 1.0]))
            base = flat[index] if np.isfinite(flat[index]) else 0.0
            flat[index] = base + sign * abs(float(rng.normal())) * scale * max(1.0, abs(base))
    return result


def variance_guided_fuzz(
    initial_state: Any,
    evaluate: Callable[[Any], Observation | Mapping[str, Any]],
    *,
    validate: Callable[[Any], bool] | None = None,
    mutate: Callable[[Any, np.random.Generator, Mapping[str, Any]], Any] | None = None,
    restart: Callable[[np.random.Generator], Any] | None = None,
    oracle: Callable[[Observation], bool] | None = None,
    config: FuzzConfig | None = None,
) -> dict[str, Any]:
    """Run bounded black-box search. Every valid evaluation reaches the oracle.

    evaluate should isolate framework failures and return Observation.errors;
    an unexpected exception in the callback propagates, rather than being
    silently labelled a framework defect. The oracle may flag a discrepancy
    even when its output cannot be assigned a guidance score.
    """
    config = config or FuzzConfig()
    validate = validate or (lambda state: True)
    if not validate(copy.deepcopy(initial_state)):
        raise ValueError("Initial state is outside the shared input domain")
    rng = np.random.default_rng(config.seed)
    records = []
    first_hit = None
    best_state, best_score = None, None
    invalid_proposals = restarts = stagnation = 0

    def observe(state, kind):
        nonlocal first_hit, best_score, best_state
        result = evaluate(copy.deepcopy(state))
        observation = result if isinstance(result, Observation) else Observation(result)
        context = variance_context(observation.outputs) if not observation.errors else {
            "score": None, "reason": "framework_execution_error", "deviations": []}
        flag = bool(oracle(observation)) if oracle is not None else False
        if flag and first_hit is None:
            first_hit = {"evaluation": len(records) + 1, "state": copy.deepcopy(state), "kind": kind}
        score = context["score"]
        if score is not None and (best_score is None or score > best_score):
            best_score, best_state = score, copy.deepcopy(state)
        row = {"evaluation": len(records) + 1, "kind": kind, "score": score,
               "score_reason": context["reason"], "oracle_flagged": flag,
               "accepted": False, "errors": dict(observation.errors)}
        records.append(row)
        return context, row

    current = copy.deepcopy(initial_state)
    context, row = observe(current, "initial")
    row["accepted"] = True
    max_attempts = config.max_evaluations * config.max_proposals_per_evaluation
    attempts = 0
    while len(records) < config.max_evaluations and attempts < max_attempts:
        attempts += 1
        restart_due = stagnation >= config.stagnation_limit
        if restart_due:
            proposal = restart(rng) if restart else default_mutation(
                copy.deepcopy(initial_state), rng, {}, scale=1.0, edge_probability=config.edge_probability)
        else:
            proposal = mutate(copy.deepcopy(current), rng, context) if mutate else default_mutation(
                current, rng, context, scale=config.mutation_scale, edge_probability=config.edge_probability)
        if not validate(copy.deepcopy(proposal)):
            invalid_proposals += 1
            stagnation += 1
            continue
        proposed_context, row = observe(proposal, "restart" if restart_due else "mutation")
        old_score, new_score = context["score"], proposed_context["score"]
        improved = new_score is not None and (old_score is None or
            (new_score > old_score and new_score - old_score >= config.min_improvement))
        accepted = improved or restart_due
        if not accepted and new_score is not None and old_score is not None:
            temperature = max(config.initial_temperature * config.cooling_rate ** len(records), 1e-12)
            probability = config.non_improving_acceptance * math.exp(min(0.0, (new_score - old_score) / temperature))
            accepted = rng.random() < probability
            row["non_improving_acceptance_probability"] = probability
        row["accepted"] = bool(accepted)
        row["improved"] = improved
        if restart_due:
            restarts += 1
        stagnation = 0 if improved or restart_due else stagnation + 1
        if accepted:
            current, context = copy.deepcopy(proposal), proposed_context
    return {"best_state": best_state, "best_score": best_score, "last_state": current,
            "evaluations": len(records), "restarts": restarts, "invalid_proposals": invalid_proposals,
            "proposal_attempts": attempts, "proposal_budget_exhausted": attempts >= max_attempts,
            "records": records, "first_oracle_hit": first_hit,
            "guidance_is_not_oracle": True}
