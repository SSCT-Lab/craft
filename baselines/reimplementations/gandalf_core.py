"""Paper-derived Gandalf environment components (local, not official).

DOI 10.1145/3628159 §4.1 Algorithm 1 and §4.3 Equation 3.
PRs, action order, model parameters, MR application and execution evidence must
come from an explicit backend/manifest. No guessed CNN training environment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class Feedback:
    symptom: str
    difference: float | None = None
    confidence: float | None = None
    data_mean: float | None = None


def metric_d(feedback: Feedback, weights: tuple[float, float, float]) -> float:
    """Equation 3, with explicit I/Ic/md supplied by the execution backend.

    Does not infer confidence from logits or treat ordinary exceptions as crashes.
    This is the training reward, not a confirmed-bug count or common oracle.
    """
    if len(weights) != 3 or any(not math.isfinite(x) or x < 0 for x in weights) or sum(weights) <= 0:
        raise ValueError("Three finite nonnegative reward weights are required")
    if feedback.symptom == "consistent": return 0.0  # declared local convention
    if feedback.symptom == "inconsistency":
        values = (feedback.difference, feedback.confidence)
        if any(x is None or not math.isfinite(x) or x < 0 for x in values):
            raise ValueError("Inconsistency requires explicit finite difference and confidence")
        return weights[0] * feedback.difference * feedback.confidence
    if feedback.symptom in ("crash", "nonfinite"):
        if feedback.data_mean is None or not math.isfinite(feedback.data_mean):
            raise ValueError("Crash/nonfinite requires an explicit finite input-data mean")
        return weights[1 if feedback.symptom == "crash" else 2] * feedback.data_mean
    raise ValueError("Unknown symptom; invalid inputs/timeouts are not silently converted to rewards")


@dataclass(frozen=True)
class Grammar:
    """Frozen operator sequence PRs; not a claim of full DAG/309-operator support."""
    actions: tuple[str, ...]
    start: str
    terminal: str
    relations: frozenset[tuple[str, str]]

    def __post_init__(self) -> None:
        if not self.actions or len(set(self.actions)) != len(self.actions):
            raise ValueError("Action order must be explicit, nonempty and unique")
        if self.start in self.actions or self.terminal in self.actions or self.start == self.terminal:
            raise ValueError("Start and terminal must be distinct from actions")
        known = {*self.actions, self.start, self.terminal}
        if not self.relations or any(a not in known or b not in known for a, b in self.relations):
            raise ValueError("PR endpoints must belong to this grammar")


def select_action(q_values: Sequence[float], valid_actions: Sequence[int], *, epsilon: float, top_k: int, rng: np.random.Generator) -> int:
    """Algorithm 1: epsilon explore, otherwise 1/2 best and 1/2 top-k.

    Unlike the released Agent's 0.4/0.6 and ascending argsort slice, this follows
    the paper's policy. It must be labelled as a different implementation profile.
    """
    if not 0 <= epsilon <= 1 or type(top_k) is not int or top_k < 1:
        raise ValueError("Invalid epsilon/top_k")
    if not valid_actions or len(set(valid_actions)) != len(valid_actions):
        raise ValueError("Need nonempty unique valid actions")
    if any(type(i) is not int or i < 0 or i >= len(q_values) or not math.isfinite(q_values[i]) for i in valid_actions):
        raise ValueError("Invalid action index or nonfinite Q value")
    if rng.random() < epsilon: return int(rng.choice(valid_actions))
    ranked = sorted(valid_actions, key=lambda i: (-q_values[i], i))
    if rng.random() < 0.5: return ranked[0]
    return int(rng.choice(ranked[:top_k]))


class CNNEnvironment:
    """Executable sequence/feedback core with reset/step, requiring a real backend.

    Local policies: one-hot current operator (+start), uniformly chosen feasible
    episode length, exact action-sequence trap detection at completion. These are
    explicit choices because the published CNNEnvironment is absent. A backend
    must assign fixed graph parameters for this trap key to be meaningful.
    """
    def __init__(self, grammar: Grammar, evaluate: Callable[[tuple[str, ...]], Feedback], *,
                 seed: int, min_depth: int, max_depth: int, reward_weights: tuple[float, float, float], trap_penalty: float):
        if not callable(evaluate): raise ValueError("A model-generation/MR/execution backend is required")
        if type(min_depth) is not int or type(max_depth) is not int or not 1 <= min_depth <= max_depth or not math.isfinite(trap_penalty) or trap_penalty >= 0:
            raise ValueError("Explicit valid depth range and negative trap penalty required")
        metric_d(Feedback("consistent"), reward_weights)
        self.grammar, self.evaluate = grammar, evaluate
        self.rng = np.random.default_rng(seed)
        self.weights, self.trap_penalty = reward_weights, trap_penalty
        self.feasible = [{node for node in (*grammar.actions, grammar.start) if (node, grammar.terminal) in grammar.relations}]
        for _ in range(max_depth):
            self.feasible.append({node for node in (*grammar.actions, grammar.start)
                if any((node, target) in grammar.relations and target in self.feasible[-1] for target in grammar.actions)})
        self.lengths = [n for n in range(min_depth, max_depth + 1) if grammar.start in self.feasible[n]]
        if not self.lengths: raise ValueError("No complete derivation in the requested depth range")
        self.seen: set[tuple[str, ...]] = set()
        self.trace: list[str] = []
        self.done = True
        self.remaining = 0

    def _observation(self) -> np.ndarray:
        index = self.grammar.actions.index(self.trace[-1]) if self.trace else len(self.grammar.actions)
        state = np.zeros(len(self.grammar.actions) + 1, dtype=np.float32)
        state[index] = 1
        return state

    def reset(self, random_start: bool = True) -> np.ndarray:
        # `random_start` selects episode length, never invents a PR/start operator.
        self.remaining = int(self.rng.choice(self.lengths)) if random_start else self.lengths[0]
        self.trace, self.done = [], False
        return self._observation()

    def valid_actions(self) -> list[int]:
        if self.done: return []
        current = self.trace[-1] if self.trace else self.grammar.start
        return [i for i, name in enumerate(self.grammar.actions)
                if (current, name) in self.grammar.relations and name in self.feasible[self.remaining - 1]]

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        if type(action) is not int or action not in self.valid_actions():
            raise ValueError("Action cannot complete a valid CFG derivation")
        next_trace = [*self.trace, self.grammar.actions[action]]
        key = tuple(next_trace)
        done = self.remaining == 1
        if done and key in self.seen:
            reward = self.trap_penalty
        else:
            # The backend evaluates the partial graph with its output adapter;
            # only the final graph is a completed derivation under this grammar.
            graph = (self.grammar.start, *key, self.grammar.terminal) if done else (self.grammar.start, *key)
            reward = metric_d(self.evaluate(graph), self.weights)
        self.trace, self.done = next_trace, done
        self.remaining -= 1
        if done: self.seen.add(key)
        return self._observation(), reward, done
