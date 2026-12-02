"""Synthetic algorithm checks only: no CRAFT corpus, DL APIs, or model requests."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from xamt_matching import (ApiSpec, EncoderUnavailable, MatchingConfig, Parameter,
                           SentenceBertEncoder, match_apis, name_similarity, parameter_similarity)
from xamt_fuzzing import FuzzConfig, Observation, default_mutation, variance_guided_fuzz, variance_score


class TableEncoder:
    def __init__(self, table):
        self.table = table
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [self.table[t] for t in texts]


def spec(name, doc, params):
    return ApiSpec(name, doc, tuple(Parameter(*p) for p in params))


class MatchingTests(unittest.TestCase):
    def test_name_threshold_is_actual_edit_distance_not_2026_alias(self):
        self.assertEqual(name_similarity("torch.argsort", "tf.argsort"), 1.0)
        self.assertLess(name_similarity("torch.clamp", "tf.clip_by_value"), .5)

    def test_structural_matching_is_type_aware_not_only_parameter_count(self):
        a = spec("torch.op", "a", [("input", "Tensor"), ("dim", "int")])
        b = spec("tf.op", "b", [("x", "Tensor"), ("axis", "int")])
        result = parameter_similarity(a, b)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["parameter_similarity"], 2.0)
        self.assertEqual(result["parameter_alignment"], {"input": "x", "dim": "axis"})
        c = spec("tf.bad", "c", [("x", "Tensor"), ("axis", "bool")])
        self.assertFalse(parameter_similarity(a, c)["accepted"])

    def test_control_values_are_retained_in_audit(self):
        a = spec("torch.argsort", "a", [("input", "Tensor"), ("dim", "int"), ("descending", "bool")])
        b = spec("tf.argsort", "b", [("values", "Tensor"), ("axis", "int"), ("direction", "str")])
        result = parameter_similarity(a, b)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["reference_filtered_controls"][0]["name"], "descending")
        self.assertEqual(result["target_filtered_controls"][0]["name"], "direction")

    def test_unknown_types_and_unresolved_variadics_do_not_prove_a_match(self):
        a = spec("torch.op", "a", [("x", "unknown")])
        self.assertFalse(parameter_similarity(a, a)["accepted"])
        v = ApiSpec("torch.op", "a", (Parameter("args", "Tensor", kind="VAR_POSITIONAL"),))
        self.assertFalse(parameter_similarity(v, v)["accepted"])

    def test_clear_margin_retains_only_top_one_before_structural_stage(self):
        a = spec("torch.abs", "a", [("input", "Tensor")])
        b = spec("tf.abs", "b", [("x", "Tensor")])
        c = spec("tf.abss", "c", [("x", "Tensor")])
        enc = TableEncoder({"a": [1, 0], "b": [1, 0], "c": [0, 1]})
        result = match_apis(a, [b, c], enc)
        self.assertEqual([x["target_name"] for x in result["selected"]], ["tf.abs"])
        self.assertEqual(result["semantic_selection_rule"], "clear_relative_margin")

    def test_ambiguous_top_three_then_parameter_rejection(self):
        a = spec("torch.abs", "a", [("input", "Tensor")])
        candidates = [spec("tf." + name, name, [("x", "Tensor" if name != "abs2" else "int")])
                      for name in ["abs", "abs1", "abs2", "abs3"]]
        enc = TableEncoder({"a": [1, 0], **{x.description: [1, 0] for x in candidates}})
        result = match_apis(a, candidates, enc)
        self.assertEqual(len([x for x in result["audit"] if x["stage"] == "semantic_rejected"]), 1)
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual(result["relative_margin"], 0.0)

    def test_no_candidate_does_not_load_model_and_missing_model_never_falls_back(self):
        a = spec("torch.abs", "a", [("input", "Tensor")])
        b = spec("tf.matmul", "b", [("x", "Tensor")])
        result = match_apis(a, [b], None)
        self.assertEqual(result["selected"], [])
        with tempfile.TemporaryDirectory() as directory:
            encoder = SentenceBertEncoder(directory)
            self.assertIsNone(encoder.implementation_backend)
            with self.assertRaises(EncoderUnavailable):
                encoder.encode(["real document"])
        with self.assertRaises(EncoderUnavailable):
            match_apis(a, [spec("tf.abs", "b", [("x", "Tensor")])], None)

    def test_zero_embedding_is_rejected(self):
        a = spec("torch.abs", "a", [("input", "Tensor")])
        with self.assertRaises(ValueError):
            match_apis(a, [spec("tf.abs", "b", [("x", "Tensor")])], TableEncoder({"a": [0, 0], "b": [1, 0]}))

    def test_overloads_do_not_consume_distinct_api_top_k_slots(self):
        a = spec("torch.abs", "a", [("input", "Tensor")])
        targets = [ApiSpec("tf.abs", "b", (Parameter("x", "Tensor"),), variant=i) for i in range(4)]
        targets.append(ApiSpec("tf.abss", "c", (Parameter("x", "Tensor"),)))
        result = match_apis(a, targets, TableEncoder({"a": [1, 0], "b": [1, 0], "c": [1, 0]}))
        self.assertEqual({row["target_name"] for row in result["selected"]}, {"tf.abs", "tf.abss"})
        self.assertEqual(len(result["selected"]), 5)


class FuzzingTests(unittest.TestCase):
    def test_variance_is_population_variance_and_rejects_broadcast(self):
        self.assertEqual(variance_score({"a": np.array([0., 2.]), "b": np.array([2., 4.])}), 1.0)
        self.assertIsNone(variance_score({"a": np.zeros((2, 1)), "b": np.zeros((1, 2))}))
        self.assertIsNone(variance_score({"a": [np.nan], "b": [np.nan]}))

    def test_improving_proposals_become_current_and_best(self):
        result = variance_guided_fuzz(0., lambda x: {"a": np.array([0.]), "b": np.array([x])},
             mutate=lambda x, rng, ctx: x + 1., config=FuzzConfig(max_evaluations=5, non_improving_acceptance=0))
        self.assertEqual(result["evaluations"], 5)
        self.assertEqual(result["best_state"], 4.)
        self.assertEqual(result["best_score"], 4.)

    def test_paper_minimum_improvement_threshold_is_enforced(self):
        result = variance_guided_fuzz(1., lambda x: {"a": [0.], "b": [x]},
             mutate=lambda x, rng, ctx: x + .0001,
             config=FuzzConfig(max_evaluations=2, non_improving_acceptance=0))
        self.assertFalse(result["records"][1]["improved"])
        self.assertFalse(result["records"][1]["accepted"])
        self.assertEqual(result["last_state"], 1.)

    def test_stagnation_reinitializes_and_oracle_sees_all_executions(self):
        calls = []
        def oracle(observation):
            calls.append(observation)
            return True
        result = variance_guided_fuzz(0., lambda x: {"a": [x], "b": [x]},
             mutate=lambda x, rng, ctx: x, restart=lambda rng: 2., oracle=oracle,
             config=FuzzConfig(max_evaluations=7, stagnation_limit=2, non_improving_acceptance=0))
        self.assertGreater(result["restarts"], 0)
        self.assertEqual(len(calls), 7)
        self.assertIsNotNone(result["first_oracle_hit"])

    def test_nonfinite_discrepancy_can_hit_oracle_without_guidance_score(self):
        result = variance_guided_fuzz(0., lambda x: Observation({"a": [np.nan], "b": [1.]}),
             oracle=lambda obs: True, config=FuzzConfig(max_evaluations=1))
        self.assertIsNone(result["best_score"])
        self.assertTrue(result["records"][0]["oracle_flagged"])

    def test_domain_rejections_do_not_execute_invalid_proposals(self):
        seen = []
        def evaluate(x):
            seen.append(x)
            return {"a": [x], "b": [x]}
        result = variance_guided_fuzz(1, evaluate, validate=lambda x: x >= 0,
             mutate=lambda x, rng, ctx: -1, restart=lambda rng: 1,
             config=FuzzConfig(max_evaluations=2, stagnation_limit=2))
        self.assertEqual(seen, [1, 1])
        self.assertEqual(result["invalid_proposals"], 2)

    def test_non_improving_acceptance_and_reproducibility(self):
        config = FuzzConfig(max_evaluations=3, non_improving_acceptance=1, stagnation_limit=20)
        run = lambda: variance_guided_fuzz(1., lambda x: {"a": [x], "b": [x]},
             mutate=lambda x, rng, ctx: x + 1, config=config)
        a, b = run(), run()
        self.assertEqual(a["last_state"], 3.)
        self.assertEqual(a["records"], b["records"])

    def test_paper_minimum_variance_improvement_is_applied(self):
        result = variance_guided_fuzz(1., lambda x: {"a": [0.], "b": [x]},
             mutate=lambda x, rng, ctx: x + .0001,
             config=FuzzConfig(max_evaluations=2, non_improving_acceptance=0))
        self.assertFalse(result["records"][1]["improved"])
        self.assertFalse(result["records"][1]["accepted"])

    def test_default_mutation_preserves_nested_shape_dtype_and_does_not_mutate_input(self):
        original = {"x": np.array([[1., 2.]], dtype=np.float32)}
        mutated = default_mutation(original, np.random.default_rng(3), {"deviations": [[1.], [-1.]]}, edge_probability=0)
        self.assertEqual(mutated["x"].shape, (1, 2))
        self.assertEqual(mutated["x"].dtype, np.float32)
        np.testing.assert_array_equal(original["x"], [[1., 2.]])
        self.assertFalse(np.array_equal(mutated["x"], original["x"]))

    def test_programming_error_is_not_silently_counted_as_framework_crash(self):
        def broken(x):
            raise RuntimeError("programming error")
        with self.assertRaisesRegex(RuntimeError, "programming error"):
            variance_guided_fuzz(0, broken, config=FuzzConfig(max_evaluations=1))


if __name__ == "__main__":
    unittest.main()
