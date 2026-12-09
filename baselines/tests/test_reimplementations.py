"""Paper-component contracts and cache compatibility; never benchmark outcomes."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.implementation import identity, report_identity
from baselines.mirror_cache import build_cache, make_catalog, validate_cache
from baselines.reimplementations.dllens_core import ConstraintSolver, PropertyMutator, UnsupportedConstraint, invariant_constraints
from baselines.reimplementations.gandalf_core import CNNEnvironment, Feedback, Grammar, metric_d, select_action
from baselines.runtime import DEFAULT_CONFIG, ROOT, configuration_issues, inspect_tool, read_json, stage, write_json


class DLLensComponents(unittest.TestCase):
    def test_typed_solution_matches_tensor_and_scalar_constraints(self):
        solver = ConstraintSolver({"x_ndims": "int", "x_shape_0": "int", "x_dtype": "str", "axis": "int", "ratio": "real", "flag": "bool"})
        result = solver.solve(["assert (x.ndims == 2) is True", "x.shape[0] == 3", "x.dtype in ['float32']",
                               "-x.ndims <= axis < x.ndims", "axis == -1", "3 * ratio == 1", "flag is False"])
        self.assertEqual(result.status, "sat")
        self.assertEqual(result.values, {"x_ndims": 2, "x_shape_0": 3, "x_dtype": "float32", "axis": -1,
                                         "ratio": {"numerator": 1, "denominator": 3}, "flag": False})
        self.assertEqual(solver.solve(["axis > 2", "axis < 1"]).status, "unsat")

    def test_unsupported_constraints_do_not_silently_disappear(self):
        solver = ConstraintSolver({"axis": "int"})
        for expression in ("__import__('os').system('true')", "axis / 2 > 1", "axis is 1", "x.shape[axis] == 2", "unknown == 2", "axis", "axis + 'text' > 1"):
            with self.subTest(expression=expression):
                self.assertFalse(solver.validate_constraint(expression))
                with self.assertRaises(UnsupportedConstraint): solver.solve([expression])

    def test_invariants_use_all_observed_valid_samples(self):
        samples = [{"x": np.ones((2, 3), dtype="float32"), "axis": 0}, {"x": np.zeros((4, 3), dtype="float32"), "axis": 1}]
        constraints = invariant_constraints(samples)
        self.assertEqual(set(constraints), {"assert (x.ndims == 2) is True", "assert (x.dtype == 'float32') is True", "assert (x.shape[1] == 3) is True"})
        solver = ConstraintSolver({"x_ndims": "int", "x_dtype": "str", "x_shape_1": "int"})
        self.assertEqual(solver.solve(constraints).status, "sat")
        with self.assertRaises(ValueError): invariant_constraints([])
        with self.assertRaises(ValueError): invariant_constraints([{"x": 1}, {"y": 1}])

    def test_mutations_have_paper_bounds_and_seed_reproducibility(self):
        mutator = PropertyMutator(seed=42, num_element_limit=3125)
        self.assertEqual([x for _, x in mutator.mutate(0)], list(range(-5, 6)))
        self.assertEqual([x for _, x in mutator.mutate(True)], [False, True])
        self.assertEqual(mutator.mutate("unchanged"), [])
        self.assertTrue(all(-100 <= x <= 100 for _, x in mutator.mutate(0.0)))
        first = PropertyMutator(seed=42, num_element_limit=3125).mutate(np.ones((2, 3), dtype="float32"))
        second = PropertyMutator(seed=42, num_element_limit=3125).mutate(np.ones((2, 3), dtype="float32"))
        self.assertEqual([x.ndim for key, x in first if key == "ndims"], list(range(6)))
        self.assertEqual({str(x.dtype) for key, x in first if key == "dtype"}, {"float16", "float32", "float64"})
        for (key, a), (key2, b) in zip(first, second):
            self.assertEqual(key, key2); np.testing.assert_array_equal(a, b)
            self.assertLessEqual(a.size, 3125)


class GandalfComponents(unittest.TestCase):
    def test_metric_d_requires_explicit_evidence(self):
        self.assertEqual(metric_d(Feedback("inconsistency", difference=2, confidence=.25), (1, 2, 3)), .5)
        self.assertEqual(metric_d(Feedback("crash", data_mean=.25), (1, 2, 3)), .5)
        self.assertEqual(metric_d(Feedback("nonfinite", data_mean=.25), (1, 2, 3)), .75)
        for feedback in (Feedback("timeout"), Feedback("crash"), Feedback("inconsistency", difference=float("nan"), confidence=1)):
            with self.assertRaises(ValueError): metric_d(feedback, (1, 1, 1))

    def test_selection_descends_q_and_respects_cfg_mask(self):
        rng = np.random.default_rng(17)
        actions = {select_action([10, 40, 30, 20], [0, 2, 3], epsilon=0, top_k=2, rng=rng) for _ in range(200)}
        self.assertEqual(actions, {2, 3})
        self.assertEqual(select_action([10, 40], [0], epsilon=1, top_k=6, rng=rng), 0)

    def test_derivation_and_trap_do_not_execute_an_invalid_terminal(self):
        grammar = Grammar(("conv", "relu", "dead"), "start", "output",
                          frozenset({("start", "conv"), ("start", "dead"), ("conv", "relu"), ("relu", "output")}))
        calls = []
        def backend(graph):
            calls.append(graph)
            return Feedback("inconsistency", difference=2, confidence=.25)
        env = CNNEnvironment(grammar, backend, seed=17, min_depth=1, max_depth=3, reward_weights=(1, 1, 1), trap_penalty=-20)
        np.testing.assert_array_equal(env.reset(), [0, 0, 0, 1])
        self.assertEqual(env.valid_actions(), [0])
        with self.assertRaises(ValueError): env.step(2)
        self.assertFalse(env.step(0)[2]); self.assertEqual(env.step(1)[1:], (.5, True))
        self.assertEqual(calls, [("start", "conv"), ("start", "conv", "relu", "output")])
        env.reset(); env.step(0)
        self.assertEqual(env.step(1)[1:], (-20, True))
        self.assertEqual(len(calls), 3)
        with self.assertRaises(ValueError): env.step(0)


class MirrorCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.catalog = {"status": "synthetic_fixture", "apis": {
            fw: [{"name": prefix + ".first", "params": "input alpha", "desc": "dense beta"},
                 {"name": prefix + ".second", "params": "", "desc": "dense beta"}]
            for fw, prefix in (("pytorch", "torch"), ("tensorflow", "tf"))}}
        self.path = self.root / "catalog.json"
        write_json(self.path, self.catalog)

    def build(self):
        def encode(texts):
            return np.array([[3, 4] if "first" in text else [4, -3] for text in texts])
        return build_cache(self.path, self.root / "cache", encode, model={"id": "synthetic"}, name_policy="leaf")

    def test_all_pairs_exact_cosine_empty_policy_and_run_rejection(self):
        manifest = self.build(); cache = self.root / "cache"
        self.assertEqual(manifest["score_count"], 48)
        rows = read_json(cache / "results/pytorch_name/tensorflow/torch.first.json")
        np.testing.assert_allclose([r["similarity"] for r in rows], [1, 0], atol=1e-12)
        rows = read_json(cache / "results/tensorflow_para/tensorflow/tf.second.json")
        self.assertEqual([r["similarity"] for r in rows], [0, 0])
        validate_cache(cache, for_run=False)
        with self.assertRaisesRegex(ValueError, "Synthetic"): validate_cache(cache)
        (cache / "results/pytorch_name/tensorflow/torch.first.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "hash"): validate_cache(cache, for_run=False)

    def test_encoder_failure_leaves_no_complete_manifest(self):
        with self.assertRaisesRegex(ValueError, "zero"):
            build_cache(self.path, self.root / "bad", lambda texts: np.zeros((len(texts), 2)), model={}, name_policy="full")
        self.assertFalse((self.root / "bad/cache_manifest.json").exists())
        with self.assertRaisesRegex(ValueError, "scores"):
            build_cache(self.path, self.root / "large", None, model={}, name_policy="full", max_scores=1)

    def test_native_staging_rejects_a_synthetic_cache(self):
        import sys
        if not (ROOT / "baselines/vendor/mirrorfuzz/MirrorFuzz/src").exists():
            self.skipTest("Fetch pinned source for staging contract")
        self.build()
        config = read_json(DEFAULT_CONFIG)
        config["tools"]["mirrorfuzz"].update(implementation_profile="paper_reimplementation_v1",
            native_cache_dir=str(self.root / "cache"), framework_pythons={"pytorch": sys.executable, "tensorflow": sys.executable})
        config["llm"]["model"] = "fixture-not-called"
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            stage("mirrorfuzz", config, self.root / "work", self.root)

    def test_duplicate_metadata_requires_explicit_resolution(self):
        scope = {"status": "candidate", "frameworks": {"pytorch": ["torch.first"], "tensorflow": ["tf.first"]}}
        write_json(self.root / "scope.json", scope)
        for fw, prefix in (("pytorch", "torch"), ("tensorflow", "tf")):
            rows = [{"api_name": prefix + ".first", "parameters": "input alpha", "api_description": "dense beta"}] * 2
            if fw == "pytorch": rows[1] = dict(rows[1], parameters="conflicting parameter")
            write_json(self.root / fw / f"{fw}_api_list_jsons.json", rows)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            make_catalog(self.root / "scope.json", self.root, self.root / "selected.json")
        scope["metadata_row_indices"] = {"pytorch": {"torch.first": 1}}
        write_json(self.root / "scope.json", scope)
        result = make_catalog(self.root / "scope.json", self.root, self.root / "selected.json")
        self.assertEqual(result["apis"]["pytorch"][0]["params"], "conflicting parameter")
        self.assertEqual(result["selected_rows"]["tensorflow"]["tf.first"], 0)

    def test_real_pinned_mather_reads_generated_rows_in_requested_order(self):
        source = ROOT / "baselines/vendor/mirrorfuzz/MirrorFuzz/src/APIsMatcher/Mather.py"
        if not source.exists(): self.skipTest("Fetch pinned source for consumer contract")
        self.build()
        module_path = self.root / "cache/Mather.py"
        module_path.write_bytes(source.read_bytes())
        spec = importlib.util.spec_from_file_location("fixture_mather", module_path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        values = module.get_semantic_similarity(["torch.first"], ["tf.second", "tf.first"], "pytorch", "tensorflow", "name")
        np.testing.assert_allclose(values, [0, 1], atol=1e-12)
        targets = self.catalog["apis"]["tensorflow"]
        values = module.calculate_similarity(self.catalog["apis"]["pytorch"][0], self.catalog["apis"], targets,
                                             "pytorch", "tensorflow", "sem", 1, .35, .5)
        self.assertEqual(values[0][0], "tf.first")
        self.assertAlmostEqual(values[0][1]["final_similarity"], 1)

    def test_official_operation_and_parameter_matching_end_to_end(self):
        import re
        source = ROOT / "baselines/vendor/mirrorfuzz/MirrorFuzz/src/APIsMatcher/Mather.py"
        if not source.exists(): self.skipTest("Fetch pinned source for consumer contract")
        self.catalog["apis"] = {fw: [{"name": f"{prefix}.op{i}", "params": f"parameter{i}", "desc": f"documentation{i}"}
                                    for i in range(8)] for fw, prefix in (("pytorch", "torch"), ("tensorflow", "tf"))}
        write_json(self.path, self.catalog)
        def encode(texts):
            return np.eye(8)[[int(re.search(r"\d+$", text)[0]) for text in texts]]
        build_cache(self.path, self.root / "cache", encode, model={"id": "synthetic"}, name_policy="leaf")
        module_path = self.root / "cache/Mather.py"
        module_path.write_bytes(source.read_bytes())
        spec = importlib.util.spec_from_file_location("fixture_mather_full", module_path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        for src, dst, name in (("pytorch", "tensorflow", "torch.op0"), ("tensorflow", "pytorch", "tf.op0"), ("pytorch", "pytorch", "torch.op0")):
            operation, parameter = module.calc_text_and_sem_sim(name, src, dst, "both")
            self.assertEqual(len(operation), 6)
            self.assertEqual(len(parameter), 2)
            self.assertAlmostEqual(max(operation.values()), 1)
            self.assertFalse(set(operation) & set(parameter))


class ProvenanceTests(unittest.TestCase):
    def test_components_cannot_be_launched_as_full_baselines(self):
        config = read_json(DEFAULT_CONFIG)
        for name in ("dllens", "gandalf"):
            upstream = identity(name, config)
            config["tools"][name]["implementation_profile"] = "paper_reimplementation_v1"
            local = identity(name, config)
            self.assertNotEqual(upstream["digest"], local["digest"])
            self.assertTrue(local["component_only"])
            self.assertTrue(any("not an integrated" in issue for issue in configuration_issues(name, config)))
        self.assertEqual(report_identity({"config": config})["implementation_profile"], "legacy_unrecorded")

    def test_upstream_solver_methods_stay_blocked_despite_local_solver(self):
        if not (ROOT / "baselines/vendor/dllens").exists(): self.skipTest("Fetch pinned source for audit")
        audit = inspect_tool("dllens", read_json(DEFAULT_CONFIG))
        methods = {issue["symbol"] for issue in audit["issues"] if issue["kind"] == "missing_core_method"}
        self.assertEqual(methods, {"ConstraintSolver.solve", "ConstraintSolver.validate_constraint"})


if __name__ == "__main__":
    unittest.main()
