from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from execution import child_environment, execute_target, static_checks
from intent import CHECKS, build_audit_record, build_source_intent_contract, finalize_audits, summarize_metrics, validate_review


class StaticExecutionTests(unittest.TestCase):
    def test_tensorflow_alias_computation_is_rejected(self):
        for code in [
            "import tensorflow as x\nx.math.abs([-1])",
            "from tensorflow.math import abs as absolute\nabsolute([-1])",
            "import tensorflow as tf\na=tf\na.constant([1])",
        ]:
            with self.subTest(code=code):
                self.assertIn("source_framework_compute", static_checks(code)["errors"])

    def test_unused_tensorflow_import_and_comments_are_not_compute(self):
        checks = static_checks("import tensorflow as tf\n# tf.abs(x)\nimport torch\nx=torch.ones(1)")
        self.assertTrue(checks["ok"])
        self.assertEqual(checks["tensorflow_calls"], [])

    def test_syntax_and_dynamic_code(self):
        self.assertIn("syntax_error", static_checks("x = (")["errors"])
        self.assertIn("dynamic_code_or_import", static_checks("eval('1+1')")["errors"])

    def test_child_does_not_inherit_credentials(self):
        with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "fake", "ARBITRARY_SECRET": "fake", "OPENAI_API_KEY": "fake"}):
            env = child_environment(17)
        self.assertNotIn("DASHSCOPE_API_KEY", env)
        self.assertNotIn("ARBITRARY_SECRET", env)
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertEqual(env["TF_ENABLE_ONEDNN_OPTS"], "0")
        with self.assertRaises(ValueError):
            child_environment(17, {"custom_token": "fake"})

    def test_nonnegative_budget_counters_are_not_credentials(self):
        env = child_environment(17, {"EXPERIMENT_REMAINING_HTTP": "0", "EXPERIMENT_REMAINING_TOKENS": "12000"})
        self.assertEqual(env["EXPERIMENT_REMAINING_TOKENS"], "12000")
        self.assertEqual(env["EXPERIMENT_REMAINING_HTTP"], "0")
        with self.assertRaises(ValueError):
            child_environment(17, {"EXPERIMENT_REMAINING_TOKENS": "not-a-counter"})

    def test_rejected_embedded_key_is_not_written(self):
        with tempfile.TemporaryDirectory() as folder:
            # Deliberately synthetic test value; never use a real credential here.
            result = execute_target("key='sk-" + "z" * 32 + "'", folder, python_executable=sys.executable)
            self.assertFalse(result["executable"])
            self.assertFalse((Path(folder) / "target.py").exists())
            self.assertNotIn("z" * 32, (Path(folder) / "execution.json").read_text())


class SubprocessExecutionTests(unittest.TestCase):
    def test_tensor_method_trace_does_not_recurse_during_metadata_capture(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the method-trace integration fixture")
        fixtures = [
            ("torch.Tensor.reshape", "import torch\nx=torch.tensor([[1.,2.],[3.,4.]])\nresult=x.reshape(4)\n", [4]),
            ("torch.Tensor.view", "import torch\nx=torch.tensor([1.0],dtype=torch.bfloat16)\nresult=x.view(torch.int16)\n", [1]),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for index, (api, code, shape) in enumerate(fixtures):
                with self.subTest(api=api):
                    result = execute_target(code, Path(folder) / str(index), python_executable=sys.executable,
                                            expected_api=api, timeout_seconds=30)
                    self.assertTrue(result["executable"], result)
                    self.assertEqual(result["expected_api_call_count"], 1)
                    trace = json.loads(Path(result["trace_path"]).read_text())
                    self.assertEqual(trace["expected_api_calls"][0]["output"]["shape"], shape)

    def test_bounded_logs_and_nonzero_exit_are_not_success(self):
        with tempfile.TemporaryDirectory() as folder:
            result = execute_target("print('x' * 100000)\nraise ValueError('fixture')", folder,
                                    python_executable=sys.executable, require_torch=False,
                                    timeout_seconds=20, max_log_bytes=1000)
            self.assertFalse(result["runtime_ok"])
            self.assertFalse(result["executable"])
            self.assertEqual(result["reason"], "runtime_error")
            self.assertTrue(result["logs"]["stdout"]["truncated"])
            self.assertLessEqual(Path(result["stdout_path"]).stat().st_size, 1000)

    def test_timeout_is_not_success_and_output_directory_is_immutable(self):
        with tempfile.TemporaryDirectory() as folder:
            result = execute_target("while True: pass", folder, python_executable=sys.executable,
                                    require_torch=False, timeout_seconds=1)
            self.assertTrue(result["timed_out"])
            self.assertFalse(result["executable"])
            self.assertEqual(result["reason"], "timeout")
            with self.assertRaises(FileExistsError):
                execute_target("print('again')", folder, python_executable=sys.executable, require_torch=False)

    def test_torch_core_trace_and_seed_replay(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for the execution-trace integration fixture")
        traces = []
        with tempfile.TemporaryDirectory() as folder:
            for index in range(2):
                result = execute_target("import torch\nx=torch.randn(2,3)\nresult=torch.abs(x)\nprint(result.shape)",
                                        Path(folder) / str(index), python_executable=sys.executable,
                                        expected_api="torch.abs", seed=71, timeout_seconds=30)
                self.assertTrue(result["executable"], result)
                self.assertGreater(result["torch_operation_count"], 0)
                self.assertEqual(result["expected_api_call_count"], 1)
                traces.append(json.loads(Path(result["trace_path"]).read_text()))
        first = traces[0]["expected_api_calls"][0]
        second = traces[1]["expected_api_calls"][0]
        self.assertEqual(first["args"][0]["shape"], [2, 3])
        self.assertEqual(first["args"][0]["sha256"], second["args"][0]["sha256"])


class IntentAuditTests(unittest.TestCase):
    def test_source_contract_hashes_actual_values_without_target_mapping(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            source = directory / "source.py"
            source.write_text("# source fixture only", encoding="utf-8")
            values = directory / "values.npz"
            np.savez_compressed(values, x=np.array([-2.0, 3.0], dtype=np.float64))
            source_values = directory / "source.npz"
            np.savez_compressed(source_values, input_0=np.array([-2.0, 3.0], dtype=np.float64))
            descriptor = directory / "case.json"
            descriptor.write_text('{"x":{"__ndarray__":"x","dtype":"float64"}}')
            contract = build_source_intent_contract({"case_id": "fixture", "tf_api": "tf.abs",
                "pytorch_api": "torch.some_wrong_mapping", "source_code_path": str(source),
                "inputs_path": str(values), "frozen_case_path": str(descriptor), "source_inputs_path": str(source_values),
                "original_case": {"description": "absolute-value case"}})
            self.assertNotIn("torch.some_wrong_mapping", json.dumps(contract))
            self.assertEqual(contract["arrays"][0]["dtype"], "float64")
            self.assertEqual(contract["arrays"][0]["preview"], [-2.0, 3.0])
            self.assertEqual(len(contract["fixture_hashes"]), 4)

    def fixture(self):
        return build_audit_record(
            {"case_id": "tf_abs_0", "tf_api": "tf.abs", "pytorch_api": "torch.abs",
             "original_case": {"description": "absolute values including negatives", "inputs": {}},
             "source_preflight": {"executable": True}},
            "crossprobe", {"executable": True, "expected_api": "torch.abs", "code_sha256": "fixture"})

    def review(self, record, reviewer, label="preserved"):
        checks = {key: "pass" for key in CHECKS}
        if label == "changed":
            checks["core_operation"] = "fail"
        return {"review_id": record["review_id"], "reviewer": reviewer,
                "reviewer_kind": "independent_agent", "label": label,
                "checklist": checks, "rationale": "Fixture-specific API and input evidence inspected.",
                "evidence_paths": [str(Path(__file__).resolve())]}

    def test_pending_or_disagreement_is_never_preserved(self):
        record = self.fixture()
        pending = finalize_audits([record], [self.review(record, "first")])
        self.assertFalse(pending[0]["counts_as_preserved"])
        disputed = finalize_audits([record], [self.review(record, "first"), self.review(record, "second", "changed")])
        self.assertEqual(disputed[0]["review_status"], "disagreement")
        self.assertFalse(disputed[0]["counts_as_preserved"])

    def test_independent_agreement_and_adjudication(self):
        record = self.fixture()
        agreed = finalize_audits([record], [self.review(record, "first"), self.review(record, "second")])
        self.assertTrue(agreed[0]["counts_as_preserved"])
        adjudicated = finalize_audits(
            [record], [self.review(record, "first"), self.review(record, "second", "changed")],
            adjudications=[self.review(record, "third", "changed")])
        self.assertEqual(adjudicated[0]["review_status"], "adjudicated")
        self.assertFalse(adjudicated[0]["counts_as_preserved"])

    def test_empty_rationale_or_uncertain_preserved_check_is_rejected(self):
        record = self.fixture()
        review = self.review(record, "first")
        review["rationale"] = ""
        with self.assertRaises(ValueError):
            validate_review(review)
        review = self.review(record, "first")
        review["checklist"]["parameters"] = "uncertain"
        with self.assertRaises(ValueError):
            validate_review(review)

    def test_fixed_denominator_and_P_does_not_exceed_S(self):
        record = self.fixture()
        audits = finalize_audits([record], [self.review(record, "first"), self.review(record, "second")])
        results = [dict(case_id="tf_abs_0", method="crossprobe", executable=True),
                   dict(case_id="tf_abs_0", method="craft", executable=False)]
        summary = summarize_metrics(results, audits, expected_case_ids=["tf_abs_0"])
        self.assertEqual(summary["crossprobe"]["P"], 1)
        self.assertEqual(summary["craft"]["P"], 0)
        self.assertEqual(summary["craft"]["N"], summary["crossprobe"]["N"])
        with self.assertRaises(ValueError):
            summarize_metrics(results + [dict(case_id="extra", method="craft", executable=False)], audits)
        with self.assertRaises(ValueError):
            summarize_metrics(results + [results[0]], audits)


if __name__ == "__main__":
    unittest.main()
