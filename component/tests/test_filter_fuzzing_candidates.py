"""Regression checks for false exclusions and source-corpus accounting."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from component.filter_fuzzing_candidates import classify, collect, strict_json


def sample(target: str = "tensorflow") -> dict:
    return {
        "round": 1, "mutation_strategy": "boundary", "is_bug_candidate": True,
        "torch_test_case": {"api": "torch.add"},
        f"{target}_test_case": {"api": "tf.add" if target == "tensorflow" else "paddle.add"},
        "execution_result": {
            "torch_success": True, f"{target}_success": True,
            "torch_error": None, f"{target}_error": None,
            "comparison_error": "NaN 位置不一致", "results_match": False,
        },
    }


class ExclusionTests(unittest.TestCase):
    def test_numerical_or_semantic_disagreement_survives(self) -> None:
        for error in ("NaN 位置不一致", "Inf 位置不一致", "数值不一致，最大差异: 0.00001",
                      "形状不一致: torch=(2,3), tf=(3,2)", "结果不一致: torch=nan, tf=0.0"):
            with self.subTest(error=error):
                record = sample()
                record["execution_result"]["comparison_error"] = error
                self.assertEqual(classify(record, "tensorflow")[0], "candidate")

    def test_comparator_exception_requires_success_on_both_sides(self) -> None:
        record = sample()
        record["execution_result"]["comparison_error"] = "比较过程出错: numpy boolean subtract"
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "comparator_exception"))
        record["execution_result"]["torch_success"] = False
        record["execution_result"]["torch_error"] = "RuntimeError: unknown failure"
        self.assertEqual(classify(record, "tensorflow")[0], "candidate")

    def test_only_exact_equal_scalar_nan_is_excluded(self) -> None:
        record = sample()
        record["execution_result"]["comparison_error"] = "结果不一致: torch=nan, tf=nan"
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "equal_scalar_nan"))

    def test_crash_is_not_hidden_by_another_exclusion_rule(self) -> None:
        record = sample()
        record["execution_result"].update(
            comparison_error="比较过程出错: segmentation fault", tensorflow_success=False,
            tensorflow_error="AbortedError: backend failed")
        self.assertEqual(classify(record, "tensorflow")[:2], ("candidate", "critical_runtime_symptom"))

    def test_missing_kernel_and_generic_signature_errors_are_not_false_positives(self) -> None:
        for error in ("RuntimeError: kernel not registered for float16",
                      "TypeError: clamp() received an invalid combination of arguments",
                      "TypeError: Got an unexpected keyword argument 'axis'"):
            with self.subTest(error=error):
                record = sample()
                record["execution_result"].update(tensorflow_success=False, tensorflow_error=error)
                self.assertEqual(classify(record, "tensorflow")[0], "candidate")

    def test_constructor_parameter_must_be_present(self) -> None:
        record = sample()
        record["tensorflow_test_case"] = {"api": "tf.keras.layers.Dropout", "rate": 0.0}
        record["execution_result"].update(tensorflow_success=False,
            tensorflow_error="TypeError: Dropout.__init__() missing 1 required positional argument: 'rate'")
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "dropped_constructor_argument"))
        del record["tensorflow_test_case"]["rate"]
        self.assertEqual(classify(record, "tensorflow")[0], "candidate")

    def test_matrix_dispatch_requires_recorded_tensor(self) -> None:
        record = sample("paddle")
        record["paddle_test_case"] = {"api": "paddle.mm", "mat2": {"shape": [2, 2]}}
        record["execution_result"].update(paddle_success=False,
            paddle_error="TypeError: mm() missing 1 required positional argument: 'mat2'")
        self.assertEqual(classify(record, "paddle")[:2], ("excluded", "dropped_matrix_argument"))
        record["paddle_test_case"]["mat2"] = None
        self.assertEqual(classify(record, "paddle")[0], "candidate")

    def test_string_argument_requires_matching_input_type(self) -> None:
        record = sample()
        record["torch_test_case"] = {"api": "torch.full", "fill_value": "nan"}
        record["execution_result"].update(torch_success=False,
            torch_error="TypeError: full(): argument 'fill_value' must be Number, not str")
        before = copy.deepcopy(record)
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "string_scalar_argument"))
        self.assertEqual(record, before)
        record["torch_test_case"]["fill_value"] = 3.0
        self.assertEqual(classify(record, "tensorflow")[0], "candidate")

    def test_conjugate_export_error_is_harness_failure(self) -> None:
        record = sample()
        record["execution_result"].update(torch_success=False,
            torch_error="RuntimeError: Can't call numpy() on Tensor that has conjugate bit set. Use tensor.resolve_conj().numpy() instead.")
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "tensor_export_failure"))

    def test_dot_alias_requires_wrong_named_argument(self) -> None:
        record = sample()
        record["torch_test_case"] = {"api": "torch.dot", "other": {"shape": [2]}}
        record["execution_result"].update(torch_success=False,
            torch_error='TypeError: dot() missing 1 required positional arguments: "tensor"')
        self.assertEqual(classify(record, "tensorflow")[:2], ("excluded", "dot_parameter_alias"))
        record["torch_test_case"]["tensor"] = {"shape": [2]}
        self.assertEqual(classify(record, "tensorflow")[0], "candidate")


class CorpusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.suite = Path(self.tmp.name) / "pt_tf_test"
        (self.suite / "fuzzing/result").mkdir(parents=True)
        self.filename = "torch_add_fuzzing_result_20260201_010000.json"
        self.raw = {"results": [{"fuzzing_results": [sample(), sample()]}]}
        self.path = self.suite / "fuzzing/result" / self.filename
        self.path.write_text(json.dumps(self.raw))
        brief = {"operator": "torch_add", "file": self.filename, "round": 1,
                 "mutation_strategy": "boundary", "torch_error": None, "tensorflow_error": None,
                 "comparison_error": "NaN 位置不一致"}
        self.report = {"summary": {"total_operators": 1, "total_bug_candidates": 2},
                       "details": {"only_comparison_error": [brief, copy.deepcopy(brief)]}}
        self.report_path = self.suite / "fuzzing/bug_candidates_report.json"
        self.report_path.write_text(json.dumps(self.report))

    def test_repeated_records_are_not_silently_deduplicated(self) -> None:
        records, hashes = collect(self.suite, "tensorflow")
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0]["candidate_id"], records[1]["candidate_id"])
        self.assertIn("fuzzing/result/" + self.filename, hashes)

    def test_same_count_different_corpus_is_rejected(self) -> None:
        self.report["details"]["only_comparison_error"][0]["round"] = 3
        self.report_path.write_text(json.dumps(self.report))
        with self.assertRaisesRegex(ValueError, "do not match"):
            collect(self.suite, "tensorflow")

    def test_missing_candidate_evidence_is_not_counted_as_exclusion(self) -> None:
        del self.raw["results"][0]["fuzzing_results"][0]["execution_result"]
        self.path.write_text(json.dumps(self.raw))
        with self.assertRaises(ValueError):
            collect(self.suite, "tensorflow")

    def test_nonfinite_export_is_valid_json(self) -> None:
        encoded = strict_json({"v": [float("nan"), float("inf"), -float("inf")]})
        decoded = json.loads(encoded, parse_constant=lambda value: self.fail(value))
        self.assertEqual(decoded, {"v": ["NaN", "Infinity", "-Infinity"]})


if __name__ == "__main__":
    unittest.main()
