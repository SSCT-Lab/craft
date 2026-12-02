import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from craft_adapter import CraftAdapter
from prepare_data import freeze_manifest, tags_for, integer_exact_comparison, NATIVE_OUTPUT_ADAPTOR, describe_for_prompt


def outcome(success=True, match=True):
    return {"tf_success": True, "pytorch_success": success, "results_match": match,
            "status": "consistent" if success and match else "inconsistent" if success else "pytorch_error"}


class FakeComparator:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.sources = []

    def _materialize_shared_tensors(self, source_api, target_api, source, target):
        return copy.deepcopy(source), copy.deepcopy(target)

    def _execute_test_case_sequential(self, source_api, target_api, source, target):
        self.sources.append(copy.deepcopy(source))
        return next(self.outcomes)

    def _build_llm_prompt(self, *args):
        return "native prompt"


class FakeClient:
    def __init__(self, operations):
        self.operations = iter(operations)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        operation = next(self.operations)
        if isinstance(operation, BaseException):
            raise operation
        if isinstance(operation, tuple) and operation[0] == "raw":
            text = operation[1]
        elif isinstance(operation, dict):
            text = json.dumps(operation)
        else:
            data = {"operation": operation, "tensorflow_test_case": {"api": "tf.abs", "x": 999},
                    "pytorch_test_case": {"api": "torch.abs", "x": -1}}
            text = json.dumps(data)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], model="qwen-plus", usage=None)


class CraftSchedulerTests(unittest.TestCase):
    def run_adapter(self, outcomes, operations):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        client = FakeClient(operations)
        comparator = FakeComparator(outcomes)
        case = {"case_id": "fixture", "tf_api": "tf.abs", "pytorch_api": "torch.abs", "seed": 1,
                "source_preflight": {"status": "eligible"}}
        def export(comp, value, api, framework, path):
            import numpy as np
            Path(path).write_text("result = 1\n", encoding="utf-8")
            np.savez_compressed(Path(path).with_suffix(".npz"))
            return str(path)
        with patch("craft_adapter.bare_comparator", return_value=comparator), \
             patch("craft_adapter.load_frozen_case", return_value={"api": "tf.abs", "x": -1}), \
             patch("craft_adapter.export_script", side_effect=export):
            result = CraftAdapter(client, output_root=self.temp.name, documents={"tf.abs": "TF official docs", "torch.abs": "Torch official docs"}).run(case)
        return result, client, comparator

    def test_initial_pass_has_three_fuzz_rounds_but_one_migration(self):
        result, client, _ = self.run_adapter([outcome()] * 4, ["mutation"] * 3)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(len(result["fuzz_attempts"]), 3)
        self.assertEqual(len(client.calls), 3)
        self.assertTrue(result["executable"])

    def test_two_repairs_have_one_fuzz_and_source_is_immutable(self):
        result, client, comp = self.run_adapter([outcome(False), outcome(False), outcome(), outcome()], ["repair", "repair", "mutation"])
        self.assertEqual(result["assigned_fuzz_rounds"], 1)
        self.assertEqual([src["x"] for src in comp.sources[:3]], [-1, -1, -1])
        self.assertEqual(comp.sources[3]["x"], 999)
        self.assertEqual(len(result["attempts"]), 3)

    def test_numerical_difference_is_runtime_success_not_repaired(self):
        result, client, _ = self.run_adapter([outcome(True, False)], [])
        self.assertTrue(result["executable"])
        self.assertTrue(result["candidate_inconsistency"])
        self.assertEqual(len(client.calls), 0)
        self.assertEqual(result["fuzz_attempts"], [])

    def test_mutation_not_allowed_to_rescue_failed_original_migration(self):
        result, client, _ = self.run_adapter([outcome(False)], ["mutation"])
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertFalse(result["executable"])

    def test_three_repairs_exhausted_without_a_fourth_call(self):
        result, client, _ = self.run_adapter([outcome(False)] * 4, ["repair"] * 3)
        self.assertEqual(result["status"], "migration_failed")
        self.assertEqual(len(result["attempts"]), 4)
        self.assertEqual(len(client.calls), 3)

    def test_malformed_json_is_a_model_failure_not_transport_failure(self):
        result, _, _ = self.run_adapter([outcome(False)], [("raw", "{bad JSON}")])
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertEqual(result["generation_failure"]["stage"], "repair")
        self.assertNotIn("infrastructure_error", result)

    def test_nonobject_json_is_rejected_without_get_crash(self):
        for reply in ["[]", "null", "42", '"hello"']:
            with self.subTest(reply=reply):
                result, _, _ = self.run_adapter([outcome(False)], [("raw", reply)])
                self.assertEqual(result["status"], "invalid_model_output")
                self.assertFalse(result["executable"])

    def test_invalid_fuzz_reply_preserves_original_migration_success(self):
        result, _, _ = self.run_adapter([outcome()], [("raw", "not JSON")])
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertEqual(result["generation_failure"]["stage"], "fuzz")
        self.assertTrue(result["executable"])
        self.assertTrue(Path(result["target_code_path"]).is_file())
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["fuzz_attempts"], [])

    def test_unsupported_model_dtype_is_normal_generation_failure(self):
        reply = {"operation": "repair", "pytorch_test_case": {"api": "torch.abs", "x": {"shape": [1], "dtype": "invented_float"}}}
        result, _, comp = self.run_adapter([outcome(False)], [reply])
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertFalse(result["executable"])
        self.assertEqual(len(comp.sources), 1)

    def test_model_resource_shape_is_rejected_before_materialization(self):
        reply = {"operation": "mutation", "tensorflow_test_case": {"api": "tf.abs", "x": {"shape": [10**8]}},
                 "pytorch_test_case": {"api": "torch.abs", "x": {"shape": [10**8]}}}
        result, _, comp = self.run_adapter([outcome()], [reply])
        self.assertEqual(result["status"], "invalid_model_output")
        self.assertTrue(result["executable"])
        self.assertEqual(len(comp.sources), 1)

    def test_only_sdk_errors_are_classified_request_failed(self):
        import httpx
        from openai import APITimeoutError
        result, _, _ = self.run_adapter([outcome(False)], [APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))])
        self.assertEqual(result["status"], "request_failed")
        self.assertIn("infrastructure_error", result)
        from qwen_client import QwenRequestError, BudgetExceeded
        for known_failure in [QwenRequestError('sanitized request failure'), BudgetExceeded('campaign budget reached')]:
            with self.subTest(error_type=type(known_failure).__name__):
                result, _, _ = self.run_adapter([outcome(False)], [known_failure])
                self.assertEqual(result['status'], 'request_failed')
        with self.assertRaisesRegex(RuntimeError, "unexpected client bug"):
            self.run_adapter([outcome(False)], [RuntimeError("unexpected client bug")])

    def test_unexpected_harness_error_is_not_relabelled_model_failure(self):
        with patch.object(FakeComparator, "_materialize_shared_tensors", side_effect=RuntimeError("harness defect")):
            with self.assertRaisesRegex(RuntimeError, "harness defect"):
                self.run_adapter([outcome()], [])


class ManifestTests(unittest.TestCase):
    def test_source_universe_keeps_unmapped_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = freeze_manifest(directory)
            self.assertEqual(len(cases), 1053)
            self.assertEqual(len({c["case_id"] for c in cases}), 1053)
            self.assertTrue(any(c["pytorch_api"] is None for c in cases))
            again = freeze_manifest(directory)
            self.assertEqual([c["case_id"] for c in cases], [c["case_id"] for c in again])

    def test_tags_preserve_boundary_layout_dtype(self):
        tags = tags_for({"description": "empty NHWC input", "dtype": "bfloat16"})
        self.assertEqual(set(tags), {"boundary", "layout", "dtype"})


class IntegerOracleTests(unittest.TestCase):
    def test_adjacent_large_int64_values_do_not_pass_float_tolerance(self):
        import numpy as np
        a, b = np.array([2**60], dtype="int64"), np.array([2**60+1], dtype="int64")
        self.assertTrue(np.allclose(a, b, atol=1e-5, rtol=1e-5))
        self.assertFalse(integer_exact_comparison(a, b)[0])

    def test_mixed_signed_unsigned_never_promotes_through_float64(self):
        import numpy as np
        a, b = np.array([2**63-1], dtype="int64"), np.array([2**63], dtype="uint64")
        self.assertFalse(integer_exact_comparison(a, b)[0])

    def test_exact_integer_layout_and_one_hot_normalization(self):
        import numpy as np
        source = np.arange(12, dtype="int64").reshape(1,2,3,2)
        target = source.transpose(0,3,1,2)
        self.assertTrue(integer_exact_comparison(source,target,{"data_format":"NHWC"})[0])
        source = np.array([[7,3],[3,7]],dtype="int64")
        target = np.array([[1,0],[0,1]],dtype="int64")
        self.assertTrue(integer_exact_comparison(source,target,{"on_value":7,"off_value":3},"torch.nn.functional.one_hot")[0])

    def test_float_comparison_is_delegated_to_native(self):
        import numpy as np
        self.assertIsNone(integer_exact_comparison(np.array([1.]),np.array([1.000001])))


class ExportOutputAdaptorTests(unittest.TestCase):
    def normalize(self, value, metadata):
        import numpy as np
        namespace = {"np": np, "torch": SimpleNamespace(Tensor=type("UnusedTensor", (), {})),
                     "_craft_output_metadata": {"one_hot":False,"data_format":"","axis":-1,"on_value":1,"off_value":0,**metadata}}
        exec(NATIVE_OUTPUT_ADAPTOR, namespace)
        return namespace["_craft_align_output"](value)

    def test_channel_last_output_layouts_match_native_normalization(self):
        import numpy as np
        for shape, fmt, perm in [((1,2,3),"NWC",(0,2,1)),((1,2,3,4),"NHWC",(0,2,3,1)),((1,2,3,4,5),"NDHWC",(0,2,3,4,1))]:
            with self.subTest(data_format=fmt):
                raw = np.arange(np.prod(shape)).reshape(shape)
                actual = self.normalize(raw,{"data_format":fmt})
                self.assertTrue(np.array_equal(actual,raw.transpose(perm)))

    def test_one_hot_nondefault_values_and_axis_match_native_numpy_order(self):
        import numpy as np
        raw = np.eye(3,dtype="int64")[[0,2]]
        actual = self.normalize(raw,{"one_hot":True,"on_value":2.5,"off_value":-.5,"axis":0})
        expected = np.moveaxis(np.where(raw==1,2.5,-.5),-1,0)
        self.assertTrue(np.array_equal(actual,expected))
        self.assertEqual(actual.dtype,expected.dtype)

    def test_nested_outputs_are_aligned_leaf_by_leaf(self):
        import numpy as np
        raw=np.arange(6).reshape(1,2,3)
        actual=self.normalize({"a":[raw],"b":(raw,)},{"data_format":"NWC"})
        self.assertTrue(np.array_equal(actual["a"][0],raw.transpose(0,2,1)))
        self.assertTrue(np.array_equal(actual["b"][0],raw.transpose(0,2,1)))


class ScalarComplexMaterializationRegression(unittest.TestCase):
    def test_native_complex_scalar_keeps_value_dtype_and_executes_both_methods(self):
        import numpy as np
        from prepare_data import bare_comparator, load_native
        native = load_native()
        comparator = bare_comparator(20261116)
        for dtype in ["complex64", "complex128"]:
            with self.subTest(dtype=dtype):
                descriptor = {"shape":[],"dtype":dtype}
                np.random.seed(20261116)
                expected = native.LLMEnhancedComparator.generate_numpy_data(comparator,descriptor)
                np.random.seed(20261116)
                actual = comparator.generate_numpy_data(descriptor)
                self.assertIsInstance(actual,np.ndarray)
                self.assertEqual(actual.shape,())
                self.assertEqual(actual.dtype,np.asarray(expected).dtype)
                self.assertTrue(np.array_equal(actual,np.asarray(expected)))
                self.assertEqual(actual.declared_dtype,dtype)
                result = comparator._execute_test_case_sequential("tf.math.abs","torch.abs",
                    {"api":"tf.math.abs","x":actual},
                    {"api":"torch.abs","x":actual.copy()})
                self.assertTrue(result["tf_success"],result)
                self.assertTrue(result["pytorch_success"],result)
                self.assertTrue(result["results_match"],result)


class RecursivePromptDescriptionRegression(unittest.TestCase):
    def test_nested_concat_arrays_become_descriptors_without_changing_values(self):
        import numpy as np
        arrays=[np.arange(16,dtype="float32").reshape(4,4),np.eye(4,dtype="float32")]
        originals=[a.copy() for a in arrays]
        flat={"api":"tf.concat","values":arrays,"axis":np.int64(1)}
        described=describe_for_prompt(flat)
        self.assertEqual(described["values"],[{"shape":[4,4],"dtype":"float32"}]*2)
        self.assertEqual(described["axis"],1)
        json.dumps(described)
        for value,before in zip(arrays,originals):
            self.assertTrue(np.array_equal(value,before))

    def test_tuple_kwargs_zero_dimensional_arrays_and_scalar_metadata(self):
        import numpy as np
        scalar=np.asarray(2+3j,dtype="complex128")
        original={"args":(np.arange(3,dtype="int32"),),"kwargs":{"value":scalar,"axis":np.int32(-1),"keepdims":np.bool_(True),"dtype":np.dtype("complex128")}}
        described=describe_for_prompt(original)
        self.assertEqual(described["kwargs"]["value"],{"shape":[],"dtype":"complex128"})
        self.assertEqual(described["kwargs"]["dtype"],"complex128")
        self.assertEqual(described["kwargs"]["axis"],-1)
        self.assertIs(described["kwargs"]["keepdims"],True)
        self.assertIsInstance(original["args"],tuple)
        self.assertEqual(scalar.item(),2+3j)
        json.dumps(described)

    def test_actual_native_prompt_builds_for_nested_concat_and_kwargs(self):
        import numpy as np
        from prepare_data import bare_comparator
        comp=bare_comparator(20261116)
        value=comp.generate_numpy_data({"shape":[4,4],"dtype":"float32"})
        source={"api":"tf.concat","values":[value,value.copy()],"axis":np.int64(1),
                "kwargs":{"nested":(np.asarray(1+2j,dtype="complex64"),)}}
        target={**source,"api":"torch.cat"}
        result={"tf_api":"tf.concat","pytorch_api":"torch.cat","status":"consistent",
                "tf_success":True,"pytorch_success":True,"results_match":True}
        prompt=comp._build_llm_prompt(result,source,target,"TF docs fixture","Torch docs fixture")
        self.assertIn('"shape": [',prompt)
        self.assertIn('"complex64"',prompt)
        self.assertIsInstance(source["values"][0],np.ndarray)


if __name__ == "__main__":
    unittest.main()
