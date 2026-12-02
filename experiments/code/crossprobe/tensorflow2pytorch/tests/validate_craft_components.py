"""Three real CRAFT execution/export checks with an offline fake LLM response.

This is a component test. It makes NO network request and is not comparison data.
"""
import copy
import json
import sys
import uuid
import runpy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from prepare_data import DATA, EXPERIMENT, bare_comparator, read_cases, load_frozen_case, write_json, load_native, digest, export_script
from craft_adapter import CraftAdapter
from execution import execute_target


class OfflineClient:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(model="OFFLINE_TEST_DOUBLE_NO_NETWORK", usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"operation":"skip"}'))])


def main():
    directory = EXPERIMENT / "validation/craft_components" / ("run_" + uuid.uuid4().hex[:10])
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    for api in ["tf.math.abs", "tf.broadcast_to", "tf.transpose"]:
        case = next(c for c in read_cases() if c["tf_api"] == api and c["seed_index"] == (3 if api == "tf.broadcast_to" else 0))
        case = json.loads((DATA / "cases" / case["case_id"] / "case.json").read_text(encoding="utf-8"))
        if case["source_preflight"]["status"] != "eligible":
            raise RuntimeError("Need source-only preflight before component validation: " + api)
        client = OfflineClient()
        result = CraftAdapter(client, output_root=directory / "mock_artifacts", documents={api: "official documentation fixture", case["pytorch_api"]: "official documentation fixture"}).run(case)
        result["validation_only"] = True
        result["llm_backend"] = "offline_fake_client_no_network"
        if not result.get("target_code_path"):
            raise AssertionError(result)
        execution = execute_target(Path(result["target_code_path"]).read_text(encoding="utf-8"), directory / (case["case_id"] + "_execute"), python_executable=sys.executable, seed=case["seed"], expected_api=case["pytorch_api"])
        if not execution["executable"]:
            raise AssertionError(execution)
        results.append({"case_id": case["case_id"], "api": api, "native_status": result["status"], "executable": execution["executable"], "offline_fake_calls": client.calls, "result": result, "execution": execution})
    # Regression: target-only params may not propagate into the frozen source.
    case = json.loads((DATA / "cases" / next(c["case_id"] for c in read_cases() if c["tf_api"] == "tf.math.abs" and c["seed_index"] == 0) / "case.json").read_text(encoding="utf-8"))
    comparator = bare_comparator(case["seed"])
    original = load_frozen_case(case)
    comparator._fixed_source_case = copy.deepcopy(original)
    target = copy.deepcopy(original)
    target.update({"api": "torch.abs", "dim": 1, "keepdim": True, "perm": [0, 1]})
    source, _ = comparator._materialize_shared_tensors(case["tf_api"], "torch.abs", original, target)
    assert "dim" not in source and "keepdim" not in source and "perm" not in source
    execution = comparator._execute_test_case_sequential(case["tf_api"], "torch.abs", original, target)
    assert execution["tf_success"], execution
    native = load_native()
    source_int = native.tf.constant([2**60], dtype=native.tf.int64)
    target_int = native.torch.tensor([2**60+1], dtype=native.torch.int64)
    assert comparator.compare_tensors(source_int, target_int)[0] is False
    assert comparator.compare_tensors({"leaf": [source_int]}, {"leaf": [target_int]})[0] is False
    for dtype in ["bfloat16", "string", "bool", "complex64"]:
        values = copy.deepcopy(comparator.generate_numpy_data({"shape": [2, 3], "dtype": dtype}))
        assert str(comparator._tf_tensor(values).dtype) == "<dtype: '" + dtype + "'>"
        if dtype == "bfloat16":
            assert str(comparator._torch_from_numpy(values).dtype) == "torch.bfloat16"
    # Export is the full reconstruction, including native comparison-side output
    # alignment. These are synthetic component fixtures, never pilot outcomes.
    import numpy as np
    comparator._fixed_source_case = None
    fixtures = [
        ("conv_nhwc", "tf.nn.conv2d", "torch.nn.functional.conv2d",
         {"input":np.arange(12,dtype="float32").reshape(1,3,4,1),
          "filters":np.array([1.,2.,3.,4.],dtype="float32").reshape(2,2,1,1),
          "strides":[1,1,1,1],"padding":"VALID","data_format":"NHWC"}),
        ("one_hot_axis", "tf.one_hot", "torch.nn.functional.one_hot",
         {"indices":np.array([0,2],dtype="int32"),"depth":3,"axis":0,
          "on_value":2.5,"off_value":-.5,"dtype":"float64"}),
    ]
    normalization_replays=[]
    for name,source_api,target_api,flat in fixtures:
        source_case={**copy.deepcopy(flat),"api":source_api}
        target_case={**copy.deepcopy(flat),"api":target_api,"_tf_api":source_api}
        source_case,target_case=comparator._materialize_shared_tensors(source_api,target_api,source_case,target_case)
        native_result=comparator._execute_test_case_sequential(source_api,target_api,source_case,target_case)
        assert native_result["tf_success"] and native_result["pytorch_success"] and native_result["results_match"],native_result
        source_path=export_script(comparator,source_case,source_api,"tf",directory/(name+"_source.py"))
        target_path=export_script(comparator,target_case,target_api,"torch",directory/(name+"_target.py"))
        source_value=runpy.run_path(source_path)["result"].numpy()
        target_values=runpy.run_path(target_path)
        target_value=target_values["result"]
        assert source_value.shape==target_value.shape,(name,source_value.shape,target_value.shape)
        assert source_value.dtype==target_value.dtype,(name,source_value.dtype,target_value.dtype)
        assert np.allclose(source_value,target_value,atol=1e-5,rtol=1e-5,equal_nan=True),name
        replay=execute_target(Path(target_path).read_text(encoding="utf-8"),directory/(name+"_execute"),python_executable=sys.executable,seed=20261116,expected_api=target_api)
        assert replay["executable"],replay
        normalization_replays.append({"fixture":name,"native":native_result,"source_shape":list(source_value.shape),"exported_shape":list(target_value.shape),"raw_target_shape":list(target_values["raw_result"].shape),"source_dtype":str(source_value.dtype),"exported_dtype":str(target_value.dtype),"execution":replay})
    report = {"validation_only": True, "live_api_calls": 0,
              "source_immutability_regression": "passed", "integer_exact_nested_regression": "passed",
              "declared_dtype_regression": "passed",
              "output_normalization_regression":"passed",
              "output_normalization_replays":normalization_replays,
              "code_sha256": {p.name: digest(p) for p in [EXPERIMENT / "code/prepare_data.py", EXPERIMENT / "code/craft_adapter.py", Path(__file__)]},
              "three_real_export_replays": results}
    write_json(directory / "summary.json", report)
    write_json(EXPERIMENT / "validation/craft_components/latest_pass.json", {"summary_path": str(directory / "summary.json"), "exported_scripts_replayed": len(results),"normalized_export_replays":len(normalization_replays)})
    print(json.dumps({"validation_only": True, "live_api_calls": 0, "exported_scripts_replayed": len(results), "source_immutability_regression": "passed"}))


if __name__ == "__main__":
    main()
