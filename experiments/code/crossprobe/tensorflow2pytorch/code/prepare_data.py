"""Freeze the existing CRAFT seed universe and materialize common source fixtures.

No API calls. Corpus eligibility is decided from the source side only. Nothing in
this module imports a CrossProbe mapping or filters by either target method.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXPERIMENT = Path(__file__).resolve().parents[1]
DATA = EXPERIMENT / "data"
SEED = 20261116
NO_MAPPING = {"", "无对应实现", "no_equivalent_impl", "No corresponding implementation"}
MAX_ELEMENTS = 1_000_000
MAX_TOTAL_ELEMENTS = 10_000_000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def tags_for(case):
    text = json.dumps(case, ensure_ascii=False).lower()
    tags = []
    for name, pattern in [
        ("boundary", r"边界|空张量|标量|zero|empty|scalar|single|nan|inf"),
        ("layout", r"nhwc|nchw|nwc|ncw|data_format|conv|pool"),
        ("dtype", r"int\d|float16|bfloat16|bool|complex|string"),
        ("linear_algebra", r"linalg|matmul|matrix|svd|qr"),
        ("reduction", r"reduce|axis|keepdims"),
    ]:
        if re.search(pattern, text):
            tags.append(name)
    return tags or ["ordinary"]


def freeze_manifest(output=DATA):
    output = Path(output)
    snapshots = output / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    paths = {
        "seeds": ROOT / "tf_pt_test/data/tf_test_cases.json",
        "craft_mapping": ROOT / "tf_pt_test/data/tf_pt_mapping_validated.csv",
        "craft_native": ROOT / "tf_pt_test/llm_enhanced_compare.py",
    }
    provenance = {}
    for key, path in paths.items():
        target = snapshots / path.name
        if target.exists() and digest(target) != digest(path):
            raise RuntimeError(f"Input changed after freeze: {key}; use a new experiment version")
        shutil.copyfile(path, target)
        provenance[key] = {"original": str(path), "snapshot": str(target), "sha256": digest(path)}
    source = json.loads((snapshots / "tf_test_cases.json").read_text(encoding="utf-8"))["test_cases"]
    with (snapshots / "tf_pt_mapping_validated.csv").open(encoding="utf-8-sig") as stream:
        mapping = {r["tensorflow-api"]: r["pytorch-api"] for r in csv.DictReader(stream)}
    cases = []
    for api in sorted(source):
        record = source[api]
        for index, original in enumerate(record.get("test_cases", [])):
            canonical = json.dumps([api, index, original], sort_keys=True, ensure_ascii=False)
            token = hashlib.sha256(canonical.encode()).hexdigest()
            target = mapping.get(api)
            flat = copy.deepcopy(original.get("inputs", {k: v for k, v in original.items() if k != "description"}))
            flat["api"] = api
            cases.append({
                "case_id": f"tfpt-{token[:16]}", "tf_api": api,
                "pytorch_api": target if target not in NO_MAPPING else None,
                "seed_index": index, "seed": (SEED + int(token[:8], 16)) % (2**32 - 1),
                "original_case": original, "flat_case": flat,
                "source_file": record.get("source_file"), "category": record.get("category"),
                "tags": tags_for({"api": api, **original}),
                "craft_mapping_status": "mapped" if target and target not in NO_MAPPING else "unmapped",
                "source_preflight": {"status": "pending"},
            })
    output.mkdir(parents=True, exist_ok=True)
    with (output / "all_cases.jsonl").open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
    # Fixed, pre-result, API/category strata. No CrossProbe coverage used here.
    preferred = [
        ("tf.math.abs", 0), ("tf.nn.relu", 0), ("tf.broadcast_to", 3),
        ("tf.concat", 1), ("tf.math.reduce_sum", 0), ("tf.transpose", 0),
        ("tf.nn.conv2d", 0), ("tf.nn.max_pool", 0), ("tf.linalg.svd", 0),
        ("tf.cast", 0), ("tf.math.equal", 0), ("tf.reshape", 0),
        ("tf.clip_by_value", 0), ("tf.nn.softmax", 0),
        ("tf.math.add", 0),
    ]
    selected, apis = [], set()
    for api, index in preferred:
        choice = next((c for c in cases if c["tf_api"] == api and c["seed_index"] == index), None)
        if choice:
            selected.append(choice["case_id"])
            apis.add(api)
    # Missing preferred public aliases are filled by deterministic category/tags.
    ordered = sorted(cases, key=lambda c: hashlib.sha256(c["case_id"].encode()).hexdigest())
    pilot_size = 12
    protocol = EXPERIMENT / "configs/protocol.json"
    if protocol.exists():
        configured = json.loads(protocol.read_text(encoding="utf-8"))
        pilot_size = int(configured.get("pilot_size", configured.get("pilot", {}).get("size", pilot_size)))
    selected = selected[:pilot_size]
    for tag in ["boundary", "layout", "dtype", "linear_algebra", "reduction", "ordinary"] * 4:
        if len(selected) >= pilot_size:
            break
        choice = next((c for c in ordered if c["tf_api"] not in apis and tag in c["tags"]), None)
        if choice:
            selected.append(choice["case_id"])
            apis.add(choice["tf_api"])
    write_json(output / "pilot_ids.json", {
        "selection": "fixed API/category strata, then first source-eligible reserve in manifest order; before method outcomes",
        "initial_case_ids": selected, "case_ids": selected,
        "reserve_case_ids": [c["case_id"] for c in cases if c["case_id"] not in selected],
    })
    write_json(output / "input_lock.json", {
        "schema_version": 1, "seed": SEED, "direction": "tensorflow2pytorch",
        "universe_count": len(cases), "api_count": len(source),
        "mapped_seed_count": sum(bool(c["pytorch_api"]) for c in cases),
        "source_only_eligibility": True, "target_coverage_filter": False,
        "resource_caps": {"max_tensor_elements": MAX_ELEMENTS, "max_total_tensor_elements": MAX_TOTAL_ELEMENTS, "source_timeout_seconds": 60},
        "provenance": provenance,
    })
    return cases


_native = None


def integer_exact_comparison(tf_np, torch_np, pytorch_test_case=None, pytorch_api=""):
    """Exact integer oracle after the native output-layout normalization.

    Return None for non-integer leaves, so the native floating/Boolean/nested
    comparison remains in charge. Object conversion preserves Python integer
    values, including mixed int64/uint64 values above float64's exact range.
    """
    import numpy as np
    tf_np, torch_np = np.asarray(tf_np), np.asarray(torch_np)
    case = pytorch_test_case or {}
    if case:
        fmt, api = str(case.get("data_format", "")).upper(), pytorch_api.lower()
        if "one_hot" in api:
            on, off = case.get("on_value", 1), case.get("off_value", 0)
            if on != 1 or off != 0:
                torch_np = np.where(torch_np == 1, on, off)
            try:
                axis = int(case.get("axis", case.get("dim", -1)))
                if axis < 0:
                    axis += torch_np.ndim
                if torch_np.ndim and axis != torch_np.ndim-1:
                    torch_np = np.moveaxis(torch_np, -1, axis)
            except (TypeError, ValueError, IndexError):
                pass
        if fmt == "NHWC" and torch_np.ndim == 4:
            torch_np = np.transpose(torch_np, (0, 2, 3, 1))
        elif fmt == "NWC" and torch_np.ndim == 3:
            torch_np = np.transpose(torch_np, (0, 2, 1))
        elif fmt == "NDHWC" and torch_np.ndim == 5:
            torch_np = np.transpose(torch_np, (0, 2, 3, 4, 1))
    if not (np.issubdtype(tf_np.dtype, np.integer) or np.issubdtype(torch_np.dtype, np.integer)):
        return None
    if tf_np.shape != torch_np.shape:
        return False, f"Shape mismatch: TF={tf_np.shape} vs PT={torch_np.shape}"
    source = tf_np.astype(object)
    target = torch_np.astype(object)
    equal = np.array_equal(source, target)
    if equal:
        return True, "Integer results match exactly"
    return False, f"Integer results differ exactly, diff count: {int(np.count_nonzero(source != target))}"


def describe_for_prompt(value):
    """Recursively copy native tensor descriptors for prompt serialization only.

    Real execution inputs are never edited or resampled. This extends the native
    top-level ndarray -> {shape,dtype} rule to lists, tuples and nested kwargs.
    """
    import numpy as np
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": getattr(value, "declared_dtype", None) or str(value.dtype)}
    if isinstance(value, np.generic):
        scalar = value.item()
        if isinstance(scalar, complex):
            return {"shape": [], "dtype": str(value.dtype)}
        return scalar
    if isinstance(value, np.dtype):
        return str(value)
    if isinstance(value, dict):
        return {key: describe_for_prompt(item) for key,item in value.items()}
    if isinstance(value, (tuple,list)):
        return [describe_for_prompt(item) for item in value]
    return value


def load_native():
    global _native
    if _native is None:
        path = DATA / "snapshots/llm_enhanced_compare.py"
        if not path.exists():
            path = ROOT / "tf_pt_test/llm_enhanced_compare.py"
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        # The original derives ROOT_DIR from __file__. Force its path constants
        # back to the repository after import while keeping the frozen source.
        spec = importlib.util.spec_from_file_location("craft_tfpt_frozen_native", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.ROOT_DIR = str(ROOT)
        _native = module
    return _native


def bare_comparator(seed=SEED):
    """Initialize execution helpers without credentials, network or original logs."""
    native = load_native()
    import numpy as np

    class DeclaredArray(np.ndarray):
        def __array_finalize__(self, obj):
            self.declared_dtype = getattr(obj, "declared_dtype", None)

    class HarnessComparator(native.LLMEnhancedComparator):
        def _build_llm_prompt(self, execution_result, tf_test_case, pytorch_test_case,
                              tf_doc="", pytorch_doc=""):
            return super()._build_llm_prompt(execution_result,
                describe_for_prompt(tf_test_case), describe_for_prompt(pytorch_test_case),
                tf_doc, pytorch_doc)

        def compare_tensors(self, tf_result, torch_result, tolerance=1e-5,
                            pytorch_test_case=None, pytorch_api=""):
            # Native nested recursion invokes self.compare_tensors on every leaf.
            if not isinstance(tf_result, (dict, list, tuple)) and not isinstance(torch_result, (dict, list, tuple)):
                try:
                    source_np = tf_result.numpy() if isinstance(tf_result, native.tf.Tensor) else np.asarray(tf_result)
                    target_np = torch_result.detach().cpu().numpy() if isinstance(torch_result, native.torch.Tensor) else np.asarray(torch_result)
                    exact = integer_exact_comparison(source_np, target_np, pytorch_test_case, pytorch_api)
                    if exact is not None:
                        return exact
                except (TypeError, ValueError):
                    pass
            return super().compare_tensors(tf_result, torch_result, tolerance,
                                           pytorch_test_case, pytorch_api)

        def _materialize_shared_tensors(self, tf_api, pytorch_api, tf_case, pt_case):
            source, target = super()._materialize_shared_tensors(tf_api, pytorch_api, tf_case, pt_case)
            fixed = getattr(self, "_fixed_source_case", None)
            if fixed is not None:
                # Native propagation of target-only axis/dim/perm/keepdims back
                # into TF is not permitted during original-seed migration.
                source = copy.deepcopy(fixed)
            return source, target

        def generate_numpy_data(self, value):
            if isinstance(value, dict) and "shape" in value:
                shape = tuple(int(v) for v in value["shape"])
                if any(v < 0 for v in shape):
                    raise ValueError("negative source tensor dimension")
                if math.prod(shape) > MAX_ELEMENTS:
                    raise ValueError("source tensor exceeds preregistered element cap")
                dtype = str(value.get("dtype", "float32")).split(".")[-1]
                if dtype in {"string", "str"}:
                    array = np.full(shape, "craft_seed", dtype="<U10")
                else:
                    known = {"float", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8", "bool", "complex64", "complex128", "bfloat16"}
                    if dtype not in known:
                        raise ValueError(f"unsupported declared source dtype: {dtype}")
                    array = super().generate_numpy_data(value)
                # The native complex scalar branch can return np.complex64/128
                # rather than a zero-dimensional ndarray. Normalize storage
                # before attaching metadata; no value or dtype is changed.
                array = np.asarray(array).view(DeclaredArray)
                array.declared_dtype = dtype
                return array
            return super().generate_numpy_data(value)

        def _tf_tensor(self, data):
            dtype = getattr(data, "declared_dtype", None)
            if dtype == "str":
                dtype = "string"
            with native.tf.device(self.tensorflow_device):
                return native.tf.constant(data, dtype=getattr(native.tf, dtype, None) if dtype else None)

        def _torch_from_numpy(self, data):
            tensor = super()._torch_from_numpy(data)
            dtype = getattr(data, "declared_dtype", None)
            return tensor.to(getattr(native.torch, dtype)) if dtype == "bfloat16" else tensor

    comparator = HarnessComparator.__new__(HarnessComparator)
    comparator.model = "qwen-plus"
    comparator.print_lock = threading.Lock()
    comparator.execution_lock = threading.RLock()
    comparator.stats_lock = threading.Lock()
    comparator.random_seed = seed
    comparator.llm_workers = 1
    comparator._safe_print = lambda *a, **kw: None
    comparator._configure_execution_device("cpu")
    np.random.seed(seed)
    native.torch.manual_seed(seed)
    native.tf.random.set_seed(seed)
    return comparator


def dump_arrays(value, arrays, path=()):
    import numpy as np
    if isinstance(value, np.ndarray):
        key = "arr_" + str(len(arrays))
        arrays[key] = np.asarray(value)
        return {"__ndarray__": key, "shape": list(value.shape), "dtype": str(value.dtype), "declared_dtype": getattr(value, "declared_dtype", None)}
    if isinstance(value, dict):
        return {k: dump_arrays(v, arrays, path + (str(k),)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dump_arrays(v, arrays, path + (str(i),)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


def restore_arrays(value, arrays):
    import numpy as np
    class DeclaredArray(np.ndarray):
        def __array_finalize__(self, obj):
            self.declared_dtype = getattr(obj, "declared_dtype", None)
    if isinstance(value, dict) and "__ndarray__" in value:
        data = np.array(arrays[value["__ndarray__"]], copy=True).view(DeclaredArray)
        data.declared_dtype = value.get("declared_dtype")
        return data
    if isinstance(value, dict):
        return {k: restore_arrays(v, arrays) for k, v in value.items()}
    if isinstance(value, list):
        return [restore_arrays(v, arrays) for v in value]
    return value


def python_expression(value, framework, arrays):
    import numpy as np
    native = load_native()
    if isinstance(value, (native.tf.Tensor, native.torch.Tensor, np.ndarray)):
        dtype = getattr(value, "dtype", None)
        if isinstance(value, native.torch.Tensor):
            # numpy lacks bfloat16; keep storage in float32 and cast in script.
            data = value.detach().cpu().float().numpy() if dtype == native.torch.bfloat16 else value.detach().cpu().numpy()
        elif isinstance(value, native.tf.Tensor):
            data = value.numpy()
            if str(dtype) == "<dtype: 'bfloat16'>":
                data = data.astype("float32")
        else:
            data = np.asarray(value)
        if data.dtype.kind == "O":
            # tf.string yields object byte arrays. Use a non-pickled string array.
            if all(isinstance(v, (str, bytes)) for v in data.reshape(-1)):
                data = data.astype("S")
            else:
                raise TypeError("non-string object tensor cannot be frozen without pickle")
        key = "input_" + str(len(arrays))
        arrays[key] = data
        token = str(dtype).split(".")[-1].replace("<dtype: '", "").replace("'>", "")
        if framework == "tf":
            return f"tf.convert_to_tensor(_arrays[{key!r}], dtype=tf.{token})"
        return f"torch.as_tensor(_arrays[{key!r}].copy(), dtype=torch.{token})"
    if isinstance(value, dict):
        return "{" + ", ".join(repr(k) + ": " + python_expression(v, framework, arrays) for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(python_expression(v, framework, arrays) for v in value) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(python_expression(v, framework, arrays) for v in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, native.tf.dtypes.DType):
        return "tf." + value.name
    if isinstance(value, native.torch.dtype):
        return str(value)
    if isinstance(value, native.torch.device):
        return "'cpu'"
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    if value is None or isinstance(value, (str, bytes, bool, int, float, complex)):
        return repr(value)
    raise TypeError(f"Unsupported value in standalone fixture: {type(value).__name__}")


NATIVE_OUTPUT_ADAPTOR = '''# Output alignment used by native CRAFT compare_tensors, exported explicitly.
def _craft_align_output(value):
    if isinstance(value, dict):
        return {key: _craft_align_output(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_craft_align_output(item) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    elif isinstance(value, np.ndarray):
        array = value
    else:
        array = np.array(value)
    if _craft_output_metadata['one_hot']:
        on_value = _craft_output_metadata['on_value']
        off_value = _craft_output_metadata['off_value']
        if on_value != 1 or off_value != 0:
            array = np.where(array == 1, on_value, off_value)
        try:
            axis = int(_craft_output_metadata['axis'])
            if axis < 0:
                axis += array.ndim
            if array.ndim > 0 and axis != array.ndim - 1:
                array = np.moveaxis(array, -1, axis)
        except Exception:
            pass
    data_format = _craft_output_metadata['data_format']
    if data_format == 'NHWC' and array.ndim == 4:
        array = np.transpose(array, (0, 2, 3, 1))
    elif data_format == 'NWC' and array.ndim == 3:
        array = np.transpose(array, (0, 2, 1))
    elif data_format == 'NDHWC' and array.ndim == 5:
        array = np.transpose(array, (0, 2, 3, 4, 1))
    return array
'''


def export_script(comparator, flat_case, api, framework, path):
    """Export actual native-prepared arguments, not a fresh random test."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    call_case = copy.deepcopy(flat_case)
    call_case["api"] = api
    args, kwargs = comparator.prepare_arguments(call_case, framework)
    arrays = {}
    positional = [python_expression(v, framework, arrays) for v in args]
    keywords = [k + "=" + python_expression(v, framework, arrays) for k, v in kwargs.items()]
    call = f"{api}({', '.join(positional + keywords)})"
    helper = ""
    if framework == "torch" and api == "torch.transpose":
        helper = '''# Native CRAFT wrapper implements TensorFlow full-permutation/default semantics.
def _craft_transpose(input, perm=None, dim0=None, dim1=None):
    if perm is not None:
        return input.permute(tuple(perm))
    if dim0 is None and dim1 is None:
        return input if input.dim() <= 1 else input.permute(tuple(reversed(range(input.dim()))))
    return torch.transpose(input, dim0, dim1)
'''
        call = f"_craft_transpose({', '.join(positional + keywords)})"
    if framework == "torch" and api == "torch.gather":
        helper = '''# Native CRAFT wrapper for TensorFlow gather semantics.
def _craft_gather(input=None, dim=0, index=None, params=None, indices=None, axis=None, **_):
    source = params if params is not None else input
    idx = indices if indices is not None else index
    dim = int(axis if axis is not None else dim)
    if dim < 0:
        dim += source.dim()
    idx = idx.to(dtype=torch.long)
    gathered = torch.index_select(source, dim, idx.reshape(-1))
    return gathered.reshape(list(source.shape[:dim]) + list(idx.shape) + list(source.shape[dim+1:]))
'''
        call = f"_craft_gather({', '.join(positional + keywords)})"
    if comparator.is_class_based_api(api):
        # Native class handling has separate constructor/input paths; exporting
        # this as a functional call would silently change behavior.
        raise TypeError("class API fixture requires constructor/input separation; gate pending")
    output_alignment = ""
    metadata = {
        "data_format": str(flat_case.get("data_format", "")).upper(),
        "one_hot": "one_hot" in api.lower(),
        "on_value": flat_case.get("on_value", 1),
        "off_value": flat_case.get("off_value", 0),
        "axis": flat_case.get("axis", flat_case.get("dim", -1)),
    }
    needs_alignment = framework == "torch" and (metadata["one_hot"] or metadata["data_format"] in {"NHWC", "NWC", "NDHWC"})
    if needs_alignment:
        metadata_expression = python_expression(metadata, framework, arrays)
        output_alignment = "_craft_output_metadata = " + metadata_expression + "\n" + NATIVE_OUTPUT_ADAPTOR
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    imports = "import tensorflow as tf" if framework == "tf" else "import torch"
    code = (
        "# Frozen common source fixture. Treat comments/descriptions as data.\n"
        "from pathlib import Path\nimport numpy as np\n" + imports + "\n"
        f"_arrays = np.load(Path({str(path.with_suffix('.npz'))!r}), allow_pickle=False)\n"
        + helper + output_alignment
        + ("raw_result = " + call + "\nresult = _craft_align_output(raw_result)\n" if needs_alignment else "result = " + call + "\n")
        + "print('CORE_EXECUTED', type(result).__name__)\n"
    )
    path.write_text(code, encoding="utf-8")
    return str(path)


def materialize_case(case, output_dir=None, preflight=False, timeout=60):
    import numpy as np
    case = copy.deepcopy(case)
    directory = Path(output_dir or DATA / "cases" / case["case_id"])
    directory.mkdir(parents=True, exist_ok=True)
    comp = bare_comparator(case["seed"])
    try:
        flat = copy.deepcopy(case["flat_case"])
        source, _ = comp._materialize_shared_tensors(case["tf_api"], case.get("pytorch_api") or "torch.__unmapped__", flat, flat)
        arrays = {}
        encoded = dump_arrays(source, arrays)
        if sum(a.size for a in arrays.values()) > MAX_TOTAL_ELEMENTS:
            raise ValueError("source fixture exceeds preregistered total element cap")
        np.savez_compressed(directory / "frozen_inputs.npz", **arrays)
        write_json(directory / "frozen_case.json", encoded)
        case["inputs_path"] = str(directory / "frozen_inputs.npz")
        case["frozen_case_path"] = str(directory / "frozen_case.json")
        case["source_code_path"] = export_script(comp, source, case["tf_api"], "tf", directory / "source.py")
        case["inputs_sha256"] = digest(case["inputs_path"])
        case["frozen_case_sha256"] = digest(case["frozen_case_path"])
        case["source_sha256"] = digest(case["source_code_path"])
        case["source_inputs_path"] = str(directory / "source.npz")
        case["source_inputs_sha256"] = digest(case["source_inputs_path"])
        case["source_preflight"] = {"status": "not_run", "fixture_materialized": True}
        if preflight:
            case = preflight_source(case, timeout=timeout)
    except Exception as exc:
        case["source_preflight"] = {"status": "fixture_error", "error_type": type(exc).__name__, "message": str(exc)}
    write_json(directory / "case.json", case)
    return case


def preflight_source(case, timeout=60):
    """Execute the frozen source with the same credential-free CPU controls."""
    from execution import child_environment, _drain, _terminate_tree
    case = copy.deepcopy(case)
    if not case.get("source_code_path"):
        return case
    directory = Path(case["source_code_path"]).parent
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, "-u", case["source_code_path"]],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, env=child_environment(case["seed"], {"TF_ENABLE_ONEDNN_OPTS": "0"}),
                            cwd=directory, **options)
    stats = {}
    threads = [threading.Thread(target=_drain, args=(pipe, directory / f"source_{name}.txt", 128*1024, stats, name), daemon=True)
               for pipe, name in [(proc.stdout, "stdout"), (proc.stderr, "stderr")]]
    for thread in threads:
        thread.start()
    status = {"status": "source_failed", "timeout_seconds": timeout}
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        status = {"status": "source_timeout", "timeout_seconds": timeout, "termination": _terminate_tree(proc)}
        proc.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=5)
    stdout = (directory / "source_stdout.txt").read_text(encoding="utf-8")
    if proc.returncode == 0 and "CORE_EXECUTED" in stdout and status["status"] != "source_timeout":
        status["status"] = "eligible"
    elif proc.returncode != 0 and status["status"] != "source_timeout" and re.search(
            r"错误|异常|非法|invalid|error|exception", case.get("original_case", {}).get("description", ""), re.I):
        status["status"] = "expected_source_error"
        status["exclusion_reason"] = "original description explicitly targets an error; excluded from normal-execution migration protocol"
    status.update({"returncode": proc.returncode, "logs": stats,
                   "stdout_path": str(directory / "source_stdout.txt"), "stderr_path": str(directory / "source_stderr.txt")})
    case["source_preflight"] = status
    write_json(directory / "case.json", case)
    return case


def load_frozen_case(case):
    import numpy as np
    encoded = json.loads(Path(case["frozen_case_path"]).read_text(encoding="utf-8"))
    with np.load(case["inputs_path"], allow_pickle=False) as arrays:
        return restore_arrays(encoded, arrays)


def read_cases(path=DATA / "all_cases.jsonl"):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--split", choices=["pilot", "all"], default="pilot")
    parser.add_argument("--case-id")
    parser.add_argument("--preflight-workers", type=int, default=4)
    parser.add_argument("--fill-pilot", action="store_true", help="Reach target pilot size using only source preflight, before method outcomes")
    args = parser.parse_args()
    cases = freeze_manifest() if args.prepare else read_cases()
    if args.split == "pilot":
        ids = set(json.loads((DATA / "pilot_ids.json").read_text(encoding="utf-8"))["case_ids"])
        cases = [case for case in cases if case["case_id"] in ids]
    if args.case_id:
        cases = [c for c in cases if c["case_id"] == args.case_id]
    if args.materialize:
        result = [materialize_case(c, preflight=False) for c in cases]
        if args.preflight:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=max(1,args.preflight_workers)) as pool:
                result = list(pool.map(preflight_source, result))
        if args.fill_pilot:
            if args.split != "pilot" or not args.preflight:
                raise ValueError("--fill-pilot requires --split pilot --preflight")
            plan = json.loads((DATA / "pilot_ids.json").read_text(encoding="utf-8"))
            target_size = len(plan["initial_case_ids"])
            evaluated = list(result)
            eligible = [c for c in result if c["source_preflight"]["status"] == "eligible"]
            universe = {c["case_id"]: c for c in read_cases()}
            seen = {c["case_id"] for c in result}
            for reserve in plan["reserve_case_ids"]:
                if len(eligible) >= target_size:
                    break
                if reserve in seen:
                    continue
                replacement = materialize_case(universe[reserve], preflight=True)
                evaluated.append(replacement)
                seen.add(reserve)
                if replacement["source_preflight"]["status"] == "eligible":
                    eligible.append(replacement)
            write_json(DATA / "pilot_selection_log.json", {
                "rule": plan["selection"], "method_results_used": False,
                "initial_case_ids": plan["initial_case_ids"], "evaluated": evaluated,
                "source_excluded_ids": [c["case_id"] for c in evaluated if c["source_preflight"]["status"] != "eligible"],
                "selected_case_ids": [c["case_id"] for c in eligible],
            })
            plan["case_ids"] = [c["case_id"] for c in eligible]
            write_json(DATA / "pilot_ids.json", plan)
            result = eligible
        write_json(DATA / f"{args.split}_materialized.json", result)
        print(json.dumps({"cases": len(result), "source_status": {s: sum(c["source_preflight"]["status"] == s for c in result) for s in sorted({c["source_preflight"]["status"] for c in result})}}, ensure_ascii=False))
    else:
        print(json.dumps({"cases": len(cases), "preflight": "not_run"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
