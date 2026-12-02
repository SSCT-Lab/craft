"""TensorScope output diagnostics. Agreement is never a migration/intent gate."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def save_outputs(path, result):
    """Save observed output leaves without source-framework computation on targets."""
    arrays, structure = {}, []
    def visit(value, location):
        if isinstance(value, dict):
            for key in sorted(value): visit(value[key], location + [str(key)])
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value): visit(item, location + [str(i)])
        else:
            declared_dtype = str(getattr(value, "dtype", "unknown"))
            if hasattr(value, "detach"):
                value = value.detach().cpu()
                if str(value.dtype).endswith("bfloat16"): value = value.float()
            if hasattr(value, "numpy"): value = value.numpy()
            array = np.asarray(value)
            if "bfloat16" in declared_dtype: array = array.astype("float32")
            if array.dtype.kind == "O":
                if all(isinstance(x, (str, bytes)) for x in array.reshape(-1)): array = array.astype("S")
                else: raise TypeError("Output object arrays cannot be archived without pickle")
            key = "output_" + str(len(arrays))
            arrays[key] = array
            structure.append({"key": key, "location": location, "declared_dtype": declared_dtype,
                              "shape": list(array.shape), "storage_dtype": str(array.dtype)})
    visit(result, [])
    path = Path(path)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(structure, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_output_files(source, target, atol=1e-5, rtol=1e-5):
    result = {"agrees": True, "atol": atol, "rtol": rtol, "used_for_S_or_P": False, "leaves": []}
    with np.load(source, allow_pickle=False) as a, np.load(target, allow_pickle=False) as b:
        if a.files != b.files:
            return {**result, "agrees": False, "reason": "output_leaf_count_mismatch"}
        for key in a.files:
            x, y = a[key], b[key]
            item = {"key": key, "source_shape": list(x.shape), "target_shape": list(y.shape),
                    "source_storage_dtype": str(x.dtype), "target_storage_dtype": str(y.dtype)}
            if x.shape != y.shape: item.update(agrees=False, reason="shape_mismatch")
            elif (x.dtype.kind in "biu") != (y.dtype.kind in "biu"):
                item.update(agrees=False, reason="integer_or_boolean_vs_inexact_dtype")
            elif x.dtype.kind in "biuSU" or y.dtype.kind in "biuSU":
                item.update(agrees=bool(np.array_equal(x, y)), comparison="exact")
            else:
                finite = np.isfinite(x) & np.isfinite(y)
                with np.errstate(invalid="ignore", over="ignore"):
                    item.update(agrees=bool(np.allclose(x, y, atol=atol, rtol=rtol, equal_nan=True)),
                                comparison="absolute_relative_positionwise_nonfinite")
                    diff = np.max(np.abs(x[finite].astype(np.complex128) - y[finite].astype(np.complex128))) if finite.any() else None
                item["max_finite_absolute_difference"] = float(diff) if diff is not None and np.isfinite(diff) else None
            result["leaves"].append(item)
            result["agrees"] = result["agrees"] and item["agrees"]
    return result
