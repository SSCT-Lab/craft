"""Materialize the documented DLLens sample assignment subset and align eager inputs.

Native constructors infer source dtypes. Random NumPy values are redrawn from an
explicit local seed. Source scripts and counterpart function bodies are data.
"""
from __future__ import annotations

import argparse
import ast
import math
from pathlib import Path

import numpy as np

from ..runtime import DEFAULT_CONFIG, read_json, sha256, write_json
from .dllens_core import invariant_constraints


class UnsupportedSample(ValueError):
    pass


def qualified(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return qualified(node.value) + "." + node.attr
    raise UnsupportedSample("Expected a literal constructor or dtype")


def materialize(script, names, framework, seed, max_elements=65536):
    import tensorflow as tf
    import torch
    if framework not in ("pytorch", "tensorflow") or max_elements < 1:
        raise ValueError("Invalid source framework or element budget")
    if len(script) > 100_000:
        raise UnsupportedSample("Sample exceeds parser budget")
    tree = ast.parse(script)
    if sum(1 for _ in ast.walk(tree)) > 10000:
        raise UnsupportedSample("Sample exceeds parser budget")
    values = {}
    rng = np.random.RandomState(seed)
    redrawn = False
    dtypes = {"bool", "int8", "int16", "int32", "int64", "uint8", "float16",
              "float32", "float64", "complex64", "complex128", "half", "double"}
    def check_size(data):
        pending = [data]
        remaining = max_elements
        while pending:
            item = pending.pop()
            if isinstance(item, (tuple, list)):
                remaining -= len(item)
                if remaining >= 0:
                    pending.extend(item)
            elif isinstance(item, (np.ndarray, torch.Tensor)) or tf.is_tensor(item):
                remaining -= math.prod(item.shape)
            else:
                remaining -= 1
            if remaining < 0:
                raise UnsupportedSample("Input exceeds materialization budget")
    def value(node):
        nonlocal redrawn
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            items = [value(item) for item in node.elts]
            return tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, (ast.Constant, ast.UnaryOp)):
            literal = ast.literal_eval(node)
            if literal is None or type(literal) in (bool, float, int, complex, str):
                return literal
        if not isinstance(node, ast.Call):
            raise UnsupportedSample("Unsupported expression: " + type(node).__name__)
        call = qualified(node.func)
        if call == "np.random.randn" and not node.keywords:
            dims = [ast.literal_eval(item) for item in node.args]
            if len(dims) > 8 or any(type(i) is not int or not 0 <= i <= max_elements for i in dims) or math.prod(dims) > max_elements:
                raise UnsupportedSample("Random tensor exceeds shape limits")
            redrawn = True
            return rng.randn(*dims)
        allowed = {"np.array": np.array}
        prefix = "torch" if framework == "pytorch" else "tf"
        allowed.update({"torch.tensor": torch.tensor} if framework == "pytorch" else {"tf.constant": tf.constant})
        if call not in allowed or len(node.args) != 1 or [k.arg for k in node.keywords] not in ([], ["dtype"]):
            raise UnsupportedSample("Unsupported constructor/signature: " + call)
        kwargs = {}
        if node.keywords:
            dtype = node.keywords[0].value
            kind = "np" if call == "np.array" else prefix
            if isinstance(dtype, ast.Constant) and isinstance(dtype.value, str):
                if kind == "torch":
                    raise UnsupportedSample("Torch tensor dtype must be a dtype object")
                token = dtype.value
            else:
                parts = qualified(dtype).split(".")
                if len(parts) != 2 or parts[0] != kind:
                    raise UnsupportedSample("Unsupported dtype namespace")
                token = parts[1]
            if token not in dtypes:
                raise UnsupportedSample("Unsupported dtype: " + token)
            if isinstance(dtype, ast.Constant):
                kwargs["dtype"] = token
            elif kind == "np":
                kwargs["dtype"] = np.dtype(token)
            else:
                kwargs["dtype"] = getattr(tf if kind == "tf" else torch, token)
        data = value(node.args[0])
        check_size(data)
        return allowed[call](data, **kwargs)
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise UnsupportedSample("Only simple assignments are supported")
        item = value(stmt.value)
        check_size(item)
        values[stmt.targets[0].id] = item
    if not set(names).issubset(values):
        raise UnsupportedSample("Missing declared inputs")
    return {name: values[name] for name in names}, redrawn


def convert_input(value, target):
    """Preserve tensor dtype/shape, scalar values and ordered container types."""
    import tensorflow as tf
    import torch
    if target not in ("pytorch", "tensorflow", "numpy"):
        raise ValueError("Unknown target framework")
    if isinstance(value, (list, tuple)):
        return type(value)(convert_input(item, target) for item in value)
    if tf.is_tensor(value):
        array = value.numpy()
    elif isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        return value
    array = np.array(array, copy=True)
    if target == "tensorflow":
        return tf.convert_to_tensor(array)
    if target == "pytorch":
        return torch.from_numpy(array)
    return array


def direct_wrapper(script, framework, inputs, functions):
    """Interpret an official wrapper consisting of a single reviewed native call."""
    tree = ast.parse(script)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedSample("Expected one wrapper definition")
    f = tree.body[0]
    if (f.name != framework + "_call" or f.decorator_list or len(f.body) != 1
            or not isinstance(f.body[0], ast.Return) or not isinstance(f.body[0].value, ast.Call)
            or f.args.vararg or f.args.kwarg or f.args.kwonlyargs or f.args.posonlyargs):
        raise UnsupportedSample("Unsupported wrapper structure")
    names = [arg.arg for arg in f.args.args]
    if set(inputs) - set(names):
        raise UnsupportedSample("Arguments differ from wrapper signature")
    bound = dict(zip(reversed(names), (ast.literal_eval(n) for n in reversed(f.args.defaults))))
    bound.update(inputs)
    if set(bound) != set(names):
        raise UnsupportedSample("Missing wrapper argument")
    call = f.body[0].value
    name = qualified(call.func)
    if name not in functions:
        raise UnsupportedSample("Unreviewed native call: " + name)
    def argument(node):
        if isinstance(node, ast.Name) and node.id in bound:
            return bound[node.id]
        raise UnsupportedSample("Expected direct argument forwarding")
    if any(kw.arg is None for kw in call.keywords):
        raise UnsupportedSample("Keyword expansion is unsupported")
    return functions[name](*[argument(arg) for arg in call.args],
                           **{kw.arg: argument(kw.value) for kw in call.keywords})


def output_check(ref, other, oracle):
    if ref.shape != other.shape or ref.dtype != other.dtype:
        return {"matches": False, "reason": "shape_or_dtype", "source": [list(ref.shape), str(ref.dtype)],
                "target": [list(other.shape), str(other.dtype)]}
    if ref.dtype.kind in "biu":
        matches = np.array_equal(ref, other)
    else:
        matches = np.allclose(other, ref, rtol=oracle["rtol"], atol=oracle["atol"], equal_nan=oracle["equal_nan"])
    return {"matches": bool(matches), "shape": list(ref.shape), "dtype": str(ref.dtype)}


def replay(source: Path, framework: str, field: str, seed: int, oracle=None) -> dict:
    """Validate a fixed set of public, deterministic source APIs on released samples."""
    import tensorflow as tf
    import torch
    record = read_json(source)
    if oracle is None:
        oracle = read_json(DEFAULT_CONFIG)["oracle"]
    api = record["function_name"].split("(")[0]
    functions = {
        "pytorch": {"torch.abs": torch.abs, "torch.square": torch.square, "torch.neg": torch.neg,
                    "torch.exp": torch.exp, "torch.sin": torch.sin, "torch.cos": torch.cos,
                    "torch.stack": torch.stack, "torch.cat": torch.cat},
        "tensorflow": {"tf.math.abs": tf.math.abs, "tf.math.square": tf.math.square,
                       "tf.math.negative": tf.math.negative, "tf.math.exp": tf.math.exp,
                       "tf.math.sin": tf.math.sin, "tf.math.cos": tf.math.cos,
                       "tf.concat": tf.concat, "tf.stack": tf.stack,
                       "tf.abs": tf.abs, "tf.square": tf.square, "tf.negative": tf.negative,
                       "tf.exp": tf.exp, "tf.sin": tf.sin, "tf.cos": tf.cos}}
    if api not in functions[framework]:
        raise UnsupportedSample("No reviewed source callable for " + api)
    other = "tensorflow" if framework == "pytorch" else "pytorch"
    outcomes, validated = [], []
    for i, script in enumerate(record[field]):
        phase = "materialize"
        row = {"index": i}
        try:
            inputs, row["random_redrawn"] = materialize(script, record["inputs"], framework, (seed+i) % 2**32)
            phase = "source_call"
            reference = direct_wrapper(record["counterparts"][framework], framework, inputs, functions[framework])
            phase = "conversion"
            normalized, target_inputs = {}, {}
            for name, item in inputs.items():
                original = convert_input(item, "numpy")
                target_inputs[name] = convert_input(item, other)
                restored = convert_input(target_inputs[name], "numpy")
                assert_input_equal(original, restored)
                normalized[name] = original
            validated.append(normalized)
            row["status"] = "source_valid_and_aligned"
            phase = "target_call"
            target = direct_wrapper(record["counterparts"][other], other, target_inputs, functions[other])
            row["comparison"] = output_check(convert_input(reference, "numpy"), convert_input(target, "numpy"), oracle)
        except (ValueError, TypeError, SyntaxError, RuntimeError, OverflowError, tf.errors.OpError) as exc:
            if phase == "target_call":
                row["comparison"] = {"matches": None, "reason": str(exc)[:240]}
            else:
                row.update(status=phase + "_failed", reason=str(exc)[:240])
        outcomes.append(row)
    # Skipping an unparsed seed can create a spurious invariant.
    complete = bool(validated) and len(validated) == len(outcomes)
    return {"kind": "dllens_released_input_replay", "api": api, "framework": framework,
            "source_sha256": sha256(source), "field": field, "seed": seed, "outcomes": outcomes,
            "versions": {"pytorch": str(torch.__version__), "tensorflow": tf.__version__},
            "complete": complete, "oracle": {k: oracle[k] for k in ("rtol", "atol", "equal_nan")},
            "all_outputs_match": bool(outcomes) and all(r.get("comparison", {}).get("matches") is True for r in outcomes),
            "invariants": invariant_constraints(validated) if complete else None}


def assert_input_equal(original, actual):
    if type(original) is not type(actual):
        raise ValueError("Conversion changed the input type")
    if isinstance(original, (list, tuple)):
        if len(original) != len(actual):
            raise ValueError("Conversion changed container length")
        for a, b in zip(original, actual):
            assert_input_equal(a, b)
    elif isinstance(original, np.ndarray):
        if original.shape != actual.shape or original.dtype != actual.dtype or original.tobytes() != actual.tobytes():
            raise ValueError("Conversion changed tensor shape, dtype or values")
    elif original is not actual and original != actual:
        raise ValueError("Conversion changed a scalar")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counterpart", type=Path, required=True)
    parser.add_argument("--framework", choices=("pytorch", "tensorflow"), required=True)
    parser.add_argument("--field", choices=("sample_inputs", "llm_inputs"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.counterpart, args.framework, args.field, args.seed)
    write_json(args.output, result)
    return 0 if result["complete"] and result["all_outputs_match"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
