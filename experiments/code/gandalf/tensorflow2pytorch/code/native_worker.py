"""Execute Gandalf's existing CPU operator modules with frozen source bindings."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import inspect
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import atomic_json

from .native_adapter import TensorValue, UnsupportedCase, bind_inputs, load_source_call


BASE = Path(__file__).resolve().parents[1]
UPSTREAM = BASE / "working" / "Gandalf-tf-pt"


def plain(value):
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, (complex, bytes)):
        return repr(value)
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return value


def tensor_description(value):
    from fixed_common import array_record

    flat = value.array.reshape(-1)
    preview = flat if flat.size <= 32 else np.concatenate((flat[:12], flat[-4:]))
    return {
        "key": value.key, "declared_dtype": value.dtype, **array_record(value.array),
        "values_are_complete": flat.size <= 32, "values": plain(preview.tolist()),
    }


def torch_input(torch, value, perm=None):
    dtype = getattr(torch, value.dtype, None)
    if not isinstance(dtype, torch.dtype):
        raise UnsupportedCase(f"PyTorch cannot bind source dtype {value.dtype}")
    array = value.array if perm is None else value.array.transpose(perm)
    native = torch.as_tensor(np.array(array, copy=True, order="C"), dtype=dtype)
    return native


def capture(type_name, snapshot, value, leaves, key):
    try:
        return {"type": type_name, "tree": snapshot(value, leaves, key)}
    except (TypeError, ValueError, RuntimeError) as exc:
        return {"type": type_name, "evidence_error": f"{type(exc).__name__}: {exc}"}


def reference(tf, job, args, kwargs, normalized, folder, freeze_output, compare_output):
    def source_value(value):
        if isinstance(value, TensorValue):
            return tf.convert_to_tensor(value.array, dtype=getattr(tf, value.dtype))
        if isinstance(value, list):
            return [source_value(item) for item in value]
        return value

    method = tf
    for field in job["case"]["source_api"].split(".")[1:]:
        method = getattr(method, field)
    leaves = {}
    try:
        result = method(*(source_value(item) for item in args),
                        **{key: source_value(value) for key, value in kwargs.items()})
        snapshot = freeze_output(result, leaves, "tensorflow_reference")
        if leaves:
            np.savez_compressed(folder / "reference_outputs.npz", **leaves)
        diagnostic = {"source_output": snapshot}
        if isinstance(result, tf.Tensor) and isinstance(normalized, np.ndarray):
            diagnostic["numeric"] = compare_output(result.numpy(), normalized)
        atomic_json(folder / "reference.json", diagnostic)
    except Exception as exc:
        atomic_json(folder / "reference.json", {"error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()


def execute(job, torch, tf, interpreter, layout, methods_table):
    from formal_outputs import compare_output, freeze_output
    from torch.utils._python_dispatch import TorchDispatchMode

    folder = Path(job["attempt"])
    case = job["case"]
    started = time.monotonic()
    seed = case["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    tf.random.set_seed(seed)
    source, args, kwargs = load_source_call(Path(job["archive"]), case)

    def finish(status, detail=None, **evidence):
        executable = status == "executed"
        record = {
            "fingerprint": job["fingerprint"], "case_id": case["case_id"],
            "source_api": case["source_api"], "abstract_op": job["op"],
            "status": status, "detail": detail, "S": int(executable),
            "elapsed_seconds": round(time.monotonic() - started, 6),
            **evidence,
        }
        atomic_json(folder / "execution.json", record)
        return record

    try:
        invocation = bind_inputs(case["source_api"], job["op"], args, kwargs)
        input_tensors = [
            torch_input(torch, value, layout.get(invocation.transport_rank)
                        if value.array.ndim == invocation.transport_rank else None)
            for value in invocation.inputs
        ]
    except UnsupportedCase as exc:
        return finish("unsupported_parameters", str(exc))
    except (TypeError, ValueError, RuntimeError) as exc:
        traceback.print_exc()
        return finish("unsupported_input_binding", str(exc))

    binding = {
        "op": invocation.op, "registered_constructor": methods_table[invocation.op],
        "params": plain(invocation.params), "native_input_shape": invocation.shape,
        "call_style": invocation.call_style, "source_code": source,
        "inputs": [tensor_description(value) for value in invocation.inputs],
        "native_inputs": [{"dtype": str(value.dtype), "shape": list(value.shape)} for value in input_tensors],
        "canonical_to_native_permutation": layout.get(invocation.transport_rank),
        "restore_output_layout": invocation.restore_output_layout,
        "module_state": {key: tensor_description(value) for key, value in invocation.state.items()},
    }
    atomic_json(folder / "binding.json", binding)
    atomic_json(folder / "native_started.json", {"abstract_op": job["op"], "fingerprint": job["fingerprint"]})

    try:
        operator, declared_shape = interpreter.get_op_and_shape(
            invocation.op, invocation.params, invocation.shape,
        )
        layers = operator if isinstance(operator, list) else [operator]
        if not layers or any(not callable(layer) for layer in layers):
            raise TypeError("Gandalf returned no callable native operator")
        if invocation.state:
            current = operator.state_dict()
            state = {key: torch_input(torch, value) for key, value in invocation.state.items()}
            if any(key not in current or current[key].shape != value.shape or current[key].dtype != value.dtype
                   for key, value in state.items()):
                return finish("unsupported_fixed_state", "Native parameter shapes and dtypes must match the frozen state")
            # Embedding's table uses the same row-by-column schema on both sides.
            operator.load_state_dict(state, strict=True)
    except Exception as exc:
        traceback.print_exc()
        return finish("construction_failed", f"{type(exc).__name__}: {exc}")

    layer_evidence = []
    for layer in layers:
        entry = {"type": f"{type(layer).__module__}.{type(layer).__qualname__}", "repr": repr(layer)}
        forward = getattr(type(layer), "forward", None)
        if forward:
            try:
                entry["native_forward"] = inspect.getsource(forward)
            except (OSError, TypeError):
                pass
        layer_evidence.append(entry)

    trace = []

    def describe(value):
        if isinstance(value, torch.Tensor):
            return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device)}
        if isinstance(value, (tuple, list)):
            return [describe(item) for item in value]
        if value is None or isinstance(value, (str, bool, int, float)):
            return plain(value)
        return repr(value)

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            call = {"operation": str(func), "args": describe(args),
                    "kwargs": {key: describe(value) for key, value in kwargs.items()}}
            trace.append(call)
            output = func(*args, **kwargs)
            call["result"] = describe(output)
            return output

    try:
        with torch.no_grad(), Trace():
            if invocation.call_style == "single":
                output = layers[0](input_tensors[0])
            elif invocation.call_style == "list":
                output = layers[0](input_tensors)
            else:
                output = layers[0](*input_tensors)
            for layer in layers[1:]:
                output = layer(output)
    except Exception as exc:
        traceback.print_exc()
        return finish("target_execution_failed", f"{type(exc).__name__}: {exc}",
                      native_layers=layer_evidence, trace=trace)

    finishes = {}
    raw = capture(type(output).__name__, freeze_output, output, finishes, "pytorch_raw")
    normalized = None
    if isinstance(output, torch.Tensor):
        try:
            normalized = output.detach().cpu().numpy()
            if invocation.restore_output_layout and output.ndim == invocation.transport_rank:
                normalized = normalized.transpose(np.argsort(layout[output.ndim]))
        except (TypeError, RuntimeError):
            pass
    if normalized is not None:
        logical = capture("ndarray", freeze_output, normalized, finishes, "pytorch_source_layout")
    else:
        logical = None
    if finishes:
        np.savez_compressed(folder / "target_outputs.npz", **finishes)
    record = finish("executed", native_layers=layer_evidence, trace=trace, declared_shape=plain(declared_shape),
                    target_output=raw, target_in_source_layout=logical)
    reference(tf, job, args, kwargs, normalized, folder, freeze_output, compare_output)
    return record


def serve():
    # Stdout is the launcher protocol. Operator diagnostics go to the attempt logs.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str(BASE / "tools"))
    sys.path.insert(0, str(UPSTREAM))
    import tensorflow as tf
    import torch
    from src.configuration.ops.methods_table import methods_table
    from src.interpreter.interpreter.torch_interpreter import TorchInterpreter
    from src.model_json import ModelJSON

    torch.set_num_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    interpreter = TorchInterpreter()
    layout = {len(order): order for order in ModelJSON.dim_convert}

    def reply(value):
        print(json.dumps(value, ensure_ascii=False), file=protocol_out, flush=True)

    reply({"phase": "ready", "versions": {"tensorflow": tf.__version__,
                                         "torch": torch.__version__.split("+")[0], "numpy": np.__version__}})
    for line in sys.stdin:
        job = json.loads(line)
        folder = Path(job["attempt"])
        with (
            (folder / "stdout.log").open("w", encoding="utf-8") as out,
            (folder / "stderr.log").open("w", encoding="utf-8") as err,
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                execute(job, torch, tf, interpreter, layout, methods_table)
            except Exception:
                traceback.print_exc()
                reply({"phase": "infrastructure_error", "case_id": job["case"]["case_id"]})
                continue
        atomic_json(folder / "completed.json", {"fingerprint": job["fingerprint"]})
        reply({"phase": "completed", "case_id": job["case"]["case_id"]})


if __name__ == "__main__":
    serve()
