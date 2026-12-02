"""Native Gandalf TensorFlow worker on the fixed PyTorch cohort."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import inspect
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

from experiments.craft_vs_tensorscope.tensorflow2pytorch.code.numeric_oracle import compare_output_files, save_outputs
from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import atomic_json

from ...tensorflow2pytorch.code.native_worker import UPSTREAM, plain, tensor_description
from .native_adapter import UnsupportedCase, bind, load_fixture, payload


def native_array(tf, value, order=None):
    array = value.array if order is None else value.array.transpose(order)
    if value.dtype == "bfloat16":
        return tf.cast(tf.convert_to_tensor(array), tf.bfloat16)
    return tf.convert_to_tensor(array, dtype=tf.dtypes.as_dtype(value.dtype))


def load_weights(tf, operator, inputs, state):
    operator.build(inputs[0].shape)
    variables = {variable.name.split(":", 1)[0]: variable for variable in operator.weights}
    for name, frozen in state.items():
        variable = variables.get(name)
        if variable is None or tuple(variable.shape) != frozen.array.shape or tf.dtypes.as_dtype(variable.dtype).name != frozen.dtype:
            raise UnsupportedCase(f"Frozen state and native TensorFlow variable differ for {name}")
    for name, frozen in state.items():
        variables[name].assign(native_array(tf, frozen))


def layer_evidence(layer):
    evidence = {"type": f"{type(layer).__module__}.{type(layer).__qualname__}", "repr": repr(layer)}
    try:
        evidence["native_call"] = inspect.getsource(type(layer).call)
    except (AttributeError, TypeError, OSError):
        pass
    return evidence


def describe(value):
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"shape": [int(size) if size is not None else None for size in value.shape], "dtype": str(value.dtype)}
    return str(type(value).__name__)


def save_reference_and_diagnostic(result, spec, order, case, source_dir, folder):
    try:
        save_outputs(folder / "target_outputs.npz", result)
        logical = result
        if spec.spatial and hasattr(result, "numpy") and len(result.shape) == len(order):
            logical = result.numpy().transpose(np.argsort(order))
        save_outputs(folder / "source_layout_outputs.npz", logical)
        if "outputs.npz" in case["fixture"]["sha256"]:
            archived = payload(source_dir, case, ("outputs.npz",))
            path = folder / "reference_outputs.npz"
            path.write_bytes(archived["outputs.npz"])
            diagnostic = compare_output_files(path, folder / "source_layout_outputs.npz")
            atomic_json(folder / "numeric_diagnostic.json", diagnostic)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        atomic_json(folder / "numeric_diagnostic.json", {"error": f"{type(exc).__name__}: {exc}"})
        traceback.print_exc()


def execute(job, tf, callbacks, interpreter, registry, layouts):
    folder = Path(job["attempt"])
    case = job["case"]
    source_dir = Path(job["archive"])
    started = time.monotonic()
    meta, arrays, source = load_fixture(source_dir, case)
    seed = meta["seed"]
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    selected_op = job["op"]

    def finish(status, detail=None, **evidence):
        result = {
            "case_id": case["case_id"], "source_api": case["source_api"],
            "fingerprint": job["fingerprint"], "abstract_op": selected_op, "status": status,
            "detail": detail, "S": int(status == "executed"),
            "elapsed_seconds": round(time.monotonic() - started, 6),
            **evidence,
        }
        atomic_json(folder / "execution.json", result)
        return result

    try:
        spec = bind(meta, arrays, source, job["op"])
        selected_op = spec.op
    except UnsupportedCase as exc:
        return finish("unsupported_parameters", str(exc))
    order = layouts[spec.inputs[0].array.ndim] if spec.spatial else None
    try:
        inputs = [native_array(tf, value, order) for value in spec.inputs]
    except (TypeError, ValueError, tf.errors.OpError) as exc:
        traceback.print_exc()
        return finish("unsupported_input_binding", f"{type(exc).__name__}: {exc}")
    shapes = [list(value.shape[1:]) for value in inputs]
    current_shape = shapes[0] if spec.call_style == "single" else shapes
    binding = {
        "op": spec.op, "registered_constructor": registry[spec.op],
        "native_input_shape": current_shape, "params": plain(spec.params),
        "source_torch_invocation": {key: meta[key] for key in
                                    ("call_args", "call_kwargs", "module", "forward_input", "forward_input_inferred", "module_state")},
        "operands": [tensor_description(value) for value in spec.inputs],
        "tensorflow_inputs": [describe(value) for value in inputs],
        "torch_to_tensorflow_permutation": order,
        "call_style": spec.call_style, "tensorflow_training": spec.training,
        "frozen_native_variables": {key: tensor_description(value) for key, value in spec.state.items()},
    }
    atomic_json(folder / "binding.json", binding)
    atomic_json(folder / "native_started.json", {"abstract_op": spec.op, "fingerprint": job["fingerprint"]})
    try:
        operator, declared_shape = interpreter.get_op_and_shape(spec.op, spec.params, current_shape)
        layers = operator if isinstance(operator, list) else [operator]
        if not layers or any(not callable(layer) for layer in layers):
            raise TypeError("Gandalf returned no callable TensorFlow component")
        if spec.state:
            load_weights(tf, operator, inputs, spec.state)
    except UnsupportedCase as exc:
        return finish("unsupported_fixed_state", str(exc))
    except Exception as exc:
        traceback.print_exc()
        return finish("construction_failed", f"{type(exc).__name__}: {exc}")

    trace = []

    def observe(op_type, args, attrs, results, op_name=None, graph=None):
        if len(trace) < 128:
            trace.append({"operation": op_type.decode("utf-8", errors="replace") if isinstance(op_type, bytes) else op_type,
                          "inputs": [describe(item) for item in args], "outputs": [describe(item) for item in results]})

    evidence = [layer_evidence(layer) for layer in layers]
    options = {} if spec.training is None else {"training": spec.training}
    callbacks.add_op_callback(observe)
    try:
        if spec.call_style == "single":
            output = layers[0](inputs[0], **options)
        elif spec.call_style == "list":
            output = layers[0](inputs, **options)
        else:
            output = layers[0](*inputs, **options)
        for layer in layers[1:]:
            output = layer(output)
    except Exception as exc:
        traceback.print_exc()
        return finish("target_execution_failed", f"{type(exc).__name__}: {exc}", native_layers=evidence, trace=trace)
    finally:
        callbacks.remove_op_callback(observe)
    record = finish("executed", native_layers=evidence, trace=trace,
                    declared_shape=plain(declared_shape), output_type=type(output).__name__)
    save_reference_and_diagnostic(output, spec, order, case, source_dir, folder)
    return record


def serve():
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, str(UPSTREAM.parent.parent / "tools"))
    sys.path.insert(0, str(UPSTREAM))
    import tensorflow as tf
    import torch
    from tensorflow.python.framework import op_callbacks
    from src.configuration.ops.methods_table import methods_table
    from src.interpreter.interpreter.tf_interpreter import TFInterpreter
    from src.model_json import ModelJSON

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    torch.set_num_threads(1)
    interpreter = TFInterpreter()
    layouts = {len(order): tuple(map(int, np.argsort(order))) for order in ModelJSON.dim_convert}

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
                execute(job, tf, op_callbacks, interpreter, methods_table, layouts)
            except Exception:
                traceback.print_exc()
                reply({"phase": "infrastructure_error", "case_id": job["case"]["case_id"]})
                continue
        atomic_json(folder / "completed.json", {"fingerprint": job["fingerprint"]})
        reply({"phase": "completed", "case_id": job["case"]["case_id"]})


if __name__ == "__main__":
    serve()
