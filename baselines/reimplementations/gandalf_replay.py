"""CPU inference check for the published Gandalf ResNet18 PyTorch/TF graphs."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..recovery import apply_recovery, spec_for
from ..runtime import DEFAULT_CONFIG, git, read_json, registry, resolve, sha256, write_json


class OperatorFactory:
    def __init__(self, framework, modules):
        self.framework = framework
        self.modules = modules

    def get_op_and_shape(self, layer_name, params, shape):
        return self.modules[layer_name].get_op_and_shape(shape, params, self.framework)


def prepare_pair(work, config):
    root = resolve(config["tools"]["gandalf"]["root"])
    commit = registry()["gandalf"]["commit"]
    if git(root, "rev-parse", "HEAD") != commit or git(root, "status", "--porcelain"):
        raise ValueError("Expected clean pinned Gandalf checkout")
    shutil.copytree(root / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    apply_recovery("gandalf", config, work, work)
    pt_file = work / "src/example_torch.json"
    tf_file = work / "src/example_tf.json"
    pt, tf = read_json(pt_file), read_json(tf_file)
    if pt["network"] != tf["network"] or pt["input_shape"] != tf["input_shape"]:
        raise ValueError("Published examples have different graphs")
    from src.configuration.ops.methods_table import methods_table
    modules = {}
    changes = {}
    # This registry eagerly imports every backend and operator. The published
    # methods_table below provides the exact factories for this particular graph.
    for package in ("src/interpreter/interpreter/ops", "src/configuration/support/torch_expansion",
                    "src/configuration/support/tf_expansion"):
        index = work / package / "__init__.py"
        before = sha256(index)
        index.write_text("")
        changes[str(index.relative_to(work))] = {"original": before, "staged": sha256(index),
                                                 "change": "load graph factories on demand"}
    for name in sorted({layer["name"] for layer in pt["network"]}):
        module = methods_table[name].split(".")[1]
        relative = f"src/interpreter/interpreter/ops/{module}.py"
        path = work / relative
        lines = path.read_text().splitlines(keepends=True)
        unused = [line for line in lines if line.strip() == "import jittor" or line.startswith("from src.configuration.support.jittor_expansion.")]
        original = sha256(path)
        path.write_text("".join(line for line in lines if line not in unused))
        changes[relative] = {"original": original, "staged": sha256(path), "omitted_imports": [s.strip() for s in unused]}
        modules[name] = importlib.import_module("src.interpreter.interpreter.ops." + module)
    return pt, modules, {"main_commit": commit, "recovery_commit": spec_for("gandalf")["source_commit"],
                         "torch_graph_sha256": sha256(pt_file), "tf_graph_sha256": sha256(tf_file),
                         "imports_in_work_copy": changes}


def pair_weights(pt_model, tf_model):
    import tensorflow as tf
    import torch
    pt_types = (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.Linear)
    pt_layers = [m for m in pt_model.modules() if isinstance(m, pt_types)]
    tf_layers = []
    for entry in tf_model.my_layers:
        layer = entry[0] if isinstance(entry, tuple) else entry
        if hasattr(layer, "conv11"):
            layer = layer.conv11
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.BatchNormalization, tf.keras.layers.Dense)):
            tf_layers.append(layer)
    if len(pt_layers) != len(tf_layers):
        raise ValueError("Unmatched trainable layer counts")
    digest = hashlib.sha256()
    assigned = 0
    for src, dst in zip(pt_layers, tf_layers):
        if isinstance(src, torch.nn.Conv2d) and isinstance(dst, tf.keras.layers.Conv2D):
            arrays = [src.weight.detach().numpy().transpose(2, 3, 1, 0)]
        elif isinstance(src, torch.nn.Linear) and isinstance(dst, tf.keras.layers.Dense):
            arrays = [src.weight.detach().numpy().T]
        elif isinstance(src, torch.nn.BatchNorm2d) and isinstance(dst, tf.keras.layers.BatchNormalization):
            arrays = [t.detach().numpy() for t in (src.weight, src.bias, src.running_mean, src.running_var)]
        else:
            raise ValueError("Unmatched trainable layer types")
        if not isinstance(src, torch.nn.BatchNorm2d) and src.bias is not None:
            arrays.append(src.bias.detach().numpy())
        dst.set_weights(arrays)
        for a in arrays:
            digest.update(a.tobytes())
        assigned += len(arrays)
    if assigned != len(tf_model.weights):
        raise ValueError("Unassigned TensorFlow model state")
    return {"weighted_layers": len(pt_layers), "assigned_variables": assigned, "values_sha256": digest.hexdigest()}


def replay(work, config, seed):
    import torch
    import tensorflow as tf
    graph, modules, source = prepare_pair(work, config)
    from src.interpreter.pytorch_model import PyTorchNetwork
    from src.interpreter.tf_model import TensorFlowNetwork
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tf.random.set_seed(seed)
    network, shape = graph["network"], graph["input_shape"]
    pt = PyTorchNetwork(network, OperatorFactory("PyTorch", modules), shape).eval()
    model = TensorFlowNetwork(network, OperatorFactory("TensorFlow", modules), shape)
    zeros = np.zeros([1, *shape], dtype=np.float32)
    model(tf.constant(zeros), training=False)
    weights = pair_weights(pt, model)
    cases = []
    for name, x in (("zeros", zeros), ("normal", np.random.default_rng(seed).standard_normal(zeros.shape).astype("float32"))):
        with torch.inference_mode():
            a = pt(torch.from_numpy(x.transpose(0, 3, 1, 2).copy())).numpy()
        b = model(tf.constant(x), training=False).numpy()
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Output shape or finite-value check failed")
        delta = np.abs(a - b)
        rtol, atol = config["oracle"]["rtol"], config["oracle"]["atol"]
        cases.append({"input": name, "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                      "output_shape": list(a.shape), "pytorch_output_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
                      "tensorflow_output_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
                      "max_abs_difference": float(delta.max()), "allclose": bool(np.allclose(a, b, rtol=rtol, atol=atol))})
    return {"kind": "published_graph_inference_check", "graph": graph["name"], "source": source,
            "implementation_sha256": sha256(Path(__file__)),
            "graph_operator_count": len(network), "residual_connections": sum("index" in row for row in network),
            "seed": seed, "weights": weights, "device": "cpu", "dtype": "float32", "rtol": rtol, "atol": atol,
            "frameworks": {"pytorch": str(torch.__version__), "tensorflow": tf.__version__}, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    with tempfile.TemporaryDirectory() as folder, tf.device("/CPU:0"):
        sys.path.insert(0, folder)
        try:
            result = replay(Path(folder), read_json(args.config), args.seed)
        finally:
            sys.path.remove(folder)
    write_json(args.output, result)
    return 0 if all(row["allclose"] for row in result["cases"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
