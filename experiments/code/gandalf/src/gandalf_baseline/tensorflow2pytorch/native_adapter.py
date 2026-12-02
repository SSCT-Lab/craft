"""Bind exact frozen TensorFlow arguments to existing Gandalf operator schemas."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import io
import math
from pathlib import Path
import zipfile

import numpy as np


class UnsupportedCase(ValueError):
    """The existing Gandalf component cannot represent this source invocation."""


@dataclass
class TensorValue:
    key: str
    array: np.ndarray
    dtype: str


@dataclass
class Invocation:
    op: str
    inputs: list[TensorValue]
    params: dict = field(default_factory=dict)
    transport_rank: int | None = None
    call_style: str = "single"
    state: dict[str, TensorValue] = field(default_factory=dict)
    restore_output_layout: bool = True

    @property
    def shape(self):
        shapes = [list(value.array.shape[1:]) for value in self.inputs]
        return shapes[0] if self.call_style == "single" else shapes


COMPARE = {
    "tf.math.equal": "==", "tf.math.greater": ">", "tf.math.greater_equal": ">=",
    "tf.math.less": "<", "tf.math.less_equal": "<=",
}
LIST_BINARY = {"Add", "Subtract", "Multiply", "Divide", "Maximum", "Minimum"}
REDUCTIONS = {"ReduceMean", "ReduceMax", "ReduceSum", "ReduceProd"}
LAYOUT_SENSITIVE = REDUCTIONS | {"Gather", "Reshape", "Transpose", "Tile", "Slice"}
UNARY = {
    "ReLU", "ReLU6", "ELU", "SeLU", "LeakyReLU", "Softmax", "Sigmoid", "Tanh",
    "Ceil", "Floor", "Exp", "Sqrt", "Square", "Rsqrt", "Shape",
}
CAST_DTYPES = {"float32", "float64", "int8", "int16", "int32", "int64"}


def file_sha(data):
    return hashlib.sha256(data).hexdigest()


def frozen_member(archive_path, case, name):
    fixture = case["fixture"]
    with zipfile.ZipFile(archive_path) as archive:
        data = archive.read(f"{fixture['prefix'].rstrip('/')}/{name}")
    if file_sha(data) != fixture["sha256"][name]:
        raise ValueError(f"Frozen evidence hash changed: {case['case_id']} {name}")
    return data


def load_source_call(archive_path: Path, case):
    source = frozen_member(archive_path, case, "source.py").decode("utf-8")
    data = frozen_member(archive_path, case, "source.npz")
    statements = ast.parse(source).body
    calls = [
        stmt.value for stmt in statements
        if isinstance(stmt, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "result" for target in stmt.targets)
    ]
    if len(calls) != 1 or not isinstance(calls[0], ast.Call):
        raise ValueError(f"Cannot resolve frozen source call: {case['case_id']}")
    call = calls[0]
    if ast.unparse(call.func) != case["source_api"]:
        raise ValueError(f"Source program disagrees with its API index: {case['case_id']}")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        args = [argument(value, arrays) for value in call.args]
        kwargs = {item.arg: argument(item.value, arrays) for item in call.keywords}
    return source, args, kwargs


def argument(node, arrays):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "tf.convert_to_tensor":
        array_ref, = node.args
        if not isinstance(array_ref, ast.Subscript) or ast.unparse(array_ref.value) != "_arrays":
            raise ValueError("Unexpected frozen tensor expression")
        key = ast.literal_eval(array_ref.slice)
        dtype_node = next((item.value for item in node.keywords if item.arg == "dtype"), None)
        dtype = argument(dtype_node, arrays) if dtype_node is not None else str(arrays[key].dtype)
        return TensorValue(key, arrays[key], dtype)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "tf":
        return node.attr
    if isinstance(node, ast.Call) and ast.unparse(node.func) == "float" and len(node.args) == 1:
        return float(ast.literal_eval(node.args[0]))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [argument(item, arrays) for item in node.elts]
    return ast.literal_eval(node)


def bind_args(args, kwargs, parameters, defaults):
    names = parameters.split()
    bound = dict(zip(names, args))
    if len(args) > len(names) or any(key not in names or key in bound for key in kwargs):
        raise UnsupportedCase(f"Source arguments exceed the supported signature {parameters}")
    bound.update(kwargs)
    bound = {**defaults, **bound}
    missing = set(names) - bound.keys()
    if missing:
        raise UnsupportedCase(f"Missing source arguments: {', '.join(sorted(missing))}")
    return bound


def require(condition, reason):
    if not condition:
        raise UnsupportedCase(reason)


def tensor(value):
    require(isinstance(value, TensorValue), "The native layer requires a frozen tensor operand")
    return value


def scalar(value):
    if isinstance(value, TensorValue):
        require(value.array.ndim == 0, "The native layer requires a scalar attribute")
        return value.array.item()
    return value


def spatial(value, rank, channels_last):
    if isinstance(value, int):
        return [value] * (rank - 2)
    if len(value) == rank - 2:
        return value
    channel_axis = rank - 1 if channels_last else 1
    require(len(value) == rank and value[0] == value[channel_axis] == 1,
            "Gandalf pooling supports spatial windows and strides only")
    return [item for i, item in enumerate(value) if i not in (0, channel_axis)]


def as_channels_last(value, data_format):
    rank = value.array.ndim
    last = {3: "NWC", 4: "NHWC", 5: "NDHWC"}
    first = {3: "NCW", 4: "NCHW", 5: "NCDHW"}
    require(rank in last and data_format in (last[rank], first[rank]), "Unsupported source data format")
    if data_format == first[rank]:
        axes = (0, *range(2, rank), 1)
        value = TensorValue(value.key, value.array.transpose(axes), value.dtype)
    return value


def bind_inputs(api, op, args, kwargs):
    if op in LIST_BINARY | {"Compare"}:
        values = bind_args(args, kwargs, "x y", {})
        params = {"op": COMPARE[api]} if op == "Compare" else {}
        style = "positional" if op == "Compare" else "list"
        return Invocation(op, [tensor(values["x"]), tensor(values["y"])], params, call_style=style)
    if op == "Concatenate":
        values = bind_args(args, kwargs, "values axis", {})
        inputs = [tensor(value) for value in values["values"]]
        require(len(inputs) >= 2, "Gandalf Concatenate requires two inputs")
        dim = scalar(values["axis"])
        # Negative indexing expresses the same last-axis call in the batch-free shape schema.
        if dim == inputs[0].array.ndim - 1:
            dim = -1
        return Invocation(op, inputs, {"dim": dim}, call_style="list")
    if op == "Embedding":
        values = bind_args(args, kwargs, "params ids max_norm", {"max_norm": None})
        weights = tensor(values["params"])
        require(values["max_norm"] is None and weights.array.ndim == 2,
                "Native Embedding uses an unpartitioned rank-two table without max_norm")
        rows, columns = weights.array.shape
        return Invocation(op, [tensor(values["ids"])],
                          {"input_dim": rows, "output_dim": columns, "mask_zero": False},
                          state={"weight": weights})

    defaults = {
        "Cast": ("x dtype", {}),
        "Argmax": ("x axis output_type", {"axis": 0, "output_type": "int64"}),
        "Argmin": ("x axis output_type", {"axis": 0, "output_type": "int64"}),
        "LeakyReLU": ("x alpha", {"alpha": .2}),
        "Softmax": ("x axis", {"axis": -1}),
        "Shape": ("x out_type", {"out_type": "int32"}),
        "Gather": ("x indices axis batch_dims", {"axis": None, "batch_dims": 0}),
        "Reshape": ("x shape", {}),
        "Transpose": ("x perm conjugate", {"perm": None, "conjugate": False}),
        "Slice": ("x begin size", {}),
        "Tile": ("x multiples", {}),
        "TopK": ("x k sorted index_type", {"k": 1, "sorted": True, "index_type": "int32"}),
        "BiasAdd": ("x bias data_format", {"data_format": "NHWC"}),
        "ZeroPadding2d": ("x paddings mode constant_values", {"mode": "CONSTANT", "constant_values": 0}),
    }
    if op in REDUCTIONS:
        signature, defaults_for_op = "x axis keepdims", {"axis": None, "keepdims": False}
    elif "Pool" in op:
        signature, defaults_for_op = "x ksize strides padding data_format", {
            "data_format": "NDHWC" if op.endswith("3d") else "NHWC",
        }
    elif op in UNARY or op in defaults:
        signature, defaults_for_op = defaults.get(op, ("x", {}))
    else:
        raise ValueError(f"No adapter for registered candidate {op}")
    names = {"input": "x", "features": "x", "params": "x", "tensor": "x", "value": "x"}
    values = bind_args(args, {names.get(key, key): value for key, value in kwargs.items()},
                       signature, defaults_for_op)
    value = tensor(values["x"])
    shape = value.array.shape
    rank = len(shape)
    result = Invocation(op, [value])
    params = result.params

    if op in LAYOUT_SENSITIVE:
        require(rank <= 5, "Gandalf layout tables cover ranks three through five")
        result.transport_rank = params["tensor_space"] = max(3, rank)
    if op in REDUCTIONS:
        dim = values["axis"]
        if isinstance(dim, list):
            require(len(dim) == 1, "Native reduction takes a single axis rather than an axis list")
            dim = dim[0]
        require(dim is None or rank > 0, "A scalar input cannot bind an explicit reduction axis")
        params.update(dim=None if dim is None else scalar(dim) % rank, keep_dims=values["keepdims"])
    elif op in {"Argmax", "Argmin"}:
        require(rank > 0 and values["output_type"] == "int64", "Native arg index output uses int64 and requires an axis")
        params.update(dim=scalar(values["axis"] or 0) % rank, channel_stay=False)
    elif "Pool" in op:
        expected_rank = 5 if op.endswith("3d") else 4
        require(rank == expected_rank, "Native pooling requires a batch and a channel axis")
        fmt = values["data_format"] or defaults_for_op["data_format"]
        result.inputs = [as_channels_last(value, fmt)]
        result.transport_rank = rank
        result.restore_output_layout = not fmt.startswith("NC")
        padding = values["padding"].lower()
        require(padding in {"same", "valid"}, "Native pooling supports SAME and VALID padding")
        params.update(pool_size=spatial(values["ksize"], rank, not fmt.startswith("NC")),
                      stride=spatial(values["strides"], rank, not fmt.startswith("NC")), padding=padding)
    elif op == "Cast":
        require(values["dtype"] in CAST_DTYPES, "Target dtype absent from Gandalf Cast's dtype table")
        params["target_dtype"] = values["dtype"]
    elif op == "LeakyReLU":
        params["alpha"] = scalar(values["alpha"])
    elif op == "Softmax":
        params["dim"] = scalar(values["axis"])
    elif op == "Gather":
        require(values["batch_dims"] == 0, "Native Gather has no batch_dims parameter")
        indices = tensor(values["indices"]).array
        require(rank and indices.ndim == 1, "Gandalf Gather expects a tensor and a one-dimensional index sequence")
        params.update(dim=scalar(values["axis"] or 0) % rank, index=indices.tolist())
    elif op == "Reshape":
        output = list(values["shape"])
        if output and output[0] == -1:
            size = math.prod(output[1:])
            require(size > 0 and value.array.size % size == 0, "Result batch size is not determined")
            output[0] = value.array.size // size
        require(rank and output and shape[0] == output[0], "Native Reshape preserves the first dimension")
        params["output_shape"] = output[1:]
    elif op == "Transpose":
        perm = values["perm"]
        if perm is None:
            perm = list(reversed(range(rank)))
        require(perm and perm[0] == 0, "Native Transpose preserves axis zero")
        require(not values["conjugate"] or value.array.dtype.kind != "c",
                "Native Transpose has no conjugation flag for a complex input")
        params["output_shape"] = perm
    elif op == "Tile":
        multiples = values["multiples"]
        require(multiples and multiples[0] == 1, "Native Tile preserves the first dimension")
        params["multiples"] = multiples[1:]
    elif op == "Slice":
        begin, size = values["begin"], values["size"]
        params.update(begin=begin, size=[shape[i] - begin[i] if n == -1 else n for i, n in enumerate(size)])
    elif op == "TopK":
        require(values["sorted"] and values["index_type"] == "int32",
                "Native TopK fixes sorting and has no explicit source index dtype parameter")
        params.update(k=scalar(values["k"]), output="both")
    elif op == "BiasAdd":
        bias = tensor(values["bias"]).array
        require(bias.ndim == 1 and bias.size == 1, "Gandalf BiasAdd accepts a scalar bias only")
        params["bias"] = bias.item()
    elif op == "ZeroPadding2d":
        pad = values["paddings"]
        require(rank == 4 and values["mode"].upper() == "CONSTANT" and values["constant_values"] == 0
                and pad[0] == pad[-1] == [0, 0], "Native ZeroPadding2d only pads spatial axes with zeros")
        params["pad"] = [*pad[2], *pad[1]]
        result.transport_rank = rank
    return result
