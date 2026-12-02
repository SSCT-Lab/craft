"""Bind frozen PyTorch fixtures to the existing Gandalf TensorFlow schemas."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import io
import json
import math
import zipfile

import numpy as np

from ...tensorflow2pytorch.code.native_adapter import TensorValue, UnsupportedCase, bind_args, require, tensor


@dataclass
class Invocation:
    op: str
    inputs: list[TensorValue]
    params: dict = field(default_factory=dict)
    call_style: str = "single"
    training: bool | None = None
    spatial: bool = False
    state: dict[str, TensorValue] = field(default_factory=dict)


COMPARE = {"torch.eq": "==", "torch.ge": ">=", "torch.gt": ">", "torch.le": "<=", "torch.lt": "<"}
BINARY = {"Compare", "Divide", "Maximum", "Minimum", "Subtract"}
UNARY = {"Ceil", "Exp", "Floor", "Rsqrt", "Sigmoid", "Sqrt", "Square", "Tanh"}
ACTIVATIONS = {"ReLU", "ReLU6", "ELU", "SeLU", "LeakyReLU", "Threshold", "Dropout"}


def payload(directory, case, members):
    fixture = case["fixture"]
    prefix = fixture["prefix"].rstrip("/")
    result = {}
    with zipfile.ZipFile(directory / fixture["archive"]) as archive:
        for member in members:
            value = archive.read(f"{prefix}/{member}")
            if sha256(value).hexdigest() != fixture["sha256"][member]:
                raise ValueError(f"Changed PyTorch source evidence: {case['case_id']} {member}")
            result[member] = value
    return result


def load_fixture(directory, case):
    files = payload(directory, case, ("frozen_case.json", "inputs.npz", "source.py"))
    meta = json.loads(files["frozen_case.json"])
    if any(meta[key] != case[key] for key in ("case_id", "source_api", "document_id", "case_index")):
        raise ValueError(f"Frozen PyTorch source identity changed for {case['case_id']}")
    with np.load(io.BytesIO(files["inputs.npz"]), allow_pickle=False) as arrays:
        values = {}
        if set(arrays.files) != meta["tensors"].keys():
            raise ValueError("Frozen array keys differ from the source tensor descriptors")
        for key, spec in meta["tensors"].items():
            actual = arrays[key]
            if list(actual.shape) != spec["shape"]:
                raise ValueError(f"Frozen array shape differs for {case['case_id']} {key}")
            values[key] = TensorValue(key, actual, spec["dtype"])
    return meta, values, files["source.py"].decode("utf-8")


def decode(value, tensors):
    if isinstance(value, dict) and "tensor" in value:
        return tensors[value["tensor"]]
    if isinstance(value, dict):
        return {key: decode(item, tensors) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item, tensors) for item in value]
    return value


def dimension(value, rank):
    require(isinstance(value, int) and rank > 0 and -rank <= value < rank, "Native operator needs an explicit valid axis")
    return value % rank


def spatial_values(value, count):
    if isinstance(value, (int, float)):
        return [value] * count
    require(isinstance(value, list) and len(value) == count, "Source argument rank differs from the native spatial schema")
    return value


def on_input(meta, args, kwargs, tensors):
    if meta["module"]:
        return tensor(decode(meta["forward_input"], tensors)), args, kwargs
    if "input" in kwargs:
        return tensor(kwargs.pop("input")), args, kwargs
    require(bool(args), "No frozen input operand")
    return tensor(args[0]), args[1:], kwargs


def source_mode(source):
    if "module.eval()" in source:
        return False
    if "module = " in source and "return module" in source:
        return True
    raise ValueError("Cannot verify mode from the frozen PyTorch module program")


def pool(op, shape, args, kwargs):
    spatial_rank = int(op[-2])
    require(len(shape) == spatial_rank + 2, "Native pooling requires a batch and a channel axis")
    if op.startswith("Global"):
        options = bind_args(args, kwargs, "output_size return_indices", {"return_indices": False})
        sizes = spatial_values(options["output_size"], spatial_rank)
        sizes = [length if out is None else out for length, out in zip(shape[2:], sizes)]
        require(not options["return_indices"], "Gandalf TensorFlow pooling returns values only")
        require(all(isinstance(out, int) and out > 0 and length % out == 0
                    for length, out in zip(shape[2:], sizes)),
                "The frozen adaptive windows cannot be represented by one native window and stride")
        # Uniform adaptive windows are exactly one existing pool configuration.
        windows = [length // out for length, out in zip(shape[2:], sizes)]
        spatial = windows[0] if spatial_rank == 1 else windows
        return op.removeprefix("Global"), {"pool_size": spatial, "stride": spatial, "padding": "valid"}
    defaults = {"stride": None, "padding": 0, "ceil_mode": False}
    if op.startswith("Max"):
        signature = "kernel_size stride padding dilation return_indices ceil_mode"
        defaults.update(dilation=1, return_indices=False)
    else:
        signature = "kernel_size stride padding ceil_mode count_include_pad"
        defaults["count_include_pad"] = True
        if spatial_rank > 1:
            signature += " divisor_override"
            defaults["divisor_override"] = None
    options = bind_args(args, kwargs, signature, defaults)
    require(not options["ceil_mode"], "Gandalf TensorFlow pooling has no ceil_mode parameter")
    require(not options.get("return_indices", False), "Gandalf TensorFlow max pooling returns values only")
    require(not options.get("divisor_override"), "Gandalf TensorFlow average pooling has no divisor_override")
    require(spatial_values(options.get("dilation", 1), spatial_rank) == [1] * spatial_rank,
            "Gandalf TensorFlow max pooling does not expose dilation")
    kernel = spatial_values(options["kernel_size"], spatial_rank)
    stride = spatial_values(options["stride"] or options["kernel_size"], spatial_rank)
    padding = spatial_values(options["padding"], spatial_rank)
    if any(padding):
        require(not options.get("count_include_pad", False),
                "TensorFlow SAME average pooling excludes padded positions from its divisor")
        for length, window, step, pad in zip(shape[2:], kernel, stride, padding):
            out = math.ceil(length / step)
            total = max(0, (out - 1) * step + window - length)
            require(total == 2 * pad and (length + 2 * pad - window) // step + 1 == out,
                    "Explicit PyTorch padding is not identical to Gandalf SAME pooling on the frozen input")
    return op, {"pool_size": kernel[0] if spatial_rank == 1 else kernel,
                "stride": stride[0] if spatial_rank == 1 else stride, "padding": "same" if any(padding) else "valid"}


def transpose(api, rank, args, kwargs):
    permutation = list(range(rank))
    if api == "torch.t":
        bind_args(args, kwargs, "", {})
        permutation.reverse()
    elif api == "torch.movedim":
        options = bind_args(args, kwargs, "source destination", {})
        source, destination = (options[name] for name in ("source", "destination"))
        source = [dimension(i, rank) for i in (source if isinstance(source, list) else [source])]
        destination = [dimension(i, rank) for i in (destination if isinstance(destination, list) else [destination])]
        permutation = [i for i in permutation if i not in source]
        for location, moved in sorted(zip(destination, source)):
            permutation.insert(location, moved)
    else:
        signature = "axis0 axis1" if api == "torch.swapaxes" else "dim0 dim1"
        options = bind_args(args, kwargs, signature, {})
        a, b = (dimension(options[name], rank) for name in signature.split())
        permutation[a], permutation[b] = permutation[b], permutation[a]
    require(permutation and permutation[0] == 0, "Native Transpose preserves the leading axis")
    return permutation


def bind(meta, tensors, source, op):
    api = meta["source_api"]
    args = decode(meta["call_args"], tensors)
    kwargs = decode(meta["call_kwargs"], tensors)
    if "out" in kwargs:
        require(kwargs.pop("out") is None, "Native TensorFlow has no frozen PyTorch out buffer")
    if op == "Concatenate":
        options = bind_args(args, kwargs, "tensors dim", {"dim": 0})
        inputs = [tensor(value) for value in options["tensors"]]
        require(len(inputs) >= 2, "Native Concatenate requires at least two inputs")
        rank = inputs[0].array.ndim
        dim = dimension(options["dim"], rank)
        return Invocation(op, inputs, {"dim": -1 if dim == rank - 1 else dim}, "list")

    x, args, kwargs = on_input(meta, args, kwargs, tensors)
    rank = x.array.ndim
    shape = x.array.shape
    spec = Invocation(op, [x])
    params = spec.params
    if op in BINARY:
        names, defaults = {"Divide": ("other rounding_mode", {"rounding_mode": None}),
                           "Subtract": ("other alpha", {"alpha": 1})}.get(op, ("other", {}))
        if api == "torch.min" and not args and "other" not in kwargs:
            raise UnsupportedCase("Native Minimum is elementwise and has no reduce-min variant")
        options = bind_args(args, kwargs, names, defaults)
        require(options.get("rounding_mode") is None and options.get("alpha", 1) == 1,
                "Native binary operation cannot encode source rounding or scaled subtraction")
        spec.inputs.append(tensor(options["other"]))
        spec.call_style = "positional" if op == "Compare" else "list"
        if op == "Compare":
            params["op"] = COMPARE[api]
    elif op in UNARY:
        bind_args(args, kwargs, "", {})
    elif op in ACTIVATIONS:
        defaults = {
            "ELU": ("alpha", {"alpha": 1.0}),
            "LeakyReLU": ("negative_slope", {"negative_slope": 0.01}),
            "Threshold": ("threshold value", {}),
            "Dropout": ("p", {"p": 0.5}),
        }
        signature, known = defaults.get(op, ("", {}))
        if api == "torch.nn.Hardtanh":
            signature, known = "min_val max_val", {"min_val": -1.0, "max_val": 1.0}
        if op == "Dropout" and not meta["module"]:
            signature += " training"
            known = {**known, "training": True}
        if api.endswith("_"):
            raise UnsupportedCase("Gandalf TensorFlow components do not mutate the PyTorch input in place")
        options = bind_args(args, kwargs, f"{signature} inplace", {**known, "inplace": False})
        require(not options["inplace"], "Gandalf TensorFlow components do not represent inplace=True")
        if api == "torch.nn.Hardtanh":
            require(options["min_val"] == 0 and options["max_val"] == 6, "Only the native ReLU6 clipping range is available")
        if op == "ELU":
            params["alpha"] = options["alpha"]
        elif op == "LeakyReLU":
            params["alpha"] = options["negative_slope"]
        elif op == "Threshold":
            require(options["value"] == 0, "Native Threshold implements zero as the replacement value")
            params["threshold"] = options["threshold"]
        elif op == "Dropout":
            params["p"] = options["p"]
            spec.training = source_mode(source) if meta["module"] else options["training"]
    elif op == "Softmax":
        if api == "torch.nn.Softmax2d":
            bind_args(args, kwargs, "", {})
            require(rank in (3, 4), "Softmax2d requires CHW or NCHW input")
            params["dim"] = rank - 3
        else:
            options = bind_args(args, kwargs, "dim dtype _stacklevel", {"dim": None, "dtype": None, "_stacklevel": 3})
            require(options["dtype"] in (None, x.dtype, f"torch.{x.dtype}"), "Native Softmax cannot bind a different requested dtype")
            dim = options["dim"]
            params["dim"] = dimension(0 if dim is None and rank in (1, 3) else 1 if dim is None else dim, rank)
    elif op in {"Argmax", "Argmin", "ReduceMax", "ReduceMean"}:
        options = bind_args(args, kwargs, "dim keepdim dtype", {"dim": None, "keepdim": False, "dtype": None})
        dim = options["dim"]
        require(options["dtype"] in (None, x.dtype, f"torch.{x.dtype}"), "Native reduction cannot bind a new dtype")
        if isinstance(dim, list):
            require(len(dim) == 1, "Native reduction shape contract accepts one axis")
            dim = dim[0]
        axis = None if dim is None else dimension(dim, rank)
        if op in {"Argmax", "Argmin"}:
            require(not options["keepdim"] and (rank == 1 or axis is not None),
                    "Native arg reduction takes a concrete axis and drops it")
            params.update(dim=0 if axis is None else axis, channel_stay=False)
        else:
            require(api != "torch.max" or axis is None,
                    "Native ReduceMax does not return both values and indices")
            params.update(dim=axis, keep_dims=options["keepdim"], tensor_space=max(3, rank))
    elif "Pool" in op:
        spec.spatial = True
        spec.op, options = pool(op, shape, args, kwargs)
        params.update(options)
    elif op in {"Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Repeat", "TopK"}:
        bind_geometry(spec, api, shape, args, kwargs, meta["module"])
    elif op in {"ZeroPadding2d", "Upsample2d"}:
        require(rank == 4, "Gandalf TensorFlow spatial layer expects a batch and channel axis")
        spec.spatial = True
        if op == "ZeroPadding2d":
            options = bind_args(args, kwargs, "padding value", {"value": 0})
            pad = spatial_values(options["padding"], 4)
            require(options["value"] == 0 and all(item >= 0 for item in pad),
                    "Native ZeroPadding2d cannot encode cropping or a nonzero fill")
            params["pad"] = pad
        else:
            options = bind_args(args, kwargs, "size scale_factor", {"size": None, "scale_factor": None})
            require(api.endswith("Nearest2d"), "Native Upsampling2D has no source align_corners=True setting")
            scale = options["scale_factor"]
            if scale is None and options["size"] is not None:
                scale = [end / start for start, end in zip(shape[2:], spatial_values(options["size"], 2))]
            require(scale is not None, "Missing frozen upsampling size")
            scale = spatial_values(scale, 2)
            require(all(item > 0 and int(item) == item for item in scale), "Native Upsampling2D needs integer scale factors")
            params.update(scale_factor=list(map(int, scale)), mode="nearest")
    else:
        bind_module_state(spec, meta, tensors, source, shape, args, kwargs)
    return spec


def bind_geometry(spec, api, shape, args, kwargs, module):
    op, params = spec.op, spec.params
    rank = len(shape)
    if op == "TopK":
        options = bind_args(args, kwargs, "k dim largest sorted", {"dim": -1, "largest": True, "sorted": True})
        require(dimension(options["dim"], rank) == rank - 1 and options["largest"] and options["sorted"],
                "Native TopK returns the sorted largest elements from the final axis")
        params.update(k=options["k"], output="both")
    elif op == "Flatten":
        options = bind_args(args, kwargs, "start_dim end_dim", {"start_dim": 1 if module else 0, "end_dim": -1})
        require(rank >= 2 and dimension(options["start_dim"], rank) == 1 and dimension(options["end_dim"], rank) == rank - 1,
                "Native Flatten preserves the leading axis and flattens every following axis")
    elif op == "Reshape":
        if api == "torch.ravel":
            bind_args(args, kwargs, "", {})
            output = [math.prod(shape)]
        else:
            output = list(bind_args(args, kwargs, "shape", {})["shape"])
        if output and output[0] == -1:
            trailing = math.prod(output[1:])
            require(trailing > 0 and math.prod(shape) % trailing == 0, "Ambiguous frozen reshape")
            output[0] = math.prod(shape) // trailing
        require(rank and output and shape[0] == output[0], "Native Reshape preserves the leading dimension")
        params.update(output_shape=output[1:], tensor_space=max(3, rank))
    elif op == "Transpose":
        params.update(output_shape=transpose(api, rank, args, kwargs), tensor_space=max(3, rank))
    elif op == "Repeat":
        bind_args(args, kwargs, "repeats dim output_size", {"dim": None, "output_size": None})
        raise UnsupportedCase("Native RepeatVector repeats whole vectors and inserts an axis")
    else:
        options = bind_args(args, kwargs, "dim", {"dim": None})
        dim = dimension(options["dim"], rank + int(op == "Unsqueeze"))
        if op == "Squeeze":
            require(shape[dim] == 1, "Native Squeeze requires a singleton source axis")
        params.update(dim=dim, tensor_space=max(3, rank))


def bind_module_state(spec, meta, tensors, source, shape, args, kwargs):
    op = spec.op
    state = decode(meta["module_state"], tensors)
    if op == "Embedding":
        options = bind_args(args, kwargs, "num_embeddings embedding_dim padding_idx max_norm norm_type scale_grad_by_freq sparse",
                            {"padding_idx": None, "max_norm": None, "norm_type": 2.0, "scale_grad_by_freq": False, "sparse": False})
        require(options["padding_idx"] in (None, 0) and options["max_norm"] is None
                and not options["scale_grad_by_freq"] and not options["sparse"],
                "Native Embedding exposes mask_zero and the shared frozen table")
        spec.params.update(input_dim=options["num_embeddings"], output_dim=options["embedding_dim"],
                           mask_zero=options["padding_idx"] == 0)
        spec.state = {"embeddings": tensor(state["weight"])}
    elif op == "PReLU":
        options = bind_args(args, kwargs, "num_parameters init", {"num_parameters": 1, "init": 0.25})
        require(options["num_parameters"] == 1, "Frozen channel-specific PReLU state is outside the shared-scalar binding")
        spec.params.update(share=True, init=state["weight"].array.item())
    elif op.startswith("BatchNorm"):
        bind_batch_norm(spec, meta, source, shape, args, kwargs, state)
    elif op == "LayerNorm1d":
        if meta["module"]:
            options = bind_args(args, kwargs, "normalized_shape eps elementwise_affine bias",
                                {"eps": 1e-5, "elementwise_affine": True, "bias": True})
        else:
            options = bind_args(args, kwargs, "normalized_shape weight bias eps",
                                {"weight": None, "bias": None, "eps": 1e-5})
        rank = len(shape)
        normal = options["normalized_shape"]
        normal = [normal] if isinstance(normal, int) else normal
        require(3 <= rank <= 5 and normal and list(shape[-len(normal):]) == normal
                and len(normal) < rank and all(size == 1 for size in shape[1:-len(normal)]),
                "Native LayerNorm normalizes all nonbatch axes, unlike this frozen LayerNorm call")
        spec.op = f"LayerNorm{rank - 2}d"
        spec.params.update(eps=options["eps"], affine=options.get("elementwise_affine", True))
        # An extra singleton axis changes neither the normalized values nor the state data.
        for name, destination in (("weight", "gamma"), ("bias", "beta")):
            frozen = options.get(name) if not meta["module"] else state.get(name)
            if isinstance(frozen, TensorValue):
                spec.state[destination] = TensorValue(frozen.key, frozen.array.reshape(shape[1:]), frozen.dtype)
    else:
        raise ValueError(f"No binding for registered candidate {op}")


def bind_batch_norm(spec, meta, source, shape, args, kwargs, state):
    if meta["module"]:
        options = bind_args(args, kwargs, "num_features eps momentum affine track_running_stats",
                            {"eps": 1e-5, "momentum": 0.1, "affine": True, "track_running_stats": True})
        training = source_mode(source)
        require(options["track_running_stats"] and not training,
                "Native module binding does not preserve PyTorch training-state updates")
        channels = options["num_features"]
    else:
        options = bind_args(args, kwargs, "running_mean running_var weight bias training momentum eps",
                            {"weight": None, "bias": None, "training": False, "momentum": 0.1, "eps": 1e-5})
        training = options["training"]
        require(not training, "Frozen functional BatchNorm training-state updates are outside the native binding")
        state = {key: options[key] for key in ("running_mean", "running_var", "weight", "bias") if options[key] is not None}
        options["affine"] = options["weight"] is not None or options["bias"] is not None
        channels = shape[1]
    require(len(shape) in (2, 3, 4, 5) and {"running_mean", "running_var"} <= state.keys(),
            "Native inference BatchNorm requires frozen running mean and variance")
    spec.op = "BatchNorm1d" if len(shape) <= 3 else f"BatchNorm{len(shape) - 2}d"
    spec.spatial = len(shape) >= 3
    spec.training = training
    spec.params.update(num_features=channels, eps=options["eps"], momentum=options["momentum"], affine=options["affine"])
    param_names = {"running_mean": "moving_mean", "running_var": "moving_variance", "weight": "gamma", "bias": "beta"}
    spec.state = {param_names[key]: tensor(state[key]) for key in param_names if key in state}
