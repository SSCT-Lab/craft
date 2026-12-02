"""Isolated, source-doc-reviewed CRAFT mapping additions (no model/network calls).

Existing frozen experiment modules and fixtures are never edited.  Counterpart
names identify the principal Torch primitive; they do not imply API identity.
The explicit source-semantic adapters below are part of this named variant.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys

EXTENSION = Path(__file__).resolve().parents[1]
EXPERIMENT = EXTENSION.parents[1]
OLD_CODE = EXPERIMENT / "code"
if str(OLD_CODE) not in sys.path:
    sys.path.insert(0, str(OLD_CODE))
import prepare_data as _old


def _dtype(value, default=None):
    import torch
    if value is None:
        return default
    if isinstance(value, torch.dtype):
        return value
    token = str(value).replace("<dtype: '", "").replace("'>", "").split(".")[-1]
    token = {"half": "float16", "double": "float64"}.get(token, token)
    result = getattr(torch, token, None)
    if not isinstance(result, torch.dtype):
        raise TypeError("No shared Torch dtype: " + token)
    return result


def _pick(params, *names):
    for name in names:
        if name in params:
            return params[name]
    raise TypeError("Missing required parameter: " + "/".join(names))


def _ints(value):
    import torch
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.reshape(-1).tolist()]
    return [int(x) for x in value]


def bitcast_tensor(input, dtype):
    """TF shape rules over Tensor.view(dtype), including rank-zero tensors.

    Dense, strided, little-endian CPU tensors and nonquantized shared dtypes.
    Contiguity changes storage only, never logical element order or dtype bits.
    """
    import torch
    dtype = _dtype(dtype)
    supported = {torch.float16, torch.bfloat16, torch.float32, torch.float64,
                 torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
                 torch.complex64, torch.complex128}
    if input.dtype not in supported or dtype not in supported:
        raise TypeError("Bitcast domain excludes bool, quantized and unvalidated unsigned dtypes")
    if input.device.type != "cpu" or input.layout != torch.strided or sys.byteorder != "little":
        raise ValueError("Bitcast adapter is validated for little-endian dense CPU tensors")
    source_size, target_size = input.element_size(), torch.empty((), dtype=dtype).element_size()
    shape = list(input.shape)
    if source_size > target_size:
        shape += [source_size // target_size]
    elif source_size < target_size:
        ratio = target_size // source_size
        if not shape or shape[-1] != ratio:
            raise ValueError("TF bitcast widening requires last dimension exactly equal to byte-size ratio")
        shape = shape[:-1]
    # Flatten first: Torch dtype-view rejects scalars and rescales its last
    # dimension, whereas TF appends/removes a dimension. Restore TF shape.
    return input.contiguous().reshape(-1).view(dtype).reshape(shape)


def completed_operation(source_api, params):
    """Execute a reviewed shared-domain composition; never call TensorFlow."""
    import torch
    p = params
    x = p.get("x", p.get("input", p.get("input_", p.get("value"))))
    if source_api == "tf.bitcast":
        return bitcast_tensor(x, _pick(p, "type", "dtype"))
    if source_api == "tf.math.floormod":
        y = _pick(p, "y", "other")
        if x.dtype != y.dtype or x.is_complex() or torch.any(y == 0):
            raise ValueError("floormod domain requires common real dtype and nonzero divisor")
        return torch.remainder(x, y)
    if source_api == "tf.rank":
        return torch.tensor(x.dim(), dtype=torch.int32, device=x.device)
    if source_api == "tf.nn.l2_loss":
        x = p.get("t", x)
        if not x.is_floating_point():
            raise TypeError("l2_loss requires floating input")
        return torch.sum(torch.square(x)) / 2
    if source_api == "tf.nn.bias_add":
        bias = _pick(p, "bias")
        fmt = p.get("data_format", "NHWC")
        if fmt not in {"NHWC", "NCHW"} or x.dim() < 2 or bias.dim() != 1 or bias.dtype != x.dtype:
            raise ValueError("bias_add requires NHWC/NCHW, rank>=2 and same-dtype vector bias")
        axis = 1 if fmt == "NCHW" else x.dim()-1
        if bias.numel() != x.shape[axis]:
            raise ValueError("bias length differs from channel dimension")
        shape = [1] * x.dim(); shape[axis] = bias.numel()
        return torch.add(x, bias.reshape(shape))
    if source_api == "tf.linalg.band_part":
        lower, upper = int(_pick(p, "num_lower")), int(_pick(p, "num_upper"))
        if x.dim() < 2:
            raise ValueError("band_part requires rank>=2")
        rows = torch.arange(x.shape[-2], device=x.device)[:, None]
        cols = torch.arange(x.shape[-1], device=x.device)[None, :]
        mask = ((rows-cols <= lower) if lower >= 0 else torch.ones_like(rows-cols, dtype=torch.bool))
        mask = mask & ((cols-rows <= upper) if upper >= 0 else torch.ones_like(rows-cols, dtype=torch.bool))
        return torch.where(mask, x, torch.zeros((), dtype=x.dtype, device=x.device))
    if source_api == "tf.gather_nd":
        source, indices = _pick(p, "params"), _pick(p, "indices").to(torch.long)
        if int(p.get("batch_dims", 0)) != 0:
            raise ValueError("gather_nd completion currently validates batch_dims=0 only")
        if indices.dim() < 1 or indices.shape[-1] > source.dim():
            raise ValueError("invalid gather_nd index depth")
        depth = indices.shape[-1]
        if depth == 0:
            return source.expand(tuple(indices.shape[:-1]) + tuple(source.shape))
        if any(torch.any((indices[..., k] < 0) | (indices[..., k] >= source.shape[k])) for k in range(depth)):
            raise IndexError("gather_nd index out of bounds")
        return source[tuple(indices[..., k] for k in range(depth))]
    if source_api == "tf.dynamic_partition":
        data, partitions = _pick(p, "data"), _pick(p, "partitions").to(torch.long)
        count = int(_pick(p, "num_partitions"))
        if count <= 0 or tuple(data.shape[:partitions.dim()]) != tuple(partitions.shape) or torch.any((partitions < 0) | (partitions >= count)):
            raise ValueError("invalid partition shape or IDs")
        return [data[partitions == k] for k in range(count)]
    if source_api == "tf.dynamic_stitch":
        indices, data = _pick(p, "indices"), _pick(p, "data")
        if not indices or len(indices) != len(data):
            raise ValueError("stitch needs matching nonempty input lists")
        trailing = tuple(data[0].shape[indices[0].dim():])
        pairs = []
        for ids, values in zip(indices, data):
            if tuple(values.shape[:ids.dim()]) != tuple(ids.shape) or tuple(values.shape[ids.dim():]) != trailing or values.dtype != data[0].dtype:
                raise ValueError("stitch shape/dtype mismatch")
            pairs.extend(zip(ids.reshape(-1).tolist(), values.reshape((-1,) + trailing)))
        if not pairs or any(int(i) < 0 for i, _ in pairs):
            raise ValueError("stitch domain requires at least one nonnegative index")
        maximum = max(int(i) for i, _ in pairs)
        if {int(i) for i, _ in pairs} != set(range(maximum + 1)):
            raise ValueError("stitch domain excludes unspecified missing output rows")
        output = torch.empty((maximum + 1,) + trailing, dtype=data[0].dtype, device=data[0].device)
        for index, value in pairs:  # ordered overwrite preserves last-duplicate rule
            output.index_copy_(0, torch.tensor([int(index)], dtype=torch.long, device=output.device), value.unsqueeze(0))
        return output
    if source_api == "tf.scatter_nd":
        ids, updates, shape = _pick(p, "indices").to(torch.long), _pick(p, "updates"), _ints(_pick(p, "shape"))
        depth = ids.shape[-1]
        if depth < 1 or depth > len(shape) or tuple(updates.shape) != tuple(ids.shape[:-1]) + tuple(shape[depth:]):
            raise ValueError("scatter_nd incompatible shapes")
        if any(torch.any((ids[..., k] < 0) | (ids[..., k] >= shape[k])) for k in range(depth)):
            raise IndexError("scatter_nd index out of bounds")
        output = torch.zeros(shape, dtype=updates.dtype, device=updates.device)
        return output.index_put_(tuple(ids[..., k] for k in range(depth)), updates, accumulate=True)
    if source_api == "tf.reverse_sequence":
        lengths = torch.as_tensor(_pick(p, "seq_lengths"), device=x.device, dtype=torch.long)
        seq, batch = int(p.get("seq_axis", 1)) % x.dim(), int(p.get("batch_axis", 0)) % x.dim()
        if seq == batch or lengths.dim() != 1 or lengths.numel() != x.shape[batch] or torch.any((lengths < 0) | (lengths > x.shape[seq])):
            raise ValueError("invalid reverse_sequence axes or lengths")
        value = x.movedim((seq, batch), (0, 1))
        steps = torch.arange(value.shape[0], device=x.device)[:, None]
        idx = torch.where(steps < lengths, lengths - 1 - steps, steps)
        gather_index = idx.reshape(tuple(idx.shape)+(1,)*(value.dim()-2)).expand(value.shape)
        result = torch.gather(value, 0, gather_index)
        return result.movedim((0, 1), (seq, batch))
    if source_api == "tf.math.confusion_matrix":
        labels, predictions = _pick(p, "labels").to(torch.long), _pick(p, "predictions").to(torch.long)
        if labels.dim() != 1 or predictions.shape != labels.shape or torch.any(labels < 0) or torch.any(predictions < 0):
            raise ValueError("confusion_matrix requires matching nonnegative vectors")
        count = p.get("num_classes")
        if count is None:
            if not labels.numel():
                raise ValueError("empty confusion_matrix requires explicit num_classes")
            count = int(torch.maximum(labels.max(), predictions.max())) + 1
        count = int(count)
        if count < 0 or torch.any(labels >= count) or torch.any(predictions >= count):
            raise ValueError("confusion_matrix labels exceed num_classes")
        dtype = _dtype(p.get("dtype"), torch.int32)
        weights = p.get("weights")
        weights = torch.ones_like(labels, dtype=dtype) if weights is None else weights.to(dtype)
        if weights.shape != labels.shape:
            raise ValueError("confusion_matrix weight shape differs")
        return torch.zeros((count, count), dtype=dtype, device=labels.device).index_put_((labels, predictions), weights, accumulate=True)
    if source_api == "tf.math.in_top_k":
        scores, targets, k = _pick(p, "predictions"), _pick(p, "targets").to(torch.long), int(_pick(p, "k"))
        if scores.dim() != 2 or tuple(targets.shape) != (scores.shape[0],) or not 0 < k <= scores.shape[1] or torch.any((targets < 0) | (targets >= scores.shape[1])):
            raise ValueError("invalid in_top_k dimensions/IDs/k")
        threshold = torch.topk(scores, k, dim=1).values[:, -1]
        chosen = scores.gather(1, targets[:, None])[:, 0]
        return torch.isfinite(scores).all(dim=1) & (chosen >= threshold)
    if source_api in {"tf.batch_to_space", "tf.space_to_batch"}:
        edges = _pick(p, "crops" if source_api == "tf.batch_to_space" else "paddings")
        edges = torch.as_tensor(edges, dtype=torch.long).tolist()
        blocks = p.get("block_shape", p.get("block_size"))
        blocks = [int(blocks)] * len(edges) if isinstance(blocks, int) else _ints(blocks)
        m = len(blocks); remainder = list(x.shape[1+m:]); factor = math.prod(blocks)
        if len(edges) != m or x.dim() < 1+m or any(b <= 0 for b in blocks) or any(len(e) != 2 or min(e) < 0 for e in edges):
            raise ValueError("invalid space/batch block or crop/pad shape")
        if source_api == "tf.batch_to_space":
            if x.shape[0] % factor:
                raise ValueError("batch not divisible by block product")
            batch = x.shape[0] // factor; spatial = list(x.shape[1:1+m])
            value = x.reshape(blocks + [batch] + spatial + remainder)
            perm = [m] + [v for i in range(m) for v in (m+1+i, i)] + list(range(2*m+1, x.dim()+m))
            value = value.permute(perm).reshape([batch]+[spatial[i]*blocks[i] for i in range(m)]+remainder)
            if any(sum(edges[i]) > value.shape[i+1] for i in range(m)):
                raise ValueError("crops exceed expanded dimension")
            return value[(slice(None),)+tuple(slice(a, value.shape[i+1]-b) for i,(a,b) in enumerate(edges))]
        shape = list(x.shape)
        padded_shape = [shape[0]]+[shape[i+1]+sum(edges[i]) for i in range(m)]+remainder
        if any(padded_shape[i+1] % blocks[i] for i in range(m)):
            raise ValueError("padded dimension not divisible by block")
        value = torch.zeros(padded_shape, dtype=x.dtype, device=x.device)
        value[(slice(None),)+tuple(slice(edges[i][0],edges[i][0]+shape[i+1]) for i in range(m))] = x
        divided = [padded_shape[i+1]//blocks[i] for i in range(m)]
        value = value.reshape([shape[0]]+[v for i in range(m) for v in (divided[i],blocks[i])]+remainder)
        perm = [2*i+2 for i in range(m)]+[0]+[2*i+1 for i in range(m)]+list(range(2*m+1, x.dim()+m))
        return value.permute(perm).reshape([shape[0]*factor]+divided+remainder)
    raise NotImplementedError("No implemented reviewed completion for " + source_api)


# Classification is semantic, and does not claim default/signature identity.
ADDITIONS = {
    "tf.bitcast": ("torch.Tensor.view", "conditional", "Shared nonquantized CPU dtypes; reinterpret bytes, then append/remove TF dimension; widening requires exact final ratio."),
    "tf.math.floormod": ("torch.remainder", "direct", "Same real dtype, broadcasting and floor-division remainder; nonzero divisors."),
    "tf.rank": ("torch.Tensor.dim", "conditional", "Dense tensor rank; wrap Python rank as an int32 scalar Tensor to preserve TF result representation."),
    "tf.nn.l2_loss": ("torch.sum", "composition", "Floating input: sum(square(x))/2; not an L2 norm or mean-squared loss."),
    "tf.nn.bias_add": ("torch.add", "composition", "Same-dtype rank>=2 tensor plus vector bias; explicit channel-axis reshape for NHWC/NCHW."),
    "tf.linalg.band_part": ("torch.where", "composition", "Rank>=2; row/column diagonal masks with negative bounds meaning unrestricted; preserve batch/dtype."),
    "tf.gather_nd": ("torch.Tensor.__getitem__", "composition", "batch_dims=0, valid nonnegative index tuples; preserve trailing slice shape, including depth zero."),
    "tf.dynamic_partition": ("torch.Tensor.__getitem__", "composition", "Partition shape equals data prefix, IDs within range; boolean selection retains lexicographic data order."),
    "tf.dynamic_stitch": ("torch.Tensor.index_copy_", "composition", "Matching index/data shapes, all output rows specified; ordered writes preserve last-duplicate rule."),
    "tf.scatter_nd": ("torch.Tensor.index_put_", "composition", "Valid nonnegative indices and TF update shape; zeros plus accumulate=True sums duplicates."),
    "tf.reverse_sequence": ("torch.gather", "composition", "Distinct sequence/batch axes and valid per-batch lengths; index construction reverses only each prefix."),
    "tf.math.confusion_matrix": ("torch.Tensor.index_put_", "composition", "Nonnegative vector class IDs; default int32, optional weights, explicit duplicate accumulation."),
    "tf.math.in_top_k": ("torch.topk", "composition", "Rank2 scores and valid targets/k; compare threshold including ties; nonfinite row returns false."),
    "tf.batch_to_space": ("torch.permute", "composition", "Positive block shape, divisible batch, nonnegative valid crops; reshape/permute/crop TF ordering."),
    "tf.space_to_batch": ("torch.permute", "composition", "Positive blocks, nonnegative padding and divisible padded dimensions; zero pad/reshape/permute."),
}


DEFERRED = {
    "tf.batch_to_space": (),  # implemented entries take precedence
    "tf.cond_v2": ("source_api_issue", "Not a public callable in the locked runtime; do not infer arbitrary graph-branch equivalence from eager where/if."),
    "tf.edit_distance": ("composition_pending", "Sparse sequence Levenshtein distance requires sparse/ragged representation and dynamic programming; Torch cdist is not edit distance."),
    "tf.fingerprint": ("no_native_primitive", "FarmHash64 byte-compatible fingerprint is algorithm-specific; generic Python/Torch hashing is not equivalent. An external implementation could be added separately."),
    "tf.linalg.logm": ("conditional_composition_pending", "Matrix log can be composed on restricted spectral domains, but eigen-log-eigeninverse is not a general stable logm (defective matrices and branch cuts). No native torch.linalg.logm in locked runtime."),
    "tf.linalg.tridiagonal_matmul": ("composition_pending", "Construct the exact banded matrix from compact/sequence diagonals and use matmul; format/superdiagonal padding and batching require tested adaptation."),
    "tf.linalg.tridiagonal_solve": ("composition_pending", "Dense construction plus linalg.solve may preserve restricted numerical-domain solutions; pivoting, perturb_singular and transpose/conjugate flags are not a drop-in equivalent."),
    "tf.lookup": ("source_api_issue", "Namespace rather than callable; original description refers to StaticHashTable, which requires initializer/key-value semantics absent from a tf.lookup call."),
    "tf.map_fn": ("source_api_issue", "Callable fn and output signature are needed; this structured seed only supplies x, so no particular function can honestly be reconstructed."),
    "tf.math.approx_max_k": ("conditional_composition_pending", "Exact topk can satisfy aggregate_to_topk=True output contract on finite tie-free scores, after dimension/index/output adaptation. It does not reproduce approximate candidate counts, recall or aggregate_to_topk=False behavior."),
    "tf.math.approx_min_k": ("conditional_composition_pending", "Exact smallest topk is a restricted candidate for aggregate_to_topk=True, with dimension/index adaptation; no claim of matching approximation behavior or nonaggregated output cardinality."),
    "tf.math.betainc": ("composition_pending", "Regularized incomplete beta requires a validated special-function implementation; torch.special currently has no betainc in the locked runtime. Sigmoid/beta distribution density is not equivalent."),
    "tf.nn.dilation2d": ("composition_pending", "Max-plus morphology: extract dilated spatial patches, add per-channel filters, max over kernel positions, with TF SAME/layout rules; max_pool alone omits nonflat filters."),
    "tf.nn.erosion2d": ("composition_pending", "Min-minus morphology with reflected filter orientation and SAME rules; max_pool or dilation without reflection/sign adaptation is not equivalent."),
    "tf.nn.fractional_avg_pool": ("no_native_primitive", "No native fractional_avg_pool with TensorFlow pooling sequence outputs and seed/pseudo_random/overlapping semantics; adaptive_avg_pool uses different regions."),
    "tf.nn.fractional_max_pool": ("conditional_composition_pending", "Torch fractional_max_pool2d has related random pooling, but output region sequences, pseudo_random and overlapping controls differ; require explicit region construction, not a same-name assertion."),
    "tf.nn.pool": ("composition_pending", "Dispatch 1D/2D/3D MAX/AVG with explicit layout, TF SAME asymmetric padding and dilation restrictions. A single max_pool2d row does not implement this API."),
    "tf.scan": ("source_api_issue", "The higher-order accumulation function fn is absent from structured seed. cumsum is equivalent only when fn is explicitly addition, never infer that objective."),
    "tf.signal.dct": ("composition_pending", "Cosine transform types I-IV and norm/n/axis need type-specific weights and scaling; FFT or rfft alone is not a DCT."),
    "tf.signal.idct": ("composition_pending", "Inverse DCT swaps II/III with type/norm-specific scale. A tested cosine-matrix/FFT implementation is possible; no direct core Torch IDCT in locked runtime."),
    "tf.signal.linear_to_mel_weight_matrix": ("composition_pending", "Compose HTK log-frequency triangular weights including DC handling and exact frequency limits; torchaudio defaults/Slaney scale can differ and torchaudio is not locked here."),
    "tf.sparse": ("source_api_issue", "Namespace rather than callable; description mentions sparse_to_indicator, which needs sparse index/value structure absent from tf.sparse invocation."),
    "tf.sparse.cross": ("no_native_primitive", "Sparse/ragged string feature crossing has no native Torch string tensor backend; a host-side implementation would be a separately scoped adapter."),
    "tf.sparse.reorder": ("composition_pending", "Sort COO indices lexicographically without merging duplicate coordinates. Torch coalesce also sums duplicates and is not generally identical; sparse source serialization is not yet implemented."),
    "tf.sparse.reshape": ("composition_pending", "Map sparse COO coordinates through row-major linear offsets into new shape; requires sparse representation conversion and duplicate/zero preservation."),
    "tf.sparse.slice": ("composition_pending", "Select COO coordinates in the requested box, subtract starts and preserve sparse shape; no direct dense slice equivalence without sparse-output adaptation."),
    "tf.sparse.split": ("composition_pending", "Partition COO entries and rebase coordinates, retaining TF uneven-split sizes; sparse conversion/output fixtures remain unimplemented."),
    "tf.strided_slice": ("composition_pending", "Tensor indexing is related, but TF begin/end/ellipsis/new_axis/shrink masks and negative strides require an explicit index compiler. Torch basic slicing does not support negative steps."),
}

SUSPECT_EXISTING = {
    "tf.clip_by_norm": "Confirmed semantic mismatch: tensor norm clipping is not gradient-list in-place clip_grad_norm_.",
    "tf.nn.space_to_depth": "Confirmed direction mismatch: pixel_shuffle increases spatial size; inverse pixel_unshuffle is required with layout/block-order adaptation.",
    "tf.shape": "Tensor.shape is a property, not a callable returning TF's int32/int64 shape tensor.",
    "tf.tensordot": "einsum needs a generated equation or explicit Tensor.tensordot axes adaptation; signatures do not directly match.",
    "tf.linalg.diag": "torch.diag only covers limited ranks; TF batched diagonal/offset/padding behavior requires diag_embed/adapter.",
    "tf.linalg.lstsq": "Torch returns a result record and has driver/rcond behavior; TF returns solution tensor with fast/l2_regularizer controls.",
    "tf.linalg.lu": "TF returns packed LU+permutation indices; Torch lu returns P,L,U. Output structure needs adaptation.",
    "tf.linalg.normalize": "TF returns normalized tensor AND norm; functional.normalize returns only normalized tensor and has epsilon behavior.",
    "tf.linalg.svd": "TF returns s,u,v, Torch returns u,s,vh; order, conjugate transpose and compute_uv behavior need adaptation.",
    "tf.math.floordiv": "torch.div default is true division; rounding_mode='floor' is required.",
    "tf.math.reduce_max": "torch.max(dim) returns values+indices and does not accept arbitrary dim tuples; amax is generally closer.",
    "tf.math.reduce_min": "torch.min(dim) returns values+indices; multi-axis requires amin or explicit sequential reduction.",
    "tf.math.reduce_mean": "TF integer mean and tuple axes differ from Torch dtype constraints; shared domain/explicit dtype semantics required.",
    "tf.math.reduce_prod": "TF supports axis lists; torch.prod requires single dimension or explicit multi-axis reduction.",
    "tf.math.segment_max": "scatter_reduce needs expanded index, initialization, empty-segment semantics and include_self handling.",
    "tf.math.segment_min": "scatter_reduce needs reduction-specific identity and TF empty-segment handling.",
    "tf.math.segment_mean": "scatter_reduce mean needs counts, correct include_self and empty rows; no direct signature correspondence.",
    "tf.math.segment_prod": "scatter_reduce prod needs multiplicative identity, index expansion and empty-segment policy.",
    "tf.math.segment_sum": "scatter_reduce needs explicit zeros and expanded indices; source sortedness/output size differ.",
    "tf.math.unsorted_segment_sum": "scatter_reduce must discard negative IDs and initialize exactly; no direct signature equivalence.",
    "tf.nn.max_pool": "TF SAME may require asymmetric padding; symmetric max_pool padding changes source windows.",
    "tf.nn.max_pool3d": "TF SAME/layout/ksize encodings require explicit adaptation; symmetric padding is insufficient.",
    "tf.nn.avg_pool": "TF SAME asymmetric padding and exclusion of padded cells differ from straightforward avg_pool settings.",
    "tf.nn.avg_pool3d": "Same padding/count_include_pad/layout adaptation is required.",
    "tf.nn.depth_to_space": "TensorFlow NHWC block/channel ordering must be checked against NCHW pixel_shuffle order.",
    "tf.nn.ctc_loss": "TensorFlow and Torch label representation, time-major, blank, length, reduction and logits/log-prob conventions differ.",
    "tf.quantization.quantize": "TF quantize returns quantized tensor and min/max metadata with mode controls; quantize_per_tensor is not full API correspondence.",
    "tf.signal.frame": "F.unfold is image patch extraction; arbitrary-axis 1D framing/pad_end and output ordering need explicit Tensor.unfold adaptation.",
    "tf.slice": "torch.narrow slices one dimension; TF begin/size vectors require multi-dimensional slicing.",
    "tf.split": "TF integer is number of splits; Torch integer is split size. Uneven sections also need explicit adaptation.",
    "tf.unique": "TF preserves first occurrence order and returns inverse indices; Torch unique sorts and defaults to values only.",
    "tf.pad": "TF per-axis paddings and CONSTANT/REFLECT/SYMMETRIC modes do not directly match Torch flattened pad encoding/modes.",
}


def _baseline_rows():
    path = EXTENSION / "archive/tf_pt_mapping_validated_original.csv"
    if not path.is_file():
        raise FileNotFoundError("Freeze the original mapping in extension/archive before use")
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def build_audit_report(output_dir=None):
    """Deterministic source-doc audit of 210 APIs and all 67 effective omissions.

    Source/public API documentation only. Existing143 are inventoried, not
    asserted to have passed full equivalence testing. No CP mapping is read.
    """
    directory = Path(output_dir or EXTENSION / "inputs")
    directory.mkdir(parents=True, exist_ok=True)
    corpus = _old.read_cases(EXPERIMENT / "data/all_cases.jsonl")
    groups = {}
    for case in corpus:
        groups.setdefault(case["tf_api"], []).append(case)
    baseline = {r["tensorflow-api"]:r["pytorch-api"] for r in _baseline_rows()}
    docs_path = EXPERIMENT / "data/crossprobe_public_docs_v2.json"
    docs = json.loads(docs_path.read_text(encoding="utf-8"))["apis"]
    entries, mappings = [], {}
    for api,cases in sorted(groups.items()):
        previous = baseline.get(api)
        previous_target = previous if previous and previous.startswith("torch.") else None
        source_doc = docs.get(api, {}).get("doc", "")
        entry = {"source_api":api,"case_count":len(cases),"original_csv_row_present":api in baseline,
                 "original_label":previous,"original_torch_target":previous_target,
                 "source_doc_url":"https://www.tensorflow.org/api_docs/python/"+api.replace(".","/"),
                 "source_doc_sha256":hashlib.sha256(source_doc.encode()).hexdigest(),
                 "source_doc_available":bool(source_doc)}
        if previous_target:
            entry.update(disposition="existing_suspect" if api in SUSPECT_EXISTING else "existing_retained_not_revalidated",
                         enabled=True,target_api=previous_target,
                         reason=SUSPECT_EXISTING.get(api,"Existing mapping retained as baseline; this omission audit is not a blanket proof of full signature/default/output equivalence."))
            mappings[api] = previous_target
        elif api in ADDITIONS:
            target, kind, reason = ADDITIONS[api]
            entry.update(disposition=kind,enabled=True,target_api=target,reason=reason,adapter_required=True)
            mappings[api] = target
        else:
            if api.startswith("tf.strings."):
                disposition, reason = "no_native_primitive", "Torch has no string/RaggedTensor backend for this string API. Python/ICU/RE2/formatting compositions may be possible but are not validated Torch counterparts; regex/Unicode/hash details must not be silently replaced."
            elif api.startswith("tf.io."):
                disposition, reason = "no_native_primitive", "String, CSV/Base64 or TensorFlow Example protobuf parsing is not a native Torch tensor operation. A separately tested host parser could be used but is not implemented or declared equivalent here."
            else:
                disposition, reason = DEFERRED[api]
            entry.update(disposition=disposition,enabled=False,target_api=None,reason=reason)
        target_doc = docs.get(entry.get("target_api"), {}).get("doc", "")
        entry["target_doc_sha256"] = hashlib.sha256(target_doc.encode()).hexdigest() if target_doc else None
        entries.append(entry)
    report = {"schema_version":1,"variant":"craft_mapping_completed","source_api_count":len(groups),
              "original_torch_mapping_count":sum(e["original_torch_target"] is not None for e in entries),
              "effective_omission_count":sum(e["original_torch_target"] is None for e in entries),
              "original_csv_absent_count":sum(not e["original_csv_row_present"] for e in entries),
              "implemented_addition_count":len(ADDITIONS),"enabled_mapping_count":len(mappings),
              "old_mappings_revalidated":False,"uses_crossprobe_mapping":False,
              "documentation_file":str(docs_path),"documentation_sha256":_old.digest(docs_path),
              "baseline_csv_sha256":_old.digest(EXTENSION / "archive/tf_pt_mapping_validated_original.csv"),
              "entries":entries}
    _old.write_json(directory / "craft_mapping_audit.json", report)
    _old.write_json(directory / "craft_mapping_completed.json", {"schema_version":1,"variant":"craft_mapping_completed",
        "baseline_csv_sha256":report["baseline_csv_sha256"],"mappings":mappings,"addition_sources":sorted(ADDITIONS)})
    return report


def comparator_factory(seed=_old.SEED):
    """Extend one comparator instance; do not mutate the frozen class/module."""
    base = _old.bare_comparator(seed)
    class CompletedComparator(type(base)):
        def _materialize_shared_tensors(self, tf_api, pytorch_api, tf_case, pt_case):
            self._completion_source_api = tf_api
            return super()._materialize_shared_tensors(tf_api, pytorch_api, tf_case, pt_case)

        def get_operator_function(self, api_name, framework="tf"):
            source_api = getattr(self, "_completion_source_api", None)
            if framework == "torch" and source_api in ADDITIONS:
                return completed_operation
            return super().get_operator_function(api_name, framework)

        def compare_tensors(self, tf_result, torch_result, tolerance=1e-5,
                            pytorch_test_case=None, pytorch_api=""):
            case = pytorch_test_case
            if getattr(self, "_completion_source_api", None) in ADDITIONS and case:
                # Completion recipes already return TF's logical axis order;
                # applying native NCHW->NHWC alignment again would be wrong.
                case = dict(case);case.pop("data_format", None)
            return super().compare_tensors(tf_result, torch_result, tolerance, case, pytorch_api)

        def prepare_arguments(self, test_case, framework="tf"):
            source_api = test_case.get("_tf_api") or getattr(self, "_completion_source_api", None)
            if framework != "torch" or source_api not in ADDITIONS:
                return super().prepare_arguments(test_case, framework)
            import numpy as np
            import torch
            def convert(value):
                if isinstance(value, np.ndarray):
                    return self._torch_from_numpy(value)
                if isinstance(value, dict):
                    if "shape" in value:
                        return self._torch_from_numpy(self.generate_numpy_data(value))
                    return {key:convert(item) for key,item in value.items()}
                if isinstance(value, (list,tuple)):
                    return type(value)(convert(item) for item in value)
                return value
            params = {key:convert(value) for key,value in test_case.items() if key not in {"api","_tf_api","source_api","description","name"} and not key.startswith("_")}
            if "args" in params or "kwargs" in params:
                raise TypeError("Completion uses source-named parameters; explicit args/kwargs proposals are not validated")
            return [], {"source_api":source_api,"params":params}
    base.__class__ = CompletedComparator
    return base


def export_script(comparator, flat_case, api, framework, path):
    """Export the exact reviewed composition and actual prepared Torch tensors."""
    source_api = flat_case.get("_tf_api")
    if framework != "torch" or source_api not in ADDITIONS:
        return _old.export_script(comparator, flat_case, api, framework, path)
    import numpy as np
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    case = copy.deepcopy(flat_case);case["api"] = api
    _, kwargs = comparator.prepare_arguments(case, framework)
    arrays = {}
    expression = _old.python_expression(kwargs["params"], "torch", arrays)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    runtime = "\n\n".join(inspect.getsource(function) for function in [_dtype,_pick,_ints,bitcast_tensor,completed_operation])
    code = ("# CRAFT mapping-completed variant. Source descriptions are data.\n"
            "from pathlib import Path\nimport sys\nimport math\nimport numpy as np\nimport torch\n"
            + runtime + "\n"
            + f"_arrays = np.load(Path({str(path.with_suffix('.npz'))!r}), allow_pickle=False)\n"
            + f"result = completed_operation({source_api!r}, {expression})\n"
            + "print('CORE_EXECUTED', type(result).__name__)\n")
    path.write_text(code, encoding="utf-8")
    return str(path)


def create_adapter(client, **kwargs):
    """Load a private adapter copy; dependency injection cannot alter V4."""
    name = "_craft_mapping_completed_adapter_" + hashlib.sha256(str(__file__).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, OLD_CODE / "craft_adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.bare_comparator = comparator_factory
    module.export_script = export_script
    return module.CraftAdapter(client, **kwargs)


def enriched_cases(cases, *, include_conditional=True):
    """Add only implemented audited omissions; keep all sources/old rows intact."""
    enriched = copy.deepcopy(list(cases))
    module_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mapping_path = EXTENSION / "inputs/craft_mapping_completed.json"
    if not mapping_path.is_file():
        raise FileNotFoundError("Run build_audit_report before using mapping-completed variant")
    frozen = json.loads(mapping_path.read_text(encoding="utf-8"))
    baseline = {r["tensorflow-api"]:r["pytorch-api"] for r in _baseline_rows()}
    for case in enriched:
        source = case["tf_api"]
        previous = baseline.get(source)
        case["pytorch_api"] = previous if previous and previous.startswith("torch.") else None
        if not case.get("pytorch_api") and source in ADDITIONS:
            target, kind, reason = ADDITIONS[source]
            if kind == "direct" or include_conditional:
                case["pytorch_api"] = target
                case["craft_mapping_status"] = "mapping_completed_" + kind
                case["craft_mapping"] = {"variant":"craft_mapping_completed", "source":source,
                    "principal_target":target,"kind":kind,"domain":reason,
                    "implementation_sha256":module_hash,"adapter_required":True,
                    "audit_manifest_path":str(EXTENSION / "inputs/craft_mapping_audit.json")}
        case.setdefault("craft_mapping", {"variant":"craft_mapping_completed","source":source,
            "principal_target":case.get("pytorch_api"),"kind":"existing" if case.get("pytorch_api") else "unmapped",
            "adapter_required":False})
        case["craft_mapping"]["mapping_manifest_path"] = str(mapping_path)
        case["craft_mapping"]["mapping_manifest_sha256"] = _old.digest(mapping_path)
    return enriched

