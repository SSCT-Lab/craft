"""Inspect the public APIs of installed TensorFlow and PyTorch distributions."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Any

from .reverse.common import API_NAME


def normalize_api(name: str) -> str:
    name = name.strip()
    for prefix in ("tensorflow.compat.v2.", "tensorflow.", "tf.compat.v2."):
        if name.startswith(prefix):
            return "tf." + name[len(prefix):]
    return name


def _resolve(root: Any, name: str) -> Any:
    obj = root
    for token in name.split(".")[1:]:
        obj = getattr(obj, token)
    return obj


def _record(name: str, obj: Any) -> dict[str, Any] | None:
    if not callable(obj):
        return None
    doc = inspect.getdoc(obj) or ""
    if len(doc) < 30:
        return None
    module = getattr(obj, "__module__", "") or ""
    objclass = getattr(obj, "__objclass__", None)
    if name.startswith("torch."):
        import torch
        if inspect.isclass(obj):
            if not issubclass(obj, torch.nn.Module):
                return None  # dtype/Size/typing aliases are not operator APIs.
        elif not (module.startswith("torch") or (objclass and getattr(objclass, "__module__", "").startswith("torch"))):
            return None  # imported Python helpers, not a framework callable.
        # Some torch.__all__ C++ parser helpers have only a type signature, no
        # functional API documentation. They cannot serve as DL counterparts.
        if "\n" not in doc and re.match(r"[\w.]+\(", doc):
            return None
    try:
        signature = str(inspect.signature(obj))
    except (TypeError, ValueError):
        signature = doc.splitlines()[0] if "(" in doc.splitlines()[0] else ""
    return {"api": name, "doc": doc, "signature": signature, "kind": "class" if inspect.isclass(obj) else "callable", "definition_module": module, "doc_sha256": hashlib.sha256(doc.encode()).hexdigest()}


def collect_runtime_docs(source_apis: list[str] | None = None) -> dict[str, Any]:
    """Collect actual public runtime documentation; never read CRAFT target maps."""
    import tensorflow as tf
    import torch

    records: dict[str, Any] = {}
    errors = []
    # Include all these public modules for independent alignment anchors, plus
    # every source API in the frozen seed collection (no target answer labels).
    tf_modules = ["tf", "tf.math", "tf.linalg", "tf.nn", "tf.random", "tf.signal", "tf.image", "tf.sparse", "tf.bitwise", "tf.keras.layers", "tf.keras.losses", "tf.keras.optimizers"]
    torch_modules = ["torch", "torch.nn", "torch.nn.functional", "torch.linalg", "torch.fft", "torch.special", "torch.optim", "torch.Tensor"]
    candidates: dict[str, Any] = {}
    for prefix in tf_modules + torch_modules:
        framework = tf if prefix.startswith("tf") else torch
        try:
            module = _resolve(framework, prefix)
            for name in dir(module):
                if name.startswith("_"):
                    continue
                try:
                    obj = getattr(module, name)
                    if callable(obj):
                        candidates[prefix + "." + name] = obj
                except Exception:
                    continue
        except Exception as exc:
            errors.append({"api": prefix, "error": type(exc).__name__})
    for raw in source_apis or []:
        name = normalize_api(raw)
        try:
            candidates[name] = _resolve(tf, name)
        except Exception as exc:
            errors.append({"api": name, "error": type(exc).__name__})
    for name, obj in sorted(candidates.items()):
        record = _record(name, obj)
        if record:
            records[name] = record
    return {"schema": 1, "mode": "runtime_public_documentation", "tensorflow_version": tf.__version__, "torch_version": torch.__version__, "apis": records, "collection_errors": errors, "source_apis_requested": source_apis or []}


def read_source_apis(path: str | Path | None) -> list[str] | None:
    if path is None:
        return None
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(value, list):
        return sorted({v if isinstance(v, str) else v.get("tf_api", v.get("source_api", "")) for v in value} - {""})
    if "test_cases" in value:
        return sorted(value["test_cases"])
    if "cases" in value:
        return sorted({v.get("tf_api", v.get("source_api", "")) for v in value["cases"]} - {""})
    if "apis" in value and isinstance(value["apis"], list):
        return sorted({v.get("tf_api", v.get("source_api", "")) if isinstance(v, dict) else v for v in value["apis"]} - {""})
    raise ValueError("Source API input must be a string list, CRAFT seed JSON, or cases manifest")


def runtime_record(root, api):
    if not API_NAME.fullmatch(api):
        return None
    try:
        symbol = _resolve(root, api)
        text = inspect.getdoc(symbol)
        if not callable(symbol) or not text:
            return None
        try:
            signature = str(inspect.signature(symbol))
        except (TypeError, ValueError):
            signature = text.splitlines()[0] if '(' in text.splitlines()[0] else ''
        return {'api': api, 'signature': signature, 'doc': text[:32000],
                'kind': 'class' if isinstance(symbol, type) else 'callable',
                'definition_module': getattr(symbol, '__module__', '')}
    except (AttributeError, ImportError):
        return None
