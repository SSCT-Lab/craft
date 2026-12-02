"""Common, credential-free CPU execution and evidence collection for both methods.

This runner is an isolation aid for trusted research code, not an OS security sandbox.
It never inherits API credentials and does not use output equality as a success gate.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from typing import Any


SECRET_NAME = re.compile(r"(?:key|token|secret|password|credential|authorization)", re.I)
SECRET_VALUE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
ENV_NAMES = {
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "USERPROFILE", "HOME",
    "HOMEDRIVE", "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "SYSTEMDRIVE", "VIRTUAL_ENV", "CONDA_PREFIX",
}


def _dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def static_checks(code: str) -> dict:
    """Detect invalid syntax, embedded keys, source-framework computation and indirection.

    A TensorFlow import alone is reported but allowed. TensorFlow calls, including
    tf.constant, are rejected: target inputs must come from frozen values/NumPy.
    Dynamic eval/import indirection is rejected so this static gate is reviewable.
    """
    errors: list[str] = []
    if SECRET_VALUE.search(code):
        errors.append("credential_literal")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"ok": False, "errors": errors + ["syntax_error"],
                "syntax_error": {"line": exc.lineno, "offset": exc.offset, "message": exc.msg},
                "tensorflow_calls": [], "torch_calls": []}
    aliases: dict[str, str] = {}
    tf_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
                if alias.name.startswith("tensorflow"):
                    tf_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
            if node.module.startswith("tensorflow"):
                tf_imports.append(node.module)

    def name_of(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            base = name_of(node.value)
            return f"{base}.{node.attr}" if base else ""
        return ""

    # Handle common alias rebinding without executing the module.
    for _ in range(3):
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                value = node.value
                resolved = name_of(value) if value else ""
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if resolved.startswith(("torch", "tensorflow")):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            aliases[target.id] = resolved
    tf_calls, torch_calls, dynamic = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = name_of(node.func)
            row = {"api": name, "line": node.lineno}
            if name == "tensorflow" or name.startswith("tensorflow."):
                tf_calls.append(row)
            if name == "torch" or name.startswith("torch."):
                torch_calls.append(row)
            if name in {"eval", "exec", "compile", "__import__", "importlib.import_module", "runpy.run_path", "runpy.run_module"}:
                dynamic.append(row)
    if tf_calls:
        errors.append("source_framework_compute")
    if dynamic:
        errors.append("dynamic_code_or_import")
    return {"ok": not errors, "errors": errors, "tensorflow_imports": tf_imports,
            "tensorflow_calls": tf_calls, "torch_calls": torch_calls, "dynamic_calls": dynamic}


def child_environment(seed: int, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() in ENV_NAMES and not SECRET_NAME.search(k)}
    env.update({
        "CUDA_VISIBLE_DEVICES": "-1", "NVIDIA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "2", "TF_ENABLE_ONEDNN_OPTS": "0",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
        "PYTHONHASHSEED": str(seed), "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1",
        "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    for key, value in (extra or {}).items():
        if key in {"EXPERIMENT_REMAINING_HTTP", "EXPERIMENT_REMAINING_TOKENS"}:
            if not str(value).isdigit():
                raise ValueError("Experiment budget environment variables must be nonnegative integers")
            env[key] = str(value)
            continue
        if SECRET_NAME.search(key) or SECRET_VALUE.search(str(value)):
            raise ValueError("Credentials must not be passed to a generated-code subprocess")
        if key.upper() not in {"CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "PYTHONPATH"}:
            env[key] = str(value)
    return env


def _terminate_tree(proc: subprocess.Popen) -> dict:
    if os.name == "nt":
        result = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if proc.poll() is None:
            proc.kill()
        return {"strategy": "taskkill /T /F", "returncode": result.returncode}
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return {"strategy": "killpg SIGKILL"}


def _drain(pipe, path: Path, max_bytes: int, stats: dict, key: str) -> None:
    total = 0
    kept = bytearray()
    try:
        while True:
            chunk = pipe.read(8192)
            if not chunk:
                break
            total += len(chunk)
            if len(kept) < max_bytes:
                kept.extend(chunk[:max_bytes - len(kept)])
    finally:
        pipe.close()
        text = kept.decode("utf-8", errors="replace")
        path.write_text(SECRET_VALUE.sub("[REDACTED]", text), encoding="utf-8")
        stats[key] = {"bytes_total": total, "bytes_kept": len(kept), "truncated": total > max_bytes}


def execute_target(
    code: str,
    output_dir: str | Path,
    *,
    python_executable: str,
    timeout_seconds: float = 60,
    seed: int = 20261116,
    expected_api: str | None = None,
    expected_inputs: dict | None = None,
    max_log_bytes: int = 128 * 1024,
    require_torch: bool = True,
) -> dict:
    """Execute one exported target test with a common definition for both methods.

    ``executable`` requires a normal exit, no static source leakage, and observed
    PyTorch execution. ``expected_api`` is evidence only, allowing equivalent
    composite target implementations; semantic preservation is separately audited.
    Existing result directories are refused to prevent accidental run replacement.
    """
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "execution.json").exists() or (out / "target.py").exists():
        raise FileExistsError(f"Execution output already exists: {out}")
    checks = static_checks(code)
    result = {
        "schema_version": 1, "executable": False, "runtime_ok": False,
        "reason": "static_rejection" if not checks["ok"] else "not_started",
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "static_checks": checks, "expected_api": expected_api,
        "expected_inputs": expected_inputs, "seed": seed, "timeout_seconds": timeout_seconds,
        "python_executable": str(Path(python_executable).resolve()), "device": "cpu",
        "output_dir": str(out), "target_code_path": str(out / "target.py"),
        "trace_path": str(out / "trace.json"), "stdout_path": str(out / "stdout.txt"),
        "stderr_path": str(out / "stderr.txt"), "timed_out": False,
    }
    if not checks["ok"]:
        # Embedded credentials are never written even to the rejected target file.
        if "credential_literal" not in checks["errors"]:
            (out / "target.py").write_text(code, encoding="utf-8")
        _dump(out / "execution.json", result)
        return result
    if timeout_seconds <= 0 or max_log_bytes < 1:
        raise ValueError("timeout_seconds and max_log_bytes must be positive")
    (out / "target.py").write_text(code, encoding="utf-8")
    _dump(out / "worker_config.json", {"seed": seed, "expected_api": expected_api,
                                      "target": str(out / "target.py"), "trace": str(out / "trace.json"),
                                      "require_torch": require_torch,
                                      "instrument_torch": require_torch or bool(expected_api) or bool(checks["torch_calls"])})
    (out / "_execute.py").write_text(_WORKER, encoding="utf-8")
    started = time.monotonic()
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    try:
        proc = subprocess.Popen([python_executable, "-u", str(out / "_execute.py"), str(out / "worker_config.json")],
                                cwd=str(out), env=child_environment(seed), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
        log_stats: dict = {}
        threads = [threading.Thread(target=_drain, args=(pipe, out / f"{name}.txt", max_log_bytes, log_stats, name), daemon=True)
                   for pipe, name in [(proc.stdout, "stdout"), (proc.stderr, "stderr")]]
        for thread in threads:
            thread.start()
        try:
            proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            result["termination"] = _terminate_tree(proc)
            proc.wait(timeout=10)
        for thread in threads:
            thread.join(timeout=5)
        result["returncode"] = proc.returncode
        result["logs"] = log_stats
        result["runtime_ok"] = proc.returncode == 0 and not result["timed_out"]
    except (OSError, subprocess.SubprocessError) as exc:
        result["runner_error"] = f"{type(exc).__name__}: {exc}"
    result["elapsed_seconds"] = round(time.monotonic() - started, 6)
    trace = {}
    if (out / "trace.json").is_file():
        try:
            trace = json.loads((out / "trace.json").read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            result["trace_read_error"] = type(exc).__name__
    result["expected_api_call_count"] = trace.get("expected_api_call_count", 0)
    result["torch_operation_count"] = trace.get("torch_operation_count", 0)
    result["executable"] = result["runtime_ok"] and (not require_torch or result["torch_operation_count"] > 0)
    if result["timed_out"]:
        result["reason"] = "timeout"
    elif not result["runtime_ok"]:
        result["reason"] = "runtime_error" if "runner_error" not in result else "runner_error"
    elif not result["executable"]:
        result["reason"] = "no_observed_target_execution"
    else:
        result["reason"] = "executable"
    _dump(out / "execution.json", result)
    return result


# Worker is deliberately self-contained: it does not import the experiment client,
# original CRAFT comparator, or any module containing a credential loader.
_WORKER = r'''
import contextlib, functools, hashlib, json, math, random, runpy, sys, traceback
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
random.seed(cfg["seed"])
trace = {"schema_version": 1, "torch_operation_count": 0, "expected_api_call_count": 0,
         "operations": [], "expected_api_calls": [], "environment": {}, "instrumentation_errors": []}
torch = None
try:
    import numpy as np
    np.random.seed(cfg["seed"])
    trace["environment"]["numpy"] = np.__version__
except ImportError:
    np = None
TorchDispatchMode = None
if cfg.get("instrument_torch", True):
    try:
        import torch
        torch.manual_seed(cfg["seed"])
        torch.set_num_threads(1)
        trace["environment"]["torch"] = torch.__version__
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError:
        if cfg["require_torch"]:
            raise

_capturing_evidence = False

def describe(v, depth=0):
    global _capturing_evidence
    previous = _capturing_evidence
    _capturing_evidence = True
    try:
        return _describe(v, depth)
    finally:
        _capturing_evidence = previous

def _describe(v, depth=0):
    if depth > 3:
        return {"type": type(v).__name__, "truncated_depth": True}
    if torch is not None and isinstance(v, torch.Tensor):
        info = {"kind": "tensor", "shape": list(v.shape), "dtype": str(v.dtype),
                "device": str(v.device), "layout": str(v.layout)}
        try:
            with torch._C._DisableTorchDispatch():
                cpu = v.detach().cpu().contiguous()
                info["numel"] = cpu.numel()
                if cpu.numel() <= 1000000:
                    if cpu.dtype == torch.bfloat16:
                        raw = cpu.view(torch.int16).numpy().tobytes()
                    else:
                        raw = cpu.numpy().tobytes()
                    info["sha256"] = hashlib.sha256(raw).hexdigest()
                vals = cpu.reshape(-1)[:16].tolist()
                info["preview"] = [str(x) if isinstance(x, (float, complex)) and (isinstance(x, complex) or not math.isfinite(x)) else x for x in vals]
                if cpu.numel() <= 256:
                    info["values"] = describe(cpu.tolist(), depth+1)
        except Exception as exc:
            info["value_capture_error"] = type(exc).__name__
        return info
    if np is not None and isinstance(v, np.ndarray):
        return {"kind": "numpy", "shape": list(v.shape), "dtype": str(v.dtype),
                "sha256": hashlib.sha256(v.tobytes()).hexdigest()}
    if isinstance(v, dict):
        return {str(k): describe(x, depth+1) for k, x in list(v.items())[:32]}
    if isinstance(v, (tuple, list)):
        return [describe(x, depth+1) for x in v[:16]]
    if v is None or isinstance(v, (str, bool, int)):
        return v if not isinstance(v, str) else v[:500]
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    return {"type": type(v).__name__, "repr": repr(v)[:200]}

def wrap(fn, kind):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if _capturing_evidence:
            # Tensor metadata extraction may call reshape/view/contiguous. If
            # that method is also the tested API, do not recursively trace the
            # tracer itself or count instrumentation as target computation.
            return fn(*args, **kwargs)
        row = {"kind": kind, "args": describe(args), "kwargs": describe(kwargs)}
        trace["expected_api_call_count"] += 1
        try:
            value = fn(*args, **kwargs)
            row["output"] = describe(value)
            return value
        except BaseException as exc:
            row["exception"] = type(exc).__name__
            raise
        finally:
            if len(trace["expected_api_calls"]) < 32:
                trace["expected_api_calls"].append(row)
    return wrapped

if torch is not None and cfg.get("expected_api"):
    try:
        parts = cfg["expected_api"].split(".")
        if parts[0] != "torch":
            raise ValueError("Expected target API must use canonical torch prefix")
        parent = torch
        for part in parts[1:-1]:
            parent = getattr(parent, part)
        original = getattr(parent, parts[-1])
        if isinstance(original, type):
            if hasattr(original, "forward"):
                original.forward = wrap(original.forward, "module_forward")
            if hasattr(original, "__init__"):
                original.__init__ = wrap(original.__init__, "module_init")
        elif callable(original):
            setattr(parent, parts[-1], wrap(original, "function"))
    except Exception as exc:
        trace["instrumentation_errors"].append("expected_api: " + type(exc).__name__ + ": " + str(exc))

if TorchDispatchMode is not None:
    class EvidenceMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            trace["torch_operation_count"] += 1
            row = {"api": str(func)}
            capture = len(trace["operations"]) < 128
            if capture:
                row.update(args=describe(args), kwargs=describe(kwargs or {}))
            try:
                value = func(*args, **(kwargs or {}))
                if capture:
                    row["output"] = describe(value)
                return value
            except BaseException as exc:
                if capture:
                    row["exception"] = type(exc).__name__
                raise
            finally:
                if capture:
                    trace["operations"].append(row)
    mode = EvidenceMode()
else:
    mode = contextlib.nullcontext()

try:
    with mode:
        runpy.run_path(cfg["target"], run_name="__main__")
finally:
    Path(cfg["trace"]).write_text(json.dumps(trace, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
'''
