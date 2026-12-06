"""Fetch, inspect and launch upstream tools without silently replacing their methods."""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from configparser import ConfigParser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCK = Path(__file__).with_name("sources.lock.json")
DEFAULT_CONFIG = Path(__file__).parent / "configs/server.template.json"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def registry() -> dict[str, Any]:
    return read_json(LOCK)["tools"]


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE).strip()


def fetch(name: str, config: dict[str, Any]) -> dict[str, str]:
    spec = registry()[name]
    root = resolve(config["tools"][name]["root"])
    if root.exists():
        if not (root / ".git").exists() or git(root, "rev-parse", "HEAD") != spec["commit"]:
            raise ValueError(f"Refusing to replace existing checkout: {root}")
        return {"tool": name, "commit": spec["commit"], "status": "already_present"}
    root.parent.mkdir(parents=True, exist_ok=True)
    # Source-only sparse checkout prevents Gandalf's historical weights entering a new run.
    subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", spec["url"], str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "sparse-checkout", "set", *spec["source_dirs"]], check=True)
    subprocess.run(["git", "-C", str(root), "checkout", "--detach", spec["commit"]], check=True)
    return {"tool": name, "commit": git(root, "rev-parse", "HEAD"), "status": "fetched"}


def module_bindings(path: Path) -> set[str]:
    """Find module-level bindings; a local variable cannot fix a missing global."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


def inspect_tool(name: str, config: dict[str, Any]) -> dict[str, Any]:
    spec = registry()[name]
    root = resolve(config["tools"][name]["root"])
    issues: list[dict[str, Any]] = []
    observed = None
    dirty = None
    if not (root / ".git").exists():
        issues.append({"kind": "checkout_missing", "path": str(root)})
    else:
        observed = git(root, "rev-parse", "HEAD")
        dirty = git(root, "status", "--porcelain", "--untracked-files=normal")
        if observed != spec["commit"]:
            issues.append({"kind": "revision_mismatch", "expected": spec["commit"], "observed": observed})
        if dirty:
            issues.append({"kind": "unrecorded_upstream_changes", "details": dirty})
    from .recovery import inspect_recovery
    recovery = inspect_recovery(name, config)
    issues.extend(recovery["issues"])
    recovered_paths = {r["path"] for r in recovery["files"]}
    from .implementation import identity
    implementation = identity(name, config)
    cache = None
    if name == "mirrorfuzz" and implementation["profile"] == "paper_reimplementation_v1":
        from .mirror_cache import validate_cache
        value = config["tools"][name].get("native_cache_dir")
        scope = config["evaluation"].get("scope_manifest")
        try:
            if not value: raise ValueError("tools.mirrorfuzz.native_cache_dir is unset")
            cache = validate_cache(resolve(value), scope_path=resolve(scope) if scope else None)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            issues.append({"kind": "invalid_local_cache", "details": str(exc)})
    for relative in spec["required_paths"]:
        if cache and relative.startswith("MirrorFuzz/src/APIsMatcher/results/"):
            continue
        p = root / relative
        if relative not in recovered_paths and (not p.exists() or (p.is_dir() and not any(p.iterdir()))):
            issues.append({"kind": "missing_artifact", "path": relative})
    generator = root / "codes/program_generator.py"
    if name == "dllens" and generator.exists():
        bindings = module_bindings(generator)
        for symbol in spec["required_symbols"]:
            if symbol not in bindings:
                issues.append({"kind": "unbound_generator_symbol", "symbol": symbol, "path": "codes/program_generator.py"})
    for relative, classes in spec.get("required_methods", {}).items():
        path = root / relative
        if path.exists():
            tree = ast.parse(path.read_text())
            for cls, methods in classes.items():
                definitions = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
                names = {n.name for c in definitions for n in c.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
                for method in methods:
                    if method not in names:
                        issues.append({"kind": "missing_core_method", "path": relative, "symbol": cls + "." + method})
    return {"tool": name, "root": str(root), "expected_commit": spec["commit"], "observed_commit": observed,
            "unit": spec["unit"], "status": "blocked" if issues else "artifact_present_not_runtime_verified",
            "issues": issues, "recovered_source_files": len(recovered_paths), "implementation": implementation,
            "local_cache_validated": cache is not None, "note": spec["note"]}


def doctor(config: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": 1, "observed_at": datetime.now(timezone.utc).isoformat(),
            "host": {"platform": platform.platform(), "machine": platform.machine(), "python": sys.executable},
            "tools": {name: inspect_tool(name, config) for name in registry()},
            "interpretation": "Artifact presence is necessary, not sufficient; probe imports and validate server configuration separately."}


def execute(argv: list[str], cwd: Path, timeout: float, log: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Bound the entire POSIX process group, including children of generated tests."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = "failed"
    returncode = None
    with log.open("w", encoding="utf-8") as output:
        try:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as exc:
            output.write(str(exc) + "\n")
            return {"status": "launch_failed", "returncode": None, "elapsed_seconds": time.monotonic() - started}
        try:
            returncode = proc.wait(timeout=timeout)
            status = "exited_zero" if returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timed_out"
        finally:
            # Also reap detached-in-group workers when the top-level process exits early.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    return {"status": status, "returncode": returncode, "elapsed_seconds": time.monotonic() - started}


def probe(name: str, config: dict[str, Any], output: Path, timeout: int = 45) -> dict[str, Any]:
    spec = registry()[name]
    root = resolve(config["tools"][name]["root"])
    cwd = root / spec["cwd"]
    # Import only; no __main__, model downloads, LLM calls or fuzzing loops are requested.
    code = f"import importlib; importlib.import_module({spec['probe_module']!r})"
    argv = [config["tools"][name]["python"], "-c", code]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TF_CPP_MIN_LOG_LEVEL="2")
    log = output / f"{name}.log"
    result = execute(argv, cwd, timeout, log, env)
    record = {"tool": name, "kind": "import_probe_not_fuzzing", "argv": argv, "cwd": str(cwd),
              "artifact": inspect_tool(name, config), "execution": result, "log": str(log),
              "log_sha256": sha256(log), "tail": log.read_text(encoding="utf-8", errors="replace")[-3000:]}
    write_json(output / f"{name}.json", record)
    return record


def configuration_issues(name: str, config: dict[str, Any]) -> list[str]:
    issues = []
    from .implementation import identity
    impl = identity(name, config)
    if impl["component_only"]:
        issues.append("Paper components are not an integrated native baseline; generator/backend adapter remains missing")
    for key in ("pytorch", "tensorflow"):
        if not config["frameworks"].get(key):
            issues.append(f"frameworks.{key} is unset")
    for key in ("scope_manifest", "seed_corpus_manifest", "hardware_manifest"):
        value = config["evaluation"].get(key)
        if not value or not resolve(value).is_file():
            issues.append(f"evaluation.{key} must point to an existing manifest")
    if config["device"] not in ("cpu", "cuda"):
        issues.append("device must be cpu or cuda")
    budget = config["budget"]
    for key in ("wall_seconds_per_tool_per_seed", "case_timeout_seconds", "workers"):
        if not isinstance(budget.get(key), int) or isinstance(budget[key], bool) or budget[key] <= 0:
            issues.append(f"budget.{key} must be a positive integer")
    # The native implementations do not share a worker scheduler.
    if budget["workers"] != 1:
        issues.append("only a single native process is supported by this launcher")
    if name == "dllens":
        if config["device"] != "cpu":
            issues.append("DLLens upstream forces CUDA_VISIBLE_DEVICES empty; current adapter supports CPU only")
        for key in ("counterpart_dir", "constraints_dir"):
            value = config["tools"][name].get(key)
            if not value or not resolve(value).is_dir() or not any(resolve(value).iterdir()):
                issues.append(f"tools.dllens.{key} must be a nonempty directory")
    if name == "mirrorfuzz":
        from .llm import validate
        issues.extend(validate(config))
        if not config["llm"].get("model"):
            issues.append("llm.model is unset")
        if not config["evaluation"].get("historical_bug_cutoff"):
            issues.append("evaluation.historical_bug_cutoff is unset")
        for fw, value in config["tools"][name]["framework_pythons"].items():
            if not value or not resolve(value).is_file():
                issues.append(f"tools.mirrorfuzz.framework_pythons.{fw} is missing")
    return issues


def command(name: str, config: dict[str, Any], work: Path, output: Path) -> list[str]:
    spec, cfg = registry()[name], config["tools"][name]
    argv = [cfg["python"], *spec["entrypoint"]]
    if name == "dllens":
        for key in ("counterpart_dir", "constraints_dir"):
            value = cfg.get(key)
            argv += [f"--{key}", str(resolve(value)) if value else f"<SET_{key.upper()}>"]
        argv += ["--program_dir", str(output / "native"), "--time_limit", str(config["budget"]["wall_seconds_per_tool_per_seed"]),
                 "--num_program", str(cfg["num_program"]), "--api_source", cfg["api_source"], "--library_name", cfg["library_name"]]
    return argv


def stage(name: str, config: dict[str, Any], destination: Path, output: Path) -> None:
    """Copy source, never historical experiment outputs; log all portability edits."""
    spec = registry()[name]
    root = resolve(config["tools"][name]["root"])
    destination.mkdir(parents=True, exist_ok=False)
    if name == "gandalf":
        selected = ["src", "torchsummary", "trials/dqn", "preliminary_trials"]
    else:
        selected = ["codes", "utils"] if name == "dllens" else ["MirrorFuzz/src"]
    for relative in selected:
        src, dst = root / relative, destination / relative
        if src.exists():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "Results", "Tests"))
    # DLLens resolves signature/source metadata from data/; published result trees remain excluded.
    if name == "dllens":
        shutil.copytree(root / "data", destination / "data", ignore=shutil.ignore_patterns("working_dir", "api_keys", "*.key"))
    from .recovery import apply_recovery
    apply_recovery(name, config, destination, output)
    diffs = []

    def replace(relative: str, old: str, new: str) -> None:
        p = destination / relative
        before = p.read_text(encoding="utf-8")
        if old not in before:
            raise ValueError(f"Upstream patch anchor missing: {relative}")
        after = before.replace(old, new)
        p.write_text(after, encoding="utf-8")
        diffs.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile=relative, tofile=relative))

    if name == "gandalf":
        replace("trials/dqn/dqn.py", 'os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"', '# CUDA visibility is inherited from the CRAFT launcher.')
        replace("trials/dqn/dqn.py", "DURATION_BY_SECONDS = 4 * 60 * 60", f'DURATION_BY_SECONDS = {config["budget"]["wall_seconds_per_tool_per_seed"]}')
    if name == "mirrorfuzz":
        cfg = config["tools"][name]
        cp = ConfigParser()
        cp.read(destination / "MirrorFuzz/src/config.ini")
        values = {"save_folder": str(output / "native"), "timeout": config["budget"]["case_timeout_seconds"],
                  "test_deep_learning_framework": "tensorflow,pytorch", "llm_model": config["llm"]["model"]}
        for key in ("generation_number", "similarity_algorithm", "super_parameter_sim_K", "super_parameter_crash_K", "llm_model_ip", "llm_model_port"):
            values[key] = cfg[key]
        for key, value in values.items():
            cp.set("run", key, str(value))
        with (destination / "MirrorFuzz/src/config.ini").open("w") as f:
            cp.write(f)
        # Quoting is done for the upstream shell command, not by JSON encoding.
        interpreters = {fw: shlex.quote(str(resolve(path))) for fw, path in cfg["framework_pythons"].items()}
        replace("MirrorFuzz/src/synthesis.py", "import ast\n", "import ast\nimport shlex\nCRAFT_FRAMEWORK_PYTHONS = " + repr(interpreters) + "\n")
        replace("MirrorFuzz/src/synthesis.py", "/root/miniconda3/envs/{test_dlf}/bin/python3", "{CRAFT_FRAMEWORK_PYTHONS[test_dlf]}")
        replace("MirrorFuzz/src/synthesis.py", "cd {save_folder}/runtime/", "cd {shlex.quote(save_folder + '/runtime/')}")
        # The upstream write path differs from the read path by one directory.
        replace("MirrorFuzz/src/synthesis.py", "f'../IdentifyAPIs/result/", "f'./IdentifyAPIs/result/")
        for fw in ("pytorch", "tensorflow"):
            catalog = destination / f"MirrorFuzz/src/CrawlerAPIs/{fw}/{fw}_api_list_html.csv"
            if not catalog.exists():
                import csv
                metadata = read_json(catalog.with_name(f"{fw}_api_list_jsons.json"))
                with catalog.open("w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([row["api_name"]] for row in metadata)
        if cfg.get("implementation_profile", "upstream") == "paper_reimplementation_v1":
            from .mirror_cache import validate_cache
            cache_dir = resolve(cfg["native_cache_dir"])
            scope = config["evaluation"].get("scope_manifest")
            cache_manifest = validate_cache(cache_dir, scope_path=resolve(scope) if scope else None)
            cache_target = destination / "MirrorFuzz/src/APIsMatcher/results"
            if cache_target.exists():
                raise ValueError("Refuse to overlay an existing native cache")
            shutil.copytree(cache_dir / "results", cache_target)
            for relative, expected in cache_manifest["files_sha256"].items():
                if relative.startswith("results/") and sha256(cache_target / relative[len("results/"):]) != expected:
                    raise ValueError("Cache changed while staging")
            write_json(output / "cache_manifest.json", cache_manifest)
            write_json(output / "cache_catalog.json", read_json(cache_dir / "catalog.json"))
            import csv
            api_catalog = read_json(cache_dir / "results/target_filtered.json")
            for fw, rows in api_catalog.items():
                with (destination / f"MirrorFuzz/src/CrawlerAPIs/{fw}/{fw}_api_list_html.csv").open("w", newline="") as stream:
                    csv.writer(stream).writerows([row["name"]] for row in rows)
    if config.get("llm", {}).get("mode") == "controlled":
        from .llm_adapters import patch_llm
        diffs.append(patch_llm(name, destination))
    (output / "portability.patch").write_text("".join(diffs), encoding="utf-8")
    manifest = {str(p.relative_to(destination)): sha256(p) for p in sorted(destination.rglob("*")) if p.is_file()}
    write_json(output / "staged_files.json", manifest)


def launch(name: str, config: dict[str, Any], seed: int, output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    audit = inspect_tool(name, config)
    issues = configuration_issues(name, config)
    from .implementation import identity
    record: dict[str, Any] = {"schema_version": 1, "tool": name, "seed": seed,
        "unit": registry()[name]["unit"], "status": "blocked", "comparable": False,
        "config": config, "artifact": audit, "configuration_issues": issues, "implementation": identity(name, config),
        "metrics": {k: None for k in ("generated_tests", "valid_tests", "candidate_alerts", "confirmed_bugs", "branch_coverage")},
        "limitations": ["Native oracles, API scope and per-case test budgets still require verified instrumentation.",
                        "Token/cost thresholds use provider usage and can be crossed by one in-flight response; request count is checked before send.",
                        "A zero process exit code does not establish valid tests or confirmed bugs.",
                        "DLLens precomputed counterpart testing excludes synthesis; charge preprocessing separately for end-to-end comparisons."]}
    write_json(output / "run.json", record)
    if audit["issues"] or issues:
        return record
    work = output / "work"
    try:
        stage(name, config, work, output)
        write_json(output / "experiment_config.json", config)
        argv = command(name, config, work, output)
        cwd = work / registry()[name]["cwd"]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=str(seed),
                   CRAFT_BASELINE_SEED=str(seed), TF_CPP_MIN_LOG_LEVEL="2")
        if config.get("llm", {}).get("mode") == "controlled" and name in ("dllens", "mirrorfuzz"):
            env["CRAFT_BASELINE_CONFIG"] = str(output / "experiment_config.json")
            env["CRAFT_BASELINE_LLM_LOG"] = str(output / "llm_events.jsonl")
        if config["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        record.update(status="running", argv=argv, cwd=str(cwd))
        write_json(output / "run.json", record)
        bootstrap = Path(__file__).with_name("bootstrap.py")
        actual_argv = [argv[0], str(bootstrap), str(output / "run.json"), *argv[1:]]
        record["launcher_argv"] = actual_argv
        record["bootstrap_sha256"] = sha256(bootstrap)
        write_json(output / "run.json", record)
        execution = execute(actual_argv, cwd, config["budget"]["wall_seconds_per_tool_per_seed"], output / "stdout.log", env)
        record.update(status="executed_unvalidated" if execution["status"] == "exited_zero" else execution["status"], execution=execution)
        if (output / "llm_events.jsonl").exists():
            from .llm import summary
            record["llm_usage"] = summary(output / "llm_events.jsonl")
            if record["llm_usage"]["stop_reason"]:
                record["status"] = "llm_stopped"
        record["limitations"].append("Generator RNGs are seeded; generated programs, external LLMs and native child-process RNG propagation still require verification.")
    except (OSError, ValueError, KeyError) as exc:
        record.update(status="preparation_failed", error=str(exc))
    write_json(output / "run.json", record)
    return record
