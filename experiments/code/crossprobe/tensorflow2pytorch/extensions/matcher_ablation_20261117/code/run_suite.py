"""Isolated exploratory four-group pilot; no full-data or implicit live phase.

All generation uses the frozen qwen-plus configuration. Automatic matcher errors
and low BERT semantic quality remain observable method failures, whereas broken
workers, transport errors and interrupted campaigns are not counted as S=0.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch

SUITE_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = SUITE_ROOT.parents[1]
for path in (EXP_ROOT / "code", SUITE_ROOT / "code"):
    sys.path.insert(0, str(path))

from common import read_json, sanitized, sha256, utc_now, write_json
from execution import _drain, _terminate_tree, child_environment, execute_target
from intent import (build_audit_record, build_source_intent_contract, export_audit_csv,
                    finalize_audits, read_review_csv, summarize_metrics)


GROUPS = ("craft_completed_map", "crossprobe_qwen_plus_v4", "crossprobe_qwen_auto", "crossprobe_bert_v3_diagnostic")
TASK_CODES = {"craft_completed_map": "cf", "crossprobe_qwen_plus_v4": "v4",
              "crossprobe_qwen_auto": "au", "crossprobe_bert_v3_diagnostic": "bt"}
INFRASTRUCTURE_STATUSES = {
    "method_worker_timeout", "method_worker_error", "request_failed", "budget_exhausted",
    "blocked_missing_documentation", "blocked_export_failure", "interrupted",
    "source_reexecution_failed", "source_not_eligible",
}
TERMINAL_STATUSES = {"completed", "executable_candidate_inconsistency", "invalid_model_output", "skipped",
    "operator_pair_changed", "migration_failed", "unmapped", "generated", "target_syntax_error", "screened_out"}
SOURCE_FIELDS = {
    "case_id", "tf_api", "seed", "seed_index", "original_case", "source_file", "category", "tags",
    "source_code_path", "inputs_path", "frozen_case_path", "source_inputs_path", "source_preflight",
    "source_sha256", "inputs_sha256", "frozen_case_sha256", "source_inputs_sha256",
}
FIXTURES = (("source_code_path", "source_sha256"), ("inputs_path", "inputs_sha256"),
            ("frozen_case_path", "frozen_case_sha256"), ("source_inputs_path", "source_inputs_sha256"))
PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
             "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE")


class SuiteBlocked(RuntimeError):
    """Incomplete infrastructure/preparation state; never a method negative."""


def resolve_path(value):
    value = str(value)
    if value.startswith("exp:"):
        return (EXP_ROOT / value[4:]).resolve()
    if value.startswith("suite:"):
        return (SUITE_ROOT / value[6:]).resolve()
    path = Path(value)
    return path.resolve() if path.is_absolute() else (SUITE_ROOT / path).resolve()


def load_config(path=None):
    path = Path(path or SUITE_ROOT / "configs/suite.json").resolve()
    config = read_json(path)
    if set(config["group_configs"]) != set(GROUPS):
        raise ValueError("Suite must declare exactly the four preregistered groups")
    active_groups(config)
    config["_config_path"] = str(path)
    base = read_json(resolve_path(config.get("base_protocol", "exp:configs/protocol.json")))
    migration = dict(base, **config.get("migration", {}))
    if not migration["model"].startswith("qwen-plus"):
        raise ValueError("All four groups must generate with the same qwen-plus model")
    if migration.get("repair_bound") != 3 or migration.get("fuzzing_bound") != 3:
        raise ValueError("CRAFT must retain the full frozen repair/fuzz bounds")
    if migration.get("crossprobe_generations_per_case") != 1:
        raise ValueError("CrossProbe has exactly one migration generation per case")
    config["_migration"] = migration
    return config


def active_groups(config):
    active = tuple(config.get("active_groups", GROUPS))
    if not active or len(active) != len(set(active)) or not set(active).issubset(GROUPS):
        raise ValueError("Invalid or duplicate active suite groups")
    excluded = config.get("excluded_groups", {})
    if set(excluded) != set(GROUPS) - set(active):
        raise ValueError("Every excluded group requires an explicit availability disposition")
    if excluded:
        if set(excluded) != {"crossprobe_qwen_auto"}:
            raise ValueError("Only the unavailable automatic Qwen arm may be excluded in this pilot")
        disposition = excluded["crossprobe_qwen_auto"]
        if disposition.get("category") != "availability" or not disposition.get("reason", "").strip():
            raise ValueError("Automatic Qwen exclusion needs an availability reason, not an S=0 result")
    return active


def source_only_case(case):
    """Do not expose CRAFT's target pair, target arguments or output to CP."""
    return {name: copy.deepcopy(case[name]) for name in SOURCE_FIELDS if name in case}


def fixture_matches(case):
    return all(case.get(field) and Path(case[field]).is_file() and sha256(case[field]) == case.get(digest)
               for field, digest in FIXTURES)


def load_cases(config):
    cases = read_json(resolve_path(config.get("source_cases", "exp:data/pilot_materialized.json")))
    if len(cases) != 12 or len({case["case_id"] for case in cases}) != 12:
        raise SuiteBlocked("Only the exact frozen 12-case pilot is authorized in this suite")
    if any(case.get("source_preflight", {}).get("status") != "eligible" or not fixture_matches(case) for case in cases):
        raise SuiteBlocked("Frozen pilot source preflight or four-fixture hashes do not match")
    frozen = read_json(EXP_ROOT / "data/pilot_ids.json")
    # Historical pilot_ids may be a list or an object containing the IDs.
    if isinstance(frozen, dict):
        frozen = frozen.get("case_ids", frozen.get("pilot_ids", frozen.get("selected_case_ids", [])))
    if list(frozen) != [case["case_id"] for case in cases]:
        raise SuiteBlocked("Source cohort/order differs from the previously frozen pilot")
    return cases


def _expected_source_apis(config):
    source = resolve_path(config.get("source_api_inventory", "exp:data/all_cases.jsonl"))
    with source.open(encoding="utf-8-sig") as handle:
        return sorted({json.loads(line)["tf_api"] for line in handle if line.strip()})


def code_lock(config):
    paths = [Path(config["_config_path"]), resolve_path(config.get("base_protocol", "exp:configs/protocol.json"))]
    paths += sorted((EXP_ROOT / "code").glob("*.py"))
    paths += sorted((SUITE_ROOT / "code").glob("*.py")) + sorted((SUITE_ROOT / "tests").glob("*.py"))
    return {str(path.resolve()): sha256(path) for path in paths}


def _lock_file(path, locks):
    path = Path(path).resolve()
    if not path.is_file():
        raise SuiteBlocked("Required preparation artifact is missing: " + str(path))
    locks[str(path)] = sha256(path)
    return path


def _manifest_files(path, manifest, locks):
    for relative, expected in manifest.get("artifact_files", {}).items():
        child = (path.parent / relative).resolve()
        if not child.is_relative_to(path.parent.resolve()) or not child.is_file() or sha256(child) != expected:
            raise SuiteBlocked("Preparation manifest file/hash mismatch: " + str(child))
        _lock_file(child, locks)
    for field in ("source_artifacts", "source_checkpoint_files"):
        for name, expected in manifest.get(field, {}).items():
            source = Path(name).resolve()
            if not source.is_file() or sha256(source) != expected:
                raise SuiteBlocked("Upstream frozen matcher artifact/hash mismatch: " + str(source))
            _lock_file(source, locks)


def validate_group_artifacts(config, cases):
    """Structural/hash validation independent of any desired performance rank."""
    locks, report = {}, {}
    expected_apis = _expected_source_apis(config)
    for group in active_groups(config):
        settings = config["group_configs"][group]
        mapping = _lock_file(resolve_path(settings["mapping"]), locks)
        docs = _lock_file(resolve_path(settings["documentation"]), locks)
        manifest_path = _lock_file(resolve_path(settings["manifest"]), locks)
        manifest = read_json(manifest_path)
        _manifest_files(manifest_path, manifest, locks)
        if group == "craft_completed_map" and mapping.suffix == ".json":
            frozen_mapping = read_json(mapping)
            rows = [{"tf_api": source, "pytorch_api": target} for source, target in frozen_mapping["mappings"].items()]
        else:
            with mapping.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not {"tf_api", "pytorch_api"}.issubset(reader.fieldnames or []):
                    raise SuiteBlocked("Mapping lacks source/target columns for " + group)
                rows = list(reader)
        if len({row["tf_api"] for row in rows}) != len(rows):
            raise SuiteBlocked("Duplicate source mapping in " + group)
        meta_path = mapping.with_suffix(".meta.json")
        if meta_path.exists():
            _lock_file(meta_path, locks)
            meta = read_json(meta_path)
            if meta.get("csv_sha256") and meta["csv_sha256"] != sha256(mapping):
                raise SuiteBlocked("Mapping metadata hash mismatch for " + group)
        if group == "crossprobe_qwen_plus_v4":
            if settings["adapter_kind"] != "v4" or not manifest.get("structural_completion"):
                raise SuiteBlocked("Previously frozen V4 matching manifest is incomplete")
            if manifest.get("csv_sha256") != sha256(mapping) or manifest.get("documentation_sha256") != sha256(docs):
                raise SuiteBlocked("Previously frozen V4 mapping/docs lineage changed")
            # This group references the existing files in place; no rebuild.
            if mapping != (EXP_ROOT / "inputs/crossprobe_alignment_v4/mapping.csv").resolve():
                raise SuiteBlocked("Existing V4 group must use its original frozen mapping")
        elif group in {"crossprobe_qwen_auto", "crossprobe_bert_v3_diagnostic"}:
            required_kind = "v4" if group == "crossprobe_qwen_auto" else "plain"
            if settings["adapter_kind"] != required_kind:
                raise SuiteBlocked("Incorrect generation adapter for matcher variant: " + group)
            variants = importlib.import_module("matcher_variants")
            verified = variants.verify_variant(manifest_path.parent, expected_apis=sorted({case["tf_api"] for case in cases}))
            if verified.get("variant") != group:
                raise SuiteBlocked("Matcher variant identity differs from its suite group")
            if not verified.get("structural_ready") or verified.get("csv_sha256") != sha256(mapping):
                raise SuiteBlocked("Matcher variant is not structurally frozen: " + group)
            if verified.get("documentation_sha256") != sha256(docs):
                raise SuiteBlocked("Matcher documentation hash mismatch: " + group)
            if settings.get("matching_model") and settings["matching_model"] != verified.get("model_requested"):
                raise SuiteBlocked("Declared matching model differs from the actual variant manifest")
            if group == "crossprobe_bert_v3_diagnostic" and not verified.get("diagnostic_only"):
                raise SuiteBlocked("BERT V3 must remain explicitly diagnostic")
            # semantic_quality_passed deliberately is not a readiness condition.
        else:
            if settings["adapter_kind"] != "craft_completed":
                raise SuiteBlocked("Completed CRAFT adapter kind is required")
            completion = importlib.import_module("craft_mapping_completion")
            if manifest.get("documentation_sha256") and manifest["documentation_sha256"] != sha256(docs):
                raise SuiteBlocked("CRAFT omission audit documentation hash differs")
            baseline = SUITE_ROOT / "archive/tf_pt_mapping_validated_original.csv"
            if manifest.get("baseline_csv_sha256"):
                _lock_file(baseline, locks)
                if sha256(baseline) != manifest["baseline_csv_sha256"]:
                    raise SuiteBlocked("Archived original CRAFT mapping differs from completion audit")
            enriched = completion.enriched_cases(cases, include_conditional=True)
            pairs = {row["tf_api"]: row["pytorch_api"] for row in rows}
            if len(enriched) != len(cases) or any(c["case_id"] != original["case_id"] or not fixture_matches(c)
                                                  for c, original in zip(enriched, cases)):
                raise SuiteBlocked("CRAFT enrichment changed the frozen source cohort")
            if any(c.get("pytorch_api") != pairs.get(c["tf_api"]) for c in enriched):
                raise SuiteBlocked("CRAFT enriched targets do not match the frozen completed mapping")
        if settings["adapter_kind"] == "v4":
            records = _lock_file(mapping.parent / "mapping_records.json", locks)
            decisions = read_json(records).get("records", [])
            expected = expected_apis if group == "crossprobe_qwen_plus_v4" else sorted({case["tf_api"] for case in cases})
            if {row["source_api"] for row in decisions} != set(expected):
                raise SuiteBlocked("V4-style matcher dispositions do not cover the source API universe")
        report[group] = {"mapping_sha256": sha256(mapping), "documentation_sha256": sha256(docs),
                         "manifest_sha256": sha256(manifest_path), "mapped_source_count": len(rows),
                         "semantic_quality_passed": manifest.get("semantic_quality_passed"),
                         "semantic_quality_blocks_execution": False,
                         "matching_model_requested": manifest.get("model_requested"),
                         "matching_variant": manifest.get("variant", manifest.get("mode")),
                         "display_name": settings.get("display_name", group),
                         "diagnostic": bool(settings.get("diagnostic", False))}
    return locks, report


def verify(config_path=None, *, run_tests=True, worker_checks=True):
    config = load_config(config_path)
    starting_code_lock = code_lock(config)
    output = SUITE_ROOT / "results/preparation"
    output.mkdir(parents=True, exist_ok=True)
    checks, errors, locks, groups = {"offline_tests_requested": run_tests, "worker_path_checks_requested": worker_checks}, [], {}, {}
    test_returncode = None
    if run_tests:
        command = [sys.executable, "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", str(SUITE_ROOT / "tests"), "-v"]
        env = child_environment(20261116, {"PYTHONDONTWRITEBYTECODE": "1"})
        test = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=SUITE_ROOT)
        test_returncode = test.returncode
        (output / "offline_tests.log").write_text(sanitized(test.stdout + "\n" + test.stderr), encoding="utf-8")
        checks["suite_offline_tests_pass"] = test_returncode == 0
    try:
        cases = load_cases(config)
        checks["exact_frozen_12_sources"] = True
        locks, groups = validate_group_artifacts(config, cases)
        checks["all_active_matchers_structurally_frozen"] = True
        for case in cases:
            for field, _ in FIXTURES:
                _lock_file(case[field], locks)
        _lock_file(resolve_path(config.get("source_cases", "exp:data/pilot_materialized.json")), locks)
        _lock_file(EXP_ROOT / "data/pilot_ids.json", locks)
        _lock_file(resolve_path(config.get("source_api_inventory", "exp:data/all_cases.jsonl")), locks)
        checks["main_runtime_matches_protocol"] = Path(sys.executable).resolve() == Path(config["_migration"]["method_python"]).resolve()
        if worker_checks:
            validation = validate_worker_paths(config["_config_path"])
            checks["all_active_actual_worker_paths_offline"] = validation["passed"]
            _lock_file(validation["report_path"], locks)
    except Exception as exc:
        checks["preparation_checks_complete"] = False
        errors.append({"type": type(exc).__name__, "message": sanitized(str(exc))})
    ending_code_lock = code_lock(config)
    checks["code_and_config_unchanged_during_verification"] = starting_code_lock == ending_code_lock
    checks["preparation_artifacts_unchanged_during_verification"] = bool(locks) and all(
        Path(path).is_file() and sha256(path) == expected for path, expected in locks.items())
    stamp = {"created_utc": utc_now(), "passed": all(checks.values()), "checks": checks, "errors": errors,
             "code_lock": ending_code_lock, "artifact_lock": locks, "groups": groups,
             "test_returncode": test_returncode, "real_http_requests": 0,
             "active_groups": list(active_groups(config)), "excluded_groups": config.get("excluded_groups", {}),
             "stage": "exploratory_after_observing_prior_v4_pilot", "full_phase_authorized": False}
    write_json(output / "verification.json", stamp)
    return stamp


def require_verification(config):
    stamp = read_json(SUITE_ROOT / "results/preparation/verification.json")
    if not stamp.get("passed") or stamp.get("code_lock") != code_lock(config):
        raise SuiteBlocked("Suite verification has not passed for the current code/config")
    if not stamp.get("artifact_lock") or any(not Path(path).is_file() or sha256(path) != digest
                                             for path, digest in stamp["artifact_lock"].items()):
        raise SuiteBlocked("A frozen suite preparation artifact changed after verification")
    return stamp


def _adapter(group, settings):
    if settings["adapter_kind"] == "v4":
        from alignment_llm import CrossProbeLLMAlignmentAdapter
        cls = CrossProbeLLMAlignmentAdapter
    elif settings["adapter_kind"] == "plain":
        from crossprobe import CrossProbeAdapter
        cls = CrossProbeAdapter
    else:
        raise ValueError("Invalid CrossProbe adapter kind for " + group)
    return cls.from_csv(resolve_path(settings["mapping"]), documentation=resolve_path(settings["documentation"]))


def run_worker(case_path, group, output, config_path=None, *, client_factory=None, craft_factory=None, adapter_factory=None):
    from qwen_client import BudgetExceeded, QwenClient, QwenRequestError
    config = load_config(config_path)
    if group not in active_groups(config):
        raise SuiteBlocked("Excluded unavailable group cannot be run or counted")
    generation = config["_migration"]
    case = read_json(case_path)
    if not fixture_matches(case):
        raise SuiteBlocked("Worker source fixture hashes changed")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    client = (client_factory or QwenClient)(generation, output / "requests",
        max_http_attempts=int(os.environ.get("EXPERIMENT_REMAINING_HTTP", "0")),
        max_accounted_tokens=int(os.environ.get("EXPERIMENT_REMAINING_TOKENS", "0")))
    settings = config["group_configs"][group]
    try:
        if group == "craft_completed_map":
            completion = importlib.import_module("craft_mapping_completion")
            enriched = completion.enriched_cases([case], include_conditional=True)[0]
            if not fixture_matches(enriched):
                raise SuiteBlocked("CRAFT enriched case changed source fixture")
            docs = read_json(resolve_path(settings["documentation"]))["apis"]
            lookup = {name: value.get("doc", "") if isinstance(value, dict) else value for name, value in docs.items()}
            factory = craft_factory or completion.create_adapter
            adapter = factory(client, model=generation["model"], output_root=output / "method_artifacts", documents=lookup,
                temperature=generation["temperature"], max_tokens=generation["max_output_tokens"],
                repair_rounds=generation["repair_bound"], fuzz_rounds=generation["fuzzing_bound"])
            result = adapter.run(enriched)
            result["method_target_api"] = enriched.get("pytorch_api")
        else:
            adapter = (adapter_factory or _adapter)(group, settings)
            source_case = source_only_case(case)
            source = Path(source_case["source_code_path"]).read_text(encoding="utf-8")
            result = adapter.generate(source, client, model=generation["model"], temperature=generation["temperature"],
                max_tokens=generation["max_output_tokens"], intent=build_source_intent_contract(source_case), core_api=source_case["tf_api"])
            result["target_code_path"] = None
            if result.get("code"):
                target = output / "generated_target.py"
                target.write_text(result["code"], encoding="utf-8")
                result["target_code_path"] = str(target.resolve())
            result["method_target_api"] = adapter.mapping.get(source_case["tf_api"], {}).get("pytorch_api")
    except BudgetExceeded:
        result = {"status": "budget_exhausted", "target_code_path": None, "infrastructure_error": {"type": "BudgetExceeded"}}
    except QwenRequestError as exc:
        result = {"status": "request_failed", "target_code_path": None, "infrastructure_error": {"type": type(exc).__name__, "message": str(exc)}}
    result.update(case_id=case["case_id"], group=group, method=group,
                  algorithm="craft" if group == "craft_completed_map" else "crossprobe",
                  generation_model=generation["model"], accounting=client.accounting())
    write_json(output / "method_result.json", sanitized(result))
    return result


def validate_worker_paths(config_path=None):
    """Exercise all active production worker paths with injected offline replies.

    CP's trivial fake code is never executed. CRAFT uses a skip reply after its
    real initial native computation; exported initial artifacts are replayed as
    engineering regressions only. No result here contributes to migration S/P.
    """
    config = load_config(config_path)
    cases = load_cases(config)
    # MAX_PATH applies to native TF/NumPy calls on this Windows host. Compact
    # filesystem keys preserve full case/group identities in the JSON evidence.
    run = SUITE_ROOT / "validation/w" / uuid.uuid4().hex[:8]
    run.mkdir(parents=True)
    watched = {str(Path(case[field]).resolve()) for case in cases for field, _ in FIXTURES}
    watched.update(str(resolve_path(config["group_configs"][group][field])) for group in active_groups(config) for field in ("mapping", "documentation", "manifest"))
    before = {path: sha256(path) for path in watched}
    rows, network_attempts = [], []

    def no_network(*args, **kwargs):
        network_attempts.append("attempted")
        raise AssertionError("Network is denied in offline worker preparation")

    for index, case in enumerate(cases):
        for group in active_groups(config):
            output = run / f"{index:02d}" / TASK_CODES[group]
            output.mkdir(parents=True)
            case_path = output / "case.json"
            write_json(case_path, source_only_case(case))
            calls = []

            class OfflineClient:
                def __init__(self, *args, **kwargs):
                    self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

                def create(self, **kwargs):
                    encoded = json.dumps(kwargs, ensure_ascii=False, allow_nan=False).encode("utf-8")
                    import hashlib
                    calls.append({"model": kwargs["model"], "request_bytes": len(encoded), "request_sha256": hashlib.sha256(encoded).hexdigest()})
                    content = '{"operation":"skip"}' if group == "craft_completed_map" else "import torch\nresult=torch.tensor([1],dtype=torch.int32)\n"
                    usage = SimpleNamespace(model_dump=lambda: {"total_tokens": 0})
                    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                                           usage=usage, model="offline-fake-no-network")

                def accounting(self):
                    return {"http_attempts": 0, "fake_calls": len(calls), "known_total_tokens": 0, "conservative_accounted_tokens": 0}

            row = {"case_id": case["case_id"], "source_api": case["tf_api"], "group": group,
                   "fake_code_scored": False, "semantic_preservation_claimed": False}
            try:
                with patch.dict(os.environ, child_environment(case["seed"]), clear=True), \
                     patch("socket.socket.connect", no_network), patch("socket.socket.connect_ex", no_network), \
                     patch("socket.create_connection", no_network), patch("socket.getaddrinfo", no_network):
                    result = run_worker(case_path, group, output, config["_config_path"], client_factory=OfflineClient)
                    if result["status"] in INFRASTRUCTURE_STATUSES or result["status"] not in TERMINAL_STATUSES:
                        raise SuiteBlocked("Offline production worker did not reach a method terminal outcome")
                    row.update(method_status=result["status"], fake_calls=calls)
                    if group == "craft_completed_map" and result.get("target_code_path"):
                        execution = execute_target(Path(result["target_code_path"]).read_text(encoding="utf-8"), output / "artifact_replay",
                            python_executable=config["_migration"]["method_python"], seed=case["seed"],
                            timeout_seconds=config["_migration"]["execution_timeout_seconds"], expected_api=result.get("method_target_api"))
                        if not execution["executable"]:
                            raise SuiteBlocked("Native CRAFT export failed independent artifact replay")
                        row["native_export_replay_passed"] = True
                    elif group == "craft_completed_map" and case["tf_api"] == "tf.bitcast":
                        raise SuiteBlocked("Completed CRAFT bitcast did not produce an initial exported artifact")
                    row["passed"] = fixture_matches(case)
                    if not row["passed"]:
                        raise SuiteBlocked("Offline worker changed source fixture")
            except Exception as exc:
                row.update(passed=False, error_type=type(exc).__name__, error=sanitized(str(exc)))
            rows.append(row)
    unchanged = all(Path(path).is_file() and sha256(path) == expected for path, expected in before.items())
    expected_tasks = len(cases) * len(active_groups(config))
    passed = len(rows) == expected_tasks and all(row["passed"] for row in rows) and unchanged and not network_attempts
    report = {"created_utc": utc_now(), "passed": passed, "purpose": "Offline worker-path engineering validation; excluded from all S/P metrics",
              "case_group_count": len(rows), "real_http_requests": 0, "network_attempts": len(network_attempts),
              "active_groups": list(active_groups(config)), "excluded_groups": config.get("excluded_groups", {}),
              "source_and_matcher_artifacts_unchanged": unchanged, "fixture_hashes": before, "tasks": rows}
    path = run / "validation.json"
    write_json(path, report)
    write_json(SUITE_ROOT / "validation/worker_paths/latest.json", {"passed": passed, "report_path": str(path), "case_group_count": len(rows), "real_http_requests": 0})
    return {"passed": passed, "report_path": str(path), "case_group_count": len(rows)}


def request_budget(directory, config):
    requests = [read_json(path) for path in (Path(directory) / "tasks").glob("**/requests/*.json")]
    http = int(config.get("pilot_max_http_attempts", 336)) - len(requests)
    tokens = int(config.get("pilot_max_accounted_tokens", 8000000)) - sum(row["reserved_accounted_tokens"] for row in requests)
    return {"remaining_http": max(0, http), "remaining_tokens": max(0, tokens),
            "http_attempts": len(requests), "reserved_accounted_tokens": sum(row["reserved_accounted_tokens"] for row in requests)}


def method_environment(seed, generation, budget):
    env = child_environment(seed, {"PYTHONDONTWRITEBYTECODE": "1",
        "EXPERIMENT_REMAINING_HTTP": str(budget["remaining_http"]), "EXPERIMENT_REMAINING_TOKENS": str(budget["remaining_tokens"])})
    if not os.environ.get(generation["key_environment"]):
        raise SuiteBlocked("Missing experiment-specific API key environment variable")
    env[generation["key_environment"]] = os.environ[generation["key_environment"]]
    for name in PROXY_ENV:
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def launch_worker(command, output, env, *, timeout_seconds=720, max_log_bytes=131072):
    options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    proc = subprocess.Popen(command, cwd=SUITE_ROOT, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    logs = {}
    threads = [threading.Thread(target=_drain, args=(pipe, Path(output) / name, max_log_bytes, logs, channel), daemon=True)
               for pipe, name, channel in [(proc.stdout, "worker_stdout.log", "stdout"), (proc.stderr, "worker_stderr.log", "stderr")]]
    for thread in threads:
        thread.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_tree(proc)
        proc.wait()
    except BaseException:
        _terminate_tree(proc)
        proc.wait()
        raise
    finally:
        for thread in threads:
            thread.join(timeout=10)
    return {"returncode": proc.returncode, "timed_out": timed_out, "logs": logs}


def group_order(case_index, groups=GROUPS):
    # Deterministic Latin rotation balances placement; never conditioned on results.
    groups = tuple(groups)
    offset = case_index % len(groups)
    return groups[offset:] + groups[:offset]


def save_terminal_record(case, group, result, output, generation, worker_state):
    """Persist only terminal method outcomes; infrastructure gets a blocker."""
    output = Path(output)
    status = result.get("status", "method_worker_error")
    if worker_state.get("timed_out"):
        status = "method_worker_timeout"
    elif worker_state.get("returncode", 0) != 0:
        status = "method_worker_error"
    if status in INFRASTRUCTURE_STATUSES:
        write_json(output / "incomplete.json", {"case_id": case["case_id"], "group": group,
                   "status": status, "countable": False, "worker": worker_state})
        raise SuiteBlocked("Incomplete suite task: " + group + " / " + case["case_id"] + " / " + status)
    if status not in TERMINAL_STATUSES:
        raise SuiteBlocked("Method did not produce a known terminal status: " + str(status))
    target = result.get("target_code_path")
    if result.get("executable") and not target:
        raise SuiteBlocked("Method observed runtime success but has no exported target artifact")
    execution = {"executable": False, "reason": status}
    if target:
        if not Path(target).is_file():
            raise SuiteBlocked("Method reports a missing exported target artifact")
        execution = execute_target(Path(target).read_text(encoding="utf-8"), output / "execution",
            python_executable=generation["method_python"], timeout_seconds=generation["execution_timeout_seconds"],
            seed=case["seed"], expected_api=result.get("method_target_api"))
    record = {"case_id": case["case_id"], "group": group, "method": group, "status": status,
              "algorithm": "craft" if group == "craft_completed_map" else "crossprobe", "terminal": True,
              "executable": bool(execution["executable"]), "execution": execution,
              "method_result_path": str((output / "method_result.json").resolve()), "target_code_path": target,
              "worker": worker_state, "generation_model": generation["model"]}
    audit = build_audit_record(source_only_case(case), group, execution, target)
    audit["group"] = group
    write_json(output / "record.json", record)
    write_json(output / "audit.json", audit)
    return record, audit


def _campaign_path(run_name):
    # A name, not a path, prevents accidental writes into old experiment results.
    if not run_name or Path(run_name).name != run_name or any(c in run_name for c in ("/", "\\", ":")) or run_name in {".", ".."}:
        raise ValueError("--run-name must be a single fresh directory name")
    directory = SUITE_ROOT / "results" / run_name
    if os.name == "nt":
        longest = directory / "tasks/tfpt-0000000000000000/cf/method_artifacts/tfpt-0000000000000000/migration_00_target.npz.tmp"
        if len(str(longest)) >= 255:
            raise ValueError("--run-name is too long for native Windows artifact paths; choose a shorter name")
    return directory


def run_pilot(run_name, config_path=None):
    config = load_config(config_path)
    stamp = require_verification(config)
    generation = config["_migration"]
    if not os.environ.get(generation["key_environment"]):
        raise SuiteBlocked("Missing experiment-specific API key environment variable")
    cases = load_cases(config)
    groups = active_groups(config)
    directory = _campaign_path(run_name)
    if directory.exists():
        raise FileExistsError("Suite campaign directories are immutable; choose a fresh run name")
    directory.mkdir(parents=True)
    write_json(directory / "campaign.json", {"created_utc": utc_now(), "phase": "pilot", "groups": list(groups), "declared_groups": list(GROUPS),
        "active_groups": list(groups), "excluded_groups": config.get("excluded_groups", {}),
        "task_layout": TASK_CODES,
        "case_ids": [case["case_id"] for case in cases], "stage": "exploratory_after_observing_prior_v4_pilot",
        "config_path": config["_config_path"], "config": {k: v for k, v in config.items() if not k.startswith("_")},
        "generation": generation, "verification": stamp, "full_phase_authorized": False})
    write_json(directory / "source_intent_contracts.json", {case["case_id"]: build_source_intent_contract(source_only_case(case)) for case in cases})
    audits = []
    active = {}
    try:
        for index, case in enumerate(cases):
            for group in group_order(index, groups):
                # Recheck every source fixture before every method; method data may
                # differ only via documented target-side adaptation.
                if not fixture_matches(case):
                    raise SuiteBlocked("A frozen source fixture changed during the suite")
                output = directory / "tasks" / case["case_id"] / TASK_CODES[group]
                output.mkdir(parents=True)
                active = {"case_id": case["case_id"], "group": group}
                write_json(output / "case.json", source_only_case(case))
                budget = request_budget(directory, config)
                if not budget["remaining_http"] or not budget["remaining_tokens"]:
                    raise SuiteBlocked("Suite campaign request/token budget exhausted; campaign is incomplete")
                command = [generation["method_python"], "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker", group,
                           "--case", str(output / "case.json"), "--output", str(output), "--config", config["_config_path"]]
                state = launch_worker(command, output, method_environment(case["seed"], generation, budget),
                                      timeout_seconds=config.get("method_timeout_seconds", 720))
                result = read_json(output / "method_result.json") if (output / "method_result.json").is_file() else {"status": "method_worker_error"}
                record, audit = save_terminal_record(case, group, result, output, generation, state)
                audits.append(audit)
                print(json.dumps({"completed_case": index + 1, "total_cases": len(cases), "group": group,
                                  "status": record["status"], "executable": record["executable"]}), flush=True)
        # Method-local immutable fixtures are checked again before publishing S.
        if not all(fixture_matches(case) for case in cases):
            raise SuiteBlocked("Source fixtures changed during the completed suite")
        export_audit_csv(audits, directory / "reviews_template.csv", blind=False)
        return summarize(directory)
    except BaseException as exc:
        write_json(directory / "blocked.json", dict(active, created_utc=utc_now(), countable=False,
            status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "infrastructure_or_preparation_failure",
            error_type=type(exc).__name__, reason=sanitized(str(exc)),
            resume_policy="Preserve partial artifacts; use a fresh complete four-group pilot after correction"))
        raise


def summarize(directory):
    directory = Path(directory)
    campaign = read_json(directory / "campaign.json")
    if (directory / "blocked.json").exists():
        raise SuiteBlocked("Interrupted/blocked suite has no final S/P summary")
    groups = active_groups(dict(campaign, active_groups=campaign.get("groups", GROUPS)))
    records, audits = [], []
    for cid in campaign["case_ids"]:
        for group in groups:
            task = directory / "tasks" / cid / campaign.get("task_layout", {}).get(group, group)
            if not (task / "record.json").is_file() or not (task / "audit.json").is_file():
                raise SuiteBlocked("Incomplete four-group campaign cannot be summarized")
            record, audit = read_json(task / "record.json"), read_json(task / "audit.json")
            if record.get("group") != group or record.get("method") != group or record.get("case_id") != cid or not record.get("terminal"):
                raise SuiteBlocked("Suite task identity/terminal marker mismatch")
            if record["status"] in INFRASTRUCTURE_STATUSES:
                raise SuiteBlocked("An incomplete infrastructure task cannot become a method negative")
            records.append(record)
            audits.append(audit)
    reviews = read_review_csv(directory / "reviews.csv") if (directory / "reviews.csv").is_file() else []
    adjudications = read_json(directory / "adjudications.json") if (directory / "adjudications.json").is_file() else []
    finalized = finalize_audits(audits, reviews, minimum_reviewers=2, adjudications=adjudications)
    metrics = summarize_metrics(records, finalized, expected_case_ids=campaign["case_ids"])
    for group in groups:
        value = metrics[group]
        value["migration_success_rate_percent"] = 100 * value["migration_success_rate"]
        if not value["intent_review_complete"]:
            value["P_provisional"] = value["P"]
            value["P"] = None
            value["intent_preserving_executable_rate"] = None
    with (directory / "adapter_record.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        columns = ["case_id", "group", "algorithm", "status", "executable", "target_code_path", "generation_model"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    result = {"created_utc": utc_now(), "phase": "pilot", "stage": campaign["stage"], "metrics": metrics,
              "declared_groups": list(GROUPS), "active_groups": list(groups), "excluded_groups": campaign.get("excluded_groups", {}),
              "group_provenance": campaign.get("verification", {}).get("groups", {}),
              "full_phase_authorized": False,
              "meaning": "Shared frozen N. P remains pending until two independent reviews; low-quality BERT mappings are diagnostic method outcomes, not a preparation veto."}
    write_json(directory / "audits_finalized.json", finalized)
    write_json(directory / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(SUITE_ROOT / "configs/suite.json"))
    parser.add_argument("--phase", choices=["verify", "pilot", "summarize"])
    parser.add_argument("--run-name")
    parser.add_argument("--worker", choices=GROUPS)
    parser.add_argument("--case")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.worker:
        if not args.case or not args.output:
            parser.error("--worker requires --case and --output")
        run_worker(args.case, args.worker, args.output, args.config)
        return 0
    if args.phase == "verify":
        stamp = verify(args.config)
        print(json.dumps({"passed": stamp["passed"], "checks": stamp["checks"], "errors": stamp["errors"]}, ensure_ascii=False, indent=2))
        return 0 if stamp["passed"] else 2
    if not args.run_name:
        parser.error("--run-name is required for pilot/summarize")
    result = run_pilot(args.run_name, args.config) if args.phase == "pilot" else summarize(_campaign_path(args.run_name)) if args.phase == "summarize" else None
    if result is None:
        parser.error("--phase or --worker is required")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
