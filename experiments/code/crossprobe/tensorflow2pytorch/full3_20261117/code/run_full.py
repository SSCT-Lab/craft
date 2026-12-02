"""Resumable authorized full-source experiment, exactly three fixed groups.

Terminal method outcomes are immutable. Infrastructure failures stay pending.
Completed paid responses can be replayed by sequence and canonical request hash;
an unresolved dispatched/transport-unknown request is never blindly resent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import uuid

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
EXT = EXP / "extensions/matcher_ablation_20261117"
for p in (EXP / "code", EXT / "code", ROOT / "code"):
    sys.path.insert(0, str(p))
from common import read_json, sanitized, sha256, utc_now
from execution import child_environment, execute_target, _drain, _terminate_tree
from intent import build_source_intent_contract, build_audit_record, finalize_audits, read_review_csv, summarize_metrics, export_audit_csv
from qwen_client import QwenClient, QwenRequestError, BudgetExceeded

GROUPS = ("craft_completed_map", "crossprobe_qwen_auto", "crossprobe_bert_v3_diagnostic")
CODES = dict(zip(GROUPS, ("cf", "au", "bt")))
FIXTURES = (("source_code_path", "source_sha256"), ("inputs_path", "inputs_sha256"),
            ("frozen_case_path", "frozen_case_sha256"), ("source_inputs_path", "source_inputs_sha256"))
TERMINAL = {"completed", "executable_candidate_inconsistency", "invalid_model_output", "skipped",
            "operator_pair_changed", "migration_failed", "unmapped", "generated", "target_syntax_error", "screened_out"}
REJECTED_HTTP = {400, 401, 403, 404, 422, 429}
THREAD_GUARD = threading.RLock()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex[:6] + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(sanitized(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(tmp, path)


class FileLock:
    def __init__(self, path, timeout=60): self.path = Path(path); self.timeout = timeout
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if self.handle.seek(0, 2) == 0:
            self.handle.write(b"0"); self.handle.flush()
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + self.timeout
            while True:
                try: msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError:
                    if time.monotonic() >= deadline: self.handle.close(); raise TimeoutError("State lock unavailable")
                    time.sleep(.05)
        else:
            import fcntl
            if self.timeout == 0:
                try: fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: self.handle.close(); raise TimeoutError("State lock unavailable")
            else: fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self
    def __exit__(self, *args):
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def event(run, kind, **fields):
    run = Path(run)
    with THREAD_GUARD, FileLock(run / ".events.lock"):
        with (run / "events.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(sanitized(dict(created_utc=utc_now(), event=kind, **fields)), ensure_ascii=False) + "\n")
            handle.flush(); os.fsync(handle.fileno())


def path(value):
    value = str(value)
    for prefix, parent in (("full:", ROOT), ("exp:", EXP), ("ext:", EXT)):
        if value.startswith(prefix): return (parent / value[len(prefix):]).resolve()
    p = Path(value)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def config(file=None):
    file = Path(file or ROOT / "configs/full.json").resolve()
    cfg = read_json(file)
    if tuple(cfg["groups"]) != GROUPS or set(cfg["group_configs"]) != set(GROUPS):
        raise ValueError("Full campaign must contain exactly CRAFT/automatic-Qwen/BERT; V4 is not authorized")
    if cfg.get("batch_size") != 50 or cfg.get("case_workers") != 2:
        raise ValueError("Frozen execution uses batches of50 and two concurrent cases")
    base = read_json(path(cfg["base_protocol"]))
    generation = dict(base, **cfg.get("migration", {}))
    if not generation["model"].startswith("qwen-plus") or generation["repair_bound"] != 3 or generation["fuzzing_bound"] != 3 or generation["crossprobe_generations_per_case"] != 1:
        raise ValueError("Frozen Qwen Plus/full-CRAFT/one-shot-CP generation protocol changed")
    cfg.update(_file=str(file), _generation=generation)
    return cfg


def private_suite(cfg):
    name = "_full_private_suite_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, EXT / "code/run_suite.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.load_config = lambda *_: dict(cfg, _migration=cfg["_generation"])
    module.active_groups = lambda *_: GROUPS
    module.resolve_path = path
    return module


def fixture_ok(case):
    return all(case.get(k) and Path(case[k]).is_file() and case.get(h) == sha256(case[k]) for k, h in FIXTURES)


def inventory(cfg):
    rows = [json.loads(line) for line in path(cfg["source_inventory"]).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    return rows


def cohort(cfg):
    all_cases = read_json(path(cfg["source_cases"]))
    preparation = read_json(path(cfg["source_manifest"]))
    if not preparation.get("all_sources_dispositioned"):
        raise RuntimeError("Full source preparation still has pending dispositions")
    original = inventory(cfg)
    if len(original) != 1053 or len(all_cases) != 1053 or len({c["case_id"] for c in all_cases}) != 1053 or {c["case_id"] for c in all_cases} != {c["case_id"] for c in original}:
        raise RuntimeError("All1053 original sources must receive a unique preflight disposition")
    pending = {"pending", "not_run", "running", "source_pending", "infrastructure_error"}
    if any(not c.get("source_preflight", {}).get("status") or c["source_preflight"]["status"] in pending for c in all_cases):
        raise RuntimeError("Full source preflight is incomplete")
    eligible = [c for c in all_cases if c["source_preflight"]["status"] == "eligible"]
    if not eligible or not all(fixture_ok(c) for c in eligible): raise RuntimeError("Eligible source fixture/hash mismatch")
    return all_cases, eligible


def files_lock(paths):
    return {str(Path(p).resolve()): sha256(p) for p in paths}


def algorithm_lock():
    snapshots=[]
    lock=EXP/"data/input_lock.json"
    if lock.is_file():
        snapshots.append(lock)
        for source in read_json(lock)["provenance"].values():
            frozen=Path(source["snapshot"])
            if sha256(frozen)!=source["sha256"]:raise RuntimeError("Legacy source/native snapshot differs from its original lock")
            snapshots.append(frozen)
    return files_lock(sorted((EXP / "code").glob("*.py")) + sorted((EXT / "code").glob("*.py")) + snapshots)


def prepare_lock(cfg):
    all_cases, eligible = cohort(cfg)
    locked = [Path(cfg["_file"]), path(cfg["base_protocol"]), path(cfg["source_inventory"]), path(cfg["source_cases"]),
              path(cfg["source_manifest"])]
    expected = sorted({c["tf_api"] for c in inventory(cfg)})
    from prepare_matchers import verify_matcher
    for group in GROUPS:
        settings = cfg["group_configs"][group]
        locked.extend([path(settings[k]) for k in ("mapping", "documentation", "manifest")])
        manifest_path = path(settings["manifest"]); manifest = read_json(manifest_path)
        if group != "craft_completed_map":
            manifest = verify_matcher(manifest_path.parent, expected_apis=expected)
            if manifest.get("csv_sha256") != sha256(path(settings["mapping"])):
                raise RuntimeError("Full matcher CSV lineage mismatch")
            if manifest.get("variant")!=group or manifest.get("adapter_kind")!=settings["adapter_kind"]:
                raise RuntimeError("Matcher group/adapter identity mismatch")
            if manifest.get("documentation_sha256")!=sha256(path(settings["documentation"])):
                raise RuntimeError("Configured generation documentation differs from frozen matcher corpus")
            if settings.get("matching_model") and settings["matching_model"]!=manifest.get("model_requested"):
                raise RuntimeError("Actual automatic matching model differs from declared model")
        else:
            import craft_mapping_completion
            pairs=read_json(path(settings["mapping"]))["mappings"]
            if any(c.get("pytorch_api")!=pairs.get(c["tf_api"]) for c in craft_mapping_completion.enriched_cases(eligible,include_conditional=True)):
                raise RuntimeError("CRAFT actual enrichment differs from declared frozen mapping")
        for rel, expected_hash in manifest.get("artifact_files", {}).items():
            child = (manifest_path.parent / rel).resolve()
            if not child.is_relative_to(manifest_path.parent.resolve()) or not child.is_file() or sha256(child) != expected_hash:
                raise RuntimeError("Full matcher artifact mismatch")
            locked.append(child)
        for field in ("source_artifacts", "source_checkpoint_files", "external_artifacts"):
            for name, expected_hash in manifest.get(field, {}).items():
                if sha256(name) != expected_hash: raise RuntimeError("Matcher source/checkpoint lineage mismatch")
                locked.append(Path(name))
        if group != "craft_completed_map":
            locked.extend([manifest_path.parent/"FROZEN.json",manifest_path.parent/"variant_manifest.json"])
    for c in eligible:
        locked.extend(Path(c[k]) for k, _ in FIXTURES)
    return all_cases, eligible, dict(files_lock(locked), **algorithm_lock())


def verify(cfg_file=None):
    cfg = config(cfg_file); before = algorithm_lock()
    own_files = sorted((ROOT / "code").glob("*.py")) + sorted((ROOT / "tests").glob("*.py")) + [Path(cfg["_file"])]
    own_before = files_lock(own_files)
    output = ROOT / "results/preparation"; output.mkdir(parents=True, exist_ok=True)
    test = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
                          env=child_environment(20261116), capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "tests.log").write_text(sanitized(test.stdout + "\n" + test.stderr), encoding="utf-8")
    checks = {"offline_tests": test.returncode == 0}; errors = []; locked = {}
    try:
        sources, cases, locked = prepare_lock(cfg)
        checks.update(source1053_complete=len(sources) == 1053, source_eligible_fixtures=bool(cases),
                      fixed_three_matchers=True, algorithm_unchanged=before == algorithm_lock())
    except Exception as exc:
        checks["preparation_complete"] = False; errors.append({"type": type(exc).__name__, "reason": sanitized(str(exc))})
    own = files_lock(own_files)
    checks["full_implementation_unchanged_during_verification"] = own == own_before
    stamp = dict(created_utc=utc_now(), passed=all(checks.values()), checks=checks, errors=errors,
                 artifact_lock=locked, implementation_lock=own, real_http_requests=0)
    atomic(output / "verification.json", stamp)
    return stamp


def assert_lock(locks):
    if not locks or any(not Path(p).is_file() or sha256(p) != h for p, h in locks.items()):
        raise RuntimeError("Frozen source/algorithm/config/matcher artifact changed")


def request_spec(kwargs, generation):
    value = copy.deepcopy(kwargs)
    value.update(model=generation["model"], temperature=generation["temperature"], max_tokens=generation["max_output_tokens"])
    value["extra_body"] = dict(value.get("extra_body") or {}, enable_thinking=False)
    return value


def restored_response(raw):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=c["message"].get("content"))) for c in raw["choices"]],
        model=raw.get("model"), id=raw.get("id"), usage=SimpleNamespace(model_dump=lambda: raw.get("usage")) if raw.get("usage") else None,
        model_dump=lambda: copy.deepcopy(raw))


class PendingReconciliation(QwenRequestError): pass
class ProviderPaused(QwenRequestError): pass


def provider_response(run,status=None):
    run=Path(run)
    with FileLock(run/".provider.lock"):
        file=run/"provider_state.json"
        state=read_json(file) if file.exists() else {"consecutive_429":0}
        state["consecutive_429"]=state["consecutive_429"]+1 if status==429 else 0
        state.update(updated_utc=utc_now(),last_http_status=status)
        atomic(file,state)
        if status in {401,403} or state["consecutive_429"]>=3:
            pause=run/"provider_pause.json"
            if not pause.exists():
                value=dict(created_utc=utc_now(),http_status=status,consecutive_429=state["consecutive_429"],
                    reason="authentication_or_permission_rejection" if status in {401,403} else "three_consecutive_HTTP429", 
                    resume_policy="Restore provider availability/credential environment, then explicitly use --clear-provider-pause; model/config remain frozen")
                atomic(pause,value)
                event(run,"provider_circuit_opened",http_status=status,consecutive_429=state["consecutive_429"])


def clear_provider_pause(run):
    run=Path(run)
    with FileLock(run/".provider.lock"):
        pause=run/"provider_pause.json"
        if not pause.exists():return
        old=read_json(pause)
        archive=run/"provider_pauses"/(utc_now().replace(":","-")+"_"+uuid.uuid4().hex[:6]+".json")
        atomic(archive,old)
        if not pause.resolve().is_relative_to(run.resolve()):raise RuntimeError("Invalid provider pause path")
        pause.unlink()
        atomic(run/"provider_state.json",dict(consecutive_429=0,updated_utc=utc_now(),explicitly_cleared=True))
        event(run,"provider_circuit_explicitly_cleared",previous_http_status=old.get("http_status"),archive=str(archive),operator_pid=os.getpid())


def request_rows(task):
    return [(p, read_json(p)) for p in Path(task).glob("a/*/requests/*.json")]


def resolutions(task):
    p = Path(task) / "reconciliations.json"
    result = read_json(p) if p.is_file() else {}
    for value in result.values():
        if value.get("status") not in {"confirmed_no_generation", "recovered_response"} or not value.get("reviewer"):
            raise PendingReconciliation("Invalid request reconciliation")
        evidence = Path(value.get("evidence_path", ""))
        if not evidence.is_file() or sha256(evidence) != value.get("evidence_sha256"):
            raise PendingReconciliation("Request reconciliation evidence hash mismatch")
    return result


def unresolved_requests(task):
    resolved = resolutions(task)
    return [dict(ledger=str(p), **r) for p, r in request_rows(task)
            if r["status"] in {"dispatched_outcome_unknown", "transport_outcome_unknown"} and r["call_id"] not in resolved]


def reserve_budget(run, ledger, tokens):
    run = Path(run)
    with FileLock(run / ".budget.lock"):
        budget = read_json(run / "budget.json")
        if budget["http_reserved"] >= budget["http_limit"] or budget["tokens_reserved"] + tokens > budget["token_limit"]:
            raise BudgetExceeded("Full campaign budget reached; pending work retained")
        budget["http_reserved"] += 1; budget["tokens_reserved"] += tokens
        budget.setdefault("reservations", {})[str(Path(ledger).resolve())] = tokens
        atomic(run / "budget.json", budget)


class ResumeClient(QwenClient):
    """Same generation protocol, durable replay, explicit uncertain transport state."""
    def __init__(self, generation, output, *, task, run, **limits):
        super().__init__(generation, output, **limits)
        self.task, self.run = Path(task), Path(run)
        self.sequence = 0; self.replays = 0; self.local_http = 0; self.local_tokens = 0

    def create(self, **kwargs):
        spec = request_spec(kwargs, self.config); signature = digest(spec)
        self.sequence += 1; sequence = self.sequence
        resolved = resolutions(self.task)
        rows = request_rows(self.task)
        same = [(p, r) for p, r in rows if r["sequence"] == sequence]
        if any(r["request_sha256"] != signature for _, r in same):
            raise PendingReconciliation("Replayed task produced a different request specification")
        responses=[]
        for p, row in same:
            response = row.get("response") if row["status"] == "completed" else None
            fix = resolved.get(row["call_id"], {})
            if fix.get("status") == "recovered_response": response = read_json(fix["evidence_path"])
            if response is not None: responses.append((p,response))
        if responses:
            if len({digest(raw) for _,raw in responses}) != 1:
                raise PendingReconciliation("Multiple distinct paid replies need explicit reconciliation; no best-output selection")
            p,response=responses[0]
            self.replays += 1
            event(self.run, "paid_response_replayed", task=str(self.task), sequence=sequence, ledger=str(p), request_sha256=signature)
            return restored_response(response)
        if unresolved_requests(self.task):
            raise PendingReconciliation("Unknown dispatched request requires evidence reconciliation before any resend")
        reserve = len(json.dumps(spec.get("messages", []), ensure_ascii=False).encode("utf-8")) + 1024 + self.config["max_output_tokens"]
        for retry in range(self.config.get("transport_retries", 1) + 1):
            if (self.run/"provider_pause.json").exists():raise ProviderPaused("Provider circuit is paused; explicit logged clear is required before new requests")
            if self.max_http_attempts is not None and self.local_http >= self.max_http_attempts:
                raise BudgetExceeded("Per-task HTTP protection reached")
            if self.max_accounted_tokens is not None and self.local_tokens + reserve > self.max_accounted_tokens:
                raise BudgetExceeded("Per-task token protection reached")
            call_id = uuid.uuid4().hex
            ledger = self.output_dir / f"s{sequence:03d}_{call_id[:8]}.json"
            reserve_budget(self.run, ledger, reserve)
            self.local_http += 1; self.local_tokens += reserve
            row = dict(call_id=call_id, sequence=sequence, request_sha256=signature, request=sanitized(spec),
                status="dispatched_outcome_unknown", started_utc=utc_now(), reserved_accounted_tokens=reserve, retry=retry)
            atomic(ledger, row)  # fsync before HTTP; a missing ledger means HTTP was never invoked.
            event(self.run, "request_dispatched", task=str(self.task), sequence=sequence, ledger=str(ledger), request_sha256=signature)
            try:
                response = self._sdk.chat.completions.create(**spec)
                raw = response.model_dump()
                row.update(status="completed", response=sanitized(raw), usage=raw.get("usage"), finished_utc=utc_now())
                atomic(ledger, row)
                provider_response(self.run)
                return response
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                known = status in REJECTED_HTTP
                row.update(status="known_rejected" if known else "transport_outcome_unknown", error_type=type(exc).__name__,
                           status_code=status, provider_request_id=getattr(exc,"request_id",None), finished_utc=utc_now())
                atomic(ledger, row)
                if not known: raise PendingReconciliation("Provider outcome unknown; no automatic resend") from None
                provider_response(self.run,status)
                if (self.run/"provider_pause.json").exists():raise ProviderPaused("Provider circuit opened; task pending without further retries") from None
                if status != 429 or retry >= self.config.get("transport_retries", 1):
                    raise QwenRequestError(f"Provider rejected request, HTTP {status}; task remains pending") from None
                time.sleep(min(2 ** retry, 4))

    def accounting(self):
        rows = [r for _, r in request_rows(self.task)]
        return dict(http_attempts=len(rows), known_total_tokens=sum((r.get("usage") or {}).get("total_tokens", 0) for r in rows),
                    conservative_accounted_tokens=sum(r["reserved_accounted_tokens"] for r in rows), replayed_responses=self.replays)


def worker(case_file, group, output, run, cfg_file):
    cfg = config(cfg_file); task = Path(output).parents[1]
    with FileLock(task / ".worker.lock"):
        # Protect against an orphan worker from a killed coordinator. The later
        # worker reuses an already published outcome rather than sending again.
        for previous in sorted(task.glob("a/*/method_result.json"), reverse=True):
            result = read_json(previous)
            if previous.parent != Path(output) and result.get("status") in TERMINAL:
                result["recovered_method_result_path"] = str(previous)
                atomic(Path(output) / "method_result.json", result)
                return result
        legacy = private_suite(cfg)
        factory = lambda generation, requests, **limits: ResumeClient(generation, requests, task=task, run=run, **limits)
        return legacy.run_worker(case_file, group, output, cfg_file, client_factory=factory)


def worker_active(task):
    try:
        with FileLock(Path(task) / ".worker.lock", timeout=0): pass
        return False
    except TimeoutError: return True


def launch_worker(command, output, env, timeout):
    output = Path(output)
    options = {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session":True}
    proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options)
    atomic(output / "worker_session.json", dict(pid=proc.pid, coordinator_pid=os.getpid(), started_utc=utc_now(), state="running"))
    logs = {}; threads = []
    for pipe, filename, channel in [(proc.stdout,"stdout.log","stdout"),(proc.stderr,"stderr.log","stderr")]:
        thread = threading.Thread(target=_drain,args=(pipe,output/filename,131072,logs,channel),daemon=True)
        thread.start(); threads.append(thread)
    timed_out = False
    try: proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired: timed_out=True; _terminate_tree(proc); proc.wait()
    except BaseException: _terminate_tree(proc); proc.wait(); raise
    finally:
        for thread in threads: thread.join(timeout=10)
    state = dict(pid=proc.pid,returncode=proc.returncode,timed_out=timed_out,logs=logs,state="finished",finished_utc=utc_now())
    atomic(output / "worker_session.json",state)
    return state


def task_dir(run, index, group): return Path(run) / "t" / f"{index:04d}" / CODES[group]


def terminal_valid(task):
    terminal = Path(task) / "terminal.json"
    if not terminal.is_file(): return False
    value = read_json(terminal); assert_lock(value["artifact_lock"])
    return True


def finish_task(task, record_path, audit_path, *, provenance=None, extra_files=()):
    record, audit = read_json(record_path), read_json(audit_path)
    if record["status"] not in TERMINAL: raise RuntimeError("Infrastructure is not a terminal method result")
    files = [Path(record_path), Path(audit_path), *map(Path, extra_files)]
    if record.get("target_code_path"): files.append(Path(record["target_code_path"]))
    execution = record.get("execution", {})
    for name in ("trace_path", "target_code_path"):
        if execution.get(name) and Path(execution[name]).is_file(): files.append(Path(execution[name]))
    for p in files[:]:
        if p.suffix == ".py" and p.with_suffix(".npz").exists(): files.append(p.with_suffix(".npz"))
    terminal = dict(created_utc=utc_now(), case_id=record["case_id"], group=record["group"],
                    record_path=str(Path(record_path).resolve()), audit_path=str(Path(audit_path).resolve()),
                    artifact_lock=files_lock(files), provenance=provenance or {"kind": "new_full_task"})
    atomic(Path(task) / "terminal.json", terminal)
    atomic(Path(task) / "status.json", dict(state="terminal", case_id=record["case_id"], group=record["group"], executable=record["executable"]))
    return terminal


def p1_reuse(cfg, case, group, task):
    p1 = path(cfg["reuse_pilot"]); campaign = read_json(p1 / "campaign.json")
    if case["case_id"] not in campaign["case_ids"]: return {"reused": False, "reason": "not_pilot_case"}
    # New runner code is not an algorithm change. Frozen imported algorithm files are.
    for filename, expected in campaign["verification"]["code_lock"].items():
        p = Path(filename)
        if p.parent.name == "code" and sha256(p) != expected: return {"reused": False, "reason": "pilot_algorithm_changed"}
    generation_fields = ("model", "temperature", "max_output_tokens", "enable_thinking", "repair_bound", "fuzzing_bound", "crossprobe_generations_per_case",
                         "execution_timeout_seconds", "numerical_atol", "numerical_rtol", "cpu_threads")
    if any(cfg["_generation"].get(k) != campaign["generation"].get(k) for k in generation_fields):
        return {"reused": False, "reason": "generation_configuration_changed"}
    old_task = p1 / "tasks" / case["case_id"] / campaign["task_layout"][group]
    record_path, audit_path = old_task / "record.json", old_task / "audit.json"
    if not record_path.is_file(): return {"reused": False, "reason": "pilot_task_missing"}
    record = read_json(record_path)
    old_contract = read_json(p1 / "source_intent_contracts.json")[case["case_id"]]
    contract = build_source_intent_contract(case)
    if digest(contract) != digest(old_contract): return {"reused": False, "reason": "source_contract_changed"}
    legacy = private_suite(cfg)
    if group == "craft_completed_map":
        import craft_mapping_completion
        enriched = craft_mapping_completion.enriched_cases([case], include_conditional=True)[0]
        result = read_json(old_task / "method_result.json")
        if enriched.get("pytorch_api") != result.get("method_target_api"):
            return {"reused": False, "reason": "craft_pair_changed"}
        old_docs_path = Path(campaign["config"]["group_configs"][group]["documentation"].replace("exp:", str(EXP)+"/"))
        new_docs = read_json(path(cfg["group_configs"][group]["documentation"]))["apis"]
        old_docs = read_json(old_docs_path)["apis"]
        if any(new_docs.get(api) != old_docs.get(api) for api in (case["tf_api"],enriched.get("pytorch_api"))):
            return {"reused":False,"reason":"craft_pair_documentation_changed"}
        compatibility = digest(dict(pair=enriched.get("pytorch_api"), contract=contract, generation={k:cfg["_generation"].get(k) for k in generation_fields}))
    else:
        adapter = legacy._adapter(group, cfg["group_configs"][group])
        source = Path(case["source_code_path"]).read_text(encoding="utf-8")
        result = read_json(old_task / "method_result.json")
        if result["status"] == "screened_out":
            current = adapter.screen(source, case["tf_api"])
            if digest(current) != digest(result["screening"]): return {"reused": False, "reason": "screening_changed"}
            compatibility = digest(current)
        else:
            messages = adapter.build_messages(source, contract, case["tf_api"])
            if digest(messages) != digest(result.get("messages")): return {"reused": False, "reason": "per_api_generation_context_changed"}
            compatibility = digest(messages)
    reviews_path = p1 / "reviews.csv"
    adjudication_path=p1/"adjudications.json"
    provenance = dict(kind="p1_reference", pilot=str(p1), record_path=str(record_path), audit_path=str(audit_path),
                      compatibility_sha256=compatibility, source_contract_sha256=digest(contract), review_id=read_json(audit_path)["review_id"],
                      reviews_path=str(reviews_path) if reviews_path.is_file() else None,
                      adjudications_path=str(adjudication_path) if adjudication_path.is_file() else None,
                      no_outcome_based_selection=True, generation_configuration_equal=True)
    finish_task(task, record_path, audit_path, provenance=provenance, extra_files=[p for p in (reviews_path,adjudication_path) if p.is_file()])
    return dict(reused=True, provenance=provenance, executable=record["executable"])


def prefill_pilot(cfg,run,cases):
    if cfg["reuse_pilot"] is None:
        result = dict(created_utc=utc_now(), expected_tasks=0, compatible_references=0,
                      real_http_requests=0, tasks=[])
        atomic(Path(run) / "pilot_reuse_report.json", result)
        return result
    pilot=read_json(path(cfg["reuse_pilot"])/"campaign.json")
    wanted=set(pilot["case_ids"]); report=[]
    for index,case in enumerate(cases):
        if case["case_id"] not in wanted:continue
        for group in GROUPS:
            task=task_dir(run,index,group)
            if terminal_valid(task):
                t=read_json(task/"terminal.json")
                result={"reused":t.get("provenance",{}).get("kind")=="p1_reference"}
            else:
                task.mkdir(parents=True,exist_ok=True)
                result=p1_reuse(cfg,case,group,task)
                atomic(task/"reuse_checked.json",result)
            report.append(dict(case_id=case["case_id"],group=group,**result))
    result=dict(created_utc=utc_now(),expected_tasks=len(wanted)*3,compatible_references=sum(r["reused"] for r in report),
                real_http_requests=0,tasks=report)
    atomic(Path(run)/"pilot_reuse_report.json",result)
    return result


def ensure_bootstrap(cfg,run,campaign):
    """Recover a crash between campaign publication and auxiliary state files."""
    run=Path(run);cases=campaign["cases"]
    for case in cases:
        if not fixture_ok(case):raise RuntimeError("Bootstrap source fixtures differ from campaign")
    expected={c["case_id"]:build_source_intent_contract(c) for c in cases}
    cards=run/"source_intent_contracts.json"
    if cards.exists():
        if digest(read_json(cards))!=digest(expected):raise RuntimeError("Frozen source intent contracts changed")
    else:atomic(cards,expected)
    requests=list(run.glob("t/*/*/a/*/requests/*.json"))
    budget_path=run/"budget.json"
    if not budget_path.exists():
        if requests:raise RuntimeError("Budget state missing after durable requests; reconciliation required, never reset to zero")
        atomic(budget_path,dict(http_limit=cfg["campaign_max_http_attempts"],token_limit=cfg["campaign_max_accounted_tokens"],http_reserved=0,tokens_reserved=0,reservations={}))
    else:
        b=read_json(budget_path)
        if b["http_reserved"]<len(requests) or b["tokens_reserved"]<sum(read_json(p)["reserved_accounted_tokens"] for p in requests):
            raise RuntimeError("Budget reservations do not account for durable requests")
    if not (run/"source_exclusions.json").exists():
        sources=read_json(path(cfg["source_cases"]))
        wanted={c["case_id"] for c in cases}
        atomic(run/"source_exclusions.json",[c for c in sources if c["case_id"] not in wanted])
    return prefill_pilot(cfg,run,cases)


class Heartbeat:
    def __init__(self,run,interval=15):
        self.run=Path(run);self.interval=interval;self.stop_event=threading.Event();self.guard=threading.Lock()
        self.state={"pid":os.getpid(),"state":"initializing","current_batch":None,"active_tasks":{}}
        self.thread=None
    def write(self):
        with self.guard:value=copy.deepcopy(self.state)
        atomic(self.run/"heartbeat.json",dict(updated_utc=utc_now(),**value))
    def start(self):
        self.state["state"]="running";self.write()
        def loop():
            while not self.stop_event.wait(self.interval):self.write()
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start()
    def batch(self,index):
        with self.guard:self.state["current_batch"]=index
    def task(self,case_id,group,active):
        with self.guard:
            key=case_id+"/"+group
            if active:self.state["active_tasks"][key]={"case_id":case_id,"group":group,"started_utc":utc_now()}
            else:self.state["active_tasks"].pop(key,None)
    def finish(self):
        if self.thread is None:return
        self.stop_event.set();self.thread.join(timeout=2)
        with self.guard:self.state["state"]="coordinator_stopped";self.state["active_tasks"]={}
        self.write()


def one_task(cfg, run, index, case, group):
    task = task_dir(run, index, group); task.mkdir(parents=True, exist_ok=True)
    if terminal_valid(task): return "skipped_terminal"
    if worker_active(task):
        event(run,"task_pending_live_worker",case_id=case["case_id"],group=group)
        return "pending_live_worker"
    if unresolved_requests(task):
        atomic(task / "status.json", dict(state="pending_reconciliation", case_id=case["case_id"], group=group))
        event(run, "task_pending_unknown_request", case_id=case["case_id"], group=group)
        return "pending_reconciliation"
    if not (task / "reuse_checked.json").exists():
        reuse = p1_reuse(cfg, case, group, task)
        atomic(task / "reuse_checked.json", reuse)
        if reuse["reused"]:
            event(run, "pilot_task_referenced", case_id=case["case_id"], group=group)
            return "reused"
    # If the coordinator died after a method result was durable, finish it without
    # invoking another generation. Prefer the latest complete attempt.
    previous = sorted((task / "a").glob("*/method_result.json"), reverse=True)
    output = None
    for p in previous:
        if read_json(p).get("status") in TERMINAL: output = p.parent; break
    if output is None:
        attempts = list((task / "a").glob("*"))
        output = task / "a" / f"{len(attempts)+1:03d}"
        output.mkdir(parents=True)
        atomic(output / "case.json", private_suite(cfg).source_only_case(case))
        atomic(output/"attempt.json",dict(created_utc=utc_now(),attempt_number=len(attempts)+1,case_id=case["case_id"],group=group,state="started"))
        atomic(task / "status.json", dict(state="running", attempt=str(output), case_id=case["case_id"], group=group))
        event(run, "task_attempt_started", case_id=case["case_id"], group=group, attempt=str(output))
        generation = cfg["_generation"]; legacy = private_suite(cfg)
        command = [generation["method_python"], "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker", group,
                   "--case", str(output / "case.json"), "--output", str(output), "--run", str(run), "--config", cfg["_file"]]
        budget = dict(remaining_http=cfg.get("per_task_http_attempts", 14), remaining_tokens=cfg.get("per_task_accounted_tokens", 1000000))
        try:
            state = launch_worker(command, output, legacy.method_environment(case["seed"], generation, budget),cfg.get("method_timeout_seconds",720))
        except BaseException:
            atomic(task / "status.json", dict(state="pending_interrupted", case_id=case["case_id"], group=group))
            raise
        atomic(output / "worker_state.json", state)
        atomic(output/"attempt_outcome.json",dict(created_utc=utc_now(),worker_state=state,method_result_present=(output/"method_result.json").is_file()))
    else:
        state = read_json(output / "worker_state.json") if (output / "worker_state.json").is_file() else {"returncode": 0, "recovered_durable_method_result": True}
    result_path = output / "method_result.json"
    result = read_json(result_path) if result_path.exists() else {"status": "method_worker_error"}
    if state.get("timed_out") or state.get("returncode", 0) != 0 or result.get("status") not in TERMINAL:
        pending = "pending_reconciliation" if unresolved_requests(task) else "pending_provider_pause" if (Path(run)/"provider_pause.json").exists() else "pending_infrastructure"
        atomic(task / "status.json", dict(state=pending, case_id=case["case_id"], group=group, last_method_status=result.get("status"), attempt=str(output)))
        event(run, "task_pending", case_id=case["case_id"], group=group, reason=pending, method_status=result.get("status"))
        return pending
    if (output/"record.json").is_file() and (output/"audit.json").is_file():
        finish_task(task,output/"record.json",output/"audit.json",extra_files=[result_path])
        return "recovered_terminal"
    # execute_target is independently recoverable; a crash here costs no LLM call.
    target = result.get("target_code_path")
    if result.get("executable") and not target:
        atomic(task/"status.json",dict(state="pending_export_failure",case_id=case["case_id"],group=group,attempt=str(output)))
        event(run,"task_pending_export_failure",case_id=case["case_id"],group=group)
        return "pending_export_failure"
    execution_path = output / "execution_result.json"
    if execution_path.is_file():
        execution = read_json(execution_path)
        if execution.get("reason") == "not_started": execution_path = output / "unusable_execution.json"
    if not execution_path.is_file():
        replay_index = len(list(output.glob("exec*")))
        execution = execute_target(Path(target).read_text(encoding="utf-8"), output / f"exec{replay_index}",
            python_executable=cfg["_generation"]["method_python"], timeout_seconds=cfg["_generation"]["execution_timeout_seconds"],
            seed=case["seed"], expected_api=result.get("method_target_api")) if target else dict(executable=False, reason=result["status"])
        atomic(output / "execution_result.json", execution)
    record = dict(case_id=case["case_id"], group=group, method=group, algorithm="craft" if group == GROUPS[0] else "crossprobe",
                  terminal=True, status=result["status"], executable=execution["executable"], execution=execution,
                  target_code_path=target, method_result_path=str(result_path), generation_model=cfg["_generation"]["model"])
    audit = build_audit_record(case, group, execution, target); audit["group"] = group
    atomic(output / "record.json", record); atomic(output / "audit.json", audit)
    finish_task(task, output / "record.json", output / "audit.json", extra_files=[result_path])
    event(run, "task_terminal", case_id=case["case_id"], group=group, executable=record["executable"], method_status=record["status"])
    return "terminal"


def collected(run, campaign):
    records, audits, reused_reviews = [], [], []
    review_sources = set()
    for index, case in enumerate(campaign["cases"]):
        for group in GROUPS:
            task = task_dir(run, index, group)
            if terminal_valid(task):
                t = read_json(task / "terminal.json")
                records.append(read_json(t["record_path"])); audits.append(read_json(t["audit_path"]))
                p = t.get("provenance", {}).get("reviews_path")
                if p: review_sources.add(p)
    known = {a["review_id"] for a in audits}
    for p in review_sources:
        reused_reviews.extend(r for r in read_review_csv(p) if r["review_id"] in known)
    own = Path(run) / "reviews.csv"
    if own.is_file(): reused_reviews.extend(read_review_csv(own))
    unique = {}
    for review in reused_reviews:
        key=(review["review_id"],review["reviewer"])
        if key in unique and digest(unique[key]) != digest(review): raise RuntimeError("Conflicting duplicate intent review")
        unique[key]=review
    return records, audits, list(unique.values())


def collected_adjudications(run,campaign,audits=None):
    if audits is None:audits=collected(run,campaign)[1]
    run=Path(run);sources=set();own=run/"adjudications.json"
    if own.is_file():sources.add(str(own))
    for index,case in enumerate(campaign["cases"]):
        for group in GROUPS:
            terminal=task_dir(run,index,group)/"terminal.json"
            if terminal.is_file():
                value=read_json(terminal);reference=value.get("provenance",{}).get("adjudications_path")
                if reference:sources.add(reference)
    known={a["review_id"] for a in audits};unique={}
    for source in sources:
        for row in read_json(source):
            if row["review_id"] not in known:continue
            key=row["review_id"]
            if key in unique and digest(unique[key])!=digest(row):raise RuntimeError("Conflicting duplicate adjudication")
            unique[key]=row
    return list(unique.values())


def summarize(run, *, batch=None):
    run = Path(run); campaign = read_json(run / "campaign.json")
    records, audits, reviews = collected(run, campaign)
    ids = [c["case_id"] for c in campaign["cases"]]
    done = {cid for cid in ids if all(any(r["case_id"] == cid and r["group"] == g for r in records) for g in GROUPS)}
    paired_records = [r for r in records if r["case_id"] in done]
    paired_audits = [a for a in audits if a["case_id"] in done]
    selected = {a["review_id"] for a in paired_audits}
    adjudications=collected_adjudications(run,campaign,paired_audits)
    finalized = finalize_audits(paired_audits, [r for r in reviews if r["review_id"] in selected], minimum_reviewers=2,adjudications=adjudications)
    metrics = summarize_metrics(paired_records, finalized, expected_case_ids=sorted(done)) if done else {}
    for item in metrics.values():
        if not item["intent_review_complete"]: item["P_provisional"] = item["P"]; item["P"] = None; item["intent_preserving_executable_rate"] = None
    result = dict(created_utc=utc_now(), phase="full", groups=GROUPS, eligible_source_N=len(ids), source_universe_N=1053,
        source_excluded_N=1053-len(ids), complete_paired_N=len(done), pending_case_N=len(ids)-len(done),
        completed_task_count=len(records), expected_task_count=len(ids)*3, campaign_complete=len(records)==len(ids)*3,
        metrics_on_complete_paired_cases_only=metrics, P_pending_is_not_final=True)
    result["provider_paused"]=(run/"provider_pause.json").exists()
    if result["provider_paused"]:result["provider_pause"]=read_json(run/"provider_pause.json")
    atomic(run / "summary.json", result)
    atomic(run / "audits_finalized.json", finalized)
    atomic(run / "records_all.json", records)
    atomic(run / "audits_all.json", audits)
    temporary=run/"reviews_template.csv.tmp"
    export_audit_csv(audits,temporary,blind=False)
    os.replace(temporary,run/"reviews_template.csv")
    atomic(run / "progress.json", dict(created_utc=utc_now(), **{k:result[k] for k in ("eligible_source_N","complete_paired_N","pending_case_N","completed_task_count","expected_task_count","campaign_complete")}))
    if batch is not None: atomic(run / "batches" / f"{batch:03d}.json", result)
    csv_tmp=run/"adapter_record.csv.tmp"
    with csv_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["case_id", "group", "status", "executable", "target_code_path", "method_result_path"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(records)
        handle.flush();os.fsync(handle.fileno())
    os.replace(csv_tmp,run/"adapter_record.csv")
    return result


def run_directory(run_name):
    if not run_name or Path(run_name).name!=run_name or any(c in run_name for c in "/\\:") or run_name in {".",".."}:
        raise ValueError("Run name must be a short child name")
    run=ROOT/"results"/run_name
    longest=run/"t/0000/cf/a/001/method_artifacts/tfpt-0000000000000000/migration_00_target.npz.tmp"
    if os.name=="nt" and len(str(longest))>=255:raise ValueError("Run name exceeds safe native Windows artifact path length")
    return run


def execute(cfg_file=None, run_name="f1", *, resume=False, max_batches=None,clear_pause=False):
    with FileLock(ROOT/"results/.coordinator.lock",timeout=0):
        heartbeat=Heartbeat(ROOT/"results"/run_name)
        try:return _execute_impl(cfg_file,run_name,resume=resume,max_batches=max_batches,heartbeat=heartbeat,clear_pause=clear_pause)
        finally:heartbeat.finish()


def _execute_impl(cfg_file=None, run_name="f1", *, resume=False, max_batches=None,heartbeat=None,clear_pause=False):
    cfg = config(cfg_file)
    if not os.environ.get(cfg["_generation"]["key_environment"]):raise RuntimeError("Missing experiment-specific credential environment; no command-line/file credential is accepted")
    run = run_directory(run_name)
    if run.exists() and not resume: raise FileExistsError("Use --resume for existing full run")
    if not run.exists():
        stamp = read_json(ROOT / "results/preparation/verification.json")
        if not stamp["passed"]: raise RuntimeError("Full preparation/implementation verification is incomplete")
        assert_lock(stamp["artifact_lock"]); assert_lock(stamp["implementation_lock"])
        sources, cases = cohort(cfg)
        run.mkdir(parents=True)
        atomic(run / "campaign.json", dict(created_utc=utc_now(), phase="full", groups=GROUPS, cases=cases,
            source_universe_count=len(sources), source_exclusion_count=len(sources)-len(cases),
            artifact_lock=stamp["artifact_lock"], implementation_lock=stamp["implementation_lock"], generation=cfg["_generation"], config_file=cfg["_file"]))
        atomic(run / "source_exclusions.json", [c for c in sources if c not in cases])
        atomic(run / "source_intent_contracts.json",{c["case_id"]:build_source_intent_contract(c) for c in cases})
        atomic(run / "budget.json", dict(http_limit=cfg["campaign_max_http_attempts"], token_limit=cfg["campaign_max_accounted_tokens"], http_reserved=0, tokens_reserved=0, reservations={}))
    campaign = read_json(run / "campaign.json")
    assert_lock(campaign["artifact_lock"]); assert_lock(campaign["implementation_lock"])
    cases = campaign["cases"]
    if clear_pause:clear_provider_pause(run)
    reuse=ensure_bootstrap(cfg,run,campaign)
    event(run,"pilot_references_prepopulated",compatible_references=reuse["compatible_references"],expected_tasks=reuse["expected_tasks"])
    live=[str(p.parent) for p in run.glob("t/*/*/.worker.lock") if worker_active(p.parent)]
    if live:
        event(run,"resume_deferred_live_workers",tasks=live)
        return summarize(run)
    if heartbeat:heartbeat.start()
    event(run, "coordinator_resumed" if resume else "campaign_started", source_eligible=len(cases), groups=GROUPS)
    processed = 0
    for start in range(0, len(cases), 50):
        if (run/"provider_pause.json").exists():
            event(run,"coordinator_provider_pause",resume_requires="--clear-provider-pause")
            return summarize(run)
        if max_batches is not None and processed >= max_batches: break
        batch = start // 50
        if heartbeat:heartbeat.batch(batch)
        batch_cases = list(enumerate(cases[start:start+50], start))
        if all(terminal_valid(task_dir(run, i, g)) for i,c in batch_cases for g in GROUPS): continue
        assert_lock(campaign["artifact_lock"])
        def one_case(item):
            index, case = item
            if (run/"provider_pause.json").exists():return
            if not fixture_ok(case): raise RuntimeError("Frozen source changed before task dispatch")
            shift = index % 3
            for group in GROUPS[shift:]+GROUPS[:shift]:
                if (run/"provider_pause.json").exists():break
                if heartbeat:heartbeat.task(case["case_id"],group,True)
                try: one_task(cfg, run, index, case, group)
                except Exception as exc:
                    task=task_dir(run,index,group)
                    atomic(task/"status.json",dict(state="pending_engineering",case_id=case["case_id"],group=group,error_type=type(exc).__name__))
                    event(run,"task_pending_engineering",case_id=case["case_id"],group=group,error_type=type(exc).__name__)
                finally:
                    if heartbeat:heartbeat.task(case["case_id"],group,False)
        event(run, "batch_started", batch=batch, case_count=len(batch_cases))
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(one_case, item) for item in batch_cases]
                completed_in_batch=0
                for future in as_completed(futures):
                    future.result()
                    completed_in_batch+=1
                    if completed_in_batch%5==0:summarize(run)
                    if (run/"provider_pause.json").exists():
                        for queued in futures:queued.cancel()
                        break
        except BaseException as exc:
            event(run, "coordinator_interrupted", batch=batch, error_type=type(exc).__name__)
            summarize(run)
            raise
        result = summarize(run, batch=batch); processed += 1
        event(run, "batch_finished", batch=batch, complete_paired_N=result["complete_paired_N"], pending_case_N=result["pending_case_N"])
        if result["provider_paused"]:return result
    return summarize(run)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--config", default=str(ROOT / "configs/full.json"))
    p.add_argument("--phase", choices=("verify", "run", "summarize"))
    p.add_argument("--run-name", default="f1"); p.add_argument("--resume", action="store_true")
    p.add_argument("--max-batches", type=int)
    p.add_argument("--clear-provider-pause",action="store_true",help="Explicitly archive/clear a provider availability pause after restoring service; never resolves unknown task requests")
    p.add_argument("--worker", choices=GROUPS); p.add_argument("--case"); p.add_argument("--output"); p.add_argument("--run")
    a = p.parse_args()
    if a.clear_provider_pause and a.phase!="run":p.error("--clear-provider-pause requires --phase run")
    if a.worker:
        worker(a.case, a.worker, a.output, a.run, a.config); return 0
    if a.phase == "verify": result = verify(a.config)
    elif a.phase == "run": result = execute(a.config, a.run_name, resume=a.resume, max_batches=a.max_batches,clear_pause=a.clear_provider_pause)
    elif a.phase == "summarize": result = summarize(run_directory(a.run_name))
    else: p.error("--phase or --worker required")
    print(json.dumps(result if a.phase != "verify" else {"passed": result["passed"], "checks":result["checks"], "errors":result["errors"]}, ensure_ascii=False, indent=2))
    return 0 if result.get("passed", True) else 2


if __name__ == "__main__": raise SystemExit(main())
