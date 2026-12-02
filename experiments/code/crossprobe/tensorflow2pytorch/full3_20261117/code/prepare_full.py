"""Resume-safe common-source preparation for the frozen 1,053 CRAFT seeds.

Materialization is serial because the native generator resets global RNGs.
Only independent source-program subprocesses run concurrently.  No model calls,
target mappings, target execution outcomes, or old artifact writes are involved.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

FULL_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = FULL_ROOT.parent
sys.path.insert(0, str(EXPERIMENT / "code"))
import prepare_data as native_prepare

FIXTURES = {
    "source_code_path": "source_sha256",
    "source_inputs_path": "source_inputs_sha256",
    "frozen_case_path": "frozen_case_sha256",
    "inputs_path": "inputs_sha256",
}
TERMINAL_STATUSES = {"eligible", "expected_source_error", "source_failed", "source_timeout", "fixture_error"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def append_event(path, event):
    with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush(); os.fsync(stream.fileno())


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True  # conservatively do not remove a possibly live lock
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class PreparationLock:
    def __init__(self, path): self.path = Path(path)
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    previous = json.loads(self.path.read_text(encoding="utf-8"))
                except (ValueError, OSError) as exc:
                    raise RuntimeError("Preparation lock is malformed; do not run concurrently") from exc
                if _pid_alive(int(previous.get("pid", -1))):
                    raise RuntimeError("Another preparation process is active")
                self.path.unlink()  # checked stale exact lock, no recursive deletion
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({"pid":os.getpid(),"started_unix":time.time()}, stream)
                stream.flush();os.fsync(stream.fileno())
            return self
        raise RuntimeError("Could not acquire preparation lock")
    def __exit__(self, *_):
        self.path.unlink(missing_ok=True)


def fixture_evidence(case, require_all=False):
    files, missing = {}, []
    for path_key, expected_key in FIXTURES.items():
        value = case.get(path_key)
        if not value or not Path(value).is_file():
            missing.append(path_key)
            continue
        actual = sha256(value)
        if case.get(expected_key) and case[expected_key] != actual:
            raise ValueError("Frozen fixture hash mismatch: " + str(value))
        files[path_key] = {"path":str(Path(value).resolve()),"sha256":actual}
    if require_all and missing:
        raise ValueError("Eligible/reused case is missing fixture(s): " + ", ".join(missing))
    return files, missing


def validate_state(record, original):
    if not record.get("terminal") or record.get("original_descriptor_sha256") != canonical_hash(original):
        raise ValueError("Completed state does not match frozen source descriptor")
    case = record["case"]
    for key in ["case_id", "tf_api", "seed", "seed_index", "original_case", "flat_case", "pytorch_api"]:
        if case.get(key) != original.get(key):
            raise ValueError("Completed source case changed original field: " + key)
    for entry in record["fixture_evidence"].values():
        if not Path(entry["path"]).is_file() or sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("Completed fixture changed since preparation: " + entry["path"])
    files, missing = fixture_evidence(case, require_all=case["source_preflight"]["status"] == "eligible")
    if set(files) != set(record["fixture_evidence"]) or missing != record["missing_fixture_fields"]:
        raise ValueError("Completed fixture set changed since preparation")
    return case


def _read_corpus(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({case["case_id"] for case in rows}) != len(rows):
        raise ValueError("Source universe contains duplicate case IDs")
    return rows


def _freeze_basis(full_root, corpus_path, pilot_path, timeout):
    archive = full_root / "archive";archive.mkdir(parents=True, exist_ok=True)
    frozen = archive / "all_cases.original.jsonl"
    if frozen.exists():
        if sha256(frozen) != sha256(corpus_path):
            raise ValueError("Source corpus changed after preparation basis was frozen")
    else:
        shutil.copy2(corpus_path, frozen)
    lock = {"schema_version":1,"corpus_path":str(Path(corpus_path).resolve()),
            "corpus_sha256":sha256(frozen),"native_prepare_path":str(Path(native_prepare.__file__).resolve()),
            "native_prepare_sha256":sha256(native_prepare.__file__),
            "pilot_manifest_path":str(Path(pilot_path).resolve()),"pilot_manifest_sha256":sha256(pilot_path),
            "python_executable":str(Path(sys.executable).resolve()),"source_timeout_seconds":timeout,
            "max_elements_per_tensor":native_prepare.MAX_ELEMENTS,
            "max_total_elements":native_prepare.MAX_TOTAL_ELEMENTS,
            "target_outcomes_used":False,"source_materialization_is_serial":True}
    path = full_root / "data/preparation_basis.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != lock:
            raise ValueError("Preparation basis changed; start a new source preparation directory")
    else:
        atomic_json(path, lock)
    return _read_corpus(frozen), lock


def _commit(full_root, case, original, origin, records):
    status = case.get("source_preflight", {}).get("status")
    if status not in TERMINAL_STATUSES:
        raise ValueError("Source case lacks a terminal source disposition: " + str(status))
    files, missing = fixture_evidence(case, require_all=status == "eligible" or origin == "reused_pilot")
    record = {"schema_version":1,"terminal":True,"case":case,
        "original_descriptor_sha256":canonical_hash(original),"fixture_evidence":files,
        "missing_fixture_fields":missing,"preparation_provenance":{"origin":origin,
            "source_only":True,"target_outcomes_used":False}}
    validate_state(record, original)
    state_path = full_root / "state/cases" / (case["case_id"] + ".json")
    atomic_json(state_path, record)
    records[case["case_id"]] = record
    append_event(full_root / "state/events.jsonl", {"event":"source_case_committed",
        "case_id":case["case_id"],"status":status,"origin":origin,
        "state_sha256":sha256(state_path)})


def publish(full_root, originals, records, basis, resumed=0):
    cases = [records[case["case_id"]]["case"] for case in originals if case["case_id"] in records]
    counts = Counter(case["source_preflight"]["status"] for case in cases)
    eligible = [case for case in cases if case["source_preflight"]["status"] == "eligible"]
    exclusions = [case for case in cases if case["source_preflight"]["status"] != "eligible"]
    pending = [case["case_id"] for case in originals if case["case_id"] not in records]
    reused = [case_id for case_id,record in records.items() if record["preparation_provenance"]["origin"] == "reused_pilot"]
    manifest = {"schema_version":1,"universe_count":len(originals),"completed_count":len(cases),
        "eligible_count":len(eligible),"excluded_count":len(exclusions),"pending_count":len(pending),
        "source_status_counts":dict(sorted(counts.items())),"pending_case_ids":pending,
        "all_sources_dispositioned":not pending,"denominator_is_source_only":True,
        "reused_pilot_case_ids":sorted(reused),"resumed_completed_cases":resumed,
        "fixture_error_count":counts.get("fixture_error",0),
        "fixture_errors_are_not_claimed_semantically_invalid":True,
        "source_eligibility_has_engineering_limitations":bool(counts.get("fixture_error",0)),
        "basis":basis,"provenance":{key:record["preparation_provenance"] for key,record in records.items()}}
    data = full_root / "data"
    for name,value in [("all_materialized.json",cases),("eligible_cases.json",eligible),
                       ("source_exclusions.json",exclusions),("manifest.json",manifest),
                       ("progress.json",{k:v for k,v in manifest.items() if k not in {"provenance","basis","pending_case_ids"}})]:
        atomic_json(data / name,value)
    return manifest


def run_preparation(full_root=FULL_ROOT, *, limit=50, batch_size=50, workers=4, timeout=60,
                    corpus_path=None, pilot_path=None, materializer=None, preflighter=None):
    """Prepare next ``limit`` new cases; None prepares all remaining sources.

    All verified pilot cases are reused before applying the new-case limit.
    Tests may supply deterministic source-only materializer/preflighter stubs.
    """
    full_root = Path(full_root).resolve()
    if batch_size <= 0 or workers <= 0 or timeout <= 0 or (limit is not None and limit < 0):
        raise ValueError("Invalid preparation bounds")
    corpus_path = Path(corpus_path or EXPERIMENT / "data/all_cases.jsonl")
    pilot_path = Path(pilot_path or EXPERIMENT / "data/pilot_materialized.json")
    materializer = materializer or native_prepare.materialize_case
    preflighter = preflighter or native_prepare.preflight_source
    (full_root / "state/cases").mkdir(parents=True, exist_ok=True)
    with PreparationLock(full_root / "state/preparation.lock"):
        originals,basis = _freeze_basis(full_root,corpus_path,pilot_path,timeout)
        lookup = {case["case_id"]:case for case in originals}
        records = {}
        for state_path in sorted((full_root / "state/cases").glob("*.json")):
            record = json.loads(state_path.read_text(encoding="utf-8"))
            case_id = record["case"]["case_id"]
            if case_id not in lookup or case_id in records:
                raise ValueError("Unknown or duplicate completed source state")
            validate_state(record,lookup[case_id]);records[case_id] = record
        resumed = len(records)
        pilots = json.loads(pilot_path.read_text(encoding="utf-8"))
        if isinstance(pilots,dict): pilots = pilots.get("cases",pilots.get("pilot_cases"))
        if not isinstance(pilots,list): raise ValueError("Pilot manifest must contain case dictionaries")
        for case in pilots:
            case_id = case["case_id"]
            if case_id not in lookup: raise ValueError("Pilot case outside frozen source universe")
            if case_id in records: continue
            if case.get("source_preflight",{}).get("status") != "eligible":
                raise ValueError("Pilot reuse requires its already eligible source case")
            _commit(full_root,copy.deepcopy(case),lookup[case_id],"reused_pilot",records)
        manifest = publish(full_root,originals,records,basis,resumed)
        pending = [case for case in originals if case["case_id"] not in records]
        if limit is not None: pending = pending[:limit]
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="source_preflight") as pool:
            for offset in range(0,len(pending),batch_size):
                futures = {}
                for original in pending[offset:offset+batch_size]:
                    directory = full_root / "data/c" / original["case_id"]
                    # Deliberately serial: native NumPy/TF/Torch RNGs are global.
                    case = materializer(copy.deepcopy(original),output_dir=directory,preflight=False)
                    if case.get("source_preflight",{}).get("status") == "fixture_error":
                        _commit(full_root,case,original,"new_source_fixture_error",records)
                        atomic_json(full_root / "data/progress.json",{"completed_count":len(records),"universe_count":len(originals),"last_case_id":case["case_id"]})
                    else:
                        futures[pool.submit(preflighter,case,timeout=timeout)] = original
                for future in as_completed(futures):
                    original = futures[future]
                    # Infrastructure/harness exceptions propagate; do not
                    # fabricate a semantically invalid-source disposition.
                    case = future.result()
                    _commit(full_root,case,original,"new_source_preflight",records)
                    atomic_json(full_root / "data/progress.json",{"completed_count":len(records),"universe_count":len(originals),"last_case_id":case["case_id"]})
                manifest = publish(full_root,originals,records,basis,resumed)
        return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=FULL_ROOT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit",type=int,default=50,help="Next N new cases (verified pilot12 reused separately)")
    group.add_argument("--all",action="store_true",help="Prepare all remaining source cases; no target/model execution")
    parser.add_argument("--batch-size",type=int,default=50)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--timeout",type=int,default=60)
    args = parser.parse_args()
    result = run_preparation(args.output_root,limit=None if args.all else args.limit,
        batch_size=args.batch_size,workers=args.workers,timeout=args.timeout)
    print(json.dumps({key:result[key] for key in ["universe_count","completed_count","eligible_count",
        "excluded_count","pending_count","source_status_counts","all_sources_dispositioned"]},ensure_ascii=False))


if __name__ == "__main__":main()
