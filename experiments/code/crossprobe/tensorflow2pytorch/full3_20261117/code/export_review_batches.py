"""Export actual pending intent evidence and merge independently authored reviews.

No model calls, target execution, generated semantic labels, or algorithm edits.
The full runner remains the authority for terminal-reference integrity and the
existing intent module remains the authority for the six review dimensions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "code"))
import run_full as runner
from intent import CHECKS, finalize_audits, read_review_csv, validate_review

REVIEW_FIELDS = ["review_id","reviewer","reviewer_kind","label",*CHECKS,"rationale","evidence_paths_json"]
CORE_REVIEW_FIELDS = {"review_id","reviewer","reviewer_kind","label","checklist","rationale","evidence_paths"}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def evidence_file(path, role, *, required=True):
    if not path or not Path(path).is_file():
        if required: raise ValueError("Missing actual review evidence: " + role + ": " + str(path))
        return {"role":role,"path":str(Path(path).resolve()) if path else None,"sha256":None,"available":False}
    path = Path(path).resolve()
    return {"role":role,"path":str(path),"sha256":sha(path),"available":True}


def _normal_review(review):
    """Same decision is idempotent even if evidence paths arrive reordered."""
    result = {key:copy.deepcopy(review.get(key)) for key in CORE_REVIEW_FIELDS}
    for key in ["review_id","reviewer","reviewer_kind","label","rationale"]:
        if isinstance(result[key],str): result[key] = result[key].strip()
    if isinstance(result["checklist"],dict):
        result["checklist"] = {key:value.strip() if isinstance(value,str) else value for key,value in result["checklist"].items()}
    if isinstance(result["evidence_paths"],list):
        result["evidence_paths"] = sorted({str(Path(path).resolve()) for path in result["evidence_paths"]})
    return result


def load_state(run):
    run = Path(run).resolve();campaign = read(run / "campaign.json")
    if tuple(campaign.get("groups",runner.GROUPS)) != tuple(runner.GROUPS):
        raise ValueError("Campaign groups differ from the frozen full runner")
    records,audits,reviews = runner.collected(run,campaign)
    adjudications = runner.collected_adjudications(run,campaign,audits) if hasattr(runner,"collected_adjudications") else []
    if len({a["review_id"] for a in audits}) != len(audits): raise ValueError("Duplicate actual audit ID")
    finalized = finalize_audits(audits,reviews,adjudications=adjudications,minimum_reviewers=2)
    return campaign,records,audits,reviews,adjudications,finalized


def _terminal_index(run,campaign):
    result = {}
    for index,case in enumerate(campaign["cases"]):
        for group in runner.GROUPS:
            task = runner.task_dir(run,index,group)
            if runner.terminal_valid(task):
                terminal = read(task / "terminal.json")
                audit = read(terminal["audit_path"])
                result[audit["review_id"]] = (index,group,task / "terminal.json",terminal)
    return result


def _case_evidence(case,contract,contract_file):
    files = []
    for field,hash_field in runner.FIXTURES:
        item = evidence_file(case.get(field),"source_fixture:"+field)
        expected = contract.get("fixture_hashes",{}).get(field)
        if expected != item["sha256"] or (case.get(hash_field) and case[hash_field] != item["sha256"]):
            raise ValueError("Source fixture differs from its original frozen intent card: " + field)
        files.append(item)
    return {"source_card_file":evidence_file(contract_file,"original_source_intent_contracts"),
            "source_card_key":case["case_id"],"source_card_sha256":runner.digest(contract),
            "source_card":contract,"four_fixtures":files}


def _target_evidence(audit,record,terminal_file,terminal):
    execution = record.get("execution",{})
    execution_file = audit.get("execution_path")
    if not execution_file and execution.get("output_dir"):
        execution_file = str(Path(execution["output_dir"]) / "execution.json")
    if execution_file and Path(execution_file).is_file():
        persisted = read(execution_file)
        execution = {**persisted,**execution}
    files = [evidence_file(terminal_file,"terminal_reference"),
             evidence_file(terminal["record_path"],"actual_terminal_record"),
             evidence_file(terminal["audit_path"],"actual_audit_record"),
             evidence_file(audit.get("target_code_path") or record.get("target_code_path"),"actual_selected_target"),
             evidence_file(execution.get("target_code_path"),"execution_normalized_target_copy"),
             evidence_file(audit.get("trace_path") or execution.get("trace_path"),"actual_execution_trace"),
             evidence_file(execution_file,"actual_execution_metadata"),
             evidence_file(execution.get("stdout_path"),"actual_execution_stdout"),
             evidence_file(execution.get("stderr_path"),"actual_execution_stderr")]
    for item in files[:]:
        path = Path(item["path"])
        if path.suffix == ".py" and path.with_suffix(".npz").is_file():
            files.append(evidence_file(path.with_suffix(".npz"),item["role"]+":tensor_storage"))
    if record.get("method_result_path"):
        files.append(evidence_file(record["method_result_path"],"method_result",required=False))
    return files


def export_batches(run, *, batch_size=50):
    """Write immutable snapshots grouped by original case position then source API."""
    if batch_size <= 0: raise ValueError("batch_size must be positive")
    run = Path(run).resolve()
    with runner.FileLock(run / ".reviews.lock"):
        campaign,records,audits,reviews,adjudications,finalized = load_state(run)
        terminal_by_id = _terminal_index(run,campaign)
        record_by_pair = {(r["case_id"],r["group"]):r for r in records}
        case_by_id = {case["case_id"]:case for case in campaign["cases"]}
        cards_file = run / "source_intent_contracts.json";cards = read(cards_file)
        pending = [a for a in finalized if a.get("executable") and a.get("audit_required")
                   and a.get("review_status") in {"pending","disagreement"}]
        groups = defaultdict(list);all_evidence = {}
        for audit in pending:
            index,group,terminal_file,terminal = terminal_by_id[audit["review_id"]]
            if audit.get("group",audit["method"]) != group:
                raise ValueError("Audit/group identity does not match terminal reference")
            case = case_by_id[audit["case_id"]];card = cards[case["case_id"]]
            if card.get("case_id") != case["case_id"] or card.get("source_api") != case["tf_api"]:
                raise ValueError("Source card identity mismatch")
            source = _case_evidence(case,card,cards_file)
            target = _target_evidence(audit,record_by_pair[(case["case_id"],group)],terminal_file,terminal)
            row = {"review_id":audit["review_id"],"case_id":case["case_id"],"case_index":index,
                "group":group,"method":audit["method"],"source_api":case["tf_api"],
                "review_status":audit["review_status"],"existing_reviewer_ids":sorted(r["reviewer"] for r in audit.get("reviewers",[])),
                "existing_review_count":len(audit.get("reviewers",[])),"source":source,"target_evidence":target,
                "terminal_provenance":terminal.get("provenance",{}),
                "automatically_assigned_semantic_label":False}
            groups[(index//batch_size,case["tf_api"])].append(row)
            for item in source["four_fixtures"]+[source["source_card_file"]]+target:
                if item.get("available"): all_evidence[item["path"]] = item["sha256"]
        verifier = {"tool_path":str(Path(__file__).resolve()),"tool_sha256":sha(__file__),
            "runner_sha256":sha(runner.__file__),"intent_sha256":sha(sys.modules[finalize_audits.__module__].__file__),
            "campaign_sha256":sha(run/"campaign.json"),"automatic_semantic_labels":False,
            "target_programs_executed":False,"llm_calls":0,"existing_reviewer_labels_exported":False}
        identity = {"verifier":verifier,"batch_size":batch_size,"entries":{str(k):v for k,v in groups.items()},
            "terminal_snapshot":{key:sha(value[2]) for key,value in terminal_by_id.items()},
            "finalization_states":[{"review_id":a["review_id"],"review_status":a["review_status"],
                "reviewer_ids":sorted(r["reviewer"] for r in a.get("reviewers",[]))} for a in finalized]}
        snapshot_id = runner.digest(identity)[:20]
        output = run / "review_batches/exports" / snapshot_id
        if (output / "manifest.json").is_file():
            manifest = read(output/"manifest.json")
            for path,expected in manifest["export_file_lock"].items():
                if sha(path) != expected: raise ValueError("Existing review export snapshot was modified")
            runner.atomic(run/"review_batches/latest_export.json",{"snapshot_id":snapshot_id,"manifest_path":str(output/"manifest.json")})
            return manifest
        output.mkdir(parents=True,exist_ok=False)
        exported = []
        for (batch,api),rows in sorted(groups.items()):
            slug = re.sub(r"[^A-Za-z0-9_.-]","_",api)+"_"+hashlib.sha256(api.encode()).hexdigest()[:8]
            directory = output / f"batch_{batch:03d}" / slug
            bundle_path = directory / "evidence_bundle.json"
            bundle = {"schema_version":1,"batch_index":batch,"batch_size_source_cases":batch_size,
                "source_case_index_range":[batch*batch_size,min((batch+1)*batch_size,len(campaign["cases"]))-1],
                "source_api":api,"group_identifiers":list(runner.GROUPS),"entries":rows,
                "six_checklist_dimensions":list(CHECKS),"instructions":
                "Read each original source card, frozen inputs, target code and actual trace. Author each six-item decision independently. No template field is a semantic verdict; output equality alone is insufficient.",
                "verifier":verifier}
            runner.atomic(bundle_path,bundle)
            templates = [{"review_id":row["review_id"],"case_id":row["case_id"],"group":row["group"],
                "reviewer":"","reviewer_kind":"","label":None,"checklist":{check:None for check in CHECKS},
                "rationale":"","evidence_paths":[],"evidence_bundle_path":str(bundle_path),
                "evidence_bundle_sha256":sha(bundle_path)} for row in rows]
            runner.atomic(directory/"reviews_to_fill.json",templates)
            exported.append({"batch_index":batch,"source_api":api,"review_count":len(rows),
                "case_ids":sorted({row["case_id"] for row in rows}),"bundle_path":str(bundle_path),
                "template_path":str(directory/"reviews_to_fill.json")})
        export_lock = {str(path.resolve()):sha(path) for path in sorted(output.rglob("*.json"))}
        complete_reused = [a["review_id"] for a in finalized if a.get("executable") and a.get("review_status") in {"agreed","adjudicated"}
            and terminal_by_id[a["review_id"]][3].get("provenance",{}).get("kind") == "p1_reference"]
        manifest = {"schema_version":1,"snapshot_id":snapshot_id,"run":str(run),"batch_size":batch_size,
            "pending_executable_review_count":len(pending),"pending_source_case_count":len({a["case_id"] for a in pending}),
            "pending_review_ids":[a["review_id"] for a in pending],"completed_reused_p1_review_ids_skipped":sorted(complete_reused),
            "bundles":exported,"evidence_lock":all_evidence,"export_file_lock":export_lock,"verifier":verifier}
        runner.atomic(output/"manifest.json",manifest)
        runner.atomic(run/"review_batches/latest_export.json",{"snapshot_id":snapshot_id,"manifest_path":str(output/"manifest.json")})
        return manifest


def _verify_incoming(review,audit):
    normalized = _normal_review(review);validate_review(normalized,check_evidence_files=True)
    if not audit.get("executable") or not audit.get("audit_required"):
        raise ValueError("Do not assign intent reviews to a non-executable target")
    required = {str(Path(audit[key]).resolve()) for key in ["source_code_path","target_code_path","trace_path"] if audit.get(key)}
    if len(required) != 3 or not required.issubset(set(normalized["evidence_paths"])):
        raise ValueError("Review must cite its actual source program, selected target and execution trace")
    bundle = review.get("evidence_bundle_path")
    if bundle:
        if not review.get("evidence_bundle_sha256") or sha(bundle) != review["evidence_bundle_sha256"]:
            raise ValueError("Review evidence bundle hash mismatch")
        entries = read(bundle).get("entries",[])
        entry = next((row for row in entries if row["review_id"] == normalized["review_id"]),None)
        if not entry: raise ValueError("Review ID is not present in its cited evidence bundle")
        for item in entry["source"]["four_fixtures"]+[entry["source"]["source_card_file"]]+entry["target_evidence"]:
            if item.get("available") and sha(item["path"]) != item["sha256"]:
                raise ValueError("Evidence changed after review export: "+item["path"])
    return normalized


def _write_reviews_csv(path, existing_rows, fields, incoming):
    columns = list(fields)
    for field in REVIEW_FIELDS:
        if field not in columns: columns.append(field)
    if any(set(original)-CORE_REVIEW_FIELDS for _,original in incoming) and "review_metadata_json" not in columns:
        columns.append("review_metadata_json")
    rows = list(existing_rows)
    for normalized,original in incoming:
        row = {key:normalized[key] for key in ["review_id","reviewer","reviewer_kind","label","rationale"]}
        row.update(normalized["checklist"])
        row["evidence_paths_json"] = json.dumps(normalized["evidence_paths"],ensure_ascii=False)
        extra = {key:value for key,value in original.items() if key not in CORE_REVIEW_FIELDS}
        if extra: row["review_metadata_json"] = json.dumps(extra,ensure_ascii=False,sort_keys=True)
        rows.append(row)
    temporary = path.with_name(path.name+"."+uuid.uuid4().hex[:6]+".tmp")
    with temporary.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
        stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def merge_reviews(run, decisions, *, adjudication=False):
    """Validate authored decisions, append without losing rows or custom metadata."""
    run=Path(run).resolve()
    if isinstance(decisions,(str,Path)):
        source_path=Path(decisions).resolve();incoming=read(source_path);source_hash=sha(source_path)
    else:
        source_path=None;incoming=copy.deepcopy(decisions);source_hash=runner.digest(incoming)
    if isinstance(incoming,dict): incoming=incoming.get("reviews",incoming.get("adjudications"))
    if not isinstance(incoming,list): raise ValueError("Review input must be a list or a reviews/adjudications object")
    with runner.FileLock(run/".reviews.lock"):
        campaign,records,audits,reviews,adjudications,finalized=load_state(run)
        audit_by_id={a["review_id"]:a for a in audits}
        known={((r["review_id"]) if adjudication else (r["review_id"],r["reviewer"])):_normal_review(r)
               for r in (adjudications if adjudication else reviews)}
        additions=[];seen=set();idempotent=[]
        for original in incoming:
            if not isinstance(original,dict) or original.get("review_id") not in audit_by_id:
                raise ValueError("Review does not correspond to an actual terminal audit")
            normalized=_verify_incoming(original,audit_by_id[original["review_id"]])
            key=normalized["review_id"] if adjudication else (normalized["review_id"],normalized["reviewer"])
            if key in seen:
                if known[key] != normalized: raise ValueError("Conflicting duplicate decision within one import")
                idempotent.append(normalized["review_id"]);continue
            seen.add(key)
            if adjudication:
                initial=[r for r in reviews if r["review_id"]==normalized["review_id"]]
                if len({r["reviewer"] for r in initial})<2 or len({r["label"] for r in initial})<2:
                    raise ValueError("Third-party adjudication requires an existing two-reviewer disagreement")
                if normalized["reviewer"] in {r["reviewer"] for r in initial}:
                    raise ValueError("Adjudicator must be distinct from initial reviewers")
            if key in known:
                if known[key] != normalized: raise ValueError("Conflicting duplicate intent decision")
                idempotent.append(normalized["review_id"]);continue
            known[key]=normalized;additions.append((normalized,original))
        destination=run/("adjudications.json" if adjudication else "reviews.csv")
        before=sha(destination) if destination.exists() else None
        if not additions:
            return {"added":0,"idempotent":len(idempotent),"destination":str(destination),"file_unchanged":True}
        archive=run/"review_imports/archive";archive.mkdir(parents=True,exist_ok=True)
        if before:
            backup=archive/(destination.stem+"_"+before+destination.suffix)
            if not backup.exists():shutil.copy2(destination,backup)
        if adjudication:
            old=read(destination) if destination.exists() else []
            runner.atomic(destination,old+[{**original,**normalized} for normalized,original in additions])
        else:
            rows=[];fields=[]
            if destination.exists():
                with destination.open(encoding="utf-8-sig",newline="") as stream:
                    reader=csv.DictReader(stream);fields=reader.fieldnames or [];rows=list(reader)
            _write_reviews_csv(destination,rows,fields,additions)
        after=sha(destination)
        metadata={"schema_version":1,"source_path":str(source_path) if source_path else None,"source_sha256":source_hash,
            "destination":str(destination),"before_sha256":before,"after_sha256":after,"added":len(additions),
            "idempotent":len(idempotent),"adjudication":adjudication,
            "review_keys":[[r["review_id"],r["reviewer"]] for r,_ in additions],
            "verifier":{"tool_path":str(Path(__file__).resolve()),"tool_sha256":sha(__file__),
                "intent_sha256":sha(sys.modules[validate_review.__module__].__file__),
                "automatic_semantic_labels":False,"target_programs_executed":False,"llm_calls":0}}
        import_id=runner.digest(metadata)[:20]
        runner.atomic(run/"review_imports"/(import_id+".json"),metadata)
        # Retain complete authored data, including arbitrary verifier metadata.
        runner.atomic(run/"review_imports"/(import_id+"_authored.json"),[original for _,original in additions])
        return metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path,help="Actual full run directory containing campaign.json")
    sub=parser.add_subparsers(dest="action",required=True)
    export=sub.add_parser("export");export.add_argument("--batch-size",type=int,default=50)
    merge=sub.add_parser("merge");merge.add_argument("--decisions",required=True,type=Path);merge.add_argument("--adjudication",action="store_true")
    args=parser.parse_args()
    if args.action=="export":
        result=export_batches(args.run,batch_size=args.batch_size)
        print(json.dumps({key:result[key] for key in ["snapshot_id","pending_executable_review_count","pending_source_case_count"]}))
    else:print(json.dumps(merge_reviews(args.run,args.decisions,adjudication=args.adjudication),ensure_ascii=False))


if __name__=="__main__":main()
