"""Inventory fixed-suite candidates from existing data and native declarations; no execution-based filtering."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
WORK=BASE/"working/Gandalf-tf-pt"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/fixed_suite_preparation_20261106/operator_inventory.json")
    args=parser.parse_args()
    output=(BASE/args.output).resolve()
    if not output.is_relative_to(BASE) or output.exists():
        parser.error("choose a new inventory output inside this experiment")
    config_path=BASE/"configs/fixed_suite_operator_candidates.json"
    aliases=load(config_path)["operators"]
    snapshot=BASE/"inputs/snapshot_20261105"
    seeds=load(snapshot/"candidate_manifest.json")["seeds"]
    declaration=load(snapshot/"gandalf_declared_operators.json")
    lock=load(BASE/"patches/manifest.json")
    records=[]
    for row in aliases:
        op=row["abstract_op"]
        expression=declaration["operators"].get(op)
        native_path=None; branches=[]; digest=None
        if expression:
            parts=expression.split(".")
            if len(parts)!=3 or parts[0]!="ops" or parts[-1]!="get_op_and_shape":
                raise ValueError("unexpected upstream dispatch expression: "+expression)
            native_path=Path("src/interpreter/interpreter/ops")/(parts[1]+".py")
            file=WORK/native_path
            digest=sha(file)
            if digest!=lock["all_working_file_hashes"][native_path.as_posix()]:
                raise ValueError("unrecorded source change: "+str(native_path))
            parsed=ast.parse(file.read_text(encoding="utf-8-sig"))
            for node in ast.walk(parsed):
                if isinstance(node,ast.Compare) and isinstance(node.left,ast.Name) and node.left.id=="framework":
                    branches += [n.value for n in node.comparators if isinstance(n,ast.Constant) and n.value in {"TensorFlow","PyTorch","Jittor"}]
        selected=[s for s in seeds if s["tensorflow_api"] in row["tensorflow_apis"]]
        dtype_counts=Counter()
        def descriptors(value):
            if isinstance(value,dict):
                if "shape" in value: dtype_counts[str(value.get("dtype","unspecified"))]+=1
                for child in value.values(): descriptors(child)
            elif isinstance(value,list):
                for child in value: descriptors(child)
        for seed in selected: descriptors(seed["case"])
        records.append({**row,"upstream_declared":expression is not None,"upstream_dispatch":expression,
                        "upstream_source_file":native_path.as_posix() if native_path else None,"working_source_sha256":digest,
                        "framework_branches_present":sorted(set(branches)),"branch_presence_is_not_runtime_validation":True,
                        "source_apis_present":sorted({s["tensorflow_api"] for s in selected}),
                        "declared_pytorch_targets":sorted({s["pytorch_api"] for s in selected}),
                        "candidate_seed_count":len(selected),"seed_ids":[s["seed_id"] for s in selected],
                        "tensor_descriptor_dtype_counts":dict(dtype_counts),"source_qualified_count":0,
                        "semantic_contract_approved":False,"approved_for_primary_suite":False,
                        "required_review":["source values/domain and dtype","axis/layout/output contract","native parameter schema and defaults"]})
    matched={s for r in records for s in r["seed_ids"]}
    result={"kind":"static_fixed_suite_candidate_inventory_not_method_results","created_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "framework_direction":"tensorflow2pytorch","config_sha256":sha(config_path),
            "source_candidate_manifest_sha256":sha(snapshot/"candidate_manifest.json"),
            "native_declaration_sha256":sha(snapshot/"gandalf_declared_operators.json"),
            "candidate_operator_names":len(records),"names_with_tf_source_records":sum(bool(r["seed_ids"]) for r in records),
            "candidate_source_apis":len({api for r in records for api in r["source_apis_present"]}),"candidate_source_seeds":len(matched),
            "approved_primary_cases":0,"source_execution_performed":False,"pytorch_outcomes_used_for_selection":False,
            "gandalf_environment_or_generator_implemented":False,"llm_requests":0,"operators":records}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="operators"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
