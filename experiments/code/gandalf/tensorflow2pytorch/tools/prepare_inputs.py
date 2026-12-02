"""Freeze existing CRAFT TF/PT inputs. Experiment utility, not Gandalf code."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parents[1]
EXPERIMENT = BASE.parent
REPO = EXPERIMENT.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="snapshot_20261105")
    parser.add_argument("--cases-per-api", type=int, default=3)
    args = parser.parse_args()
    if not args.tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.tag) or args.cases_per_api < 1:
        parser.error("use a simple tag and positive case count")
    output = BASE / "inputs" / args.tag
    if output.exists():
        manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        if manifest["cases_per_api"] != args.cases_per_api:
            raise ValueError("existing snapshot has a different selection")
        for row in manifest["files"]:
            if sha(output/row["path"]) != row["sha256"]:
                raise ValueError("snapshot changed: "+row["path"])
        print(json.dumps({"existing_immutable_snapshot_verified":True, "statistics":manifest["statistics"]},ensure_ascii=False,indent=2))
        return
    source_cases = REPO / "tf_pt_test/data/tf_test_cases.json"
    mapping = REPO / "tf_pt_test/data/tf_pt_mapping_validated.csv"
    raw = json.loads(source_cases.read_text(encoding="utf-8-sig"))
    cases = raw["test_cases"]
    with mapping.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    duplicates = [name for name,count in Counter(r["tensorflow-api"].strip() for r in rows).items() if count>1]
    if duplicates:
        raise ValueError("resolve duplicate source mappings before freezing")
    seeds, inventory = [], []
    for row in sorted(rows, key=lambda r:r["tensorflow-api"]):
        tf_api, pt_api = row["tensorflow-api"].strip(), row["pytorch-api"].strip()
        entry = cases.get(tf_api, {})
        mapped = pt_api.startswith("torch.")
        selected = entry.get("test_cases",[])[:args.cases_per_api] if mapped else []
        inventory.append({"tensorflow_api":tf_api,"pytorch_api":pt_api,"mapping_label":row.get("confidence"),
                          "has_torch_target":mapped,"source_case_count":len(entry.get("test_cases",[])),
                          "candidate_count":len(selected),"mapping_semantics_validated":False,
                          "common_domain_approved":False,"reason":"pending source qualification and native upstream reachability" if mapped else "no torch target declared"})
        for index,case in enumerate(selected):
            seeds.append({"seed_id":f"{tf_api}::case_{index+1:03d}","tensorflow_api":tf_api,"pytorch_api":pt_api,
                          "case_index":index,"case":case,"source_seed_valid":None,"mapping_semantics_validated":False,
                          "concrete_inputs_frozen":False,"common_domain_approved":False})
    output.mkdir(parents=True)
    sources = [source_cases, mapping, REPO/"tf_pt_test/llm_enhanced_compare.py"]
    sources += sorted((REPO/"component/doc").rglob("*.py"))
    records = []
    for source in sources:
        name = source.relative_to(REPO).as_posix()
        target = output/"craft_project"/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        records.append({"path":target.relative_to(output).as_posix(),"original":name,"sha256":sha(target)})
    with (output/"api_inventory.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(inventory[0]))
        writer.writeheader(); writer.writerows(inventory)
    save(output/"candidate_manifest.json",{"framework_direction":"tensorflow2pytorch","status":"unqualified_source_candidates",
         "selection":"first source records per declared torch mapping; no target-outcome filtering","seeds":seeds})
    upstream = EXPERIMENT/"upstream/Gandalf-master/src/configuration/ops/methods_table.py"
    tree=ast.parse(upstream.read_text(encoding="utf-8-sig"))
    table=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="methods_table" for t in n.targets))
    save(output/"gandalf_declared_operators.json",{"source":upstream.relative_to(EXPERIMENT).as_posix(),"source_sha256":sha(upstream),
         "source_commit":"24fe2e175e9c7a5692718a8a1431bfc4a6cacffc","declared_operator_count":len(table),
         "native_search_reachability_validated":False,"operators":table})
    generated=["api_inventory.csv","candidate_manifest.json","gandalf_declared_operators.json"]
    records += [{"path":name,"sha256":sha(output/name)} for name in generated]
    statistics={"source_api_records":len(cases),"all_source_case_records":sum(len(x.get("test_cases",[])) for x in cases.values()),
                "mapping_rows":len(rows),"declared_torch_mapping_rows":sum(r["has_torch_target"] for r in inventory),
                "rows_without_torch_target":sum(not r["has_torch_target"] for r in inventory),
                "source_apis_without_mapping_row":len(set(cases)-{r["tensorflow-api"].strip() for r in rows}),
                "mapped_apis_with_cases":sum(r["candidate_count"]>0 for r in inventory),"candidate_seeds":len(seeds),
                "source_qualified_seeds":0,"approved_common_api_pairs":0,"gandalf_declared_operators":len(table)}
    save(output/"manifest.json",{"kind":"tensorflow2pytorch_input_snapshot_not_effectiveness_data","created_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
         "cases_per_api":args.cases_per_api,"statistics":statistics,"files":records,"secrets_copied":False,
         "gandalf_algorithm_code_created_or_modified":False})
    print(json.dumps(statistics,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
