"""Audit original GitHub bytes; contains no Gandalf search/generation implementation."""
from __future__ import annotations
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import urllib.request

BASE=Path(__file__).resolve().parents[1]
EXPERIMENT=BASE.parent
REPOSITORY="Gandalf401/Gandalf"
SNAPSHOTS=[("main","Gandalf","gandalf","4af3b2f01a9ac4601d8ccaf5d705c11e652a163d"),
           ("master","Gandalf-master","gandalf-master","24fe2e175e9c7a5692718a8a1431bfc4a6cacffc")]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(url):
    request=urllib.request.Request(url,headers={"User-Agent":"CRAFT-upstream-provenance-audit"})
    with urllib.request.urlopen(request,timeout=25) as response:
        return json.load(response)


def audit(refresh=False, refresh_raw=False):
    records=[]
    for branch,folder,prefix,commit in SNAPSHOTS:
        root=EXPERIMENT/"upstream"/folder
        lock=json.loads((EXPERIMENT/"references"/(prefix+"-source-lock.json")).read_text(encoding="utf-8"))
        if refresh:
            metadata=get(f"https://api.github.com/repos/{REPOSITORY}/commits/{commit}")
            tree=get(f"https://api.github.com/repos/{REPOSITORY}/git/trees/{commit}?recursive=1")
            save(BASE/"references"/(prefix+"-commit-refreshed.json"),metadata)
            save(BASE/"references"/(prefix+"-tree-refreshed.json"),tree)
        else:
            metadata=json.loads((EXPERIMENT/"references"/(prefix+"-commit.json")).read_text(encoding="utf-8"))
            tree=json.loads((EXPERIMENT/"references"/(prefix+"-tree.json")).read_text(encoding="utf-8"))
        if metadata["sha"]!=commit or tree.get("truncated") or tree["sha"] not in {commit,metadata["commit"]["tree"]["sha"]}:
            raise ValueError("tree identity mismatch")
        entries={x["path"]:x for x in tree["tree"] if x["type"]=="blob"}
        files=[]
        for item in lock["files"]:
            path=root/item["path"]; data=path.read_bytes()
            blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            digest=hashlib.sha256(data).hexdigest()
            if blob!=entries[item["path"]]["sha"] or digest!=item["sha256"]:
                raise ValueError("upstream file changed: "+str(path))
            files.append({"path":item["path"],"sha256":digest,"git_blob_sha1":blob,
                          "github_url":f"https://github.com/{REPOSITORY}/blob/{commit}/{item['path']}"})
        extra=[p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix==".py" and p.relative_to(root).as_posix() not in {x["path"] for x in lock["files"]}]
        if extra:
            raise ValueError("unverified Python files in original source directory: "+repr(extra))
        if refresh_raw:
            def verify_remote(item):
                url=f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{item['path']}"
                request=urllib.request.Request(url,headers={"User-Agent":"CRAFT-upstream-provenance-audit"})
                with urllib.request.urlopen(request,timeout=25) as response:
                    remote=response.read()
                if remote!=(root/item["path"]).read_bytes():
                    raise ValueError("local bytes differ from GitHub raw source: "+item["path"])
                return {**item,"raw_github_url":url,"raw_github_bytes_match":True}
            with ThreadPoolExecutor(max_workers=6) as pool:
                files=list(pool.map(verify_remote,files))
            print(json.dumps({"branch":branch,"raw_github_files_verified":len(files)}),flush=True)
        definitions=[]
        for path in root.rglob("*.py"):
            parsed=ast.parse(path.read_text(encoding="utf-8-sig"))
            definitions += [{"class_name":n.name,"path":path.relative_to(root).as_posix()} for n in ast.walk(parsed) if isinstance(n,ast.ClassDef) and n.name=="CNNEnvironment"]
        required="preliminary_trials/env/cnn.py"
        records.append({"branch":branch,"commit":commit,"source_directory":root.relative_to(EXPERIMENT).as_posix(),
                        "git_tree_complete":True,"tree_entries":len(tree["tree"]),"downloaded_file_count":len(files),
                        "source_origin_verified":True,"snapshot_kind":"verified source subset downloaded from GitHub, not complete git checkout",
                        "required_environment_path":required,"required_environment_in_complete_tree":required in entries,
                        "environment_class_definitions_in_downloaded_sources":definitions,"files":files})
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-github",action="store_true")
    parser.add_argument("--verify-raw-github",action="store_true",help="compare every existing source file with freshly downloaded official raw bytes")
    parser.add_argument("--output",default="results/preparation/upstream_provenance.json")
    args=parser.parse_args()
    output=(BASE/args.output).resolve()
    if not output.is_relative_to(BASE) or output.exists():
        parser.error("choose a new output file in this TF/PT experiment")
    records=audit(args.refresh_github,args.verify_raw_github)
    result={"kind":"source_origin_audit_not_gandalf_reimplementation","checked_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "repository":"https://github.com/"+REPOSITORY,"github_metadata_refreshed":args.refresh_github,
            "all_files_rechecked_against_live_raw_github":args.verify_raw_github,
            "all_original_files_verified":True,"gandalf_algorithm_code_written_or_modified_by_audit":False,
            "original_method_executable":False,"reason":"required upstream CNNEnvironment remains absent; switching frameworks does not recover it",
            "snapshots":records,
            "excluded_experiment_authored_implementations":["adapters/restricted_gandalf.py","adapters/gandalf_agent.py","adapters/paired_graph_backend.py","adapters/graph_domain.py"],
            "prior_reconstruction_results_eligible_for_tf_pt_comparison":False}
    save(output,result)
    print(json.dumps({"all_original_files_verified":True,"snapshots":[{k:v for k,v in r.items() if k!="files"} for r in records],
                      "original_method_executable":False},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
