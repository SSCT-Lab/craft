"""Create/record a minimally patched upstream working copy; never reimplement Gandalf."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone, timedelta
import difflib
import hashlib
import json
from pathlib import Path
import shutil
from verify_upstream import audit

BASE=Path(__file__).resolve().parents[1]
EXPERIMENT=BASE.parent
SOURCE=EXPERIMENT/"upstream/Gandalf-master"
WORK=BASE/"working/Gandalf-tf-pt"
PATCHES=BASE/"patches"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_required(text,old,new):
    if old not in text:
        raise ValueError("upstream patch context changed: "+old)
    return text.replace(old,new)


def initial_patch(path):
    raw=path.read_bytes()
    newline="\r\n" if b"\r\n" in raw else "\n"
    text=raw.decode("utf-8-sig").replace("\r\n","\n")
    original=text
    rel=path.relative_to(WORK).as_posix()
    if "jittor" in rel.lower() or rel.startswith("trials/classical/"):
        return
    tree=ast.parse(text)
    lines=text.splitlines(keepends=True)
    for node in tree.body:
        jittor_import=(isinstance(node,ast.Import) and any("jittor" in n.name.lower() for n in node.names)) or (
            isinstance(node,ast.ImportFrom) and ("jittor" in (node.module or "").lower() or any("jittor" in n.name.lower() for n in node.names)))
        if jittor_import:
            if isinstance(node,ast.Import) and any("jittor" not in n.name.lower() for n in node.names):
                raise ValueError("mixed import needs explicit review: "+rel)
            for index in range(node.lineno-1,node.end_lineno):
                lines[index]="# TF/PT compatibility: disabled Jittor dependency. "+lines[index]
    text="".join(lines)
    if rel=="src/model_json.py":
        text=replace_required(text,"        'PyTorch': TorchInterpreter(),\n        'Jittor': JittorInterpreter()", "        'PyTorch': TorchInterpreter()\n        # Jittor interpreter disabled for the TF/PT experiment.")
        text=replace_required(text,'torch.device("cuda:0")','torch.device("cuda:0" if torch.cuda.is_available() else "cpu")')
        text=replace_required(text,'device="cuda")','device="cuda" if torch.cuda.is_available() else "cpu")')
        text=replace_required(text,'            return res.numpy()','            return res.detach().cpu().numpy() if self.framework == \'PyTorch\' else res.numpy()')
    if rel=="src/grammar/top_level_checker.py":
        text=replace_required(text,"framework_allowed = ['TensorFlow', 'PyTorch', 'Jittor']","framework_allowed = ['TensorFlow', 'PyTorch']")
    if rel=="src/train_process/tf/normal.py":
        text=replace_required(text,".reset_states()",".reset_state()")
    if rel in {"trials/dqn/dqn.py","trials/dqn/random_select.py"}:
        text=replace_required(text,"from preliminary_trials.env.cnn import CNNEnvironment\n", "# CNNEnvironment is required by the full search entry, not by reusable components.\n")
        text=replace_required(text,"if __name__ == '__main__':\n", "if __name__ == '__main__':\n    from preliminary_trials.env.cnn import CNNEnvironment\n")
        text="\n".join("# TF/PT compatibility: retain caller device configuration. "+line if line.startswith('os.environ["CUDA_') else line for line in text.split("\n"))
    if rel=="trials/dqn/dqn.py":
        text=replace_required(text,"    jittor.flags.use_cuda = 1","    # Jittor CUDA initialization disabled for the TF/PT experiment.")
        text=replace_required(text,"shape=(self.obs_n)","shape=(self.obs_n,)")
        text=replace_required(text,"    jittor_meta = len(os.listdir(root_path + '/meta/jittor'))\n", "    # Jittor metadata pool is not part of this two-framework run.\n")
        text=replace_required(text,"    jittor_w = len(os.listdir(root_path + '/weights/jittor'))\n", "    # Jittor weights pool is not part of this two-framework run.\n")
        text=replace_required(text,"if tf_meta == torch_meta == jittor_meta == tf_w == torch_w == jittor_w:","if tf_meta == torch_meta == tf_w == torch_w:")
    if text!=original:
        ast.parse(text,filename=rel)
        bom=b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
        path.write_bytes(bom+text.replace("\n",newline).encode("utf-8"))


def record():
    lock=json.loads((EXPERIMENT/"references/gandalf-master-source-lock.json").read_text(encoding="utf-8"))
    expected={r["path"] for r in lock["files"]}
    actual={p.relative_to(WORK).as_posix() for p in WORK.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc"}
    if actual!=expected:
        raise ValueError("working copy must contain exactly upstream filenames; no replacement modules: "+repr(actual^expected))
    changed=[]; patch=[]
    for name in sorted(expected):
        src,dest=SOURCE/name,WORK/name
        if sha(src)!=sha(dest):
            if dest.suffix==".py":
                ast.parse(dest.read_text(encoding="utf-8-sig"),filename=name)
            changed.append({"path":name,"upstream_sha256":sha(src),"working_sha256":sha(dest)})
            for line in difflib.unified_diff(src.read_bytes().decode("utf-8").splitlines(keepends=True),dest.read_bytes().decode("utf-8").splitlines(keepends=True),fromfile="a/"+name,tofile="b/"+name):
                if line.endswith("\n"):
                    patch.append(line)
                else:
                    patch.extend([line+"\n","\\ No newline at end of file\n"])
    before=ast.parse((SOURCE/"trials/dqn/dqn.py").read_text(encoding="utf-8-sig"))
    after=ast.parse((WORK/"trials/dqn/dqn.py").read_text(encoding="utf-8-sig"))
    stable={}
    for name in ["DQN","DDQN","Agent","ReplayMemory"]:
        left=next(n for n in before.body if isinstance(n,ast.ClassDef) and n.name==name)
        right=next(n for n in after.body if isinstance(n,ast.ClassDef) and n.name==name)
        stable[name]=ast.dump(left,include_attributes=False)==ast.dump(right,include_attributes=False)
    if not all(stable.values()):
        raise ValueError("core DQN/Agent/ReplayMemory behavior changed; review scope before proceeding")
    operator_definitions=0
    for path in (SOURCE/"src/interpreter/interpreter/ops").glob("*.py"):
        source_tree=ast.parse(path.read_text(encoding="utf-8-sig"))
        work_tree=ast.parse((WORK/path.relative_to(SOURCE)).read_text(encoding="utf-8-sig"))
        left=[n for n in source_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        right=[n for n in work_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        operator_definitions+=len(left)
        if [ast.dump(n,include_attributes=False) for n in left]!=[ast.dump(n,include_attributes=False) for n in right]:
            raise ValueError("operator implementation changed: "+path.name)
    PATCHES.mkdir(exist_ok=True)
    (PATCHES/"gandalf_tf_pt_compatibility.patch").write_bytes("".join(patch).encode("utf-8"))
    report={"kind":"upstream_derived_runtime_compatibility_patch_not_reconstruction","recorded_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "upstream_commit":lock["commit"],"source_directory":str(SOURCE),"working_directory":str(WORK),"upstream_file_count":len(expected),
            "changed_file_count":len(changed),"unchanged_file_count":len(expected)-len(changed),"changed_files":changed,
            "all_working_file_hashes":{name:sha(WORK/name) for name in sorted(expected)},
            "core_classes_ast_unchanged":stable,"new_gandalf_source_files":[],"cnn_environment_reconstructed":False,
            "operator_definition_count":operator_definitions,"operator_definitions_ast_unchanged":True,
            "patch_sha256":sha(PATCHES/"gandalf_tf_pt_compatibility.patch")}
    (PATCHES/"manifest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in {"changed_files","all_working_file_hashes"}},ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-existing",action="store_true")
    args=parser.parse_args()
    audit()
    if not args.record_existing:
        if WORK.exists():
            parser.error("working copy already exists; inspect it or record reviewed changes")
        WORK.parent.mkdir(exist_ok=True)
        shutil.copytree(SOURCE,WORK)
        for path in WORK.rglob("*.py"):
            initial_patch(path)
    if not WORK.exists():
        parser.error("working copy missing")
    record()


if __name__=="__main__":
    main()
