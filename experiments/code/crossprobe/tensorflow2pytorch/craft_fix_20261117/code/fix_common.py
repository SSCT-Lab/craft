"""Paths and read-only imports for the failed-only CRAFT revision."""
import hashlib,importlib.util,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent;FULL=EXP/'full3_20261117';OLD=FULL/'results/f1';EXT=EXP/'extensions/matcher_ablation_20261117'
for p in [EXP/'code',EXT/'code',ROOT/'mapping',ROOT/'semantics',ROOT/'binding']:
 if str(p) not in sys.path:sys.path.insert(0,str(p))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
 sys.modules[name]=module;spec.loader.exec_module(module);return module
full=load_module('_craft_fix_frozen_durability',FULL/'code/run_full.py')
atomic=full.atomic;FileLock=full.FileLock;event=full.event
from execution import execute_target,child_environment
from intent import build_source_intent_contract,build_audit_record
import prepare_data as native
def fixture_ok(case):
 return all(Path(case[p]).is_file() and sha(case[p])==case[h] for p,h in [('source_code_path','source_sha256'),('inputs_path','inputs_sha256'),('frozen_case_path','frozen_case_sha256'),('source_inputs_path','source_inputs_sha256')])

