"""Fill only absent CRAFT target docstrings from the locked Torch runtime."""
import copy
import hashlib
import inspect
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
source=EXP/"data/crossprobe_public_docs_v2.json"
old=json.loads(source.read_text(encoding="utf-8"))
new=copy.deepcopy(old)
targets={"torch.nn.utils.clip_grad_norm_":torch.nn.utils.clip_grad_norm_,
         "torch.Tensor.__getitem__":torch.Tensor.__getitem__,
         "torch.Tensor.shape":torch.Tensor.shape}
added=[]
for name,obj in targets.items():
    if new["apis"].get(name,{}).get("doc"):
        continue
    doc=inspect.getdoc(obj)
    assert doc
    try:signature=str(inspect.signature(obj))
    except (ValueError,TypeError):signature="Runtime descriptor; refer to the docstring."
    new["apis"][name]={"api":name,"framework":"torch","doc":doc,"signature":signature,
        "source":"installed torch runtime docstring","torch_version":torch.__version__,
        "url":"https://docs.pytorch.org/docs/2.7/"}
    added.append(name)
# Existing prompt documentation, including all pilot pairs, is byte-for-byte
# identical at the entry level; no semantic mapping correction occurs here.
assert all(new["apis"][name]==value for name,value in old["apis"].items() if value.get("doc"))
new["full_craft_documentation_supplement"]={"original_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
    "added_targets":added,"source":"inspect.getdoc in fixed runtime","mapping_changed":False,
    "crossprobe_docs_changed":False}
out=ROOT/"data/craft_docs.json"
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(new,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(out),"added_targets":added,"torch_version":torch.__version__},ensure_ascii=False))
