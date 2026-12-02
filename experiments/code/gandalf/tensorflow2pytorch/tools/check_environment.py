"""Check local TF/PT runtime only; never imports or reconstructs Gandalf."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone, timedelta
from importlib import metadata, util
import json
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parents[1]


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/environment_preflight_20261105/summary.json")
    args=parser.parse_args()
    output=(BASE/args.output).resolve()
    if not output.is_relative_to(BASE) or output.exists():
        parser.error("choose a new output in the TF/PT experiment")
    import numpy as np
    import torch
    import tensorflow as tf
    torch.set_num_threads(1)
    checks=[]
    for dtype in ["float32","float64"]:
        x=np.arange(6,dtype=dtype).reshape(2,3)/3
        y=np.arange(12,dtype=dtype).reshape(3,4)/5
        shared=np.array([1,-2,3],dtype=dtype)
        cases=[("add",lambda:tf.add(tf.constant(x),tf.constant(shared)).numpy(),lambda:torch.add(torch.from_numpy(x.copy()),torch.from_numpy(shared.copy())).numpy(),x+shared),
               ("matmul",lambda:tf.matmul(tf.constant(x),tf.constant(y)).numpy(),lambda:torch.matmul(torch.from_numpy(x.copy()),torch.from_numpy(y.copy())).numpy(),x@y),
               ("relu",lambda:tf.nn.relu(tf.constant(shared)).numpy(),lambda:torch.nn.functional.relu(torch.from_numpy(shared.copy())).numpy(),np.maximum(shared,0))]
        for name,tf_call,pt_call,reference in cases:
            left,right=tf_call(),pt_call()
            atol=1e-5 if dtype=="float32" else 1e-8
            checks.append({"operation":name,"dtype":dtype,"passed":bool(np.allclose(left,reference,atol=atol,rtol=atol) and np.allclose(right,reference,atol=atol,rtol=atol)),
                           "tensorflow_output":left.tolist(),"pytorch_output":right.tolist(),"numpy_reference":reference.tolist()})
    result={"kind":"tensorflow_pytorch_environment_smoke_not_method_comparison","checked_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "python":sys.version,"runtime":{"tensorflow":tf.__version__,"torch":torch.__version__,"numpy":np.__version__,"keras":version("keras")},
            "devices":{"tensorflow_gpus":[d.name for d in tf.config.list_physical_devices("GPU")],"torch_cuda_available":torch.cuda.is_available()},
            "jittor_installed":util.find_spec("jittor") is not None,"passed":all(r["passed"] for r in checks),"checks":checks,
            "gandalf_executed":False,"craft_llm_executed":False,"llm_requests":0,
            "historical_gandalf_environment_reproduced":False}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="checks"},ensure_ascii=False,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
