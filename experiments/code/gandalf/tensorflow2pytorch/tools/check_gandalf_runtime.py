"""Exercise the patched upstream modules; no replacement graph generator or environment."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

BASE=Path(__file__).resolve().parents[1]
WORK=BASE/"working/Gandalf-tf-pt"


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def worker(output):
    import numpy as np
    import torch
    import tensorflow as tf
    torch.set_num_threads(1)
    np.random.seed(1001); tf.random.set_seed(1001)
    sys.path.insert(0,str(WORK))
    sys.path.insert(0,str(WORK/"trials/dqn"))
    from src.model_json import ModelJSON
    from src.dataset.get_dataset import get_dataset_from_mem
    import dqn
    checks=[]

    def check(name,fn):
        began=time.perf_counter()
        try:
            details=fn()
            record={"name":name,"passed":True,"details":details}
        except Exception as exc:
            record={"name":name,"passed":False,"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()}
        record["seconds"]=time.perf_counter()-began
        checks.append(record)
        save(output/(name+".json"),record)
        print(json.dumps({"name":name,"passed":record["passed"],"seconds":round(record["seconds"],2)}),flush=True)

    def imports():
        assert set(ModelJSON.interpreter_table)=={"TensorFlow","PyTorch"}
        assert not any("jittor" in name.lower() for name in sys.modules)
        assert Path(dqn.__file__).resolve()==WORK/"trials/dqn/dqn.py"
        return {"frameworks":sorted(ModelJSON.interpreter_table),"jittor_loaded":False,"dqn_module":dqn.__file__}
    check("imports_without_jittor",imports)

    examples=[("lenet5","trials/classical/{prefix}_lenet-5.json"),("resnet20","trials/classical/{prefix}_resnet-20.json"),
              ("vgg16","trials/classical/{prefix}_vgg-16.json"),("resnet18","src/example_{prefix}.json")]
    for architecture,template in examples:
        for framework,prefix in [("TensorFlow","tf"),("PyTorch","torch")]:
            name=architecture+"_"+prefix+"_forward"
            def forward(template=template,framework=framework,prefix=prefix,name=name):
                path=WORK/template.format(prefix=prefix)
                spec=json.loads(path.read_text(encoding="utf-8"))
                model=ModelJSON(spec)
                if framework=="PyTorch": model.network.eval()
                x=np.random.default_rng(1001).uniform(-.1,.1,(1,*spec["input_shape"])).astype("float32")
                result=model.predict(x,convert=True)
                assert result.shape[0]==1 and np.isfinite(result).all()
                np.savez_compressed(output/(name+"_arrays.npz"),input=x,output=result)
                details={"author_example":path.relative_to(WORK).as_posix(),"example_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                         "node_count":len(spec["network"]),"input_shape":list(x.shape),"output_shape":list(result.shape),
                         "max_abs":float(np.abs(result).max()),"random_weight_outputs_not_used_as_equivalence_or_bug_evidence":True}
                del model
                tf.keras.backend.clear_session(); gc.collect()
                return details
            check(name,forward)

    for framework,prefix in [("TensorFlow","tf"),("PyTorch","torch")]:
        def training(framework=framework,prefix=prefix):
            path=WORK/f"trials/classical/{prefix}_lenet-5.json"
            spec=json.loads(path.read_text(encoding="utf-8"))
            model=ModelJSON(spec)
            x=np.random.default_rng(1001).uniform(-.1,.1,(4,*spec["input_shape"])).astype("float32")
            prediction=model.predict(x,convert=True)
            y=np.eye(prediction.shape[-1],dtype="float32")[np.arange(4)%prediction.shape[-1]]
            if framework=="TensorFlow":
                before=[v.numpy().copy() for v in model.network.trainable_variables]
            else:
                before=[v.detach().numpy().copy() for v in model.network.parameters()]
            ds=get_dataset_from_mem(x,y,framework)
            validation=get_dataset_from_mem(x,y,framework)
            train,valid=model.train("Adam","CrossEntropy",1,2,ds,validation,shuffle=False)
            test=model.test(get_dataset_from_mem(x,y,framework))
            if framework=="TensorFlow": after=[v.numpy().copy() for v in model.network.trainable_variables]
            else: after=[v.detach().numpy().copy() for v in model.network.parameters()]
            assert any(not np.array_equal(a,b) for a,b in zip(before,after))
            assert np.isfinite(float(train[-1]["Loss"])) and np.isfinite(float(valid[-1]["Loss"]))
            assert all(np.isfinite(float(v)) for v in test.values())
            details={"author_example":path.relative_to(WORK).as_posix(),"epochs":1,"samples":4,"batch_size":2,
                     "weights_updated":True,"training_loss":float(train[-1]["Loss"]),"validation_loss":float(valid[-1]["Loss"]),
                     "native_test_results":{k:float(v) for k,v in test.items()}}
            del model
            tf.keras.backend.clear_session(); gc.collect()
            return details
        check(prefix+"_native_training",training)

    def dqn_learning():
        model=dqn.Model(85,84)
        algorithm=dqn.DQN(model,gamma=.99,learning_rate=1e-4)
        rng=np.random.default_rng(1001)
        obs=rng.normal(size=(32,85)).astype("float32")
        nxt=rng.normal(size=(32,85)).astype("float32")
        actions=rng.integers(0,84,size=32,dtype="int32")
        rewards=rng.uniform(size=32).astype("float32")
        terminals=np.zeros(32,dtype="bool")
        before=[w.copy() for w in model.model.get_weights()]
        algorithm.learn(obs,actions,rewards,nxt,terminals)
        algorithm.learn(obs,actions,rewards,nxt,terminals)
        after=model.model.get_weights()
        assert algorithm.global_step==2 and any(not np.array_equal(a,b) for a,b in zip(before,after))
        q=model.model(obs).numpy()
        assert q.shape==(32,84) and np.isfinite(q).all()
        weights=output/"dqn_roundtrip.weights.h5"
        model.model.save_weights(str(weights))
        restored=dqn.Model(85,84)
        restored.model.load_weights(str(weights))
        assert np.array_equal(q,restored.model(obs).numpy())
        return {"observation_dim":85,"action_dim":84,"original_learn_updates":algorithm.global_step,
                "q_shape":list(q.shape),"weights_roundtrip_exact":True,"synthetic_component_data_only":True}
    check("native_dqn_learning_and_weights",dqn_learning)

    def pool_count():
        pool=output/"pool"
        for category in ["meta","weights"]:
            for framework in ["tf","torch"]: (pool/category/framework).mkdir(parents=True)
        assert dqn.count_model(str(pool))==0
        assert not (pool/"meta/jittor").exists()
        return {"two_framework_empty_pool_count":0,"jittor_directories_required":False}
    check("two_framework_pool",pool_count)

    def jittor_rejected():
        spec=json.loads((WORK/"src/example_jittor.json").read_text(encoding="utf-8"))
        try:
            ModelJSON(spec)
        except Exception as exc:
            assert "No support DL framework" in str(exc)
        else:
            raise AssertionError("disabled Jittor framework accepted")
        assert not any("jittor" in n.lower() for n in sys.modules)
        return {"disabled_framework_rejected":True,"jittor_loaded":False}
    check("jittor_framework_disabled",jittor_rejected)
    report={"kind":"patched_upstream_components_acceptance_not_full_fuzzer","checks":checks,"component_checks_passed":all(c["passed"] for c in checks),
            "runtime":{"tensorflow":tf.__version__,"torch":torch.__version__,"numpy":np.__version__},
            "jittor_loaded":any("jittor" in n.lower() for n in sys.modules),"cuda_required":False,"full_search_ready":False,
            "full_search_blocker":"original CNNEnvironment/PR/reward artifact is absent; not reconstructed",
            "llm_requests":0,"method_effectiveness_runs_completed":0}
    save(output/"summary.json",report)
    return 0 if report["component_checks_passed"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/runtime_compatibility_20261105")
    parser.add_argument("--worker",action="store_true")
    args=parser.parse_args()
    output=(BASE/args.output).resolve()
    if not output.is_relative_to(BASE): parser.error("output outside experiment")
    if args.worker: return worker(output)
    if output.exists(): parser.error("choose a new result directory")
    manifest=json.loads((BASE/"patches/manifest.json").read_text(encoding="utf-8"))
    for name,digest in manifest["all_working_file_hashes"].items():
        if hashlib.sha256((WORK/name).read_bytes()).hexdigest()!=digest: raise ValueError("unrecorded working change: "+name)
    output.mkdir(parents=True)
    (output/"patch_manifest_used.json").write_bytes((BASE/"patches/manifest.json").read_bytes())
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONIOENCODING":"utf-8","CUDA_VISIBLE_DEVICES":"-1",
         "TF_NUM_INTRAOP_THREADS":"1","TF_NUM_INTEROP_THREADS":"1","TF_CPP_MIN_LOG_LEVEL":"2","OMP_NUM_THREADS":"1"}
    save(output/"run_manifest.json",{"python":sys.executable,"working_copy":str(WORK),"patch_manifest_sha256":hashlib.sha256((BASE/"patches/manifest.json").read_bytes()).hexdigest(),
         "purpose":"native upstream component acceptance; no synthetic replacement environment"})
    with (output/"stdout.log").open("wb") as stdout,(output/"stderr.log").open("wb") as stderr:
        result=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--worker","--output",str(output)],cwd=output,env=env,stdout=stdout,stderr=stderr,timeout=240)
    if (output/"summary.json").exists():
        report=json.loads((output/"summary.json").read_text(encoding="utf-8"))
        print(json.dumps({"component_checks_passed":report["component_checks_passed"],"checks":[{"name":c["name"],"passed":c["passed"],"error":c.get("error")} for c in report["checks"]],
                          "full_search_ready":False,"full_search_blocker":report["full_search_blocker"]},ensure_ascii=False,indent=2))
    else:
        print((output/"stderr.log").read_text(encoding="utf-8",errors="replace")[-5000:])
    return result.returncode


if __name__=="__main__":
    raise SystemExit(main())
