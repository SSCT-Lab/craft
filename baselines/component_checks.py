"""Replay public artifacts for the local component evidence section of the report."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .runtime import ROOT, git, read_json, registry, resolve, sha256, write_json


def pinned(name, config):
    path = resolve(config["tools"][name]["root"])
    if git(path, "rev-parse", "HEAD") != registry()[name]["commit"] or git(path, "status", "--porcelain"):
        raise ValueError("Expected the clean pinned checkout for " + name)
    return path


def mirror_check(config, cache, scope):
    from .mirror_cache import validate_cache
    manifest = validate_cache(cache, for_run=False, scope_path=scope)
    if manifest["kind"] != "candidate_real_embeddings":
        raise ValueError("This candidate check requires a real embedding cache")
    source = pinned("mirrorfuzz", config) / "MirrorFuzz/src/APIsMatcher/Mather.py"
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / source.name
        shutil.copyfile(source, path)
        (path.parent / "results").symlink_to((cache / "results").resolve(), target_is_directory=True)
        spec = importlib.util.spec_from_file_location("official_mather", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        names = read_json(scope)["frameworks"]
        for fw, api in (("pytorch", "torch.abs"), ("tensorflow", "tf.math.abs")):
            if api not in names[fw]:
                raise ValueError("This absolute-value reference check requires " + api)
            for target in names:
                with contextlib.redirect_stdout(io.StringIO()):
                    op, pa = module.calc_text_and_sem_sim(api, fw, target, "both")
                if not op or set(op).intersection(pa) or not (set(op) | set(pa)).issubset(names[target]):
                    raise ValueError("Invalid native operation/parameter match set")
                cases.append({"source": fw, "api": api, "target": target, "operation_matches": len(op),
                              "parameter_matches": len(pa), "first_operation": next(iter(op.items())),
                              "first_parameter": next(iter(pa.items()), None)})
    return {"kind": "candidate_real_cache_consumer_check", "cache_manifest_sha256": sha256(cache / "cache_manifest.json"),
            "model": manifest["model"], "policies": manifest["policies"], "score_count": manifest["score_count"],
            "scope_sha256": sha256(scope), "catalog_sha256": manifest["catalog_sha256"],
            "builder_sha256": manifest["producer_sha256"], "builder_elapsed_s": manifest["elapsed_seconds"],
            "consumer_sha256": sha256(source), "consumer_checks": cases}


def dllens_check(config, seed):
    from .reimplementations.dllens_samples import replay
    root = pinned("dllens", config) / "data/working_dir/rq1/dllens"
    apis = {"pytorch": ("torch.abs", "torch.square", "torch.neg", "torch.exp", "torch.sin", "torch.cos", "torch.stack"),
            "tensorflow": ("tf.math.abs", "tf.math.square", "tf.math.negative", "tf.math.exp", "tf.math.sin", "tf.math.cos", "tf.concat")}
    records = [replay(root / fw / "counterparts" / (api + ".json"), fw, field, seed, config["oracle"])
               for fw, names in apis.items() for api in names for field in ("llm_inputs", "sample_inputs")]
    return {"kind": "released_input_and_counterpart_replay", "source_commit": registry()["dllens"]["commit"],
            "scope": apis, "implementation_sha256": sha256(Path(__file__).parent / "reimplementations/dllens_samples.py"),
            "records": records}


def run(args, config):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    names = ("mirrorfuzz", "dllens", "gandalf") if args.tool == "all" else (args.tool,)
    passed = True
    for name in names:
        if name == "mirrorfuzz":
            result = mirror_check(config, args.cache, args.scope)
            write_json(output / "mirror_real_cache.json", result)
        elif name == "dllens":
            result = dllens_check(config, args.seed)
            write_json(output / "dllens_sample_replay.json", result)
            passed &= all(r["complete"] and r["all_outputs_match"] for r in result["records"])
        else:
            # The recovered code imports the top-level 'src' package. Isolate that
            # import and framework RNG/CPU settings from other baseline checks.
            proc = subprocess.run([sys.executable, "-m", "baselines.reimplementations.gandalf_replay",
                                   "--config", str(args.config.resolve()), "--seed", str(args.seed),
                                   "--output", str(output / "gandalf_example_replay.json")], cwd=ROOT)
            passed &= proc.returncode == 0
    return 0 if passed else 2
