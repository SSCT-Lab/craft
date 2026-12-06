"""Executed by the selected tool Python, so seeds and versions belong to that process."""
from __future__ import annotations

import importlib
import json
import random
import runpy
import sys
from pathlib import Path


def main() -> None:
    record_path = Path(sys.argv[1])
    record = json.loads(record_path.read_text())
    seed = record["seed"]
    random.seed(seed)
    numpy = importlib.import_module("numpy")
    numpy.random.seed(seed)
    env = {"python": sys.version, "executable": sys.executable, "numpy": numpy.__version__,
           "seed": seed, "frameworks": {}, "seed_scope": "generator_process_only"}
    if record["tool"] != "mirrorfuzz":
        for framework, module_name in (("pytorch", "torch"), ("tensorflow", "tensorflow")):
            module = importlib.import_module(module_name)
            version = module.__version__
            env["frameworks"][framework] = version
            expected = record["config"]["frameworks"][framework]
            if version != expected:
                raise RuntimeError(f"{framework}: configured {expected}, imported {version}")
            if framework == "pytorch":
                module.manual_seed(seed)
            else:
                module.random.set_seed(seed)
    (record_path.parent / "runtime_environment.json").write_text(json.dumps(env, indent=2) + "\n")
    argv = sys.argv[2:]
    sys.path.insert(0, str(Path.cwd()))
    if argv[0] == "-m":
        sys.argv = [argv[1], *argv[2:]]
        runpy.run_module(argv[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = argv
        runpy.run_path(argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
