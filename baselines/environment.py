"""Read installed metadata in each configured Python without modifying it."""
from __future__ import annotations

import json
import subprocess
from typing import Any

from .llm import validate

PACKAGES = {
    "craft": {"torch": "torch", "tensorflow": "tensorflow", "numpy": "numpy", "pymongo": "pymongo", "openai": "openai", "pandas": "pandas", "requests": "requests", "bs4": "beautifulsoup4", "tqdm": "tqdm"},
    "dllens": {"torch": "torch", "tensorflow": "tensorflow", "numpy": "numpy", "openai": "openai", "z3": "z3-solver", "lark": "lark-parser", "tree_sitter": "tree-sitter", "psutil": "psutil", "graphviz": "graphviz", "networkx": "networkx"},
    "gandalf": {"torch": "torch", "tensorflow": "tensorflow", "numpy": "numpy", "jittor": "jittor", "jittorsummary": "jittorsummary"},
    "mirrorfuzz": {"numpy": "numpy", "requests": "requests", "Levenshtein": "python-Levenshtein", "json5": "json5", "sklearn": "scikit-learn"},
}
SCRIPT = '''
import importlib.util, importlib.metadata, json, platform, sys
packages = json.loads(sys.argv[1])
results = {}
for module, package in packages.items():
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = None
    results[module] = {"distribution": package, "version": version, "import_spec_present": importlib.util.find_spec(module) is not None}
print(json.dumps({"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": results}))
'''


def inspect_python(python: str, packages: dict[str, str]) -> dict[str, Any]:
    try:
        proc = subprocess.run([python, "-c", SCRIPT, json.dumps(packages)], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "error_type": type(exc).__name__, "python": python}
    if proc.returncode:
        return {"status": "failed", "returncode": proc.returncode, "stderr": proc.stderr[-2000:]}
    result = json.loads(proc.stdout)
    result["missing_imports"] = [k for k, row in result["packages"].items() if not row["import_spec_present"]]
    result["status"] = "dependencies_missing" if result["missing_imports"] else "metadata_present_imports_not_executed"
    return result


def environment_report(config: dict[str, Any]) -> dict[str, Any]:
    rows = {name: inspect_python(config["tools"][name]["python"], packages) for name, packages in PACKAGES.items()}
    separate = {}
    for fw, module in (("pytorch", "torch"), ("tensorflow", "tensorflow")):
        python = config["tools"]["mirrorfuzz"]["framework_pythons"].get(fw)
        separate[fw] = inspect_python(python, {module: module}) if python else {"status": "not_configured"}
    return {"kind": "environment_readiness_not_fuzzing", "tools": rows, "mirrorfuzz_framework_runtimes": separate,
            "llm_configuration_issues": validate(config), "remote_llm_contacted": False,
            "notes": ["Metadata presence does not prove binary import compatibility; use probe next.",
                      "LLM credentials are checked only for presence and never serialized.",
                      "MongoDB service, FreeFuzz collection, embedding model/data and GPUs require server checks."]}
