"""Prepare an isolated workspace with the original baseline module paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys


CODE = Path(__file__).resolve().parent
METHODS = ("crossprobe", "tensorscope", "xamt", "gandalf")
DIRECTIONS = ("tensorflow2pytorch", "pytorch2tensorflow")


def update_json(path, **values):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    config.update(values)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def prepare(output, matching_python, tensorscope_python):
    published = CODE.parent
    if not (published / "data" / "manifest.json").is_file():
        raise FileNotFoundError("The published experiments/data directory is required.")
    output.mkdir(parents=True)
    experiments = output / "experiments"
    experiments.mkdir()

    for name in METHODS:
        shutil.copytree(CODE / name, experiments / f"craft_vs_{name}")
    shutil.copytree(CODE / "shared" / "pytorch2tensorflow_comparison",
                    experiments / "pytorch2tensorflow_comparison")
    copy_file(CODE / "shared" / "baseline_fixtures.py", experiments / "baseline_fixtures.py")
    shutil.copytree(CODE / "shared" / "craft_support", output, dirs_exist_ok=True)
    shutil.copytree(published / "data", experiments / "data")

    for direction in DIRECTIONS:
        original = published / "results" / direction / "case_results.csv"
        relocated = published / "craft_vs_crossprobe" / direction / "results" / "case_results.csv"
        copy_file(original if original.is_file() else relocated,
                  experiments / "results" / direction / "case_results.csv")

    seeds = experiments / "data" / "tensorflow" / "tf_test_cases.json"
    copy_file(seeds, output / "tf_pt_test" / "data" / seeds.name)
    shared = experiments / "pytorch2tensorflow_comparison"
    reverse_snapshot = experiments / "data" / "pytorch" / "freefuzz-torch.argVS.jsonl"
    copy_file(reverse_snapshot, shared / "data" / "snapshots" / reverse_snapshot.name)
    update_json(shared / "configs" / "protocol.json", matching_python=str(matching_python),
                tensorscope_python=str(tensorscope_python))

    gandalf = experiments / "craft_vs_gandalf" / "tensorflow2pytorch"
    shutil.copytree(experiments / "data" / "gandalf", gandalf / "inputs" / "fixed_suite_20261106")
    config = experiments / "craft_vs_tensorscope" / "tensorflow2pytorch" / "configs" / "protocol.json"
    update_json(config, python=str(tensorscope_python))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the assembled workspace")
    parser.add_argument("--matching-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--tensorscope-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(CODE.parent):
        parser.error("Use a new output directory outside the repository's experiments directory.")
    interpreters = (args.matching_python.resolve(), args.tensorscope_python.resolve())
    if not all(interpreter.is_file() for interpreter in interpreters):
        parser.error("Interpreter paths must point to existing Python executables.")
    prepare(output, *interpreters)
    print(f"Baseline workspace ready at {output}")


if __name__ == "__main__":
    main()
