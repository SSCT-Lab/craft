"""Collect public runtime documentation or export candidate same-name anchors."""

import argparse
from pathlib import Path

from experiments.code.shared.docs import collect_runtime_docs, runtime_record
from experiments.code.shared.fixtures import DEFAULT_DATA, read_jsonl

from ..src.alignment import candidate_anchors, sha256
from ..src.io import read_json, write_json


DIRECTIONS = ("tensorflow2pytorch", "pytorch2tensorflow")


def source_apis(data_root, direction):
    framework = "tensorflow" if direction == "tensorflow2pytorch" else "pytorch"
    rows = read_jsonl(data_root / framework / "source_cases.jsonl")
    return sorted({row["source_api"] for row in rows
                   if framework == "tensorflow" or row["source_status"] == "eligible"})


def prepare_direction(data_root, direction, base_docs=None):
    corpus = read_json(base_docs) if base_docs else collect_runtime_docs(source_apis(data_root, DIRECTIONS[0]))
    if direction == "pytorch2tensorflow":
        import torch

        records = corpus["apis"]
        added = []
        for api in source_apis(data_root, direction):
            if api in records:
                continue
            record = runtime_record(torch, api)
            if record:
                records[api] = record
                added.append(api)
        corpus["runtime_supplemented_pytorch_apis"] = added
        if base_docs:
            corpus["parent_documentation_sha256"] = sha256(base_docs)
    return corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    documentation = commands.add_parser("docs")
    documentation.add_argument("--direction", choices=DIRECTIONS, required=True)
    documentation.add_argument("--data-root", "--data", type=Path, default=DEFAULT_DATA)
    documentation.add_argument("--base-docs", type=Path)
    documentation.add_argument("--output", type=Path, required=True)
    anchors = commands.add_parser("anchors")
    anchors.add_argument("--docs", type=Path, required=True)
    anchors.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "docs":
        result = prepare_direction(args.data_root, args.direction, args.base_docs)
    else:
        result = candidate_anchors(read_json(args.docs))
        result["documentation_sha256"] = sha256(args.docs)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    write_json(args.output, result)


if __name__ == "__main__":
    main()
