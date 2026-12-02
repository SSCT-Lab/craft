"""Read the published source indexes and verify frozen fixture members."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path, PurePosixPath, PureWindowsPath
from zipfile import ZipFile


DEFAULT_DATA = Path(__file__).resolve().parents[2] / 'data'


def read_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class FrozenFixtures:
    def __init__(self, data):
        self.data = Path(data)
        self.rows = read_jsonl(self.data / "source_cases.jsonl")
        if len({row["case_id"] for row in self.rows}) != len(self.rows):
            raise ValueError("The published source index contains duplicate case IDs.")
        self.stack = ExitStack()
        self.archives = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return self.stack.__exit__(exc_type, exc, traceback)

    def extract(self, row, output):
        fixture = row["fixture"]
        archive_name = fixture["archive"]
        if not plain_name(archive_name):
            raise ValueError(f"Unexpected fixture archive name: {archive_name}")
        if archive_name not in self.archives:
            self.archives[archive_name] = self.stack.enter_context(ZipFile(self.data / archive_name))
        archive = self.archives[archive_name]
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for name, expected in fixture["sha256"].items():
            if not plain_name(name):
                raise ValueError(f"Unexpected fixture member name: {name}")
            content = archive.read(f"{fixture['prefix'].rstrip('/')}/{name}")
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Fixture SHA-256 differs for {row['case_id']}/{name}.")
            (output / name).write_bytes(content)


def plain_name(name):
    return bool(name and name not in {".", ".."} and PurePosixPath(name).name == name
                and PureWindowsPath(name).name == name and ":" not in name)


def tensorflow_case(source_row, seed_data, fixture_directory):
    """Make the source-only record expected by the forward migration adapters."""
    source_api = source_row["source_api"]
    source_seed = seed_data["test_cases"][source_api]["test_cases"][source_row["seed_index"]]
    fixture_directory = Path(fixture_directory).resolve()
    return {
        "case_id": source_row["case_id"],
        "tf_api": source_api,
        "seed_index": source_row["seed_index"],
        "seed": source_row["seed"],
        "source_file": source_row.get("source_test_file"),
        "original_case": source_seed,
        "source_preflight": {"status": "eligible", "executable": True},
        "source_code_path": str(fixture_directory / "source.py"),
        "source_inputs_path": str(fixture_directory / "source.npz"),
        "inputs_path": str(fixture_directory / "frozen_inputs.npz"),
        "frozen_case_path": str(fixture_directory / "frozen_case.json"),
    }
