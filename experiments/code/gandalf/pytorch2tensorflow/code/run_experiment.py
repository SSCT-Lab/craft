"""Run the frozen reverse campaign using the forward campaign's case checkpoint protocol."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import zipfile

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import (
    Store, atomic_json, digest, json_digest, load, worker_lock,
)
from experiments.pytorch2tensorflow_comparison.code.common import run_name
from experiments.pytorch2tensorflow_comparison.code.prepare_data import inventory as freefuzz_inventory

from ...tensorflow2pytorch.code import run_experiment as runner
from .native_adapter import payload


BASE = Path(__file__).resolve().parents[1]
EXPERIMENTS = BASE.parents[1]
REPO = EXPERIMENTS.parent
SOURCE = EXPERIMENTS / "data" / "pytorch"
CASE_INDEX = SOURCE / "source_cases.jsonl"
SNAPSHOT = SOURCE / "freefuzz-torch.argVS.jsonl"
CRAFT = EXPERIMENTS / "results" / "pytorch2tensorflow" / "case_results.csv"
REFERENCE = EXPERIMENTS / "pytorch2tensorflow_comparison" / "results" / "pt2tf_20261124" / "data" / "source_cases.json"
MONGO_REFERENCE = SOURCE / "mongo_export_verification.json"
CONFIG = BASE / "configs" / "frozen_input_migration.json"
WORKER = "experiments.craft_vs_gandalf.pytorch2tensorflow.code.native_worker"
DEFAULT_RUN = "pt2tf_gandalf_20261130"


def craft_results():
    with CRAFT.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["method"] == "craft_merged"]
    lookup = {row["case_id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate existing CRAFT result")
    return lookup


class Campaign(runner.Campaign):
    def __init__(self, name):
        self.root = BASE / "results" / run_name(name)
        self.config = load(CONFIG)
        self.store = Store(self.root / "gandalf")
        self.inventory = [json.loads(line) for line in CASE_INDEX.read_text(encoding="utf-8").splitlines()]
        self.cases = [row for row in self.inventory if row["source_status"] == "eligible"]
        self.craft = craft_results()
        if (len(self.cases) != self.config["source_case_count"]
                or len({row["source_api"] for row in self.cases}) != self.config["source_api_count"]
                or len(self.craft) != len(self.cases)
                or {row["case_id"]: row["source_api"] for row in self.cases}
                != {cid: row["source_api"] for cid, row in self.craft.items()}):
            raise ValueError("The reverse cohort differs from the paired CRAFT records")
        self.aliases = {api: op for op, apis in self.config["aliases"].items() for api in apis}
        self.state_blocked = self.config["fixed_weight_binding_unavailable"]
        self.native_registry = runner.registry()
        if (set(self.aliases.values()) | set(self.state_blocked.values())) - self.native_registry.keys():
            raise ValueError("A reverse candidate refers to an unregistered Gandalf component")

    def prepare(self):
        live_path = self.root / "data" / "freefuzz-torch.argVS.live.jsonl"
        live_receipt = self.root / "mongo_preflight.json"
        published = load(MONGO_REFERENCE)
        reference_sha = published["sha256"]
        if live_path.exists() or live_receipt.exists():
            receipt = load(live_receipt)
            if (not receipt["matches_snapshot"] or digest(live_path) != reference_sha
                    or receipt["live_sha256"] != reference_sha or receipt["documents"] != 465):
                raise ValueError("Live MongoDB export differs from the frozen reference")
            if not REFERENCE.is_file():
                raise ValueError(f"Live verification requires the original preflight index: {REFERENCE}")
            snapshot = live_path
            provenance_files = [live_receipt, REFERENCE]
            provenance_mode = "verified_live_export"
        else:
            snapshot = SNAPSHOT
            if (digest(snapshot) != reference_sha or published["api_documents"] != 465
                    or not published["matches_freefuzz_upstream_bson"]):
                raise ValueError("Published FreeFuzz export differs from the frozen reference")
            provenance_files = []
            provenance_mode = "published_verified_snapshot"
        keys = ("case_id", "source_api", "case_index", "document_id")
        identities = lambda rows: [tuple(row[key] for key in keys) for row in rows]
        original = load(REFERENCE) if REFERENCE.is_file() else self.inventory
        if (len(self.inventory) != 988 or len({row["case_id"] for row in self.inventory}) != 988
                or identities(self.inventory) != identities(original)
                or identities(self.inventory) != identities(freefuzz_inventory(3, ref=snapshot))
                or [r["source_status"] for r in self.inventory] != [r["source_status"] for r in original]):
            raise ValueError("FreeFuzz inventory disagrees with the frozen sampling and source preflight")
        source_audit = self.root / "data" / "source_audit.json"
        runner.freeze(source_audit, {"mode": provenance_mode, "source_sha256": reference_sha,
                                    "api_documents": 465, "ordered_candidate_count": 988})

        patch = load(runner.UPSTREAM_LOCK)
        if patch["upstream_commit"] != self.config["gandalf_source_commit"]:
            raise ValueError("Upstream Gandalf reference changed")
        for relative, expected in patch["all_working_file_hashes"].items():
            if digest(runner.UPSTREAM / relative) != expected:
                raise ValueError(f"Gandalf compatibility source changed: {relative}")

        archive_names = sorted({case["fixture"]["archive"] for case in self.cases})
        source_files = [CASE_INDEX, CRAFT, MONGO_REFERENCE, snapshot, source_audit, *provenance_files,
                        CONFIG, runner.UPSTREAM_LOCK, Path(runner.__file__),
                        *(SOURCE / filename for filename in archive_names),
                        *(BASE / "code" / name for name in ("run_experiment.py", "native_adapter.py", "native_worker.py"))]
        manifest = {
            "schema_version": 1, "protocol": self.config,
            "lock": {path.relative_to(REPO).as_posix(): digest(path) for path in source_files},
            "ordered_case_ids_sha256": json_digest([row["case_id"] for row in self.cases]),
            "upstream_working_files_verified": len(patch["all_working_file_hashes"]),
        }
        runner.freeze(self.root / "campaign.json", manifest)
        self.fingerprint = json_digest(manifest)
        check_path = self.root / "data" / "cohort_reference.json"
        if not check_path.is_file():
            checked = 0
            for case in self.cases:
                names = list(case["fixture"]["sha256"])
                payload(SOURCE, case, names)
                checked += len(names)
            atomic_json(check_path, {"N": len(self.cases), "source_preflight": dict(Counter(
                row["source_status"] for row in self.inventory)), "ordered_case_ids_sha256": manifest["ordered_case_ids_sha256"],
                "verified_fixture_members": checked, "archives": len(archive_names), "mongodb_sha256": reference_sha})
        runner.freeze(self.root / "data" / "source_cases.json", self.cases)
        api_inventory = {}
        for api, count in sorted(Counter(row["source_api"] for row in self.cases).items()):
            op, status = self.mapping(api)
            api_inventory[api] = {"abstract_op": op, "status": status, "cases": count}
        runner.freeze(self.root / "data" / "mapping_inventory.json", api_inventory)
        runner.freeze(self.root / "batch_plan.json", {
            "N": len(self.cases), "batch_size": self.config["batch_size"],
            "batches": [[row["case_id"] for row in group] for group in self.batches()],
        })


@contextmanager
def reverse_runtime():
    # The shared runner starts a named worker and passes its archive location as data.
    previous = runner.WORKER, runner.ARCHIVE
    runner.WORKER, runner.ARCHIVE = WORKER, SOURCE
    try:
        yield
    finally:
        runner.WORKER, runner.ARCHIVE = previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN)
    parser.add_argument("--phase", choices=("prepare", "run"), default="run")
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"), reverse_runtime():
        campaign.prepare()
        if args.phase == "run":
            runner.run(campaign, args.max_batches)
        else:
            print(f"Prepared {len(campaign.cases)} paired FreeFuzz fixtures.")


if __name__ == "__main__":
    main()
