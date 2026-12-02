"""Prepare and audit the successful reverse Gandalf results under the shared protocol."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import json

from experiments.craft_vs_xamt.tensorflow2pytorch.code.checkpoint_store import digest, json_digest, load, worker_lock
from experiments.pytorch2tensorflow_comparison.tools.intent_review import clean_text

from ...tensorflow2pytorch.code import intent_review as shared
from .native_adapter import payload
from .run_experiment import BASE, DEFAULT_RUN, REPO, SOURCE, Campaign, runner


def packet(campaign, case, terminal, directory):
    cid = case["case_id"]
    attempt = campaign.root / terminal["record"]["attempt"]
    terminal_path = campaign.store.task_dir(cid) / "terminal.json"
    files = payload(SOURCE, case, ("source.py", "inputs.npz", "frozen_case.json"))
    meta = json.loads(files["frozen_case.json"])
    executed = load(attempt / "execution.json")
    if executed["case_id"] != cid or executed["S"] != 1:
        raise ValueError(f"Review requires a completed native TensorFlow execution: {cid}")
    archive = SOURCE / case["fixture"]["archive"]
    paths = {
        "native_pytorch_source": archive, "source_invocation": archive,
        "source_fixture_hashes": archive, "source_inputs": archive,
        "target_binding": attempt / "binding.json",
        "executed_tensorflow_target": attempt / "execution.json",
    }
    evidence = {
        "native_pytorch_source": clean_text(files["source.py"].decode("utf-8")),
        "source_invocation": {key: meta[key] for key in (
            "source_api", "call_args", "call_kwargs", "module",
            "module_state", "forward_input", "forward_input_inferred",
        )},
        "source_fixture_hashes": case["fixture"]["sha256"],
        "source_inputs": shared.describe_arrays(io.BytesIO(files["inputs.npz"])),
        "target_binding": load(paths["target_binding"]),
        "executed_tensorflow_target": {key: executed[key] for key in (
            "abstract_op", "native_layers", "trace", "declared_shape", "output_type",
        )},
    }
    for name, key in (
        ("reference_outputs.npz", "source_outputs"), ("target_outputs.npz", "native_target_outputs"),
        ("source_layout_outputs.npz", "target_outputs_in_source_layout"),
    ):
        artifact = attempt / name
        if artifact.is_file():
            paths[key] = artifact
            evidence[key] = shared.describe_arrays(artifact)
            schema = artifact.with_suffix(".json")
            if schema.is_file():
                evidence[key + "_schema"] = load(schema)
                paths[key + "_schema"] = schema
    if "outputs.json" in case["fixture"]["sha256"]:
        evidence["source_output_schema"] = json.loads(payload(SOURCE, case, ("outputs.json",))["outputs.json"])
        paths["source_output_schema"] = archive
    if set(evidence) != set(paths):
        raise ValueError(f"An audit evidence field has no artifact reference for {cid}")
    hashes = {path: digest(path) for path in set(paths.values())}
    result = {
        "case_id": cid, "review_id": json_digest([cid, digest(terminal_path)])[:24],
        "scope": "Compare the actual frozen PyTorch test to Gandalf's executed TensorFlow component. Layout transport is documented separately. Review the source invocation and any observable source mode.",
        "checks": list(shared.audit.CHECKS), "evidence": evidence,
        "evidence_paths": {key: path.relative_to(REPO).as_posix() for key, path in paths.items()},
        "evidence_sha256": {key: hashes[path] for key, path in paths.items()},
        "terminal_sha256": digest(terminal_path),
    }
    if shared.audit.SECRET.search(shared.audit.canonical(result)):
        raise ValueError(f"Credential-like text in the audit packet for {cid}")
    result = shared.audit.sanitize(result)
    result["packet_sha256"] = json_digest(result)
    runner.freeze(directory / "packets" / f"{cid}.json", result)
    return result


def prepare(campaign, directory):
    batches = []
    for cases in campaign.batches():
        packets = []
        for case in cases:
            terminal = campaign.terminal(case)
            if terminal is None:
                raise ValueError(f"Finish migration before auditing: missing {case['case_id']}")
            if terminal["record"]["S"]:
                packets.append(packet(campaign, case, terminal, directory))
        batches.append(packets)
    runner.freeze(directory / "protocol.json", {
        **shared.audit.PROTOCOL, "endpoint": shared.audit.ENDPOINT,
        "direction": "pytorch2tensorflow", "batch_size": campaign.config["batch_size"],
        "adjudication": "Two independent stateless contexts, with a third on disagreement.",
        "arrays": "32 or fewer values included completely; larger arrays use first 12 and last 4 plus statistics.",
        "code_sha256": {"reverse_packets": digest(BASE / "code" / "intent_review.py"),
                        "shared_reviews": digest(Path(shared.__file__)),
                        "provider_backend": digest(Path(shared.audit.__file__))},
    })
    runner.freeze(directory / "batch_plan.json", {
        "source_campaign_sha256": campaign.fingerprint,
        "batches": [[p["case_id"] for p in group] for group in batches],
        "packet_hashes": {p["case_id"]: p["packet_sha256"] for group in batches for p in group},
    })
    return batches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN)
    parser.add_argument("--phase", choices=("prepare", "review", "summarize"), default="prepare")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("Worker and batch limits must be positive")
    campaign = Campaign(args.run_name)
    with worker_lock(campaign.root / "batch_runner"):
        campaign.prepare()
        directory = campaign.root / "intent_review"
        batches = prepare(campaign, directory)
        if args.phase == "review":
            try:
                shared.run_reviews(directory, batches, args.workers, args.max_batches)
            finally:
                shared.publish(campaign, directory, batches)
        else:
            shared.publish(campaign, directory, batches)


if __name__ == "__main__":
    main()
