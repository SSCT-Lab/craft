"""Build one direction's CrossProbe Flash or BERT API alignment."""

import argparse
from pathlib import Path

from experiments.code.shared.checkpoints import worker_lock
from experiments.code.shared.fixtures import DEFAULT_DATA

from ..src.alignment import sha256
from ..src.io import read_json, write_json
from ..src.matching import bert_matches, flash_matches
from ..src.model import Qwen
from .prepare import DIRECTIONS, source_apis


CONFIG = Path(__file__).resolve().parents[1] / "config/protocol.json"


def protocol(config, direction):
    value = read_json(config)
    value["key_environment"] = ("CRAFT_CROSSPROBE_API_KEY" if direction == "tensorflow2pytorch"
                                else "CRAFT_PT2TF_API_KEY")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=DIRECTIONS, required=True)
    parser.add_argument("--variant", choices=("flash", "bert"), required=True)
    parser.add_argument("--data-root", "--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--training-docs", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Matching workspace directory.")
    args = parser.parse_args()
    if args.anchors is None and (args.variant == "bert" or args.direction == "tensorflow2pytorch"):
        parser.error("--anchors is required for BERT and TensorFlow-to-PyTorch Flash matching")
    if args.variant == "bert" and args.model_dir is None:
        parser.error("--model-dir is required for BERT matching")
    settings = protocol(args.config, args.direction)
    if args.direction == "tensorflow2pytorch" and args.variant == "flash":
        settings["transport_retries"] = 0
    apis = source_apis(args.data_root, args.direction)
    training_docs = args.training_docs or args.docs
    basis = {"direction": args.direction, "variant": args.variant, "apis": apis,
             "documentation_sha256": sha256(args.docs), "config_sha256": sha256(args.config),
             "anchors_sha256": sha256(args.anchors) if args.anchors else None}
    if args.variant == "bert":
        basis.update(training_manifest_sha256=sha256(args.model_dir / "training_manifest.json"),
                     training_documentation_sha256=sha256(training_docs))
    with worker_lock(args.output):
        manifest_path = args.output / "manifest.json"
        if manifest_path.is_file() and read_json(manifest_path) != basis:
            raise ValueError("The matching configuration or inputs changed. Select a new output directory.")
        write_json(manifest_path, basis)
        mapping_path = args.output / "mapping.json"
        if mapping_path.is_file():
            saved = read_json(mapping_path)
            if saved["basis"] != basis or set(saved["mapping"]) != set(apis):
                raise ValueError("Existing mapping does not match its run manifest.")
            return
        if args.variant == "flash":
            anchors = read_json(args.anchors) if args.anchors else None
            mapping = flash_matches(apis, args.direction, read_json(args.docs), anchors,
                                    settings, Qwen(settings), args.output)
            calibration = None
        else:
            mapping, calibration = bert_matches(apis, args.direction, args.docs, training_docs,
                                                args.anchors, args.model_dir)
        write_json(mapping_path, {"basis": basis, "mapping": mapping,
                                  "diagnostic_only": args.variant == "bert",
                                  "calibrated_threshold": calibration})


if __name__ == "__main__":
    main()
