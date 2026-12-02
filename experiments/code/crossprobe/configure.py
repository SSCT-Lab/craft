"""Configure interpreter paths in a writable reproduction workspace."""

import argparse
import json
from pathlib import Path
import sys


def update_config(path, updates):
    with path.open(encoding="utf-8-sig") as stream:
        config = json.load(stream)
    config.update(updates)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--alignment-python", type=Path)
    parser.add_argument("--keep-pilot-references", action="store_true",
                        help="Use the historical migration pilot when its complete records are available.")
    args = parser.parse_args()
    method = args.method_python.resolve(strict=True)
    alignment = (args.alignment_python or args.method_python).resolve(strict=True)
    for interpreter in (method, alignment):
        if not interpreter.is_file():
            parser.error(f"Expected a Python executable file: {interpreter}")

    root = Path(__file__).resolve().parent
    forward = root / "tensorflow2pytorch"
    update_config(forward / "configs/protocol.json", {
        "method_python": str(method),
        "alignment_python": str(alignment),
    })
    update_config(root.parent / "pytorch2tensorflow_comparison/configs/protocol.json", {
        "matching_python": str(alignment),
    })
    update_config(forward / "full3_20261117/configs/full.json", {
        "reuse_pilot": "ext:results/p1" if args.keep_pilot_references else None,
    })


if __name__ == "__main__":
    main()
