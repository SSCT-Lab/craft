"""Retrieve the compatible upstream Gandalf interpreters into an external directory."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from gandalf_baseline.upstream import fetch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--local-source', type=Path, help='read the original files from a local checkout')
    args = parser.parse_args()
    engine = fetch(args.output_dir, args.local_source)
    print(f'Verified compatible engine: {engine}')


if __name__ == '__main__':
    main()
