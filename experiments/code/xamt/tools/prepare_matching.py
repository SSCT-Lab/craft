"""Collect public framework documentation or build an XAMT migration mapping."""

import argparse
import json
from pathlib import Path

from experiments.code.shared.docs import collect_runtime_docs, read_source_apis, runtime_record
from experiments.code.shared.fixtures import DEFAULT_DATA, FrozenFixtures

from ..src.matching_assets import prepare_forward, prepare_reverse


def source_apis(data):
    with FrozenFixtures(data / 'pytorch') as sources:
        return {row['source_api'] for row in sources.rows if row['source_status'] == 'eligible'}


def collect(args):
    docs = collect_runtime_docs(read_source_apis(args.data_root / 'tensorflow' / 'tf_test_cases.json'))
    if args.direction == 'pt2tf':
        import torch

        for name in sorted(source_apis(args.data_root) - docs['apis'].keys()):
            record = runtime_record(torch, name)
            if record:
                docs['apis'][name] = record
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(docs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'documentation': str(args.output), 'api_count': len(docs['apis'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for phase in ('collect', 'build'):
        command = commands.add_parser(phase)
        command.add_argument('--direction', choices=('tf2pt', 'pt2tf'), required=True)
        command.add_argument('--data-root', '--data', type=Path, default=DEFAULT_DATA)
    commands.choices['collect'].add_argument('--output', type=Path, required=True)
    build = commands.choices['build']
    build.add_argument('--documentation', type=Path, required=True)
    build.add_argument('--model-dir', type=Path, required=True)
    build.add_argument('--output-dir', type=Path, required=True)
    build.add_argument('--batch-size', type=int, default=32)
    build.add_argument('--verify-encoder', action='store_true')
    args = parser.parse_args()
    if args.command == 'collect':
        result = collect(args)
    elif args.direction == 'tf2pt':
        result = prepare_forward(args.documentation, args.model_dir, args.output_dir, batch_size=args.batch_size)
    else:
        result = prepare_reverse(args.documentation, source_apis(args.data_root), args.model_dir, args.output_dir,
                                 batch_size=args.batch_size, verify_encoder=args.verify_encoder)
    result.pop('provenance', None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
