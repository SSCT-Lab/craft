"""Run TensorScope on the published, source-executable frozen cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from experiments.code.shared.checkpoints import atomic_json, digest, load, worker_lock
from experiments.code.shared.fixtures import DEFAULT_DATA, FrozenFixtures, tensorflow_case
from experiments.code.shared.intent import build_audit_record, build_source_intent_contract, export_audit_csv
from experiments.code.tensorscope.src import reverse
from experiments.code.tensorscope.src.forward import TensorScopeAdapter


CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'protocol.json'
DIRECTIONS = {'tensorflow2pytorch': 'tensorflow', 'pytorch2tensorflow': 'pytorch'}


def source_context(row, fixture, seeds=None):
    if seeds is not None:
        return tensorflow_case(row, seeds, fixture)
    spec = load(fixture / 'frozen_case.json')
    return {
        'case_id': row['case_id'], 'source_api': row['source_api'], 'seed': spec['seed'],
        'original_case': {'arguments': spec['arguments']} if 'arguments' in spec else spec,
        'source_preflight': {'status': 'eligible', 'executable': True},
        'source_code_path': str(fixture / 'source.py'), 'inputs_path': str(fixture / 'inputs.npz'),
        'frozen_case_path': str(fixture / 'frozen_case.json'),
    }


def run_case(context, fixture, evidence, config, forward):
    if forward:
        adapter = TensorScopeAdapter(
            evidence, python_executable=config['tensorscope_python'],
            timeout=config['conversion_timeout_seconds'], execution_timeout=config['execution_timeout_seconds'],
            max_repairs=config['max_repairs'], opset=config['onnx_opset'],
        )
        return adapter.run(context)
    return reverse.run(context, fixture, fixture, evidence, config)


def run(args):
    forward = args.direction == 'tensorflow2pytorch'
    dataset = args.data.resolve() / DIRECTIONS[args.direction]
    output = args.output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Choose an output directory outside the baseline source tree.')
    python = args.converter_python.resolve()
    if not python.is_file():
        raise FileNotFoundError(python)
    config = load(args.config)
    config['tensorscope_python'] = str(python)
    seeds = load(dataset / 'tf_test_cases.json') if forward else None
    identity = {'direction': args.direction, 'source_index': digest(dataset / 'source_cases.jsonl'),
                'seed_file': digest(dataset / 'tf_test_cases.json') if forward else None,
                'config': config, 'target_python': sys.executable,
                'implementation': {path.name: digest(path) for path in sorted(CONFIG.parent.parent.glob('src/*.py'))}}

    with worker_lock(output), FrozenFixtures(dataset) as fixtures:
        rows = [row for row in fixtures.rows if row['source_status'] == 'eligible']
        if args.case_id:
            rows = [row for row in rows if row['case_id'] in args.case_id]
            unknown = set(args.case_id) - {row['case_id'] for row in rows}
            if unknown:
                raise ValueError(f'Unknown or source-ineligible IDs: {", ".join(sorted(unknown))}')
        state = output / 'run.json'
        if state.is_file() and load(state) != identity:
            raise ValueError('The output directory already belongs to a different experiment.')
        atomic_json(state, identity)
        reports = []
        for row in rows:
            case_id = row['case_id']
            record = output / 'cases' / f'{case_id}.json'
            if record.is_file():
                reports.append(load(record))
                continue
            fixture = output / 'fixtures' / case_id
            fixtures.extract(row, fixture)
            context = source_context(row, fixture, seeds)
            attempts = output / 'attempts' / case_id
            attempts.mkdir(parents=True, exist_ok=True)
            number = max((int(path.name) for path in attempts.iterdir() if path.name.isdecimal()), default=0) + 1
            evidence = attempts / f'{number:03d}'
            evidence.mkdir()
            result = run_case(context, fixture, evidence, config, forward)
            execution = result.get('execution', {})
            audit = build_audit_record(context, 'tensorscope', execution,
                                       result.get('target_code_path', execution.get('code_path')))
            report = {'case_id': case_id, 'source_api': row['source_api'], 'status': result['status'],
                      'executable': result['executable'], 'execution': result,
                      'source_contract': build_source_intent_contract(context), 'audit': audit}
            atomic_json(record, report)
            reports.append(report)
            print(f"{case_id} {result['status']}", flush=True)

        audits = [report['audit'] for report in reports]
        atomic_json(output / 'audits.json', audits)
        export_audit_csv(audits, output / 'reviews_template.csv')
        successes = sum(report['executable'] for report in reports)
        summary = {'N': len(reports), 'S': successes, 'S_over_N': successes / len(reports) if reports else None,
                   'P': None if successes else 0, 'intent_reviews_pending': successes}
        atomic_json(output / 'summary.json', summary)
        print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('direction', choices=DIRECTIONS)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--converter-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--case-id', action='append', default=[])
    run(parser.parse_args())


if __name__ == '__main__':
    main()
