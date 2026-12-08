"""Prepare immutable source/target material for independent semantic reviews."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load
from experiments.code.shared.intent import build_audit_record
from .fixed805 import ROOT, freeze, cohort, source_case


def prepare(output):
    runs = ROOT / 'baselines/runs/fixed805-20261208-v3'
    original_runs = ROOT / 'baselines/runs/fixed805-20261208'
    fixtures = original_runs / 'dllens/fixtures'
    _, rows = cohort()
    by_case = {r['case_id']: r for r in rows}
    candidates = {}

    def add(audit, method, stage, execution, target_path):
        if not audit['audit_required']:
            return
        review_id, case_id = audit['review_id'], audit['case_id']
        if review_id in candidates:
            if stage not in candidates[review_id]['stages']:
                candidates[review_id]['stages'].append(stage)
            return
        fixture = fixtures / case_id
        normalized = dict(audit, source_code_path=str(fixture / 'source.py'), inputs_path=str(fixture / 'frozen_inputs.npz'),
                          target_code_path=str(target_path))
        paths = [fixture / 'source.py', fixture / 'frozen_case.json', fixture / 'frozen_inputs.npz', fixture / 'source.npz', target_path, ROOT / 'baselines/fixed805_inputs.py', ROOT / 'baselines/fixed805_worker.py']
        native_sources = {}
        if method == 'gandalf':
            binding = load(target_path)
            engine = ROOT / 'baselines/work/fixed805/gandalf/engine'
            constructor = binding['registered_constructor'].split('.')
            native_paths = [engine / 'src/interpreter/interpreter/ops' / (constructor[1] + '.py')]
            for layer in execution.get('native_layers', []):
                native_paths.append(engine / (layer['type'].rsplit('.', 1)[0].replace('.', '/') + '.py'))
            for path in native_paths:
                if path.is_file():
                    paths.append(path)
                    native_sources[str(path)] = path.read_text()
            paths.append(Path(audit['execution_path']))
            for name in ['native_worker.py', 'native_adapter.py']:
                path = ROOT / 'experiments/code/gandalf/src/gandalf_baseline/tensorflow2pytorch' / name
                paths.append(path)
                native_sources[str(path)] = path.read_text()
        else:
            paths += [target_path.with_name('execution.json')]
            source_output = runs / 'source_replay' / case_id / 'trace.json'
            if source_output.exists(): paths.append(source_output)
            if target_path.with_name('trace.json').exists(): paths.append(target_path.with_name('trace.json'))
        output_structure = target_path.with_name('target_outputs.json' if method == 'gandalf' else 'outputs.json')
        material = {'review_id': review_id, 'case_id': case_id, 'source_api': audit['source_api'],
                    'source_code': (fixture / 'source.py').read_text(), 'frozen_case': load(fixture / 'frozen_case.json'),
                    'source_context': source_case(by_case[case_id], fixture),
                    'target_program_or_binding': target_path.read_text(), 'native_operator_sources': native_sources,
                    'execution': execution,
                    'output_structure': load(output_structure) if output_structure.exists() else None,
                    'evidence_paths': [str(p) for p in dict.fromkeys(paths)],
                    'evidence_sha256': {str(p): digest(p) for p in dict.fromkeys(paths)},
                    'numeric_agreement_is_not_a_review_label': True}
        bundle = output / 'materials' / (review_id + '.json')
        freeze(bundle, material)
        candidates[review_id] = {'review_id': review_id, 'case_id': case_id, 'source_api': audit['source_api'],
                                 'method': method, 'stages': [stage], 'audit': normalized,
                                 'material_path': str(bundle), 'material_sha256': digest(bundle)}

    for method in ['dllens', 'mirrorfuzz']:
        run = runs / method
        for path in sorted(run.glob('cases/*/terminal.json')):
            terminal = load(path)
            if terminal['S']:
                chosen = path.parent / f'attempt_{terminal["selected_attempt"]}/target/target.py'
                add(terminal['audit'], method, 'final', load(chosen.with_name('execution.json')), chosen)
            if terminal['S_first']:
                target = path.parent / 'attempt_1/target/target.py'
                execution = load(target.with_name('execution.json'))
                case = source_case(by_case[terminal['case_id']], fixtures / terminal['case_id'])
                audit = build_audit_record(case, method, execution, target_code_path=str(target))
                add(audit, method, 'first', execution, target)
    for audit in load(original_runs / 'gandalf/audits.json'):
        add(audit, 'gandalf', 'final', load(Path(audit['execution_path'])), Path(audit['target_code_path']))
    entries = sorted(candidates.values(), key=lambda r: (r['source_api'], r['review_id']))
    atomic_json(output / 'manifest.json', {'schema_version': 1, 'reviewer_kind': 'independent_agent',
                                          'not_human_gold_labels': True, 'N_per_method': 805,
                                          'cases': entries, 'distinct_programs': len(entries)})
    return {'distinct_programs': len(entries), 'by_method': {m: sum(r['method'] == m for r in entries)
                                                           for m in ['dllens', 'gandalf', 'mirrorfuzz']}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'baselines/reports/fixed805/intent_reviews')
    args = parser.parse_args()
    print(json.dumps(prepare(args.output.resolve())))


if __name__ == '__main__': main()
