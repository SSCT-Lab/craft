"""Fixed805 execution; source replay is diagnostic, never an intent label."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments.code.shared.checkpoints import atomic_json, digest, load, worker_lock
from experiments.code.shared.execution import static_checks
from experiments.code.shared.reverse.execution import diagnostic, run_worker
from .fixed700 import freeze
from .fixed805_inputs import source_case, verify_fixture


def check_target(body: str) -> None:
    checks = static_checks(body)
    if not checks['ok']:
        raise ValueError(', '.join(checks['errors']))
    allowed = {'torch', 'numpy', 'math', 'typing', 'itertools', 'functools', 'collections'}
    for node in ast.walk(ast.parse(body)):
        if isinstance(node, ast.Import):
            if any(a.name.split('.')[0] not in allowed for a in node.names):
                raise ValueError('Unsupported target import')
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or '').split('.')
            if node.level or parts[0] not in allowed or any(x.startswith('_') for x in parts):
                raise ValueError('Private or unsupported target import')
        elif isinstance(node, ast.Attribute) and node.attr.startswith('__'):
            raise ValueError('Private target attribute')
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {'open', 'input', 'exit', 'quit'}:
                raise ValueError('External I/O is not part of generated targets')
            if isinstance(node.func, ast.Attribute) and node.func.attr in {'load', 'save', 'loadtxt', 'savetxt', 'savez', 'savez_compressed', 'fromfile', 'tofile'}:
                raise ValueError('Generated targets must use the frozen tensor loader')


def execute(framework: str, case: dict, fixture: Path, evidence: Path,
            timeout: int, body: str | None = None) -> dict:
    fixture, evidence = Path(fixture).resolve(), Path(evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    path = evidence / 'target.py' if framework == 'torch' else fixture / 'source.py'
    if framework == 'torch':
        path.write_text(body + '\n', encoding='utf-8')
        try:
            check_target(body)
        except (SyntaxError, ValueError) as exc:
            record = {'executable': False, 'status': 'target_code_rejected', 'error': str(exc), 'code_sha256': digest(path)}
            atomic_json(evidence / 'execution.json', record)
            return record
    record = run_worker('baselines.fixed805_worker', (framework, path, fixture, evidence, case['seed']),
                        evidence, case['seed'], timeout)
    trace_path = evidence / 'trace.json'
    trace = load(trace_path) if trace_path.exists() else {}
    record.update(trace)
    record.update(code_path=str(path), target_code_path=str(path) if framework == 'torch' else None,
                  code_sha256=digest(path), trace_path=str(trace_path), output_dir=str(evidence),
                  executable=record['exit_code'] == 0 and not record['timed_out'] and trace.get('executed', False))
    record['status'] = 'executed' if record['executable'] else 'timeout' if record['timed_out'] else 'execution_failed'
    atomic_json(evidence / 'execution.json', record)
    return record


def ensure_source_replay(rows: list[dict], fixtures: Path, output: Path, config: dict) -> dict:
    with worker_lock(output):
        freeze(output / 'protocol.json', {'case_ids': [r['case_id'] for r in rows],
                'assets': {str(Path(__file__).resolve()): digest(Path(__file__)),
                           str(Path(__file__).with_name('fixed805_worker.py').resolve()): digest(Path(__file__).with_name('fixed805_worker.py'))},
                'versions': config['versions'], 'timeout': config['execution_timeout_seconds']})

        def one(row):
            fixture, dest = fixtures / row['case_id'], output / row['case_id']
            verify_fixture(row, fixture)
            receipt = dest / 'receipt.json'
            if receipt.exists():
                saved = load(receipt)
                for name, expected in saved['sha256'].items():
                    if digest(dest / name) != expected:
                        raise ValueError('Source replay evidence changed')
                return saved['executable']
            result = execute('tf', source_case(row, fixture), fixture, dest,
                             config['execution_timeout_seconds'])
            atomic_json(receipt, {'executable': result['executable'],
                                 'sha256': {p.name: digest(p) for p in dest.iterdir() if p.is_file()}})
            return result['executable']

        records = []
        with ThreadPoolExecutor(max_workers=config['workers']) as pool:
            futures = [pool.submit(one, row) for row in rows]
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 100 == 0:
                    print(f'TF source replay {len(records)}/{len(rows)}', flush=True)
        result = {'N': len(rows), 'completed': len(records), 'executed': sum(records),
                  'used_for_S_or_P': False, 'cohort_modified': False}
        atomic_json(output / 'summary.json', result)
        return result
