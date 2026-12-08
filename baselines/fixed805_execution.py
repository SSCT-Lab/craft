"""Fixed805 execution; source replay is diagnostic, never an intent label."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil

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
            # Published source fixtures print type(result).__name__. This exact
            # type-name diagnostic does not access private implementation state.
            type_name = (node.attr == '__name__' and isinstance(node.value, ast.Call)
                         and isinstance(node.value.func, ast.Name) and node.value.func.id == 'type'
                         and len(node.value.args) == 1 and not node.value.keywords)
            if not type_name:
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
        if config.get('source_reference_manifest'):
            return reuse_source_replay(rows, fixtures, output, config)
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


def reuse_source_replay(rows, fixtures, output, config):
    """Copy verified reference outputs after a target-only checker correction."""
    reference_path = Path(config['source_reference_manifest'])
    reference = load(reference_path)
    original = Path(reference['directory'])
    for name in ['protocol', 'summary']:
        if digest(original / (name + '.json')) != reference[name + '_sha256']:
            raise ValueError('Changed source reference ' + name)
    protocol, summary = load(original / 'protocol.json'), load(original / 'summary.json')
    if (protocol['case_ids'] != [r['case_id'] for r in rows]
            or protocol['versions'] != config['versions']
            or protocol['timeout'] != config['execution_timeout_seconds']
            or summary['completed'] != len(rows) or summary['N'] != len(rows)):
        raise ValueError('Reference source protocol differs')
    snapshot = Path(reference['source_execution_snapshot'])
    if digest(snapshot) != reference['source_execution_snapshot_sha256']:
        raise ValueError('Changed original source execution snapshot')
    if reference['source_execution_snapshot_sha256'] not in protocol['assets'].values():
        raise ValueError('Source snapshot was not part of the original protocol')
    for path in [snapshot, Path(__file__)]:
        function = next(n for n in ast.parse(path.read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'execute')
        sha = hashlib.sha256(ast.dump(function, include_attributes=False).encode()).hexdigest()
        if sha != reference['execute_ast_sha256']:
            raise ValueError('Source execution function changed')
    if digest(Path(__file__).with_name('fixed805_worker.py')) != reference['source_worker_sha256']:
        raise ValueError('Source worker changed')
    for name, expected in reference['execution_dependencies'].items():
        if digest(Path(name)) != expected:
            raise ValueError('Source execution dependency changed')
    freeze(output / 'protocol.json', {
        'kind': 'verified_existing_source_replay', 'reference_manifest': str(reference_path),
        'reference_manifest_sha256': digest(reference_path), 'case_ids': protocol['case_ids'],
        'versions': config['versions'], 'timeout': config['execution_timeout_seconds']})
    executed = 0
    for row in rows:
        verify_fixture(row, fixtures / row['case_id'])
        src, dst = original / row['case_id'], output / row['case_id']
        receipt = src / 'receipt.json'
        if digest(receipt) != reference['source_receipts'][row['case_id']]:
            raise ValueError('Changed source receipt')
        saved = load(receipt)
        expected_files = {**saved['sha256'], 'receipt.json': digest(receipt)}
        dst.mkdir(exist_ok=True)
        for name, expected in expected_files.items():
            if Path(name).name != name or digest(src / name) != expected:
                raise ValueError('Changed or invalid source evidence')
            if not (dst / name).exists():
                temporary = dst / ('.' + name + '.copying')
                shutil.copyfile(src / name, temporary)
                temporary.replace(dst / name)
            if digest(dst / name) != expected:
                raise ValueError('Changed copied source evidence')
        executed += bool(saved['executable'])
    if executed != summary['executed']:
        raise ValueError('Source reference count mismatch')
    atomic_json(output / 'summary.json', summary)
    atomic_json(output / 'reused_source.json', {
        'reference_manifest_sha256': digest(reference_path), 'verified_cases': len(rows),
        'execution_repeated': False, 'target_checker_only_changed': True})
    return summary
