"""Credential-free subprocess execution and evidence for the reverse comparison."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import threading

from experiments.craft_vs_crossprobe.tensorflow2pytorch.code.execution import (
    _drain, _terminate_tree, child_environment,
)
from experiments.craft_vs_tensorscope.tensorflow2pytorch.code.numeric_oracle import compare_output_files

from .common import REPO, read, sha, write

SAFE_IMPORTS = {'tensorflow', 'numpy', 'math', 'typing', 'itertools', 'functools', 'collections'}
BLOCKED_CALLS = {'open', 'exec', 'eval', 'compile', '__import__', 'input', 'exit', 'quit'}
BLOCKED_TF = {'config', 'data', 'debugging', 'distribute', 'io', 'saved_model', 'sysconfig', 'train'}


def check_target(body, converted=False):
    tree = ast.parse(body)
    blocked_tf = BLOCKED_TF - {'io'} if converted else BLOCKED_TF
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split('.')[0] not in SAFE_IMPORTS for alias in node.names):
                raise ValueError('Target code imports a non-TensorFlow research dependency.')
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or '').split('.')
            if node.level or parts[0] not in SAFE_IMPORTS or any(p.startswith('_') for p in parts):
                raise ValueError('Target code imports a private or unsupported dependency.')
            if parts[0] == 'tensorflow' and any(p in blocked_tf for p in (*parts[1:], *(a.name for a in node.names))):
                raise ValueError('External I/O or global configuration in a generated target.')
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith('__') or node.attr in blocked_tf:
                raise ValueError(f'Unsupported target attribute: {node.attr}')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            raise ValueError(f'Unsupported target call: {node.func.id}')


def run_worker(module, args, evidence, seed, timeout, python=None):
    evidence = Path(evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    env = child_environment(seed)
    env.update(PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               TF_CPP_MIN_LOG_LEVEL='2', TF_ENABLE_ONEDNN_OPTS='0')
    dlls = Path(sys.base_prefix) / 'Library' / 'bin'
    if dlls.is_dir():
        env['PATH'] = str(dlls) + os.pathsep + env.get('PATH', '')
    command = [str(python or sys.executable), '-B', '-X', 'utf8', '-m', module, *map(str, args)]
    proc = subprocess.Popen(command, env=env, cwd=evidence, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0,
                            start_new_session=os.name != 'nt')
    stats = {}
    threads = [threading.Thread(target=_drain, args=(pipe, evidence / f'{name}.txt', 64 * 1024, stats, name),
                                daemon=True) for name, pipe in [('stdout', proc.stdout), ('stderr', proc.stderr)]]
    for thread in threads:
        thread.start()
    expired = False
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        expired = True
        _terminate_tree(proc)
        code = proc.wait(timeout=10)
    for thread in threads:
        thread.join(timeout=10)
    return {'exit_code': code, 'timed_out': expired, **stats}


def execute(framework, case, fixture, evidence, timeout, body=None, converted=False):
    fixture, evidence = Path(fixture).resolve(), Path(evidence).resolve()
    evidence.mkdir(parents=True, exist_ok=False)
    if framework == 'tf':
        path = evidence / 'target.py'
        path.write_text(body + '\n', encoding='utf-8', newline='\n')
        try:
            check_target(body, converted=converted)
        except (SyntaxError, ValueError) as exc:
            record = {'executable': False, 'status': 'target_code_rejected', 'error': str(exc),
                      'code_sha256': sha(path)}
            write(evidence / 'execution.json', record)
            return record
    else:
        path = fixture / 'source.py'
    result_file = evidence / 'trace.json'
    record = run_worker('experiments.pytorch2tensorflow_comparison.code.worker',
                        (framework, path, fixture, evidence, case['seed']), evidence, case['seed'], timeout)
    trace = read(result_file) if result_file.is_file() else {}
    record.update(trace)
    record.update(code_path=str(path), code_sha256=sha(path), trace_path=str(result_file),
                  executable=(record['exit_code'] == 0 and not record['timed_out'] and trace.get('executed', False)))
    record['status'] = ('executed' if record['executable'] else
                        'timeout' if record['timed_out'] else 'execution_failed')
    write(evidence / 'execution.json', record)
    return record


def diagnostic(source_directory, target_directory, protocol):
    source = Path(source_directory) / 'outputs.npz'
    target = Path(target_directory) / 'outputs.npz'
    if not (source.is_file() and target.is_file()):
        return {'agrees': None, 'reason': 'output_archive_unavailable', 'used_for_S_or_P': False}
    try:
        return compare_output_files(source, target, atol=protocol['atol'], rtol=protocol['rtol'])
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        return {'agrees': None, 'reason': str(exc), 'used_for_S_or_P': False}
