"""Measure the standalone Gandalf components on the locked 45-task suite."""
from __future__ import annotations

import contextlib
from importlib.util import find_spec
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from experiments.code.shared.checkpoints import atomic_json, load, worker_lock
from experiments.code.shared.execution import child_environment
from experiments.code.shared.fixtures import DEFAULT_DATA

from .migration import freeze
from .output import compare_output, freeze_output
from .upstream import (
    CONFIG, LOCK_PATH, PACKAGE_ROOT, external_output, file_hash, layout_permutations, locked_path, verify_engine,
)


def frozen_tasks(dataset, config):
    lock_path = dataset / 'lock.json'
    if file_hash(lock_path) != config['suite_lock_sha256']:
        raise ValueError(f'Unexpected fixed-suite data lock: {lock_path}')
    lock = load(lock_path)
    for name, expected in lock['files'].items():
        path = locked_path(dataset, name)
        if file_hash(path) != expected:
            raise ValueError(f'Frozen task artifact differs from the lock: {path}')
    tasks = load(dataset / 'manifest.json')['tasks']
    if (len(tasks) != config['task_count'] or len({task['case_id'] for task in tasks}) != len(tasks)
            or len({task['abstract_op'] for task in tasks}) != config['operator_count']):
        raise ValueError('Unexpected size, case IDs or operator classes in the frozen suite')
    return tasks


def coverage_scope():
    scope = load(CONFIG / 'coverage.json')
    return {group: coverage_files(group, rows) for group, rows in scope['groups'].items()}


def coverage_files(group, rows):
    spec = find_spec('torch' if group == 'pytorch' else group)
    if spec is None or spec.origin is None:
        raise ValueError(f'Install the frozen version of {group} before measuring coverage')
    root = Path(spec.origin).parent
    files = [str(locked_path(root, row['path'])) for row in rows]
    for path, row in zip(files, rows):
        if file_hash(Path(path)) != row['sha256']:
            raise ValueError(f'Installed coverage source differs from the original locked file: {path}')
    return files


def coverage_summary(cov, groups, contexts, good_cases):
    data = cov.get_data()
    selected = {
        'all_attempts': None,
        'valid_pairs': [ctx for ctx in contexts if ctx.split('|', 1)[0] in good_cases],
        'construction': [ctx for ctx in contexts if ctx.endswith('_construct')],
        'execution': [ctx for ctx in contexts if ctx.endswith('_execute')],
    }
    views = {}
    for name, chosen in selected.items():
        data.set_query_contexts(None if chosen is None else [f'^(?:{"|".join(map(re.escape, chosen))})$'] if chosen else ['a^'])
        view = {}
        for group, files in groups.items():
            details = []
            for path in files:
                analysis = cov._analyze(path)
                arcs = analysis.branch_stats()
                details.append({'path': path, 'lines': len(analysis.statements),
                                'covered_lines': len(analysis.statements - analysis.missing),
                                'branch_exits': sum(total for total, _ in arcs.values()),
                                'covered_branch_exits': sum(taken for _, taken in arcs.values())})
            view[group] = {key: sum(row[key] for row in details)
                           for key in ('lines', 'covered_lines', 'branch_exits', 'covered_branch_exits')}
            view[group]['files'] = details
        views[name] = view
    return views


def evaluate(task, dataset, output, tf, torch, interpreters, permutations, cov, contexts):
    started, cpu_started = time.perf_counter(), time.process_time()
    case_id = task['case_id']
    record = {'case_id': case_id, 'operator': task['abstract_op'], 'errors': {}, 'stages': {},
              'tf_construct': False, 'pt_construct': False, 'tf_exec': False, 'pt_exec': False,
              'pair_match': False, 'reference_match': False}
    with np.load(locked_path(dataset, task['arrays_file']), allow_pickle=False) as data:
        array, reference = data['input'].copy(), data['reference'].copy()

    @contextlib.contextmanager
    def stage(name):
        start, cpu = time.perf_counter(), time.process_time()
        context = f'{case_id}|{name}'
        contexts.append(context)
        if cov:
            cov.start()
            cov.switch_context(context)
        try:
            yield
        finally:
            if cov:
                cov.stop()
            record['stages'][name] = {'wall_seconds': time.perf_counter() - start,
                                      'cpu_seconds': time.process_time() - cpu}

    objects, outputs, leaves = {}, {}, {}
    for framework, interpreter in interpreters.items():
        name = f'{framework}_construct'
        try:
            with stage(name):
                operator, shape = interpreter.get_op_and_shape(
                    task['abstract_op'], task['gandalf_params'], task['gandalf_input_shape'])
                value = array.copy()
                if framework == 'pt' and task['gandalf_channel_transport']:
                    value = np.transpose(value, permutations[value.ndim - 3]).copy()
                tensor = tf.convert_to_tensor(value) if framework == 'tf' else torch.from_numpy(value)
                objects[framework] = operator, tensor
                record[f'{framework}_native_output_shape_metadata'] = list(shape)
                record[name] = True
        except Exception as error:
            record['errors'][framework] = f'{type(error).__name__}: {error}'

    for framework, (operator, value) in objects.items():
        if framework == 'pt' and not record['tf_exec']:
            record['errors']['pt'] = 'Skipped because TensorFlow execution failed'
            continue
        try:
            with stage(f'{framework}_execute'), torch.no_grad():
                for layer in operator if isinstance(operator, list) else [operator]:
                    value = layer(value)
            record[f'{framework}_exec'] = True
            if not isinstance(value, (tuple, list, dict)):
                value = np.asarray(value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value.numpy())
                if framework == 'pt' and task['gandalf_channel_transport'] and value.ndim == array.ndim:
                    value = np.transpose(value, np.argsort(permutations[value.ndim - 3])).copy()
            record[f'{framework}_output'] = freeze_output(value, leaves, f'{framework}_output')
            outputs[framework] = value
        except Exception as error:
            record['errors'][framework] = f'{type(error).__name__}: {error}'

    record['construct'] = record['tf_construct'] and record['pt_construct']
    record['pair_exec'] = record['tf_exec'] and record['pt_exec']
    if record['pair_exec'] and outputs.keys() == {'tf', 'pt'}:
        pair = compare_output(outputs['tf'], outputs['pt'])
        tf_ref, pt_ref = (compare_output(outputs[key], reference) for key in ('tf', 'pt'))
        record.update(pair_match=pair['match'], reference_match=tf_ref['match'] and pt_ref['match'],
                      oracle={'pair': pair, 'tf_reference': tf_ref, 'pt_reference': pt_ref})
    if leaves:
        path = output / f'{case_id}.outputs.npz'
        np.savez(path, **leaves)
        record['output_archive_sha256'] = file_hash(path)
    record['wall_seconds'] = time.perf_counter() - started
    record['cpu_seconds'] = time.process_time() - cpu_started
    return record


def worker(dataset, output, upstream, seed, instrument):
    started = time.perf_counter()
    sys.path.insert(0, str(upstream))
    import psutil
    import tensorflow as tf
    import torch
    from src.interpreter.interpreter.tf_interpreter import TFInterpreter
    from src.interpreter.interpreter.torch_interpreter import TorchInterpreter

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    tf.random.set_seed(seed)
    np.random.seed(seed)
    interpreters = {'tf': TFInterpreter(), 'pt': TorchInterpreter()}
    tasks = frozen_tasks(dataset, load(CONFIG / 'fixed_suite.json'))
    context_ids = []
    cov = None
    if instrument:
        import coverage
        groups = coverage_scope()
        cov = coverage.Coverage(data_file=str(output / '.coverage'), branch=True,
                                include=[path for paths in groups.values() for path in paths], config_file=False)
    permutations = layout_permutations(upstream)
    rows = [evaluate(task, dataset, output, tf, torch, interpreters, permutations, cov, context_ids)
            for task in tasks]
    if cov:
        cov.save()
        good = {row['case_id'] for row in rows if row['pair_exec']}
        atomic_json(output / 'coverage.json', coverage_summary(cov, groups, context_ids, good))
    memory = psutil.Process().memory_info()
    atomic_json(output / 'completed.json', {'cases': rows, 'wall_seconds': time.perf_counter() - started,
                                            'process_cpu_seconds': time.process_time(),
                                            'peak_working_set_bytes': getattr(memory, 'peak_wset', None),
                                            'rss_at_completion_bytes': memory.rss})


def run_suite(dataset, output, upstream, repetitions, phase):
    dataset, upstream = dataset.resolve(), upstream.resolve()
    output = external_output(output)
    config = load(CONFIG / 'fixed_suite.json')
    tasks = frozen_tasks(dataset, config)
    pinned = verify_engine(upstream, load(LOCK_PATH))
    repetitions = repetitions or config['repetitions']
    provenance = {'suite_lock_sha256': config['suite_lock_sha256'], 'upstream': pinned,
                  'repetitions': repetitions, 'code_sha256': file_hash(Path(__file__))}
    with worker_lock(output / 'session'):
        freeze(output / 'protocol.json', provenance)
        if phase == 'prepare':
            return {'N': len(tasks), 'repetitions': repetitions, **pinned}
        if phase == 'coverage':
            coverage_scope()
        return run_repetitions(output, dataset, upstream, repetitions, phase, config)


def run_repetitions(output, dataset, upstream, repetitions, phase, config):
    results = []
    for iteration in range(1, repetitions + 1):
        directory = output / phase / f'run_{iteration:03d}'
        done = directory / 'completed.json'
        if phase == 'coverage' and not (output / 'performance' / directory.name / done.name).is_file():
            raise ValueError('Complete the performance phase before replaying coverage')
        if not done.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            seed = config['seed'] + iteration
            args = [sys.executable, '-B', '-m', 'gandalf_baseline.fixed_suite', str(dataset),
                    str(directory), str(upstream), str(seed), phase]
            env = {**child_environment(seed), 'PYTHONPATH': str(PACKAGE_ROOT / 'src')}
            env.pop('TF_ENABLE_ONEDNN_OPTS', None)
            with (directory / 'worker.log').open('wb') as log:
                subprocess.run(args, env=env, cwd=Path(DEFAULT_DATA).resolve().parent.parent,
                               stdout=log, stderr=subprocess.STDOUT, timeout=config['suite_timeout_seconds'], check=True)
        result = load(done)
        if phase == 'coverage':
            original = load(output / 'performance' / directory.name / done.name)
            fields = ('case_id', 'construct', 'pair_exec', 'pair_match', 'reference_match', 'tf_output', 'pt_output')
            manifests = [[{key: row.get(key) for key in fields} for row in run['cases']]
                         for run in (original, result)]
            if manifests[0] != manifests[1]:
                raise ValueError(f'Coverage replay changed native outputs or outcomes in {directory.name}')
        results.append(result)
    rows = [row for result in results for row in result['cases']]
    totals = {name: sum(row[name] for row in rows) for name in ('construct', 'pair_exec', 'pair_match', 'reference_match')}
    summary = {'N': len(rows), 'repetitions': repetitions, **totals,
               'reference_success_rate': totals['reference_match'] / len(rows),
               'conditional_reference_agreement': (totals['reference_match'] / totals['pair_exec']
                                                   if totals['pair_exec'] else None),
               'per_run': [{key: value for key, value in result.items() if key != 'cases'} for result in results]}
    atomic_json(output / phase / 'summary.json', summary)
    return summary


if __name__ == '__main__':
    data_dir, output_dir, upstream_dir, worker_seed, mode = sys.argv[1:]
    worker(Path(data_dir), Path(output_dir), Path(upstream_dir), int(worker_seed), mode == 'coverage')
