"""Fixed-seed counterpart: Torch export, ONNX conversion, then native TF execution."""
from __future__ import annotations

from pathlib import Path

from experiments.pytorch2tensorflow_comparison.code.common import read
from experiments.pytorch2tensorflow_comparison.code.execution import diagnostic, execute, run_worker

WORKER = 'experiments.craft_vs_tensorscope.pytorch2tensorflow.code.convert'


def stage(name, case, fixture, folder, protocol, extra):
    folder = Path(folder).resolve()
    result = run_worker(WORKER, (name, fixture, folder, extra), folder, case['seed'],
                        protocol['conversion_timeout_seconds'], protocol.get('tensorscope_python'))
    path = folder / 'stage.json'
    metadata = read(path) if path.is_file() else {'status': 'timeout' if result['timed_out'] else 'worker_failed'}
    if metadata['status'] == 'dependency_unavailable':
        raise RuntimeError(metadata['error'])
    return {**result, **metadata}


def run(case, fixture, source_directory, method_dir, protocol):
    export_dir = method_dir / 'export'
    exported = stage('export', case, fixture, export_dir, protocol, protocol['onnx_opset'])
    if exported['status'] != 'exported' or exported['exit_code'] != 0:
        return {'status': 'torch_onnx_export_failed', 'executable': False, 'export': exported}
    conversion_dir = method_dir / 'conversion'
    converted = stage('convert', case, fixture, conversion_dir, protocol, export_dir)
    if converted['status'] != 'converted' or converted['exit_code'] != 0:
        return {'status': converted['status'], 'executable': False, 'export': exported, 'conversion': converted}
    dest = conversion_dir / 'graph.pb'
    body = f'''graph_def = tf.compat.v1.GraphDef()
graph_def.ParseFromString(tf.io.read_file({str(dest)!r}).numpy())
program = tf.compat.v1.wrap_function(lambda: tf.import_graph_def(graph_def, name=''), [])
bindings = {converted['input_bindings']!r}
feeds = [program.graph.get_tensor_by_name(name) for _, name in bindings]
fetches = [program.graph.get_tensor_by_name(name) for name in {converted['output_bindings']!r}]
compute = program.prune(feeds=feeds, fetches=fetches)
results = compute(*[tensor(key) for key, _ in bindings])
result = results[0] if len(results) == 1 else results
'''
    target_dir = method_dir / 'target'
    execution = execute('tf', case, fixture, target_dir, protocol['execution_timeout_seconds'], body=body, converted=True)
    return {'status': execution['status'], 'executable': execution['executable'], 'export': exported,
            'conversion': converted, 'execution': execution,
            'numeric_diagnostic': diagnostic(source_directory, target_dir, protocol)}
