"""Isolated native execution. Entry point used by execution.run_worker."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys
import traceback

import numpy as np

from experiments.craft_vs_tensorscope.tensorflow2pytorch.code.numeric_oracle import save_outputs

from .common import read, write


def execute_torch(code, fixture, seed, trace):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if len(trace) < 128:
                trace.append(str(func))
            return func(*args, **(kwargs or {}))

    with Observe():
        return runpy.run_path(str(code), run_name='__main__',
                              init_globals={'fixture_path': fixture / 'inputs.npz'})['result']


def execute_tensorflow(code, fixture, seed, trace):
    import tensorflow as tf
    from tensorflow.python.framework import op_callbacks

    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.random.set_seed(seed)
    specs = read(fixture / 'frozen_case.json')['tensors']
    with np.load(fixture / 'inputs.npz', allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}

    def observe(op_type, inputs, attrs, outputs, op_name=None, graph=None):
        if len(trace) < 128:
            trace.append(op_type.decode('utf-8', errors='replace') if isinstance(op_type, bytes) else op_type)

    # Eager tf.constant can bypass the general op callback.
    constant = tf.constant

    def traced_constant(*args, **kwargs):
        value = constant(*args, **kwargs)
        observe('Const', (), (), (value,))
        return value

    def tensor(key):
        spec = specs[key]
        value = arrays[key]
        dtype = tf.dtypes.as_dtype(spec['dtype'])
        if spec['dtype'] == 'bfloat16':
            return tf.cast(constant(value), dtype)
        return constant(value, dtype=dtype)

    op_callbacks.add_op_callback(observe)
    tf.constant = traced_constant
    try:
        namespace = runpy.run_path(str(code), run_name='__main__', init_globals={'tensor': tensor, 'tf': tf})
        if 'result' not in namespace:
            raise ValueError('The target must assign its computed output to result.')
        if not trace:
            raise ValueError('No native TensorFlow operation was observed.')
        return namespace['result']
    finally:
        tf.constant = constant
        op_callbacks.remove_op_callback(observe)


def main():
    framework, code, fixture, output, seed = sys.argv[1:]
    code, fixture, output = map(Path, (code, fixture, output))
    seed = int(seed)
    np.random.seed(seed)
    operations = []
    report = {'executed': False, 'framework': framework, 'operations': operations}
    try:
        operation = execute_torch if framework == 'torch' else execute_tensorflow
        result = operation(code, fixture, seed, operations)
        report['executed'] = True
        report['output_structure'] = type(result).__name__
        try:
            save_outputs(output / 'outputs.npz', result)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            report['diagnostic_error'] = f'{type(exc).__name__}: {exc}'[:1500]
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'[:2000]
        traceback.print_exc()
    write(output / 'trace.json', report)
    return 0 if report['executed'] else 1


if __name__ == '__main__':
    sys.exit(main())
