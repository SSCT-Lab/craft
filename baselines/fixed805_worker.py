"""Credential-free native TF source / PyTorch target worker."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys
import traceback

import numpy as np

from experiments.code.shared.checkpoints import atomic_json
from experiments.code.shared.numeric_oracle import save_outputs
from .fixed805_inputs import input_bindings


def main() -> int:
    framework, code, fixture, output, seed = sys.argv[1:]
    code, fixture, output = map(Path, (code, fixture, output))
    seed = int(seed)
    np.random.seed(seed)
    operations, loaded = [], []
    report = {'executed': False, 'framework': framework, 'operations': operations,
              'loaded_input_keys': loaded}
    try:
        if framework == 'torch':
            import torch
            from torch.utils._python_dispatch import TorchDispatchMode
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            torch.manual_seed(seed)
            specs = input_bindings(fixture)
            with np.load(fixture / 'source.npz', allow_pickle=False) as archive:
                arrays = {k: archive[k].copy() for k in archive.files}

            def tensor(key):
                dtype = specs[key]['dtype']
                if dtype == 'string' or not hasattr(torch, dtype):
                    raise TypeError(f'Frozen source dtype {dtype} has no native PyTorch tensor dtype')
                loaded.append(key)
                return torch.tensor(arrays[key].copy(), dtype=getattr(torch, dtype))

            class Observe(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    if len(operations) < 128:
                        operations.append(str(func))
                    return func(*args, **(kwargs or {}))

            with Observe():
                namespace = runpy.run_path(str(code), run_name='__main__',
                                          init_globals={'tensor': tensor, 'torch': torch})
            if not operations:
                raise ValueError('No native PyTorch operation observed')
        else:
            import tensorflow as tf
            from tensorflow.python.framework import op_callbacks
            tf.config.set_visible_devices([], 'GPU')
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
            tf.random.set_seed(seed)

            def observe(op_type, inputs, attrs, outputs, op_name=None, graph=None):
                if len(operations) < 128:
                    operations.append(op_type.decode() if isinstance(op_type, bytes) else op_type)

            op_callbacks.add_op_callback(observe)
            try:
                namespace = runpy.run_path(str(code), run_name='__main__')
            finally:
                op_callbacks.remove_op_callback(observe)
        result = namespace['result']
        report['executed'] = True
        report['output_structure'] = type(result).__name__
        try:
            save_outputs(output / 'outputs.npz', result)
        except (ValueError, TypeError, RuntimeError, OSError) as exc:
            report['diagnostic_error'] = f'{type(exc).__name__}: {exc}'[:1500]
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'[:2000]
        traceback.print_exc()
    atomic_json(output / 'trace.json', report)
    return 0 if report['executed'] else 1


if __name__ == '__main__':
    sys.exit(main())
