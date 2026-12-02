"""TensorScope reverse conversion workers: PyTorch→ONNX and ONNX→native TensorFlow."""
from __future__ import annotations

import importlib
import hashlib
from pathlib import Path
import runpy
import sys
import traceback

import numpy as np

from experiments.craft_vs_tensorscope.tensorflow2pytorch.code.tensorscope_constraints import (
    ConstraintSet, JointConstraints, ParameterDomain,
)
from experiments.pytorch2tensorflow_comparison.code.common import read, sha, tensor_ref, write


def onnx_spec(value):
    import onnx

    spec = value.type.tensor_type
    return {'dtype': str(onnx.helper.tensor_dtype_to_np_dtype(spec.elem_type)),
            'shape': [d.dim_value if d.HasField('dim_value') else None for d in spec.shape.dim]}


def export_onnx(fixture, output, opset):
    import onnx
    import torch

    torch.set_num_threads(1)
    case = read(fixture / 'frozen_case.json')
    torch.manual_seed(case['seed'])
    src = runpy.run_path(str(fixture / 'source.py'))
    data = src['load_inputs']()
    names = [key for key, spec in case['tensors'].items() if not spec['role'].startswith('state.')]
    if not names:
        raise ValueError('The export track requires at least one frozen tensor input.')

    class Operator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if case['module']:
                self.operator = src['build_module'](data)

        def forward(self, *args):
            values = dict(zip(names, args))
            if case['module']:
                return self.operator(values[case['forward_input']['tensor']])
            return src['call'](values)

    if case['module'] and not tensor_ref(case['forward_input']):
        raise ValueError('Module export requires a single frozen tensor forward input.')
    exporter = Operator()
    model_path = output / 'model.onnx'
    torch.onnx.export(exporter, tuple(data[key] for key in names), str(model_path), input_names=names,
                      opset_version=opset, dynamo=False, training=torch.onnx.TrainingMode.PRESERVE,
                      do_constant_folding=False)
    graph = onnx.load(model_path)
    onnx.checker.check_model(graph)
    graph = onnx.shape_inference.infer_shapes(graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, model_path)
    if not graph.graph.input or any(v.name not in names for v in graph.graph.input):
        raise ValueError('Exported graph lost its frozen input binding.')
    return {'source_api': case['source_api'], 'opset': opset, 'onnx_sha256': sha(model_path),
            'inputs': {v.name: onnx_spec(v) for v in graph.graph.input},
            'outputs': {v.name: onnx_spec(v) for v in graph.graph.output},
            'onnx_nodes': [{'operator': n.op_type, 'domain': n.domain, 'inputs': list(n.input),
                            'outputs': list(n.output)} for n in graph.graph.node]}


def input_constraints(case, inputs, tf_specs, initializers):
    observations, source, target = {}, [], []
    for name, onnx_value in inputs.items():
        observed = case['tensors'][name]
        converted = initializers[name] if name in initializers else tf_specs[name]
        converted_origin = 'constant ONNX parameter kept at its frozen value' if name in initializers else 'TensorFlow graph input'
        observations[name] = {'dtype': observed['dtype'], 'shape': observed['shape']}
        for value, origin, domains in [(observed, 'frozen PyTorch descriptor', source),
                                       (onnx_value, 'ONNX graph input', target),
                                       (converted, converted_origin, target)]:
            shape = tuple(value['shape'])
            domains.append(ParameterDomain(name=name, dtypes=(value['dtype'],),
                                           rank=(len(shape), len(shape)), shape=shape, provenance=origin))
    left, right = ConstraintSet(source), ConstraintSet(target)
    constraints = JointConstraints(left, right, max_rank=max(1, *(len(v['shape']) for v in observations.values())))
    return {'source': left.to_dict(), 'target': right.to_dict(), 'observed': observations,
            'intersection': constraints.check_observations(observations),
            'scope': 'Declared input dtype, rank and dimensions of the actual exported signature',
            'unmodeled': ['PyTorch and TensorFlow internal kernel predicates']}


def bind_static_kernels(model_path, output, arrays, exported):
    """Supply the converter exact frozen Conv kernels at its initializer boundary."""
    import onnx

    model = onnx.load(model_path)
    uses = {}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name in arrays:
                uses.setdefault(name, []).append((node.op_type, index))
    names = [name for name, positions in uses.items()
             if all(op in ('Conv', 'ConvTranspose') and index in (1, 2) for op, index in positions)]
    if not names:
        return model_path, {}
    inputs = [value for value in model.graph.input if value.name not in names]
    if not inputs:
        raise ValueError('ONNX Conv kernel binding would remove every data input.')
    initializers = {}
    for name in names:
        value = arrays[name]
        spec = {'shape': list(value.shape), 'dtype': str(value.dtype)}
        if spec != exported['inputs'][name]:
            raise ValueError(f'Frozen kernel does not match its ONNX signature: {name}')
        initializer = onnx.numpy_helper.from_array(value, name=name)
        if onnx.numpy_helper.to_array(initializer).tobytes() != value.tobytes():
            raise ValueError(f'Kernel bytes changed in ONNX initializer: {name}')
        model.graph.initializer.append(initializer)
        initializers[name] = {**spec, 'sha256': hashlib.sha256(value.tobytes()).hexdigest(), 'uses': uses[name]}
    del model.graph.input[:]
    model.graph.input.extend(inputs)
    onnx.checker.check_model(model)
    path = output / 'bound_kernels.onnx'
    onnx.save(model, path)
    return path, initializers


def output_layout_permutations(exported, model):
    spatial = {'Conv', 'ConvTranspose', 'AveragePool', 'GlobalAveragePool', 'MaxPool', 'GlobalMaxPool'}
    origins = {value: node['operator'] for node in exported['onnx_nodes'] for value in node['outputs']}
    permutations = {}
    for index, ((name, spec), tensor) in enumerate(zip(exported['outputs'].items(), model.outputs)):
        shape = spec['shape']
        if origins.get(name) not in spatial or len(shape) not in (3, 4, 5) or None in shape:
            continue
        actual = tensor.shape.as_list()
        if actual != shape and actual == [shape[0], *shape[2:], shape[1]]:
            permutations[index] = [0, len(shape) - 1, *range(1, len(shape) - 1)]
    return permutations


def native_tensorflow(fixture, output, export_dir):
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    # The converter's optional dependencies are installed only in the reverse experiment directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.deps'))
    try:
        converter = importlib.import_module('onnx2tf.onnx2tf')
    finally:
        sys.path.pop(0)
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    case = read(fixture / 'frozen_case.json')
    exported = read(export_dir / 'stage.json')
    model_path = export_dir / 'model.onnx'
    if sha(model_path) != exported['onnx_sha256']:
        raise ValueError('The exported ONNX artifact changed before conversion.')
    with np.load(fixture / 'inputs.npz', allow_pickle=False) as data:
        arrays = {name: data[name] for name in exported['inputs']}
    conversion_path, initializers = bind_static_kernels(model_path, output, arrays, exported)
    names = [name for name in arrays if name not in initializers]
    arrays = {name: arrays[name] for name in names}
    frozen_image = next((a for a in arrays.values() if a.ndim == 4 and a.shape[-1] == 3), None)
    probes = []
    for name, value in arrays.items():
        path = output / f'{name}.npy'
        np.save(path, value, allow_pickle=False)
        probes.append([name, str(path)])

    def frozen_validation_image():
        if frozen_image is None:
            raise ValueError('The converter requested an image probe absent from the frozen input.')
        return frozen_image.astype(np.float32)

    # onnx2tf 1.28 can request an image even when custom inputs are supplied.
    # Give that validation path the actual frozen input and keep conversion offline.
    original_image_provider = converter.download_test_image_data
    converter.download_test_image_data = frozen_validation_image
    try:
        model = converter.convert(input_onnx_file_path=str(conversion_path),
                                  output_folder_path=str(output / 'conversion_aux'),
                                  keep_shape_absolutely_input_names=names, not_use_onnxsim=True,
                                  not_use_opname_auto_generate=True, disable_model_save=True,
                                  custom_input_op_name_np_data_path=probes, non_verbose=True)
    finally:
        converter.download_test_image_data = original_image_provider
    model_input_names = [tensor.name.split(':', 1)[0] for tensor in model.inputs]
    if set(model_input_names) != set(names) or len(names) != len(model_input_names):
        raise ValueError(f'ONNX/TensorFlow input names did not line up: {model_input_names!r}')
    specs = {name: tf.TensorSpec(tensor.shape, tensor.dtype, name=name)
             for name, tensor in zip(model_input_names, model.inputs)}
    tf_specs = {name: {'dtype': spec.dtype.name, 'shape': spec.shape.as_list()} for name, spec in specs.items()}
    joint = input_constraints(case, exported['inputs'], tf_specs, initializers)
    write(output / 'joint_constraints.json', joint)
    if not joint['intersection']['satisfiable']:
        return {'status': 'joint_constraints_reject_frozen_seed', 'input_names': model_input_names}
    permutations = output_layout_permutations(exported, model)

    class Target(tf.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        @tf.function(autograph=False)
        def run(self, *values):
            data = values[0] if len(values) == 1 else list(values)
            leaves = tf.nest.flatten(self.model(data, training=False))
            return {f'y{i}': tf.transpose(value, permutations[i]) if i in permutations else value
                    for i, value in enumerate(leaves)}

    target = Target()
    concrete = target.run.get_concrete_function(*[specs[name] for name in model_input_names])
    output_names = [f'y{i}' for i in range(len(concrete.structured_outputs))]
    if len(output_names) != len(exported['outputs']):
        raise ValueError('TensorFlow conversion changed the number of ONNX output leaves.')
    # A frozen GraphDef keeps variables as constants and avoids the Windows
    # SaveV2 checkpoint/path behavior. It is executed in an independent TF process.
    frozen = convert_variables_to_constants_v2(concrete, lower_control_flow=False)
    if len(frozen.inputs) != len(model_input_names):
        raise ValueError('Unexpected resource inputs remain in the converted TensorFlow graph.')
    graph = frozen.graph.as_graph_def(add_shapes=True)
    path = output / 'graph.pb'
    path.write_bytes(graph.SerializeToString())
    operations = sorted({op.type for op in frozen.graph.get_operations()})
    inputs = list(zip(model_input_names, (v.name for v in frozen.inputs)))
    outputs = dict(zip(sorted(output_names), (v.name for v in frozen.outputs)))
    return {'status': 'converted', 'input_bindings': inputs, 'output_bindings': [outputs[n] for n in output_names],
            'tensorflow_operations': operations, 'graph_sha256': sha(path),
            'conversion_onnx_sha256': sha(conversion_path), 'frozen_kernel_initializers': initializers,
            'output_layout_permutations': {str(i): axes for i, axes in permutations.items()}}


def main():
    stage, fixture, destination, other = sys.argv[1:]
    fixture, output = Path(fixture), Path(destination)
    try:
        if stage == 'export':
            report = {'status': 'exported', **export_onnx(fixture, output, int(other))}
        else:
            report = native_tensorflow(fixture, output, Path(other))
    except BaseException as exc:
        reason = ('dependency_unavailable' if isinstance(exc, ImportError) else 'conversion_failed')
        report = {'status': reason, 'error': f'{type(exc).__name__}: {exc}'[:2200]}
        traceback.print_exc()
    write(output / 'stage.json', report)
    return 0 if report['status'] in ('exported', 'converted') else 1


if __name__ == '__main__':
    sys.exit(main())
