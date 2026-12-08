"""Source-only TF fixture binding for the fixed805 migration campaign."""
from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.code.shared.checkpoints import digest, load


@lru_cache(maxsize=1)
def source_seeds() -> dict:
    return load(Path(__file__).resolve().parents[1] / 'experiments/data/tensorflow/tf_test_cases.json')


def input_bindings(fixture: Path) -> dict:
    tree = ast.parse((fixture / 'source.py').read_text())
    declarations = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'tf'
                and node.func.attr == 'convert_to_tensor'):
            continue
        value = node.args[0]
        if not (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name)
                and value.value.id == '_arrays' and isinstance(value.slice, ast.Constant)):
            raise ValueError('Unrecognized frozen TF input binding')
        dtype = next((k.value for k in node.keywords if k.arg == 'dtype'), None)
        if not (isinstance(dtype, ast.Attribute) and isinstance(dtype.value, ast.Name)
                and dtype.value.id == 'tf'):
            raise ValueError('Missing explicit TensorFlow input dtype')
        key = value.slice.value
        if key in declarations and declarations[key] != dtype.attr:
            raise ValueError('One source array is bound with conflicting dtypes')
        declarations[key] = dtype.attr
    result = {}
    with np.load(fixture / 'source.npz', allow_pickle=False) as arrays:
        if set(arrays.files) != set(declarations):
            raise ValueError('Frozen source arrays and declared inputs do not match')
        for key, dtype in declarations.items():
            a = arrays[key]
            result[key] = {'dtype': dtype, 'shape': list(a.shape), 'storage_dtype': str(a.dtype)}
    return result


def source_case(row: dict, fixture: Path) -> dict:
    fixture = Path(fixture).resolve()
    return {**row, 'tf_api': row['source_api'],
            'original_case': source_seeds()['test_cases'][row['source_api']]['test_cases'][row['seed_index']],
            'frozen_invocation': load(fixture / 'frozen_case.json'),
            'input_bindings': input_bindings(fixture),
            'source_preflight': {'status': 'eligible', 'executable': True},
            'source_code_path': str(fixture / 'source.py'),
            'source_inputs_path': str(fixture / 'source.npz'),
            'inputs_path': str(fixture / 'frozen_inputs.npz'),
            'frozen_case_path': str(fixture / 'frozen_case.json')}


def verify_fixture(row: dict, fixture: Path) -> None:
    for name, expected in row['fixture']['sha256'].items():
        if digest(fixture / name) != expected:
            raise ValueError(f'Frozen source changed: {row["case_id"]}/{name}')
