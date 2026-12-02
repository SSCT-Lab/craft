"""Variadic profile regressions; all fixtures are synthetic, no corpus reruns."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from tensorscope_counterparts import tf_input_ports


def argument(name, *, number_attr='', type_attr='', type_list_attr='', fixed_type=0):
    return SimpleNamespace(name=name, number_attr=number_attr, type_attr=type_attr,
                           type_list_attr=type_list_attr, type=fixed_type)


class VariadicPortTests(unittest.TestCase):
    def test_number_attr_consumes_multiple_ports_before_axis(self):
        values, axis = argument('values', number_attr='N', type_attr='T'), argument('axis', type_attr='Tidx')
        op = SimpleNamespace(type='SyntheticConcatV2', inputs=[object(), object(), object()],
                             get_attr=lambda name: {'N': 2}[name])
        ports = tf_input_ports(op, SimpleNamespace(input_arg=[values, axis]))
        self.assertEqual([p['argument'].name for p in ports], ['values', 'values', 'axis'])
        self.assertEqual([p['argument'].type_attr for p in ports], ['T', 'T', 'Tidx'])

    def test_type_list_attr_expands_independent_per_position_dtypes(self):
        values, tail = argument('values', type_list_attr='Ts'), argument('tail', fixed_type=3)
        op = SimpleNamespace(type='SyntheticTypeList', inputs=[object(), object(), object()],
                             get_attr=lambda name: {'Ts': ['float32', 'int64']}[name])
        ports = tf_input_ports(op, SimpleNamespace(input_arg=[values, tail]))
        self.assertEqual([p['declared_type'] for p in ports], ['float32', 'int64', None])
        self.assertEqual([p['argument'].name for p in ports], ['values', 'values', 'tail'])
        self.assertTrue(all(not p['argument'].type_attr for p in ports[:2]))

    def test_mismatched_profile_fails_instead_of_assigning_wrong_constraints(self):
        op = SimpleNamespace(type='SyntheticBadProfile', inputs=[object()], get_attr=lambda name: 2)
        with self.assertRaisesRegex(ValueError, 'port count mismatch'):
            tf_input_ports(op, SimpleNamespace(input_arg=[argument('values', number_attr='N')]))

    def test_real_float_concat_keeps_all_values_ports_float_and_axis_separate(self):
        import numpy as np
        from tensorscope_adapter import TensorScopeAdapter
        with tempfile.TemporaryDirectory(prefix='tensorscope_variadic_synthetic_') as temp:
            directory = Path(temp)
            source = directory / 'source.py'
            source.write_text("import tensorflow as tf\nimport numpy as np\n"
                "_arrays=np.load('INTENTIONALLY_MISSING_ARCHIVE_PATH.npz')\n"
                "result=tf.concat([tf.convert_to_tensor(_arrays['a'],dtype=tf.float32),"
                "tf.convert_to_tensor(_arrays['b'],dtype=tf.float32)],axis=1)\n", encoding='utf-8')
            a = np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
            b = np.array([[5.0], [-6.0]], dtype=np.float32)
            inputs = directory / 'source.npz'
            np.savez_compressed(inputs, a=a, b=b)
            result = TensorScopeAdapter(directory / 'artifacts').run({
                'case_id': 'synthetic-variadic-concat', 'source_code_path': str(source),
                'source_inputs_path': str(inputs), 'seed': 17})
            self.assertTrue(result['executable'], result)
            constraints = json.loads(Path(result['joint_constraints_path']).read_text(encoding='utf-8'))
            self.assertTrue(constraints['seed_verdict']['satisfiable'])
            self.assertTrue(all('float32' in p['dtypes'] for p in constraints['source']['parameters']))
            expressions = [p['expression'] for p in constraints['source']['predicates']]
            self.assertIn('p0.dtype == p1.dtype', expressions)
            with np.load(directory / 'artifacts/synthetic-variadic-concat/target_outputs.npz', allow_pickle=False) as outputs:
                np.testing.assert_array_equal(outputs['output_0'], np.concatenate([a, b], axis=1))


if __name__ == '__main__': unittest.main()
