"""Synthetic converter/runner integration; explicitly not the dataset pilot."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from tensorscope_counterparts import lift_source
from tensorscope_adapter import TensorScopeAdapter, generate_new_inputs, run_generated_campaign
from tensorscope_constraints import ConstraintSet, ParameterDomain, JointConstraints


class ConverterComponentTests(unittest.TestCase):
    def fixture(self, directory, expression, arrays):
        import numpy as np
        path = directory / 'source.py'
        path.write_text("import tensorflow as tf\nimport numpy as np\n_arrays=np.load('INTENTIONALLY_MISSING_EMBEDDED_PATH.npz')\nresult = " + expression + '\n', encoding='utf-8')
        inputs = directory / 'source.npz'
        np.savez_compressed(inputs, **arrays)
        return {'case_id': 'synthetic-component', 'source_code_path': str(path), 'source_inputs_path': str(inputs), 'seed': 17}

    def test_lift_duplicate_bindings_and_frozen_scalar_tensor(self):
        with tempfile.TemporaryDirectory(prefix='tensorscope_synthetic_') as tmp:
            case = self.fixture(Path(tmp), "tf.add(tf.convert_to_tensor(_arrays['x'],dtype=tf.int64),tf.convert_to_tensor(_arrays['x'],dtype=tf.int64))", {'x': [3]})
            lifted = lift_source(case['source_code_path'])
            self.assertEqual(len(lifted['bindings']), 1)
            self.assertEqual(lifted['bindings'][0]['dtype'], 'int64')
            self.assertIn('tf.add(p0, p0)', lifted['function_source'])

    def test_real_two_input_int64_conversion_and_dispatch_trace(self):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='tensorscope_synthetic_add_') as tmp:
            directory = Path(tmp)
            a = np.array([2**40, 2**40+1], dtype=np.int64)
            b = np.array([7, 11], dtype=np.int64)
            case = self.fixture(directory, "tf.add(tf.convert_to_tensor(_arrays['a'],dtype=tf.int64),tf.convert_to_tensor(_arrays['b'],dtype=tf.int64))", {'a': a, 'b': b})
            result = TensorScopeAdapter(directory / 'artifacts', timeout=90).run(case)
            self.assertTrue(result['executable'], result)
            self.assertGreater(result['execution']['torch_operation_count'], 0)
            with np.load(Path(result['counterpart_graph_path']).parent / 'target_outputs.npz', allow_pickle=False) as saved:
                self.assertEqual(str(saved['output_0'].dtype), 'int64')
                np.testing.assert_array_equal(saved['output_0'], a+b)
            constraints = json.loads(Path(result['joint_constraints_path']).read_text(encoding='utf-8'))
            self.assertTrue(constraints['seed_verdict']['satisfiable'])
            self.assertTrue(constraints['source']['predicates'])
            counterpart = json.loads(Path(result['counterpart_graph_path']).read_text(encoding='utf-8'))
            self.assertTrue(counterpart['tf2onnx_handlers'])
            self.assertIn('numeric_diagnostic', result)
            self.assertNotIn('numeric_diagnostic_error', result)

    def test_real_matmul_constraints_from_actual_pytorch_implementation(self):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='tensorscope_synthetic_mm_') as tmp:
            directory = Path(tmp)
            a, b = np.arange(6, dtype=np.float64).reshape(2, 3), np.arange(6, dtype=np.float64).reshape(3, 2)
            case = self.fixture(directory, "tf.matmul(tf.convert_to_tensor(_arrays['a'],dtype=tf.float64),tf.convert_to_tensor(_arrays['b'],dtype=tf.float64))", {'a': a, 'b': b})
            result = TensorScopeAdapter(directory / 'artifacts', timeout=90).run(case)
            self.assertTrue(result['executable'], result)
            constraints = json.loads(Path(result['joint_constraints_path']).read_text(encoding='utf-8'))
            expressions = [v['expression'] for v in constraints['target']['predicates']]
            self.assertIn('p0.shape[1] == p1.shape[0]', expressions)
            self.assertTrue(constraints['implementation_sources'])
            with np.load(Path(result['counterpart_graph_path']).parent / 'target_outputs.npz', allow_pickle=False) as saved:
                self.assertEqual(str(saved['output_0'].dtype), 'float64')
                np.testing.assert_array_equal(saved['output_0'], a@b)

    def test_real_composite_preserves_ordered_multi_node_counterpart(self):
        import numpy as np
        with tempfile.TemporaryDirectory(prefix='tensorscope_synthetic_composite_') as tmp:
            directory = Path(tmp)
            value = np.arange(6, dtype=np.float64).reshape(2, 3)
            case = self.fixture(directory, "tf.reduce_mean(tf.square(tf.convert_to_tensor(_arrays['x'],dtype=tf.float64)),axis=1)", {'x': value})
            result = TensorScopeAdapter(directory / 'artifacts', timeout=90).run(case)
            self.assertTrue(result['executable'], result)
            counterpart = json.loads(Path(result['counterpart_graph_path']).read_text(encoding='utf-8'))
            nodes = [v for v in counterpart['ordered_counterpart'] if v['op_type'] != 'Identity']
            self.assertGreaterEqual(len(nodes), 2)
            self.assertEqual(nodes[-1]['op_type'], 'ReduceMean')
            with np.load(Path(result['counterpart_graph_path']).parent / 'target_outputs.npz', allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['output_0'], np.mean(value**2, axis=1))


class ConnectedGenerationTests(unittest.TestCase):
    def test_actual_int64_extreme_values_remain_exact(self):
        domain = ConstraintSet([ParameterDomain('x', dtypes=('int64',), shape=(2,), value=(2**63-2, 2**63-1))])
        joint = JointConstraints(domain, domain)
        sample = next(generate_new_inputs(joint, seed=0))
        self.assertTrue(joint.check_observations(sample['observations'])['satisfiable'])
        self.assertTrue(all(int(v) in (2**63-2, 2**63-1) for v in sample['arrays']['x']))

    def test_actual_arrays_respect_narrow_target_interval_and_difference_region(self):
        a = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(1,), value=(-1, 1))])
        b = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(1,), value=(0.5, 1))])
        joint = JointConstraints(a, b)
        samples = list(generate_new_inputs(joint, count=5, seed=0))
        self.assertEqual(len(samples), 5)
        self.assertTrue(all(float(v['arrays']['x'][0]) >= .5 for v in samples))
        delta = list(generate_new_inputs(joint, region='source_only', count=5, seed=0))
        self.assertTrue(all(joint.check_observations(v['observations'], region='source_only')['satisfiable'] for v in delta))

    def test_range_extensions_actually_change_next_values_and_shapes(self):
        domain = ConstraintSet([ParameterDomain('x', dtypes=('float64',), rank=(1, 3), dimension=(1, 4), value=(-10, 10))])
        seen = []
        def execute(sample):
            seen.append((sample['arrays']['x'].shape, sample['sampling']['x']['value']))
            return {'python_coverage': []}
        records = run_generated_campaign(JointConstraints(domain, domain), execute, max_cases=3,
            stagnation_threshold=1, initial_sampling={'x': {'shape': [2]}})
        self.assertEqual(len(records), 3)
        self.assertEqual(seen[0], ((2,), (-5.0, 5.0)))
        self.assertEqual(seen[1], ((2, 1), (-10.0, 10.0)))
        self.assertTrue(all(not r['counts_as_original_migration'] for r in records))

    def test_runtime_error_refines_next_actual_generated_array(self):
        domain = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(64,), value=(-10, 10))])
        seen = []
        def execute(sample):
            seen.append(sample['arrays']['x'])
            return {'python_coverage': ['new:1'], 'error_message': 'x must be greater than or equal to 5'} if len(seen) == 1 else {'python_coverage': ['new:1']}
        records = run_generated_campaign(JointConstraints(domain, domain), execute, max_cases=2)
        self.assertTrue(records[0]['refinement_applied_to_next_generation'])
        self.assertGreaterEqual(float(seen[1].min()), 5)

    def test_descendant_error_refinement_has_actual_bound(self):
        domain = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(1,), value=(-10, 10))])
        records = run_generated_campaign(JointConstraints(domain, domain),
            lambda sample: {'python_coverage': [], 'error_message': 'x must be float64'}, max_cases=10, max_repairs=2)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[-1]['status'], 'descendant_error_refinement_budget_exhausted')


if __name__ == '__main__': unittest.main()
