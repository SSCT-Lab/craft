"""Synthetic mechanism checks; no CRAFT corpus test case is executed."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from tensorscope_constraints import (ParameterDomain, ConstraintSet, JointConstraints,
    UnsupportedConstraint, extract_cpp_assertions, extract_python_assertions,
    error_constraints, RangeExtension)


class ConstraintTests(unittest.TestCase):
    def test_closed_bounds_and_directional_differences(self):
        a = ConstraintSet([ParameterDomain('x', dtypes=('float32',), rank=(1, 4))])
        b = ConstraintSet([ParameterDomain('x', dtypes=('float32',), rank=(1, 5))])
        joint = JointConstraints(a, b)
        self.assertEqual(joint.solutions('source_only'), [])
        delta = joint.solutions('target_only', 1)[0]
        self.assertEqual(len(delta['x']['shape']), 5)
        self.assertTrue(joint.check_observations({'x': {'dtype': 'float32', 'shape': [2, 3, 1, 1]}})['satisfiable'])
        self.assertFalse(joint.check_observations({'x': {'dtype': 'float32', 'shape': [2]*5}})['satisfiable'])

    def test_multivariate_shape_dtype_value_constraints(self):
        a = ConstraintSet([ParameterDomain('a', rank=(2, 2)), ParameterDomain('b', rank=(2, 2))],
            [{'expression': 'a.shape[-1] == b.shape[-2]', 'provenance': 'synthetic'},
             {'expression': 'a.dtype == b.dtype', 'provenance': 'synthetic'},
             {'expression': 'a.minimum >= 0', 'provenance': 'synthetic'}])
        joint = JointConstraints(a, a)
        valid = {'a': {'dtype': 'float64', 'shape': [2, 3], 'minimum': 0}, 'b': {'dtype': 'float64', 'shape': [3, 4]}}
        self.assertTrue(joint.check_observations(valid)['satisfiable'])
        valid['b']['shape'] = [5, 4]
        self.assertFalse(joint.check_observations(valid)['satisfiable'])

    def test_unsupported_required_constraint_blocks(self):
        a = ConstraintSet([ParameterDomain('a')], unsupported=[{'expression': 'f(a)', 'provenance': 'synthetic'}])
        with self.assertRaises(UnsupportedConstraint): JointConstraints(a, a).solutions()

    def test_extract_implementation_assertions_and_invert_errors(self):
        accepted, rejected = extract_python_assertions('assert x.ndim == 2\nif x.shape[1] != y.shape[0]:\n raise ValueError("dim")\nassert unknown(x)', ['x', 'y'])
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(rejected), 1)
        a, b = extract_cpp_assertions('TORCH_CHECK(x.dim()==2 && x.size(1)==y.size(0), "shape");\nOP_REQUIRES(ctx, x.dim() >= 1, error("rank"));', ['x', 'y'])
        self.assertEqual(len(a), 2)
        self.assertFalse(b)

    def test_error_feedback_is_solver_connected_by_name_and_position(self):
        a = ConstraintSet([ParameterDomain('x')])
        predicates = error_constraints('x must be float64', ['x'])
        predicates += error_constraints('cannot compute Add as input #0 was expected to be a double tensor', ['x'])
        joint = JointConstraints(a, ConstraintSet(a.parameters, predicates))
        self.assertFalse(joint.check_observations({'x': {'dtype': 'float32', 'shape': [2]}})['satisfiable'])
        self.assertTrue(joint.check_observations({'x': {'dtype': 'float64', 'shape': [2]}})['satisfiable'])

    def test_range_stagnation_doubles_threshold(self):
        schedule = RangeExtension(2)
        self.assertFalse(schedule.observe(['a:1']))
        self.assertFalse(schedule.observe(['a:1']))
        self.assertTrue(schedule.observe(['a:1']))
        self.assertEqual(schedule.threshold, 4)
        self.assertEqual(RangeExtension.expand(-1, 1, -2, 2), (-2, 2))
        self.assertEqual(RangeExtension.expand(-1, 1, -1, 1), (-1, 1))


if __name__ == '__main__': unittest.main()
