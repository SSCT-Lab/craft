"""Regressions for numeric evidence and sampling; no experiment corpus is read."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from tensorscope_constraints import ConstraintSet, JointConstraints, ParameterDomain, RangeExtension


class NumericConstraintRegressions(unittest.TestCase):
    def positive(self):
        domain = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(2,))],
            [{'expression': 'x.minimum >= 0', 'provenance': 'synthetic'}])
        return JointConstraints(domain, domain)

    def test_missing_or_nonfinite_numeric_evidence_is_not_sat(self):
        for extra in [{}, {'minimum': 1, 'nonfinite_count': 1}, {'minimum': float('-inf')}]:
            with self.subTest(extra=extra):
                verdict = self.positive().check_observations({'x': {'dtype': 'float64', 'shape': [2], **extra}})
                self.assertFalse(verdict['satisfiable'])
                self.assertTrue(verdict['solver_status'].startswith('unknown'))

    def test_only_referenced_extremum_is_required(self):
        verdict = self.positive().check_observations({'x': {'dtype': 'float64', 'shape': [2], 'minimum': 0}})
        self.assertTrue(verdict['satisfiable'])

    def test_int64_boundary_comparison_is_exact(self):
        boundary = 2**63-1
        domain = ConstraintSet([ParameterDomain('x', dtypes=('int64',), shape=())],
            [{'expression': f'x.value < {boundary}', 'provenance': 'synthetic'}])
        joint = JointConstraints(domain, domain)
        for value, expected in [(boundary, False), (boundary-1, True)]:
            verdict = joint.check_observations({'x': {'dtype': 'int64', 'shape': [], 'value': value,
                'minimum': value, 'maximum': value}})
            self.assertEqual(verdict['satisfiable'], expected)

    def test_solutions_keep_large_integral_values_and_block_them(self):
        boundary = 2**63-1
        domain = ConstraintSet([ParameterDomain('x', dtypes=('int64',), shape=(), value=(boundary-1, boundary))])
        solutions = JointConstraints(domain, domain).solutions(limit=2)
        self.assertEqual(len(solutions), 2)
        for solution in solutions:
            x = solution['x']
            self.assertIsInstance(x['value'], int)
            self.assertGreaterEqual(x['value'], boundary-1)
            self.assertLessEqual(x['value'], boundary)
            self.assertLessEqual(x['minimum'], x['value'])
            self.assertLessEqual(x['value'], x['maximum'])
        self.assertNotEqual(solutions[0], solutions[1])

    def test_numeric_observations_honor_directional_difference(self):
        source = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(), value=(-1, 1))])
        target = ConstraintSet([ParameterDomain('x', dtypes=('float64',), shape=(), value=(0, 1))])
        joint = JointConstraints(source, target)
        obs = {'x': {'dtype': 'float64', 'shape': [], 'value': -.5, 'minimum': -.5, 'maximum': -.5}}
        self.assertFalse(joint.check_observations(obs)['satisfiable'])
        self.assertTrue(joint.check_observations(obs, region='source_only')['satisfiable'])
        self.assertFalse(joint.check_observations(obs, region='target_only')['satisfiable'])

    def test_integer_representability_and_scalar_extrema(self):
        invalid = ConstraintSet([ParameterDomain('x', dtypes=('uint8',), shape=(), value=(-2, -1))])
        self.assertEqual(JointConstraints(invalid, invalid).solutions(), [])
        valid = ConstraintSet([ParameterDomain('x', dtypes=('int64',), shape=(), value=(2**63-2, 2**63-1))])
        for solution in JointConstraints(valid, valid).solutions(limit=2):
            self.assertEqual(solution['x']['minimum'], solution['x']['value'])
            self.assertEqual(solution['x']['maximum'], solution['x']['value'])

    def test_range_expansion_keeps_int64_endpoints_exact(self):
        end = 2**63-1
        self.assertEqual(RangeExtension.expand(end-3, end-1, end-4, end), (end-4, end))
        self.assertEqual(RangeExtension.expand(end-1, end, end-1, end), (end-1, end))
        with self.assertRaises(ValueError):
            RangeExtension.expand(0, 2, 1, 3)


if __name__ == '__main__': unittest.main()
