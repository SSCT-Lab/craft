"""Test binding and output rules without loading either framework."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from gandalf_baseline.output import compare_output, freeze_output
from gandalf_baseline.pytorch2tensorflow.native_adapter import dimension
from gandalf_baseline.tensorflow2pytorch.native_adapter import TensorValue, UnsupportedCase, bind_inputs
from gandalf_baseline.upstream import locked_path


class NativeBindings(unittest.TestCase):
    def test_forward_add_retains_both_frozen_arrays(self):
        left = TensorValue('x', np.ones((1, 2), dtype='float32'), 'float32')
        right = TensorValue('y', np.zeros((1, 2), dtype='float32'), 'float32')
        binding = bind_inputs('tf.math.add', 'Add', [left, right], {})
        self.assertEqual(binding.call_style, 'list')
        self.assertIs(binding.inputs[0], left)
        self.assertIs(binding.inputs[1], right)

    def test_reverse_axis_is_normalized(self):
        self.assertEqual(dimension(-1, 3), 2)
        with self.assertRaises(UnsupportedCase):
            dimension(-4, 3)

    def test_oracle_requires_output_structure_and_dtype(self):
        source = np.array([1.0, 2.0], dtype='float32')
        self.assertTrue(compare_output(source, source.copy())['match'])
        self.assertFalse(compare_output(source, source.astype('float64'))['match'])
        self.assertFalse(compare_output(source, (source, source))['match'])
        leaves = {}
        structure = freeze_output((source, np.array([0, 1])), leaves, 'output')
        self.assertEqual(list(leaves), ['output_0', 'output_1'])
        self.assertEqual(structure['kind'], 'sequence')

    def test_locked_paths_do_not_escape_the_external_directory(self):
        with self.assertRaises(ValueError):
            locked_path(Path('.'), '../outside')


if __name__ == '__main__':
    unittest.main()
