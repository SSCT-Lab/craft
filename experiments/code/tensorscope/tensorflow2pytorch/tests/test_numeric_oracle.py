import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from numeric_oracle import save_outputs, compare_output_files


class NumericOracleTests(unittest.TestCase):
    def test_difference_is_diagnostic_not_execution_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/'a.npz',Path(temp)/'b.npz'
            save_outputs(a,np.array([np.nan,np.inf,1.0]))
            save_outputs(b,np.array([np.nan,-np.inf,1.0]))
            result=compare_output_files(a,b)
            self.assertFalse(result['agrees'])
            self.assertFalse(result['used_for_S_or_P'])

    def test_int64_does_not_pass_by_float_rounding_or_tolerance(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/'a.npz',Path(temp)/'b.npz'
            save_outputs(a,np.array([2**62],dtype='int64'))
            save_outputs(b,np.array([2**62+1],dtype='int64'))
            self.assertFalse(compare_output_files(a,b)['agrees'])

    def test_shape_checked_before_broadcast_and_nested_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/'a.npz',Path(temp)/'b.npz'
            save_outputs(a,{'z':(np.zeros((1,2)), np.array(True))})
            save_outputs(b,{'z':(np.zeros((2,)), np.array(True))})
            result=compare_output_files(a,b)
            self.assertEqual(result['leaves'][0]['reason'],'shape_mismatch')
