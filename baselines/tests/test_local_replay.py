from datetime import date
import unittest

import numpy as np

from baselines.mirror_data import check_issue_revision
from baselines.reimplementations.dllens_samples import UnsupportedSample, direct_wrapper, materialize, output_check


class RevisionTests(unittest.TestCase):
    def test_cutoff_applies_to_body_version_in_utc(self):
        row = {"created_at": "2024-10-20T00:00:00Z", "updated_at": "2024-10-31T01:00:00+02:00"}
        cutoff = date(2024, 10, 30)
        check_issue_revision(row, cutoff)
        for value in ("2024-10-30T23:30:00-02:00", "2024-10-01T00:00:00Z", "2024-10-29", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_issue_revision(dict(row, updated_at=value), cutoff)


class SampleTests(unittest.TestCase):
    def test_torch_and_tf_default_integral_types_come_from_native_constructors(self):
        for fw, constructor, expected in (("tensorflow", "tf.constant", "int32"), ("pytorch", "torch.tensor", "int64")):
            result, redrawn = materialize("x = " + constructor + "([1, 3])", ["x"], fw, 17)
            self.assertEqual(str(result["x"].numpy().dtype), expected)
            self.assertFalse(redrawn)

    def test_random_samples_replay_without_running_arbitrary_calls(self):
        script = "x = torch.tensor(np.random.randn(3, 2), dtype=torch.half)"
        a, flag = materialize(script, ["x"], "pytorch", 17)
        b, _ = materialize(script, ["x"], "pytorch", 17)
        self.assertTrue(flag)
        np.testing.assert_array_equal(a["x"].numpy(), b["x"].numpy())
        for text in ('x = open("anyfile")', 'x = torch.tensor([1], device="cuda")',
                     'x = np.random.randn(50000, 50000)'):
            with self.assertRaises(UnsupportedSample):
                materialize(text, ["x"], "pytorch", 17)

    def test_wrapper_preserves_real_arguments_and_rejects_unreviewed_calls(self):
        fn = {"torch.cat": lambda values, dim=0: (values, dim)}
        script = "def pytorch_call(values, axis=2):\n return torch.cat(values, dim=axis)"
        self.assertEqual(direct_wrapper(script, "pytorch", {"values": [1]}, fn), ([1], 2))
        with self.assertRaises(UnsupportedSample):
            direct_wrapper(script.replace("torch.cat", "torch.anything"), "pytorch", {"values": [1]}, fn)

    def test_output_comparison_rejects_broadcast_and_dtype_promotion(self):
        oracle = {"rtol": .001, "atol": 1e-5, "equal_nan": True}
        ref = np.array([1], dtype=np.int32)
        for other in (ref.reshape(1, 1), ref.astype("float32"), ref + 1):
            self.assertFalse(output_check(ref, other, oracle)["matches"])
