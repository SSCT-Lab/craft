"""Exercise matching and fixed-input screening without a live provider."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..src.alignment import sha256
from ..src.io import write_json
from ..src.matching import bert_matches, flash_matches
from ..src.migration import forward_adapter


DOCS = {"apis": {
    "tf.math.abs": {"kind": "callable", "doc": "Computes the elementwise absolute value."},
    "torch.abs": {"kind": "callable", "doc": "Computes the elementwise absolute value."},
    "torch.neg": {"kind": "callable", "doc": "Returns the elementwise negative."},
}}
ANCHORS = {"pairs": [{"tf_api": "tf.math.abs", "pytorch_api": "torch.abs", "reviewed": True,
                    "approved": True, "reason": "Both APIs compute absolute value."}]}


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def ask(self, model, messages, path):
        self.calls.append((model, messages, path))
        return self.reply


class CrossProbeTests(unittest.TestCase):
    def test_reviewed_flash_anchor_preserves_constraints_and_skips_model(self):
        with TemporaryDirectory() as directory:
            client = FakeClient("unused")
            mapping = flash_matches(["tf.math.abs"], "tensorflow2pytorch", DOCS, ANCHORS,
                                    {"flash_matching_model": "qwen-flash"}, client, Path(directory))
        self.assertEqual(client.calls, [])
        self.assertEqual(mapping["tf.math.abs"]["target_api"], "torch.abs")
        adapter = forward_adapter("flash", mapping, DOCS["apis"])
        source = "import tensorflow as tf\nresult = tf.math.abs(tf.constant([-2.0]))\n"
        self.assertTrue(adapter.screen(source, "tf.math.abs")["eligible"])
        messages = adapter.build_messages(source, {}, "tf.math.abs")
        self.assertIn("Both APIs compute absolute value", messages[-1]["content"])
        self.assertFalse(adapter.screen(source, "tf.constant")["eligible"])

    def test_reverse_flash_rejects_target_outside_candidates_and_reuses_terminal(self):
        with TemporaryDirectory() as directory:
            client = FakeClient('{"target_api":"tf.nonexistent","reason":"fiction"}')
            settings = {"flash_matching_model": "qwen-flash"}
            result = flash_matches(["torch.abs"], "pytorch2tensorflow", DOCS, None,
                                   settings, client, Path(directory))
            again = flash_matches(["torch.abs"], "pytorch2tensorflow", DOCS, None,
                                  settings, client, Path(directory))
        self.assertEqual(result, again)
        self.assertEqual(result["torch.abs"]["status"], "match_validation_failed")
        self.assertEqual(len(client.calls), 1)

    def test_bert_uses_reviewed_pair_and_applies_threshold_in_both_directions(self):
        import numpy as np

        with TemporaryDirectory() as directory:
            root = Path(directory)
            docs, anchors = root / "docs.json", root / "anchors.json"
            vectors, checkpoint = root / "trained_embeddings.npz", root / "encoder.json"
            write_json(docs, DOCS)
            write_json(anchors, ANCHORS)
            write_json(checkpoint, {"test": True})
            np.savez(vectors, names=["tf.math.abs", "torch.abs", "torch.neg"],
                     embeddings=np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]))
            write_json(root / "training_manifest.json", {
                "trained": True, "encoder_finetuned": True, "documentation_sha256": sha256(docs),
                "anchors_sha256": sha256(anchors), "trained_embeddings_sha256": sha256(vectors),
                "checkpoint_files": {checkpoint.name: sha256(checkpoint)}, "calibration": {"threshold": 0.5},
            })
            tf_map, _ = bert_matches(["tf.math.abs"], "tensorflow2pytorch", docs, docs, anchors, root)
            pt_map, _ = bert_matches(["torch.abs", "torch.neg"], "pytorch2tensorflow", docs, docs, anchors, root)
            self.assertEqual(tf_map["tf.math.abs"]["target_api"], "torch.abs")
            self.assertEqual(pt_map["torch.abs"]["target_api"], "tf.math.abs")
            self.assertEqual(pt_map["torch.neg"]["status"], "below_bert_threshold")


if __name__ == "__main__":
    unittest.main()
