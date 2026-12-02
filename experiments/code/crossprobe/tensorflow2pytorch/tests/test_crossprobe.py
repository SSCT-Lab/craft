import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from crossprobe import CrossProbeAdapter, extract_apis, extract_python, normalize_api
from alignment import candidate_anchors, read_source_apis, build_alignment, _description
from alignment_encoder import split_anchors as encoder_split_anchors, build as build_encoder_alignment


def row(source="tf.abs", target="torch.abs"):
    return {"tf_api": source, "tf_doc": "Absolute value.\n\nArgs:\n    x: Input tensor.\n\nExamples:\n    >>> tf.abs([-1])", "pytorch_api": target, "pytorch_doc": "Absolute value.\n\nParameters:\n    input: Input tensor.\n\nExamples:\n    >>> torch.abs(torch.tensor([-1]))", "similarity": "0.9"}


class ExtractorTests(unittest.TestCase):
    def test_alias_imports_and_callable_alias(self):
        code = "import tensorflow as framework\nfrom tensorflow.math import abs as magnitude\nf=framework.math.sin\nx=magnitude([-1])\ny=f(x)\n"
        self.assertEqual(extract_apis(code), ["tf.math.abs", "tf.math.sin"])

    def test_direct_import_and_literal_getattr(self):
        code = "import tensorflow\nimport tensorflow as tf\nx=tensorflow.abs([-1])\ny=getattr(tf, 'sin')(x)"
        self.assertEqual(extract_apis(code), ["tf.abs", "tf.sin"])

    def test_non_framework_attributes_ignored(self):
        self.assertEqual(extract_apis("import numpy as np\nx=np.abs([-1])\nprint(x)"), [])

    def test_alias_shadowing_does_not_invent_api(self):
        self.assertEqual(extract_apis("import tensorflow as tf\ntf=object()\ntf.abs()"), [])

    def test_pytorch_prefix(self):
        self.assertEqual(extract_apis("from torch import abs as a\na(1)", "PyTorch"), ["torch.abs"])


class ScreeningAndGenerationTests(unittest.TestCase):
    def test_missing_one_required_api_rejects_whole_case(self):
        adapter = CrossProbeAdapter([row()])
        result = adapter.screen("import tensorflow as tf\nx=tf.abs([-1])\ny=tf.sin(x)", core_api="tf.abs")
        self.assertFalse(result["eligible"])
        self.assertEqual(result["unmapped_apis"], ["tf.sin"])

    def test_constructor_exemption_never_exempts_tested_core(self):
        adapter = CrossProbeAdapter([row()])
        source = "import tensorflow as tf\nx=tf.constant([-1])\ny=tf.abs(x)"
        self.assertTrue(adapter.screen(source, core_api="tf.abs")["eligible"])
        self.assertFalse(adapter.screen(source, core_api="tf.constant")["eligible"])
        self.assertFalse(adapter.screen(source)["eligible"])

    def test_core_call_must_really_appear(self):
        result = CrossProbeAdapter([row()]).screen("import tensorflow as tf\nprint('done')", "tf.abs")
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"], "core_api_not_statically_invoked")

    def test_context_uses_real_csv_columns_and_parameter_examples(self):
        adapter = CrossProbeAdapter([row()])
        messages = adapter.build_messages("import tensorflow as tf\ny=tf.abs([-1])", core_api="tf.abs")
        self.assertIn("Input tensor", messages[1]["content"])
        self.assertIn(">>> torch.abs", messages[1]["content"])
        self.assertIn('"target_api": "torch.abs"', messages[1]["content"])
        self.assertIn("TensorFlow test to PyTorch", messages[1]["content"])

    def test_enriched_runtime_docs_override_truncated_csv(self):
        adapter = CrossProbeAdapter([row()], {"torch.abs": {"doc": "Actual long target documentation", "signature": "(input, *, out=None)"}})
        context = adapter.build_messages("import tensorflow as tf\ny=tf.abs([-1])", core_api="tf.abs")[1]["content"]
        self.assertIn("Actual long target documentation", context)
        self.assertIn("(input, *, out=None)", context)

    def test_no_model_request_after_screening_rejection(self):
        result = CrossProbeAdapter([]).generate("import tensorflow as tf\ny=tf.abs([-1])", object(), core_api="tf.abs")
        self.assertEqual(result["llm_calls"], 0)
        self.assertEqual(result["status"], "screened_out")

    def test_generation_is_one_request_and_not_execution(self):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="```python\nimport torch\ny=torch.abs(torch.tensor([-1]))\n```"))], model="qwen-plus-test", usage={"total_tokens": 100})
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result = CrossProbeAdapter([row()]).generate("import tensorflow as tf\ny=tf.abs([-1])", client, core_api="tf.abs")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "qwen-plus")
        self.assertEqual(result["status"], "generated")
        self.assertNotIn("execution_success", result)

    def test_non_qwen_plus_model_rejected(self):
        with self.assertRaises(ValueError):
            CrossProbeAdapter([]).generate("", object(), model="gpt-4o")

    def test_csv_query_normalizes_framework_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "db.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row()))
                writer.writeheader()
                writer.writerow(row("tensorflow.abs"))
            adapter = CrossProbeAdapter.from_csv(path)
            self.assertIn("tf.abs", adapter.mapping)
            self.assertTrue(adapter.screen("import tensorflow as tf\ny=tf.abs([-1])", "tf.abs")["eligible"])
            self.assertFalse(adapter.provenance["training_checkpoint_verified"])

    def test_changed_alignment_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "db.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row()))
                writer.writeheader()
                writer.writerow(row())
            path.with_suffix(".meta.json").write_text(json.dumps({"csv_sha256": "tampered"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV hash"):
                CrossProbeAdapter.from_csv(path)

    def test_invalid_empty_csv_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "db.csv"
            path.write_text("framework,similar_api\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required"):
                CrossProbeAdapter.from_csv(path)


class AlignmentTests(unittest.TestCase):
    def test_full_encoder_split_deduplicates_aliases_and_keeps_groups_separate(self):
        apis, pairs = {}, []
        for i in range(30):
            source, target = f"tf.op_{i}", f"torch.op_{i}"
            apis[source] = {"doc_sha256": f"source_{i}"}
            apis[target] = {"doc_sha256": f"target_{i}"}
            pairs.append({"tf_api": source, "pytorch_api": target, "reviewed": True, "approved": True})
        apis["tf.math.op_0"] = {"doc_sha256": "source_0"}
        pairs.append({"tf_api": "tf.math.op_0", "pytorch_api": "torch.op_0", "reviewed": True, "approved": True})
        training, calibration = encoder_split_anchors({"apis": apis}, {"pairs": pairs})
        self.assertEqual(len(training) + len(calibration), 30)
        self.assertFalse({p["group"] for p in training} & {p["group"] for p in calibration})

    def test_full_encoder_build_rejects_untrained_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs.json").write_text(json.dumps({"apis": {}}), encoding="utf-8")
            (root / "anchors.json").write_text(json.dumps({"pairs": []}), encoding="utf-8")
            (root / "training_manifest.json").write_text(json.dumps({"trained": True, "encoder_finetuned": False}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Full-encoder trained"):
                build_encoder_alignment(root / "docs.json", root / "anchors.json", root, root / "mapping.csv")

    def test_matching_descriptor_uses_function_summary_not_signature_or_latex(self):
        doc = {"doc": "linalg.inv(A, *, out=None) -> Tensor\n\nComputes the inverse of a square matrix.\n\nLetting :math:`K` be real or complex, ...\n\nArgs:\n    A: Input matrix"}
        self.assertEqual(_description(doc), "Computes the inverse of a square matrix.")

    def test_untrained_checkpoint_is_rejected_before_matching(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs.json").write_text(json.dumps({"apis": {}}), encoding="utf-8")
            (root / "anchors.json").write_text(json.dumps({"pairs": []}), encoding="utf-8")
            (root / "training_manifest.json").write_text(json.dumps({"trained": False}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Trained alignment checkpoint"):
                build_alignment(root / "docs.json", root, root / "mapping.csv", root / "anchors.json")

    def test_tensorflow_v1_api_is_not_silently_rewritten_to_v2(self):
        self.assertEqual(normalize_api("tensorflow.compat.v1.nn.dropout"), "tf.compat.v1.nn.dropout")

    def test_same_name_candidates_need_manual_approval(self):
        doc = {"kind": "callable", "doc": "Return absolute values."}
        result = candidate_anchors({"apis": {"tf.abs": doc, "torch.abs": doc, "torch.absolute": doc}})
        self.assertEqual(len(result["pairs"]), 1)
        self.assertFalse(result["pairs"][0]["reviewed"])
        self.assertFalse(result["pairs"][0]["approved"])

    def test_read_seed_api_names_only(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "source.json"
            p.write_text(json.dumps({"test_cases": {"tf.abs": {}, "tf.sin": {}}}), encoding="utf-8")
            self.assertEqual(read_source_apis(p), ["tf.abs", "tf.sin"])

    def test_python_fence_extraction_does_not_accept_extra_prose(self):
        self.assertEqual(extract_python("```python\nx=1\n```"), "x=1\n")
        self.assertTrue(extract_python("Explanation\n```python\nx=1\n```").startswith("Explanation"))


if __name__ == "__main__":
    unittest.main()
