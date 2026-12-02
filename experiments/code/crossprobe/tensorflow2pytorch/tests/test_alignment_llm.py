import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from alignment_llm import (CrossProbeLLMAlignmentAdapter, apply_manual_override,
                           build_alignment, normalize_decision, parse_response,
                           propose)


def doc(name, text):
    import hashlib
    return {"api": name, "doc": text, "signature": "(input, dtype=None)", "kind": "callable", "doc_sha256": hashlib.sha256(text.encode()).hexdigest()}


DOCS = {
    "tf.cast": doc("tf.cast", "Casts a tensor to a new type.\n\nArgs:\n    x: Input tensor.\n    dtype: Destination numeric dtype."),
    "tf.math.abs": doc("tf.math.abs", "Computes elementwise absolute values.\n\nArgs:\n    x: Input tensor."),
    "tf.bitcast": doc("tf.bitcast", "Bitcasts a tensor from one type to another without copying data.\n\nArgs:\n    input: Original tensor."),
    "torch.abs": doc("torch.abs", "Returns elementwise absolute values.\n\nArgs:\n    input: Input tensor."),
    "torch.Tensor.to": doc("torch.Tensor.to", "Performs tensor dtype and/or device conversion.\n\nArgs:\n    dtype: Destination dtype."),
    "torch.Tensor.view": doc("torch.Tensor.view", "Returns a tensor containing the same data interpreted with a different dtype or shape.\n\nArgs:\n    dtype: Destination dtype."),
}


def decision(source="tf.cast", target="torch.Tensor.to"):
    return {"source_api": source, "status": "limited_domain", "principal_counterpart": target,
            "counterparts": [{"api": target, "role": "principal"}],
            "equivalence_conditions": ["Preserve input values and requested destination dtype."],
            "differences": ["Tensor method rather than a top-level function."],
            "composition": [], "confidence": "high", "rationale": "Actual documentation describes numeric dtype conversion.",
            "evidence": [{"api": target, "observation": "Performs dtype conversion."}], "unsupported_reason": None}


class Retriever:
    def __init__(self, target_names=None):
        self.target_names = target_names or [n for n in DOCS if n.startswith("torch.")]

    def retrieve(self, source_api, limit=12):
        return [{"api": n, "score": 1.0, "reason": "fixture candidate", "doc": DOCS[n]["doc"]} for n in self.target_names][:limit]


class Client:
    def __init__(self, values):
        self.values = list(values)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        value = self.values.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(value)))],
                               usage={"total_tokens": 12}, model="qwen-plus-fixture", id=f"fixture-{len(self.calls)}")


class AlignmentSchemaTests(unittest.TestCase):
    def test_known_counterparts_spelling_alias_is_lossless_and_recorded(self):
        value = decision()
        original = value.pop("counterparts")
        value["countersparts"] = original
        parsed = parse_response(json.dumps(value))
        self.assertEqual(parsed["counterparts"], original)
        self.assertEqual(parsed["_schema_normalizations"][0]["kind"], "lossless_field_spelling")
        self.assertFalse(parsed["_schema_normalizations"][0]["semantic_content_changed"])
        self.assertEqual(normalize_decision(parsed, "tf.cast", DOCS)["principal_counterpart"], "torch.Tensor.to")

    def test_field_alias_never_overwrites_canonical_or_repairs_invalid_shape(self):
        value = decision()
        value["countersparts"] = [{"api": "torch.abs"}]
        parsed = parse_response(json.dumps(value))
        self.assertEqual(parsed["counterparts"], value["counterparts"])
        self.assertNotIn("_schema_normalizations", parsed)
        value = decision()
        value.pop("counterparts")
        value["countersparts"] = "torch.Tensor.to"
        with self.assertRaisesRegex(ValueError, "counterparts must be a list"):
            normalize_decision(parse_response(json.dumps(value)), "tf.cast", DOCS)

    def test_real_tensor_method_is_valid_without_claiming_semantic_proof(self):
        result = normalize_decision(decision(), "tf.cast", DOCS)
        self.assertTrue(result["documentation_validation"]["checked"])
        self.assertFalse(result["documentation_validation"]["semantic_proof"])

    def test_hallucinated_namespace_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "actual frozen public documentation"):
            normalize_decision(decision(target="torch.cast_like_tf"), "tf.cast", DOCS)

    def test_unsupported_cannot_publish_a_counterpart(self):
        value = decision()
        value["status"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "must not publish"):
            normalize_decision(value, "tf.cast", DOCS)

    def test_bitcast_composition_is_structurally_supported_with_conditions(self):
        value = decision("tf.bitcast", "torch.Tensor.view")
        value["composition"] = ["Ensure required contiguous strides before dtype reinterpretation; preserve the TF byte-width-dependent output shape."]
        value["equivalence_conditions"] = ["Supported dtype-width/stride combinations; reinterpret bits rather than numeric conversion."]
        self.assertEqual(normalize_decision(value, "tf.bitcast", DOCS)["status"], "limited_domain")

    def test_json_fence_is_accepted_but_extra_prose_is_not(self):
        self.assertEqual(parse_response('```json\n{"ok":true}\n```'), {"ok": True})
        with self.assertRaises(json.JSONDecodeError):
            parse_response('Here is the answer: {"ok":true}')

    def test_outside_candidate_choice_requires_actual_document_verification(self):
        client = Client([decision(), decision()])
        record = propose("tf.cast", Retriever(["torch.abs"]), DOCS, {}, client, "qwen-plus", {"test": True})
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(record["decision"]["principal_counterpart"], "torch.Tensor.to")
        self.assertIn("Performs tensor dtype", client.calls[1]["messages"][1]["content"])

    def test_manual_override_requires_independent_reviewer_and_basis(self):
        record = {"source_api": "tf.cast", "decision": None}
        with self.assertRaisesRegex(ValueError, "reviewer"):
            apply_manual_override(record, {"decision": decision()}, DOCS)
        override = {"reviewer": "fixture reviewer", "basis": "Frozen source/target docs", "no_craft_mapping_used": True, "decision": decision()}
        self.assertTrue(apply_manual_override(record, override, DOCS)["manual_correction"]["decided_before_migration"])


class BuildAndAdapterTests(unittest.TestCase):
    def test_manual_correction_never_dispatches_a_replacement_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs, anchors = self.inputs(root)
            out = root / "output"
            build_alignment(["tf.cast"], docs, anchors, out, retriever=Retriever(), dry_run=True)
            override = root / "manual.json"
            override.write_text(json.dumps({"overrides": {"tf.cast": {"reviewer": "independent reviewer", "basis": "actual dtype method docs", "no_craft_mapping_used": True, "decision": decision()}}}), encoding="utf-8")
            client = Client([])
            result = build_alignment(["tf.cast"], docs, anchors, out, retriever=Retriever(), client=client, resume=True, manual_overrides=override)
            self.assertTrue(result["structural_completion"])
            self.assertEqual(len(client.calls), 0)

    def inputs(self, root):
        docs = root / "docs.json"
        anchors = root / "anchors.json"
        docs.write_text(json.dumps({"apis": DOCS}), encoding="utf-8")
        anchors.write_text(json.dumps({"pairs": [{"tf_api": "tf.math.abs", "pytorch_api": "torch.abs", "reviewed": True, "approved": True,
                                                    "reason": "Same elementwise absolute value on common dtypes.", "reviewer": "independent fixture reviewer"}]}), encoding="utf-8")
        return docs, anchors

    def test_partial_build_resume_and_conditions_reach_distinction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs, anchors = self.inputs(root)
            out = root / "output"
            client = Client([decision()])
            args = (["tf.cast", "tf.math.abs"], docs, anchors, out)
            first = build_alignment(*args, client=client, retriever=Retriever(), model="qwen-plus", limit=1, pilot_apis=["tf.cast"])
            self.assertFalse(first["structural_completion"])
            self.assertEqual(first["decision_count"], 1)
            final = build_alignment(*args, client=client, retriever=Retriever(), model="qwen-plus", resume=True)
            self.assertTrue(final["structural_completion"])
            self.assertEqual(final["decision_count"], 2)
            self.assertEqual(len(client.calls), 1)
            self.assertIn("mapping_records.json", final["artifact_files"])
            adapter = CrossProbeLLMAlignmentAdapter.from_csv(out / "mapping.csv", docs)
            messages = adapter.build_messages("import tensorflow as tf\nx=tf.constant([1])\ny=tf.cast(x, tf.float32)", core_api="tf.cast")
            self.assertIn("Preserve input values and requested destination dtype", messages[-1]["content"])
            self.assertIn("Performs tensor dtype", messages[-1]["content"])

    def test_dry_run_records_pending_model_work_without_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs, anchors = self.inputs(root)
            result = build_alignment(["tf.cast", "tf.math.abs"], docs, anchors, root / "output", retriever=Retriever(), dry_run=True)
            self.assertFalse(result["structural_completion"])
            self.assertEqual(result["decision_count"], 1)
            self.assertEqual(result["pending_source_count"], 1)
            self.assertEqual(result["model_request_count"], 0)

    def test_changed_model_cannot_reuse_prior_version_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            docs, anchors = self.inputs(root)
            build_alignment(["tf.math.abs"], docs, anchors, root / "output", retriever=Retriever(), dry_run=True)
            with self.assertRaisesRegex(ValueError, "different frozen inputs"):
                build_alignment(["tf.math.abs"], docs, anchors, root / "output", retriever=Retriever(), dry_run=True, model="qwen-plus-new")


if __name__ == "__main__":
    unittest.main()
