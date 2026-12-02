import csv
import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

SUITE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE / "code"))
import matcher_variants as mv


class FakeRetriever:
    def retrieve(self, source_api, limit=12):
        return [{"api": "torch.sum", "reason": "fixed fixture", "score": 0.2}]


def decision(source="tf.reduce_sum", target="torch.sum"):
    return {"source_api": source, "status": "limited_domain", "principal_counterpart": target,
            "counterparts": [{"api": target, "role": "principal"}],
            "equivalence_conditions": ["Same numeric input and explicitly aligned dtype/dim/keepdim."],
            "differences": ["Align integer accumulation dtype."], "composition": [],
            "confidence": "medium", "rationale": "The actual docs both describe reduction by sum.",
            "evidence": [{"api": target, "observation": "Sum over the selected dimensions."}],
            "unsupported_reason": None}


class FakeClient:
    def __init__(self, values):
        self.values = list(values)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        value = self.values.pop(0)
        content = value if isinstance(value, str) else json.dumps(value)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                               model=kwargs["model"], id="fixture-response")


class FakeResponse:
    def __init__(self, model):
        self.model, self.id = model, "fixture-live-ledger"
        self.usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})
        self.choices = [SimpleNamespace(message=SimpleNamespace(content="{}"))]

    def model_dump(self):
        return {"model": self.model, "id": self.id, "choices": [{"message": {"content": "{}"}}]}


class MatcherVariantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="matcher_variant_test_", dir=SUITE / "tests")
        self.root = pathlib.Path(self.tmp.name)
        self.docs = self.root / "docs.json"
        self.anchors = self.root / "anchors.json"
        self.docs.write_text(json.dumps({"apis": {
            "tf.reduce_sum": {"doc": "Sum elements along dimensions.", "signature": "(input_tensor, axis=None, keepdims=False)"},
            "tf.identity": {"doc": "Return a tensor with the same shape and contents."},
            "torch.sum": {"doc": "sum(input, dim, keepdim=False, dtype=None) -> Tensor"},
            "torch.clone": {"doc": "Returns a copy of input."}}}), encoding="utf-8")
        self.anchors.write_text(json.dumps({"pairs": []}), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, client, **kwargs):
        return mv.build_turbo_alignment(["tf.reduce_sum"], self.docs, self.anchors,
                                        self.root / "turbo", client=client, workers=1,
                                        retriever=FakeRetriever(), **kwargs)

    def test_same_prompt_and_actual_turbo_model_without_manual_changes(self):
        client = FakeClient([decision()])
        manifest = self.build(client)
        self.assertTrue(manifest["structural_ready"])
        self.assertEqual(manifest["mapped_source_count"], 1)
        self.assertEqual(manifest["manual_semantic_correction_count"], 0)
        self.assertEqual(client.calls[0]["model"], "qwen-turbo")
        self.assertEqual(client.calls[0]["messages"][0]["content"], mv.PROMPT)
        user = json.loads(client.calls[0]["messages"][1]["content"])
        self.assertIn("Sum elements", user["source"]["documentation"])
        self.assertIn("dtype", user["candidate_targets"][0]["documentation"])
        artifacts = manifest["artifact_files"]
        self.assertIn("matching_manifest.json", artifacts)
        self.assertIn("mapping.meta.json", artifacts)
        mv.verify_variant(self.root / "turbo", ["tf.reduce_sum"])

    def test_schema_error_is_retained_unmapped_terminal_disposition(self):
        client = FakeClient(['{"not_the_schema": true}'])
        manifest = self.build(client)
        self.assertTrue(manifest["structural_ready"])
        self.assertEqual(manifest["mapped_source_count"], 0)
        self.assertEqual(manifest["error_source_count"], 1)
        records = json.loads((self.root / "turbo/mapping_records.json").read_text())
        self.assertEqual(records["records"][0]["status"], "error")
        self.assertIsNone(records["records"][0]["decision"])
        self.assertEqual(manifest["disposition_count"], 1)

    def test_existing_frozen_directory_cannot_be_repaid_or_overwritten(self):
        self.build(FakeClient([decision()]))
        second = FakeClient([decision()])
        with self.assertRaisesRegex(ValueError, "already frozen"):
            self.build(second, resume=True)
        self.assertEqual(second.calls, [])

    def test_hash_tamper_and_wrong_source_universe_are_rejected(self):
        self.build(FakeClient([decision()]))
        with self.assertRaisesRegex(ValueError, "source universe"):
            mv.verify_variant(self.root / "turbo", ["tf.identity"])
        with (self.root / "turbo/support.json").open("a") as handle:
            handle.write(" ")
        with self.assertRaisesRegex(ValueError, "artifact differs"):
            mv.verify_variant(self.root / "turbo")

    def test_shared_anchor_uses_no_model_call_and_is_explicit(self):
        self.anchors.write_text(json.dumps({"pairs": [{"tf_api": "tf.reduce_sum", "pytorch_api": "torch.sum",
            "reviewed": True, "approved": True, "reviewer": "frozen_fixture", "reason": "Same operation family; align dtype."}]}), encoding="utf-8")
        client = FakeClient([])
        manifest = self.build(client)
        self.assertEqual(client.calls, [])
        self.assertEqual(manifest["shared_anchor_count"], 1)
        self.assertTrue(manifest["model_and_manual_review_policy_both_differ_from_v4"])

    def test_dry_run_stays_unfrozen_and_resumes_only_missing_plans(self):
        plan = self.build(None, dry_run=True)
        self.assertFalse(plan["structural_ready"])
        self.assertFalse((self.root / "turbo/variant_manifest.json").exists())
        client = FakeClient([decision()])
        frozen = self.build(client, resume=True)
        self.assertTrue(frozen["structural_ready"])
        self.assertEqual(len(client.calls), 1)

    def test_matching_client_records_actual_turbo_not_plus(self):
        calls = []
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: (calls.append(kw), FakeResponse(kw["model"]))[1])))
        config = {"model": "qwen-turbo", "temperature": 0, "max_output_tokens": 4096,
                  "transport_retries": 0}
        client = mv.MatchingClient(config, self.root / "ledger", sdk=sdk)
        client.chat.completions.create(model="qwen-plus", messages=[{"role": "user", "content": "fixture"}])
        record = json.loads(next((self.root / "ledger").glob("*.json")).read_text())
        self.assertEqual(calls[0]["model"], "qwen-turbo")
        self.assertEqual(record["request"]["model"], "qwen-turbo")
        self.assertEqual(record["response_model"], "qwen-turbo")
        self.assertEqual(client.accounting()["known_total_tokens"], 5)
        with self.assertRaisesRegex(ValueError, "allowlist"):
            mv.MatchingClient(dict(config, model="qwen-plus"), self.root / "denied", sdk=sdk)

    def test_paid_invalid_schema_retains_raw_ledger_in_frozen_artifact_hashes(self):
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: FakeResponse(kw["model"]))))
        config = {"model": "qwen-turbo", "temperature": 0, "max_output_tokens": 4096,
                  "transport_retries": 0}
        client = mv.MatchingClient(config, self.root / "turbo/requests/fixture", sdk=sdk)
        manifest = self.build(client)
        self.assertEqual(manifest["error_source_count"], 1)
        ledger_files = [name for name in manifest["artifact_files"] if name.startswith("requests/")]
        self.assertEqual(len(ledger_files), 1)
        raw = json.loads((self.root / "turbo" / ledger_files[0]).read_text())
        self.assertEqual(raw["response"]["choices"][0]["message"]["content"], "{}")
        self.assertEqual(raw["usage"]["total_tokens"], 5)

    def make_bert(self):
        original = self.root / "bert_original"
        original.mkdir()
        checkpoint = original / "encoder.bin"
        checkpoint.write_bytes(b"actual fixture checkpoint")
        training = original / "training_manifest.json"
        training.write_text(json.dumps({"trained": True, "encoder_finetuned": True,
            "checkpoint_files": {"encoder.bin": mv.sha256(checkpoint)}}))
        mapping = original / "mapping.csv"
        with mapping.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["tf_api", "tf_doc", "pytorch_api", "pytorch_doc", "similarity", "method"])
            writer.writeheader()
            writer.writerow({"tf_api": "tf.reduce_sum", "tf_doc": "Sum elements", "pytorch_api": "torch.clone",
                             "pytorch_doc": "Return a copy", "similarity": "0.97", "method": "fixture_failed_bert"})
        (original / "mapping.meta.json").write_text(json.dumps({"csv_sha256": mv.sha256(mapping),
            "documentation_sha256": mv.sha256(self.docs), "encoder_finetuned": True,
            "training_checkpoint_verified": True, "training_manifest_sha256": mv.sha256(training)}))
        (original / "quality_review.json").write_text(json.dumps({"mapping_sha256": mv.sha256(mapping),
            "passed": False, "decision": "Previously failed semantic audit", "training_manifest_path": str(training)}))
        return original

    def test_failed_bert_quality_is_diagnostic_and_does_not_block(self):
        original = self.make_bert()
        manifest = mv.freeze_bert_v3_diagnostic(["tf.reduce_sum", "tf.identity"], original,
                                               self.root / "bert", self.docs)
        self.assertTrue(manifest["structural_ready"])
        self.assertFalse(manifest["semantic_quality_passed"])
        self.assertFalse(manifest["semantic_quality_blocks_execution"])
        self.assertTrue(manifest["diagnostic_only"])
        self.assertEqual(manifest["source_count"], 2)
        self.assertEqual(manifest["mapped_source_count"], 1)
        with (self.root / "bert/mapping.csv").open(newline="") as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(row["pytorch_api"], "torch.clone")
        self.assertEqual(row["similarity"], "0.97")

    def test_bert_real_checkpoint_or_original_csv_tamper_blocks_structural_ready(self):
        original = self.make_bert()
        (original / "encoder.bin").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checkpoint file"):
            mv.freeze_bert_v3_diagnostic(["tf.reduce_sum"], original, self.root / "bert", self.docs)


if __name__ == "__main__":
    unittest.main()
