import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

FULL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FULL / "code"))
import prepare_matchers as pm


def decision(api, target):
    return {"source_api": api, "status": "limited_domain", "principal_counterpart": target,
            "counterparts": [{"api": target, "role": "principal"}], "equivalence_conditions": ["Align actual dtype/axes."],
            "differences": ["Documented defaults can differ."], "composition": [], "confidence": "medium",
            "rationale": "Same documented operation family.", "evidence": [{"api": target, "observation": "Actual public docs."}],
            "unsupported_reason": None}


class Retriever:
    def retrieve(self, api, limit=12):
        return [{"api": {"tf.reduce_sum": "torch.sum", "tf.identity": "torch.clone", "tf.abs": "torch.abs"}[api],
                 "score": .2, "reason": "fixture retrieval"}]


class Response:
    def __init__(self, content):
        self.model, self.id = "qwen-flash", "fixture-provider-response"
        self.content = content
        self.usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18})
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]

    def model_dump(self):
        return {"model": self.model, "id": self.id, "choices": [{"message": {"content": self.content}}]}


class SDK:
    def __init__(self, content=None, error=None):
        self.calls = []
        self.content = content or json.dumps(decision("tf.abs", "torch.abs"))
        self.error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:raise self.error
        return Response(self.content)


class FullMatcherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="full_matcher_test_", dir=FULL / "tests")
        self.root = Path(self.tmp.name)
        self.inventory = self.root / "all_cases.jsonl"
        self.inventory.write_text("\n".join(json.dumps({"tf_api": api, "pytorch_api": "UNUSED_CRAFT_FIELD"}) for api in ["tf.reduce_sum", "tf.identity", "tf.abs"]))
        self.docs = self.root / "docs.json"
        self.docs_data = {api: {"doc": api + " actual public operation documentation", "signature": "(input)"} for api in
                          ["tf.reduce_sum", "tf.identity", "tf.abs", "torch.sum", "torch.clone", "torch.abs"]}
        self.docs.write_text(json.dumps({"apis": self.docs_data}))
        self.anchors = self.root / "anchors.json"; self.anchors.write_text('{"pairs": []}')
        self.pilot = self.root / "pilot"; (self.pilot / "decisions").mkdir(parents=True)
        records = []
        for api, target, origin in [("tf.reduce_sum", "torch.sum", "qwen_automatic_alignment"), ("tf.identity", "torch.clone", "independently_reviewed_same_name_anchor")]:
            record = {"schema": 4, "source_api": api, "status": "completed", "origin": origin,
                      "input_provenance": {"source_apis": ["tf.identity", "tf.reduce_sum"], "immutable_pilot": True},
                      "decision": pm.normalize_decision(decision(api, target), api, self.docs_data),
                      "manual_semantic_correction_applied": False}
            records.append(record);pm.write_json(self.pilot / "decisions" / pm._record_name(api), record)
        pm.write_json(self.pilot / "mapping_records.json", {"records": records})
        rows, support = pm._rows_and_support(records, self.docs_data)
        pm._csv(self.pilot / "mapping.csv", rows, pm.FIELDS)
        basis = {"documentation_sha256": pm.sha256(self.docs), "anchors_sha256": pm.sha256(self.anchors),
                 "prompt_sha256": pm.digest(pm.PROMPT), "proposal_implementation_sha256": pm.sha256(pm.EXP / "code/alignment_llm.py"),
                 "retrieval_implementation_sha256": pm.sha256(pm.EXP / "code/candidate_retrieval.py")}
        pm.write_json(self.pilot / "input_basis.json", basis)
        ledger = self.pilot / "requests/00001_fixture.json"
        pm.write_json(ledger, {"status": "completed", "response_model": "qwen-flash", "response_id": "old-paid",
                    "usage": {"total_tokens": 15}, "response": {"choices": [{"message": {"content": json.dumps(decision("tf.reduce_sum", "torch.sum"))}}]}})
        pm.write_json(self.pilot / "matching_manifest.json", {"request_ledger": [{"path": "requests/00001_fixture.json", "sha256": pm.sha256(ledger)}]})
        artifacts = {q.relative_to(self.pilot).as_posix(): pm.sha256(q) for q in self.pilot.rglob("*") if q.is_file()}
        pm.write_json(self.pilot / "variant_manifest.json", {"structural_ready": True, "availability": True,
                     "model_requested": "qwen-flash", "manual_semantic_correction_count": 0,
                     "source_apis": ["tf.identity", "tf.reduce_sum"], "artifact_files": artifacts})
        self.output = self.root / "flash210"

    def tearDown(self):self.tmp.cleanup()

    def client(self, sdk):
        return pm.FullMatchingClient({"model": "qwen-flash", "max_output_tokens": 4096}, self.output / "requests", sdk=sdk)

    def prepare(self, client=None, **kwargs):
        return pm.prepare_flash210(self.inventory, self.docs, self.anchors, self.pilot, self.output,
                                   client, workers=1, retriever=Retriever(), **kwargs)

    def test_reuse_all_pilot_records_and_csv_fields_without_recalling(self):
        sdk = SDK(); manifest = self.prepare(self.client(sdk))
        self.assertTrue(manifest["structural_ready"])
        self.assertEqual(len(sdk.calls), 1)
        self.assertEqual(manifest["imported_source_count"], 2)
        self.assertEqual(manifest["imported_request_count"], 1)
        self.assertEqual(manifest["new_request_count"], 1)
        for q in (self.pilot / "decisions").glob("*.json"):
            self.assertEqual(q.read_bytes(), (self.output / "decisions" / q.name).read_bytes())
        with (self.pilot / "mapping.csv").open(newline="") as h:old = {r["tf_api"]: r for r in csv.DictReader(h)}
        with (self.output / "mapping.csv").open(newline="") as h:new = {r["tf_api"]: r for r in csv.DictReader(h)}
        for api, row in old.items():self.assertEqual(new[api], row)
        self.assertEqual(sdk.calls[0]["messages"][0]["content"], pm.PROMPT)
        self.assertEqual(sdk.calls[0]["model"], "qwen-flash")
        self.assertFalse(sdk.calls[0]["extra_body"]["enable_thinking"])
        self.assertEqual(pm.verify_matcher(self.output)["source_count"], 3)
        self.prepare(self.client(sdk)); self.assertEqual(len(sdk.calls), 1)

    def test_no_client_remains_pending_never_unsupported_or_frozen(self):
        manifest = self.prepare(dry_run=True)
        self.assertFalse(manifest["structural_ready"])
        self.assertEqual(manifest["pending_source_count"], 1)
        support = pm.read_json(self.output / "support.json")["sources"]
        pending = next(r for r in support if r["source_api"] == "tf.abs")
        self.assertEqual(pending["support_status"], "pending_preparation")
        with self.assertRaisesRegex(ValueError, "pending"):
            pm.verify_matcher(self.output)

    def test_http429_is_pending_and_resume_does_not_repeat(self):
        error_type = type("RateLimitError", (Exception,), {"status_code": 429})
        sdk = SDK(error=error_type("not serialized")); first = self.prepare(self.client(sdk))
        self.assertFalse(first["availability"])
        self.assertEqual(first["error_source_count"], 0)
        self.assertEqual(first["pending_source_count"], 1)
        sdk.error = None
        second = self.prepare(self.client(sdk))
        self.assertFalse(second["structural_ready"])
        self.assertEqual(len(sdk.calls), 1)
        self.assertEqual(pm.read_json(next((self.output / "requests").rglob("*.json")))["status_code"], 429)

    def test_connection_unknown_is_pending_and_not_automatically_resent(self):
        error_type = type("APIConnectionError", (Exception,), {})
        sdk = SDK(error=error_type("unknown")); self.prepare(self.client(sdk)); sdk.error = None
        self.prepare(self.client(sdk))
        self.assertEqual(len(sdk.calls), 1)
        self.assertEqual(pm.read_json(next((self.output / "requests").rglob("*.json")))["status"], "request_outcome_unknown")

    def test_actual_response_invalid_schema_is_terminal_method_failure(self):
        sdk = SDK(content='{"wrong_schema":true}'); manifest = self.prepare(self.client(sdk))
        self.assertTrue(manifest["structural_ready"])
        self.assertEqual(manifest["error_source_count"], 1)
        self.assertEqual(manifest["mapped_source_count"], 2)
        record = pm.read_json(self.output / "decisions" / pm._record_name("tf.abs"))
        self.assertEqual(record["failure_kind"], "model_response_invalid")
        self.assertEqual(record["provider_response_count"], 1)
        self.assertEqual(pm.verify_matcher(self.output)["source_count"], 3)

    def test_crash_after_paid_response_replays_ledger_without_second_call(self):
        sdk = SDK(); client = self.client(sdk); original_write = pm.write_json
        def interrupted(path, value):
            if Path(path).parent.name == "decisions" and value.get("source_api") == "tf.abs" and value.get("status") == "completed":
                raise OSError("simulated process interruption before decision save")
            return original_write(path, value)
        with mock.patch.object(pm, "write_json", side_effect=interrupted):
            with self.assertRaises(OSError):self.prepare(client)
        self.assertEqual(len(sdk.calls), 1)
        manifest = self.prepare(self.client(sdk))
        self.assertTrue(manifest["structural_ready"])
        self.assertEqual(len(sdk.calls), 1)

    def test_frozen_input_mutation_blocks_reuse(self):
        self.prepare(self.client(SDK()))
        (self.pilot / "requests/00001_fixture.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "External frozen source changed"):
            pm.verify_matcher(self.output)

    def test_full_inventory_cannot_selectively_omit_pilot_source(self):
        self.inventory.write_text(json.dumps({"tf_api": "tf.abs"}))
        with self.assertRaisesRegex(ValueError, "no selective omission"):
            self.prepare(self.client(SDK()))

    def test_bert_full_rows_and_failure_quality_remain_unchanged(self):
        old = self.root / "bert_original"; old.mkdir()
        checkpoint = old / "weights.bin"; checkpoint.write_bytes(b"real fixture weights")
        train = old / "training_manifest.json"
        pm.write_json(train, {"trained": True, "encoder_finetuned": True, "checkpoint_files": {"weights.bin": pm.sha256(checkpoint)}})
        pm._csv(old / "mapping.csv", [{"tf_api": "tf.abs", "tf_doc": "absolute", "pytorch_api": "torch.sum", "pytorch_doc": "sum", "similarity": "0.938", "method": "frozen_failed_bert"}], ["tf_api", "tf_doc", "pytorch_api", "pytorch_doc", "similarity", "method"])
        pm.write_json(old / "mapping.meta.json", {"csv_sha256": pm.sha256(old / "mapping.csv"), "documentation_sha256": pm.sha256(self.docs), "training_manifest_sha256": pm.sha256(train)})
        pm.write_json(old / "quality_review.json", {"mapping_sha256": pm.sha256(old / "mapping.csv"), "passed": False, "training_manifest_path": str(train)})
        dest = self.root / "bert210"; manifest = pm.prepare_bert210(self.inventory, self.docs, old, dest)
        self.assertTrue(manifest["structural_ready"])
        self.assertFalse(manifest["semantic_quality_passed"])
        self.assertFalse(manifest["semantic_quality_blocks_execution"])
        self.assertEqual(manifest["source_count"], 3)
        self.assertEqual(manifest["mapped_source_count"], 1)
        self.assertEqual((old / "mapping.csv").read_bytes(), (dest / "mapping.csv").read_bytes())
        self.assertEqual(pm.verify_matcher(dest)["mode"], pm.BERT_MODE)


if __name__ == "__main__":unittest.main()
