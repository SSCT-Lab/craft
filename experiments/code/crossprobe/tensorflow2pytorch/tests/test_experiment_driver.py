from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import qwen_client
import run_experiment
from common import sha256, write_json


def fixture_config():
    return {"model": "qwen-plus-unit-test", "temperature": 0,
            "max_output_tokens": 32, "base_url": "https://example.invalid/v1",
            "request_timeout_seconds": 5, "transport_retries": 1,
            "key_environment": "EXPERIMENT_TEST_ONLY_KEY"}


def fixture_response(text="fixture"):
    response = SimpleNamespace(
        usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 20}),
        model="qwen-plus-unit-test", id="fixture-response",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )
    response.model_dump = lambda: {"id": response.id, "model": response.model, "text": text}
    return response


class QwenClientTests(unittest.TestCase):
    def client(self, output, **kwargs):
        return qwen_client.QwenClient(fixture_config(), output, **kwargs)

    def test_forced_qwen_sampling_and_redacted_durable_record(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_TEST_ONLY_KEY": "unit-test-placeholder"}), mock.patch("openai.OpenAI") as sdk:
            fake_key = "sk-" + "u" * 32
            sdk.return_value.chat.completions.create.return_value = fixture_response(fake_key)
            client = self.client(folder, max_http_attempts=2)
            client.create(model="gpt-do-not-use", temperature=1, max_tokens=9000,
                          messages=[{"role": "user", "content": "fixture " + fake_key}])
            kwargs = sdk.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual(kwargs["model"], fixture_config()["model"])
            self.assertEqual(kwargs["temperature"], 0)
            self.assertEqual(kwargs["max_tokens"], 32)
            self.assertFalse(kwargs["extra_body"]["enable_thinking"])
            self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)
            rows = list(Path(folder).glob("*.json"))
            self.assertEqual(len(rows), 1)
            self.assertNotIn(fake_key, rows[0].read_text(encoding="utf-8"))
            record = json.loads(rows[0].read_text(encoding="utf-8"))
            self.assertEqual(record["status"], "completed")
            self.assertEqual(client.accounting()["known_total_tokens"], 20)

    def test_http_bound_is_checked_before_an_extra_request(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_TEST_ONLY_KEY": "unit-test-placeholder"}), mock.patch("openai.OpenAI") as sdk:
            sdk.return_value.chat.completions.create.return_value = fixture_response()
            client = self.client(folder, max_http_attempts=1)
            client.create(messages=[])
            with self.assertRaises(qwen_client.BudgetExceeded):
                client.create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count, 1)
            self.assertEqual(client.accounting()["http_attempts"], 1)

    def test_token_protection_is_checked_before_network_io(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_TEST_ONLY_KEY": "unit-test-placeholder"}), mock.patch("openai.OpenAI") as sdk:
            client = self.client(folder, max_accounted_tokens=1)
            with self.assertRaises(qwen_client.BudgetExceeded):
                client.create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count, 0)
            self.assertEqual(list(Path(folder).glob("*.json")), [])

    def test_transient_error_retries_and_accounts_both_attempts(self):
        error = RuntimeError("synthetic transport failure")
        error.status_code = 429
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_TEST_ONLY_KEY": "unit-test-placeholder"}), mock.patch("openai.OpenAI") as sdk, mock.patch.object(qwen_client.time, "sleep"):
            sdk.return_value.chat.completions.create.side_effect = [error, fixture_response()]
            client = self.client(folder, max_http_attempts=2)
            client.create(messages=[])
            rows = [json.loads(path.read_text(encoding="utf-8")) for path in Path(folder).glob("*.json")]
            self.assertEqual({row["status"] for row in rows}, {"request_error", "completed"})
            self.assertEqual(client.accounting()["http_attempts"], 2)
            self.assertEqual(client.accounting()["usage_missing_attempts"], 1)

    def test_nontransient_authentication_error_has_no_retry_or_secret_message(self):
        error = RuntimeError("sensitive placeholder headers must never be serialized")
        error.status_code = 401
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_TEST_ONLY_KEY": "unit-test-placeholder"}), mock.patch("openai.OpenAI") as sdk:
            sdk.return_value.chat.completions.create.side_effect = error
            client = self.client(folder)
            with self.assertRaises(RuntimeError):
                client.create(messages=[])
            self.assertEqual(sdk.return_value.chat.completions.create.call_count, 1)
            self.assertNotIn("sensitive placeholder", next(Path(folder).glob("*.json")).read_text())

    def test_does_not_fall_back_to_other_environment_credentials(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"OPENAI_API_KEY": "wrong-placeholder", "EXPERIMENT_TEST_ONLY_KEY": ""}), mock.patch("openai.OpenAI") as sdk:
            with self.assertRaises(RuntimeError):
                self.client(folder)
            self.assertFalse(sdk.called)


class DriverGateTests(unittest.TestCase):
    def test_worker_obeys_remaining_campaign_budget(self):
        cfg = fixture_config()
        cfg.update(repair_bound=3, fuzzing_bound=3, crossprobe_documentation='data/fixture_docs.json')
        case = {"case_id": "fixture", "tf_api": "tf.abs", "pytorch_api": "torch.abs"}
        docs = {"apis": {"tf.abs": {"doc": "source documentation"}, "torch.abs": {"doc": "target documentation"}}}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"EXPERIMENT_REMAINING_HTTP": "0", "EXPERIMENT_REMAINING_TOKENS": "12"}), \
             mock.patch.object(run_experiment, "protocol", return_value=cfg), \
             mock.patch.object(run_experiment, "read_json", side_effect=[case, docs]), \
             mock.patch("qwen_client.QwenClient") as client, mock.patch("craft_adapter.CraftAdapter") as adapter:
            adapter.return_value.run.return_value = {"status": "completed"}
            client.return_value.accounting.return_value = {"http_attempts": 0}
            run_experiment.worker("fixture-case.json", "craft", folder)
            self.assertEqual(client.call_args.kwargs["max_http_attempts"], 0)
            self.assertEqual(client.call_args.kwargs["max_accounted_tokens"], 12)

    def test_changed_code_or_artifact_revokes_live_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = root / "data/fixture.json"
            write_json(artifact, {"fixture": 1})
            stamp = {"implementation_complete": True, "code_lock": {"code/fixture.py": "same"},
                     "artifact_lock": {"data/fixture.json": sha256(artifact)}}
            write_json(root / "results/preparation/implementation_verification.json", stamp)
            with mock.patch.object(run_experiment, "ROOT", root), mock.patch.object(run_experiment, "code_lock", return_value={"code/fixture.py": "same"}):
                self.assertTrue(run_experiment.require_verification()["implementation_complete"])
                write_json(artifact, {"fixture": 2})
                with self.assertRaises(RuntimeError):
                    run_experiment.require_verification()
            with mock.patch.object(run_experiment, "ROOT", root), mock.patch.object(run_experiment, "code_lock", return_value={"code/fixture.py": "changed"}):
                with self.assertRaises(RuntimeError):
                    run_experiment.require_verification()

    def test_unverified_implementation_never_starts_campaign(self):
        with mock.patch.object(run_experiment, "require_verification", side_effect=RuntimeError("fixture gate rejection")), mock.patch.object(run_experiment.subprocess, "Popen") as worker:
            with self.assertRaises(RuntimeError):
                run_experiment.run_campaign("pilot", "test-fixture-only")
            worker.assert_not_called()

    def test_missing_paired_record_cannot_produce_metric(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "campaign.json", {"phase": "pilot", "case_ids": ["fixture-case"]})
            write_json(root / "tasks/fixture-case/craft/record.json", {"case_id": "fixture-case", "method": "craft", "executable": True})
            with self.assertRaises(RuntimeError):
                run_experiment.summarize(root)


if __name__ == "__main__":
    unittest.main()
