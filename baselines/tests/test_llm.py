"""Local HTTP fixtures only: no real provider, credentials or experiment results."""
from __future__ import annotations

import importlib.util
import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from baselines.llm import Client, LLMError, LLMStop, SDKClient, summary
from baselines.llm_adapters import patch_llm
from baselines.runtime import DEFAULT_CONFIG, ROOT, read_json


class Handler(BaseHTTPRequestHandler):
    responses: list[tuple[int, dict]] = []
    requests: list[dict] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append({"body": body, "authorization": self.headers.get("Authorization"), "path": self.path})
        code, data = self.responses.pop(0) if self.responses else (200, {})
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, *args: object) -> None:
        pass


def reply(n: int = 1, usage: bool = True) -> dict:
    result = {"model": "fixture-model", "choices": [{"message": {"content": "OK"}} for _ in range(n)]}
    if usage:
        result["usage"] = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    return result


class LLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = read_json(DEFAULT_CONFIG)
        self.config["llm"].update(model="fixture-model", base_url=f"http://127.0.0.1:{self.server.server_port}/v1", auth_required=False)
        self.config["llm"]["api_key_env"] = "CRAFT_TEST_KEY"
        self.log = self.root / "llm_events.jsonl"
        self.messages = [{"role": "user", "content": "private fixture prompt"}]
        Handler.requests, Handler.responses = [], []

    def client(self) -> Client:
        return Client(self.config, self.log, "craft")

    def test_effective_parameters_auth_usage_and_no_secret_logging(self) -> None:
        Handler.responses = [(200, reply(n=3))]
        with patch.dict(os.environ, {"CRAFT_TEST_KEY": "secret-fixture-token"}):
            self.client().complete(self.messages, n=3)
        req = Handler.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["body"]["messages"], self.messages)
        self.assertEqual(req["body"]["n"], 3)
        self.assertEqual(req["body"]["temperature"], 0.1)
        self.assertEqual(req["body"]["max_tokens"], 2048)
        self.assertEqual(req["authorization"], "Bearer secret-fixture-token")
        self.assertNotIn("secret-fixture-token", self.log.read_text())
        self.assertNotIn("private fixture prompt", self.log.read_text())
        self.assertEqual(summary(self.log)["known_prompt_tokens"], 10)
        self.assertIsNone(summary(self.log)["cost_usd_estimated"])

    def test_request_limit_is_checked_before_second_send(self) -> None:
        self.config["budget"]["llm_request_limit"] = 1
        Handler.responses = [(200, reply())]
        self.client().complete(self.messages)
        with self.assertRaises(LLMStop):
            self.client().complete(self.messages)
        self.assertEqual(len(Handler.requests), 1)

    def test_measured_token_limit_stops_followup_and_records_overshoot(self) -> None:
        self.config["budget"]["llm_token_limit"] = 11
        Handler.responses = [(200, reply())]
        self.client().complete(self.messages)
        with self.assertRaises(LLMStop):
            self.client().complete(self.messages)
        counts = summary(self.log)
        self.assertEqual(counts["known_prompt_tokens"] + counts["known_completion_tokens"], 12)
        self.assertEqual(len(Handler.requests), 1)

    def test_missing_usage_is_unknown_and_not_free_under_budget(self) -> None:
        self.config["budget"]["llm_token_limit"] = 100
        Handler.responses = [(200, reply(usage=False))]
        with self.assertRaises(LLMStop):
            self.client().complete(self.messages)
        self.assertTrue(summary(self.log)["accounting_unknown"])
        self.assertIsNone(summary(self.log)["cost_usd_estimated"])

    def test_rate_limit_retry_is_bounded_and_counts_as_request(self) -> None:
        Handler.responses = [(429, {}), (200, reply())]
        with patch("baselines.llm.time.sleep"):
            self.client().complete(self.messages)
        self.assertEqual(summary(self.log)["requests"], 2)
        self.assertFalse(summary(self.log)["accounting_unknown"])

    def test_ambiguous_server_error_is_not_replayed(self) -> None:
        Handler.responses = [(500, {})]
        with self.assertRaises(LLMError):
            self.client().complete(self.messages)
        self.assertEqual(len(Handler.requests), 1)
        self.assertTrue(summary(self.log)["accounting_unknown"])

    def test_invalid_response_shape_is_recorded_without_replay(self) -> None:
        Handler.responses = [(200, [])]
        with self.assertRaises(LLMError):
            self.client().complete(self.messages)
        self.assertEqual(len(Handler.requests), 1)
        self.assertTrue(summary(self.log)["accounting_unknown"])
        self.assertIn('"status": "invalid_response"', self.log.read_text())

    def test_invalid_choice_keeps_returned_usage(self) -> None:
        result = reply()
        result["choices"] = [None]
        Handler.responses = [(200, result)]
        with self.assertRaises(LLMError):
            self.client().complete(self.messages)
        self.assertEqual(summary(self.log)["known_prompt_tokens"], 10)
        self.assertFalse(summary(self.log)["accounting_unknown"])

    def test_cost_prices_are_explicit_and_limit_prevents_followup(self) -> None:
        self.config["llm"].update(input_usd_per_million_tokens=1, output_usd_per_million_tokens=2)
        self.config["budget"]["llm_cost_limit_usd"] = 0.000013
        Handler.responses = [(200, reply())]
        self.client().complete(self.messages)
        self.assertAlmostEqual(summary(self.log)["cost_usd_estimated"], 0.000014)
        with self.assertRaises(LLMStop):
            self.client().complete(self.messages)

    def test_restart_cannot_reset_ledger_or_change_protocol(self) -> None:
        Handler.responses = [(200, reply())]
        self.client().complete(self.messages)
        self.config["llm"]["model"] = "another-model"
        with self.assertRaisesRegex(ValueError, "reuse"):
            self.client().complete(self.messages)
        self.assertEqual(len(Handler.requests), 1)

    def test_craft_sdk_shares_effective_settings_despite_native_arguments(self) -> None:
        path = self.root / "config.json"
        path.write_text(json.dumps(self.config))
        Handler.responses = [(200, reply())]
        with patch.dict(os.environ, {"CRAFT_BASELINE_CONFIG": str(path), "CRAFT_BASELINE_LLM_LOG": str(self.log)}):
            client = SDKClient()
            response = client.chat.completions.create(model="native-model", temperature=0.9, max_tokens=8000, messages=self.messages)
        self.assertEqual(response.choices[0].message.content, "OK")
        self.assertEqual(Handler.requests[0]["body"]["model"], "fixture-model")
        self.assertEqual(Handler.requests[0]["body"]["max_tokens"], 2048)

    def test_patched_dllens_client_runs_without_legacy_sdk_and_keeps_n(self) -> None:
        work = self.root / "work"
        (work / "codes").mkdir(parents=True)
        source = ROOT / "baselines/vendor/dllens/codes/chatgpt.py"
        if not source.exists():
            self.skipTest("fetch pinned upstream to exercise transport patch")
        (work / "codes/chatgpt.py").write_bytes(source.read_bytes())
        diff = patch_llm("dllens", work)
        self.assertIn("ask_gpt_openai", diff)
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        Handler.responses = [(200, reply(n=3))]
        env = dict(os.environ, CRAFT_BASELINE_CONFIG=str(config), CRAFT_BASELINE_LLM_LOG=str(self.log), PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "-c", "from codes.chatgpt import ChatGPTCall; c=ChatGPTCall('nonexistent.key'); assert len(c.ask_gpt_openai([{'role':'user','content':'fixture'}],num_choices=3))==3; assert c.prompt_tokens==10"], cwd=work, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(Handler.requests[0]["body"]["n"], 3)

    def test_mirrorfuzz_adapter_keeps_response_tuple(self) -> None:
        work = self.root / "work"
        cwd = work / "MirrorFuzz/src"
        (cwd / "utils").mkdir(parents=True)
        source = ROOT / "baselines/vendor/mirrorfuzz/MirrorFuzz/src/utils/utils.py"
        if not source.exists():
            self.skipTest("fetch pinned upstream to exercise transport patch")
        (cwd / "utils/utils.py").write_bytes(source.read_bytes())
        patch_llm("mirrorfuzz", work)
        # Isolate the actual patched function from unrelated sklearn/framework imports.
        node = next(n for n in ast.parse((cwd / "utils/utils.py").read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "query_llm")
        (cwd / "fixture.py").write_text("import time\n" + ast.unparse(node) + "\nr, elapsed, status=query_llm([{'role':'user','content':'fixture'}]); assert status=='SUCCESS' and elapsed>=0 and r['choices'][0]['message']['content']=='OK'\n")
        config = self.root / "config.json"
        config.write_text(json.dumps(self.config))
        Handler.responses = [(200, reply())]
        env = dict(os.environ, CRAFT_BASELINE_CONFIG=str(config), CRAFT_BASELINE_LLM_LOG=str(self.log), PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, "fixture.py"], cwd=cwd, env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(Handler.requests), 1)

    def test_shared_ledger_serializes_concurrent_budget_checks(self) -> None:
        self.config["budget"]["llm_request_limit"] = 1
        Handler.responses = [(200, reply())]
        outcomes = []
        def call() -> None:
            try:
                self.client().complete(self.messages)
                outcomes.append("ok")
            except LLMStop:
                outcomes.append("stopped")
        threads = [threading.Thread(target=call) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertCountEqual(outcomes, ["ok", "stopped"])
        self.assertEqual(len(Handler.requests), 1)


if __name__ == "__main__":
    unittest.main()
