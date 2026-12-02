import json
import tempfile
import unittest
from pathlib import Path

from v4_report import actual_pilot, preparation_accounting


class PreparationReportingTests(unittest.TestCase):
    def test_unmetered_errors_are_separate_from_known_usage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "requests" / "run"
            run.mkdir(parents=True)
            (run / "one.json").write_text(json.dumps({"request": {}, "status": "completed", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}, "response_model": "qwen-plus"}), encoding="utf-8")
            (run / "two.json").write_text(json.dumps({"request": {}, "status": "request_error", "error_type": "APIConnectionError", "usage": None}), encoding="utf-8")
            result = preparation_accounting(root)
            self.assertEqual(result["http_attempts"], 2)
            self.assertEqual(result["completed_provider_responses"], 1)
            self.assertEqual(result["usage_missing_attempts"], 1)
            self.assertEqual(result["known_total_tokens"], 12)
            self.assertIsNone(result["billing_amount"])
            self.assertIn("not assumed free", result["billing_note"])

    def test_no_pilot_metrics_are_invented_without_actual_campaign(self):
        self.assertIsNone(actual_pilot(None)["metrics"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "summary.json").write_text(json.dumps({"metrics": {"craft": {"N": 1, "S": 1, "P": 1}}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "campaign"):
                actual_pilot(root / "summary.json")


if __name__ == "__main__":
    unittest.main()
