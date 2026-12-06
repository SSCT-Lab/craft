"""Accounting and execution guards; fixtures are not benchmark results."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baselines.evaluation import comparison_report, historical_results, load_events
from baselines.runtime import DEFAULT_CONFIG, command, configuration_issues, execute, launch, module_bindings, read_json, sha256, stage, write_json


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def events(self, rows: list[dict]) -> None:
        (self.root / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    def event(self, test_id: str = "one") -> dict:
        p = self.root / "evidence.json"
        p.write_text('{"status":"compared"}')
        return {"test_id": test_id, "unit": "api_test", "valid": True, "candidate": True,
                "evidence": p.name, "evidence_sha256": sha256(p)}

    def test_missing_and_empty_logs_are_unknown_not_zero(self) -> None:
        self.assertIsNone(load_events(self.root, "api_test")["valid_tests"])
        self.events([])
        self.assertIsNone(load_events(self.root, "api_test")["valid_tests"])

    def test_alerts_do_not_become_confirmed_bugs(self) -> None:
        self.events([self.event()])
        counts = load_events(self.root, "api_test")
        self.assertEqual(counts["candidate_alerts"], 1)
        self.assertIsNone(counts["confirmed_bugs"])

    def test_reject_duplicate_ids_and_mixed_units(self) -> None:
        event = self.event()
        self.events([event, event])
        with self.assertRaisesRegex(ValueError, "unique"):
            load_events(self.root, "api_test")
        self.events([event])
        with self.assertRaisesRegex(ValueError, "Mixed"):
            load_events(self.root, "model_test")

    def test_reject_changed_evidence(self) -> None:
        self.events([self.event()])
        (self.root / "evidence.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "evidence"):
            load_events(self.root, "api_test")

    def test_confirmations_must_link_to_this_run_and_are_deduplicated(self) -> None:
        self.events([self.event()])
        bug = {"bug_id": "bug-1", "status": "confirmed", "issue_url": "https://example.org/issues/1", "test_ids": ["other-run"]}
        write_json(self.root / "confirmed_bugs.json", [bug])
        with self.assertRaisesRegex(ValueError, "reference tests"):
            load_events(self.root, "api_test")
        bug["test_ids"] = ["one"]
        write_json(self.root / "confirmed_bugs.json", [bug, bug])
        self.assertEqual(load_events(self.root, "api_test")["confirmed_bugs"], 1)

    def test_historical_iterations_are_not_independent_valid_tests(self) -> None:
        folder = self.root / "pt_tf_test/analysis"
        folder.mkdir(parents=True)
        (folder / "analysis_report_20260101_000000.csv").write_text("total_iterations,consistent_count,inconsistent_count\n8,2,3\n")
        result = historical_results(self.root)[0]
        self.assertEqual(result["executions"], 8)
        self.assertEqual(result["compared_iterations"], 5)
        self.assertNotIn("valid_tests", result)
        self.assertFalse(result["comparable"])

    def test_reject_corrupt_historical_denominator(self) -> None:
        folder = self.root / "pt_tf_test/analysis"
        folder.mkdir(parents=True)
        (folder / "analysis_report_20260101_000000.csv").write_text("total_iterations,consistent_count,inconsistent_count\n1,2,3\n")
        with self.assertRaisesRegex(ValueError, "counts"):
            historical_results(self.root)

    def test_stopped_run_preserves_llm_usage_without_inventing_bug_counts(self) -> None:
        config = read_json(DEFAULT_CONFIG)
        runs = self.root / "runs"
        write_json(runs / "fixture/run.json", {
            "tool": "dllens", "unit": "api_test", "status": "llm_stopped", "config": config,
            "llm_usage": {"requests": 2, "known_prompt_tokens": 10, "known_completion_tokens": 2,
                          "accounting_unknown": True, "cost_usd_estimated": None, "stop_reason": "llm_usage_unknown"},
        })
        audit = {"tools": {name: {"status": "blocked", "issues": []} for name in ("dllens", "gandalf", "mirrorfuzz")}}
        with patch("baselines.evaluation.doctor", return_value=audit):
            result = comparison_report(config, runs, self.root / "reports", root=self.root)
        rows = {row["tool"]: row for row in result["baseline_runs"]}
        self.assertEqual(rows["dllens"]["llm_requests"], 2)
        self.assertTrue(rows["dllens"]["llm_accounting_unknown"])
        self.assertIsNone(rows["dllens"]["confirmed_bugs"])
        self.assertIsNone(rows["dllens"]["llm_cost_usd_estimated"])
        self.assertIsNone(rows["gandalf"]["llm_requests"])
        self.assertFalse(result["ranking_available"])


class ExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = read_json(DEFAULT_CONFIG)

    def test_wall_budget_and_exit_failure_are_recorded(self) -> None:
        timed = execute([sys.executable, "-c", "import time; time.sleep(20)"], self.root, 0.1, self.root / "timeout.log")
        self.assertEqual(timed["status"], "timed_out")
        failed = execute([sys.executable, "-c", "raise SystemExit(7)"], self.root, 2, self.root / "failed.log")
        self.assertEqual(failed["returncode"], 7)
        self.assertEqual(failed["status"], "failed")

    def test_blocked_artifacts_cannot_start_or_report_zero_bugs(self) -> None:
        with patch("baselines.runtime.inspect_tool", return_value={"issues": [{"kind": "missing"}]}), patch("baselines.runtime.execute") as proc:
            result = launch("dllens", self.config, 42, self.root / "run")
        proc.assert_not_called()
        self.assertEqual(result["status"], "blocked")
        self.assertIsNone(result["metrics"]["confirmed_bugs"])
        with self.assertRaises(FileExistsError):
            launch("dllens", self.config, 42, self.root / "run")

    def test_local_variable_does_not_resolve_missing_module_symbol(self) -> None:
        p = self.root / "module.py"
        p.write_text("def f():\n    MainTester = object\nfrom x import Tensor\n")
        self.assertNotIn("MainTester", module_bindings(p))
        self.assertIn("Tensor", module_bindings(p))

    def test_template_is_not_silently_runnable(self) -> None:
        for name in ("dllens", "gandalf", "mirrorfuzz"):
            with self.subTest(tool=name):
                self.assertTrue(configuration_issues(name, self.config))

    def test_paths_remain_single_argv_items(self) -> None:
        self.config["tools"]["dllens"]["counterpart_dir"] = str(self.root / "counterparts with spaces")
        argv = command("dllens", self.config, self.root, self.root)
        self.assertEqual(argv[argv.index("--counterpart_dir") + 1], str((self.root / "counterparts with spaces").resolve()))

    def test_gandalf_staging_excludes_published_experiment_results(self) -> None:
        source = self.root / "upstream"
        (source / "trials/dqn").mkdir(parents=True)
        (source / "trials/results").mkdir()
        (source / "trials/results/old_bug.json").write_text("{}")
        text = 'os.environ["CUDA_VISIBLE_DEVICES"] = "0, 1"\nDURATION_BY_SECONDS = 4 * 60 * 60\n'
        (source / "trials/dqn/dqn.py").write_text(text)
        self.config["tools"]["gandalf"]["root"] = str(source)
        stage("gandalf", self.config, self.root / "work", self.root)
        self.assertFalse((self.root / "work/trials/results").exists())
        self.assertEqual((source / "trials/dqn/dqn.py").read_text(), text)
        self.assertTrue((self.root / "portability.patch").is_file())


if __name__ == "__main__":
    unittest.main()
