from __future__ import annotations

import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / "code/run_suite.py"
spec = importlib.util.spec_from_file_location("isolated_run_suite", MODULE)
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


def generation():
    return {"model": "qwen-plus-fixture", "temperature": 0, "max_output_tokens": 64,
            "method_python": sys.executable, "execution_timeout_seconds": 10,
            "key_environment": "EXPERIMENT_FIXTURE_ONLY_KEY", "repair_bound": 3, "fuzzing_bound": 3}


def fixture_case(root, cid="case-1"):
    paths = {}
    for field, hash_key in suite.FIXTURES:
        path = root / (field + ".txt")
        path.write_text("import tensorflow as tf\nresult=tf.abs(tf.constant([-1.0]))\n" if field == "source_code_path" else "fixture", encoding="utf-8")
        paths[field], paths[hash_key] = str(path), suite.sha256(path)
    return {"case_id": cid, "tf_api": "tf.abs", "seed": 17, "original_case": {"description": "absolute", "inputs": {}},
            "source_preflight": {"status": "eligible"}, "pytorch_api": "torch.craft_gold",
            "craft_mapping": {"private": True}, "target_case": {"private": True}, **paths}


class SuiteIsolationTests(unittest.TestCase):
    def test_only_documented_turbo_availability_exclusion_is_allowed(self):
        active = [group for group in suite.GROUPS if group != "crossprobe_qwen_auto"]
        cfg = {"active_groups": active, "excluded_groups": {"crossprobe_qwen_auto": {"category": "availability", "reason": "HTTP429 no response"}}}
        self.assertEqual(suite.active_groups(cfg), tuple(active))
        for invalid in [{"active_groups": active},
                        {"active_groups": list(suite.GROUPS[1:]), "excluded_groups": {suite.GROUPS[0]: {"category": "availability", "reason": "exclude loser"}}},
                        {"active_groups": active, "excluded_groups": {"crossprobe_qwen_auto": {"category": "performance", "reason": "low score"}}}]:
            with self.assertRaises(ValueError):
                suite.active_groups(invalid)

    def test_source_projection_removes_all_target_mapping_metadata(self):
        case = {"case_id": "x", "tf_api": "tf.cast", "original_case": {"dtype": "float32"},
                "pytorch_api": "torch.craft_private", "craft_mapping": {"gold": True},
                "flat_case": {"target": True}, "target_code_path": "private.py"}
        projected = suite.source_only_case(case)
        self.assertEqual(set(projected), {"case_id", "tf_api", "original_case"})
        projected["original_case"]["dtype"] = "int8"
        self.assertEqual(case["original_case"]["dtype"], "float32")

    def test_worker_environment_keeps_only_authorized_key_and_transport(self):
        values = {"EXPERIMENT_FIXTURE_ONLY_KEY": "unit-fixture", "UNRELATED_SECRET": "must-drop",
                  "OPENAI_API_KEY": "must-drop", "HTTPS_PROXY": "http://fixture.invalid:1"}
        with mock.patch.dict(os.environ, values):
            env = suite.method_environment(17, generation(), {"remaining_http": 4, "remaining_tokens": 123})
            self.assertEqual(env["EXPERIMENT_FIXTURE_ONLY_KEY"], "unit-fixture")
            self.assertNotIn("UNRELATED_SECRET", env)
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertEqual(env["HTTPS_PROXY"], values["HTTPS_PROXY"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
            self.assertEqual(env["TF_ENABLE_ONEDNN_OPTS"], "0")
            self.assertEqual(env["EXPERIMENT_REMAINING_HTTP"], "4")
            self.assertNotIn("EXPERIMENT_FIXTURE_ONLY_KEY", suite.child_environment(17))

    def test_group_order_balances_all_four_positions_without_results(self):
        orders = [suite.group_order(index) for index in range(12)]
        for position in range(4):
            self.assertEqual({group: sum(order[position] == group for order in orders) for group in suite.GROUPS},
                             {group: 3 for group in suite.GROUPS})

    def test_run_name_cannot_escape_isolated_results(self):
        for name in ["../old", "..", "a/b", "D:\\old", "a\\b"]:
            with self.assertRaises(ValueError):
                suite._campaign_path(name)
        self.assertEqual(suite._campaign_path("pilot_fixture").parent, suite.SUITE_ROOT / "results")

    def test_four_fixture_integrity_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            case = fixture_case(Path(folder))
            self.assertTrue(suite.fixture_matches(case))
            Path(case["source_inputs_path"]).write_text("modified", encoding="utf-8")
            self.assertFalse(suite.fixture_matches(case))

    def test_accounting_uses_all_group_ledgers_including_unknown_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index, group in enumerate(suite.GROUPS):
                suite.write_json(root / "tasks/x" / group / "requests/00001.json",
                                 {"reserved_accounted_tokens": 10 + index, "status": "dispatched_outcome_unknown"})
            budget = suite.request_budget(root, {"pilot_max_http_attempts": 5, "pilot_max_accounted_tokens": 50})
            self.assertEqual(budget["http_attempts"], 4)
            self.assertEqual(budget["remaining_http"], 1)
            self.assertEqual(budget["remaining_tokens"], 4)


class TerminalAndSummaryTests(unittest.TestCase):
    def test_unavailable_turbo_is_disclosed_without_fabricated_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            active = [group for group in suite.GROUPS if group != "crossprobe_qwen_auto"]
            exclusion = {"crossprobe_qwen_auto": {"category": "availability", "reason": "HTTP429 no returned response"}}
            suite.write_json(root / "campaign.json", {"case_ids": ["x"], "groups": active, "excluded_groups": exclusion, "stage": "fixture"})
            for group in active:
                task = root / "tasks/x" / group
                task.mkdir(parents=True)
                suite.save_terminal_record({"case_id": "x", "seed": 17}, group, {"status": "screened_out"}, task, generation(), {"returncode": 0})
            result = suite.summarize(root)
            self.assertEqual(set(result["metrics"]), set(active))
            self.assertNotIn("crossprobe_qwen_auto", result["metrics"])
            self.assertEqual(result["excluded_groups"], exclusion)
            self.assertTrue(all(value["N"] == 1 for value in result["metrics"].values()))

    def test_infrastructure_and_unknown_states_never_become_negative_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = {"case_id": "x", "seed": 17}
            for index, status in enumerate([*suite.INFRASTRUCTURE_STATUSES, "pending", "invented_status"]):
                output = root / str(index)
                output.mkdir()
                with self.assertRaises(suite.SuiteBlocked):
                    suite.save_terminal_record(case, suite.GROUPS[0], {"status": status}, output, generation(), {"returncode": 0})
                self.assertFalse((output / "record.json").exists())
            output = root / "nonzero"
            output.mkdir()
            with self.assertRaises(suite.SuiteBlocked):
                suite.save_terminal_record(case, suite.GROUPS[1], {"status": "generated"}, output, generation(), {"returncode": 1})
            self.assertTrue((output / "incomplete.json").is_file())

    def test_unmatched_mapping_is_terminal_and_remains_in_shared_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = {"case_id": "x", "tf_api": "tf.abs", "seed": 17, "source_preflight": {"status": "eligible"}}
            audit_ids = []
            for group in suite.GROUPS:
                output = root / "tasks/x" / group
                output.mkdir(parents=True)
                record, audit = suite.save_terminal_record(case, group, {"status": "screened_out"}, output, generation(), {"returncode": 0})
                self.assertFalse(record["executable"])
                self.assertEqual(record["method"], group)
                self.assertFalse(audit["audit_required"])
                audit_ids.append(audit["review_id"])
            self.assertEqual(len(set(audit_ids)), 4)
            suite.write_json(root / "campaign.json", {"case_ids": ["x"], "groups": list(suite.GROUPS), "stage": "fixture"})
            result = suite.summarize(root)
            self.assertTrue(all(value["N"] == 1 and value["S"] == 0 for value in result["metrics"].values()))

    def test_candidate_executability_is_independent_of_native_equivalence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            code = root / "candidate.py"
            code.write_text("import torch\nx=torch.abs(torch.tensor([-1]))\n", encoding="utf-8")
            execution = {"executable": True, "code_sha256": "fixture", "output_dir": str(root / "execution"), "expected_api_call_count": 0}
            with mock.patch.object(suite, "execute_target", return_value=execution) as execute:
                record, audit = suite.save_terminal_record({"case_id": "x", "seed": 17}, suite.GROUPS[0],
                    {"status": "executable_candidate_inconsistency", "target_code_path": str(code), "method_target_api": "torch.abs"},
                    root, generation(), {"returncode": 0})
            self.assertTrue(record["executable"])
            self.assertEqual(audit["label"], "uncertain")
            self.assertEqual(execute.call_args.kwargs["expected_api"], "torch.abs")

    def test_summary_requires_every_group_and_keeps_executable_intent_pending(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            suite.write_json(root / "campaign.json", {"case_ids": ["x"], "groups": list(suite.GROUPS), "stage": "fixture"})
            with self.assertRaises(suite.SuiteBlocked):
                suite.summarize(root)
            for group in suite.GROUPS:
                task = root / "tasks/x" / group
                record = {"case_id": "x", "method": group, "group": group, "status": "generated", "terminal": True,
                          "executable": True, "algorithm": "crossprobe", "generation_model": "qwen-plus-fixture"}
                audit = suite.build_audit_record({"case_id": "x"}, group, {"executable": True, "code_sha256": group})
                suite.write_json(task / "record.json", record)
                suite.write_json(task / "audit.json", audit)
            summary = suite.summarize(root)
            for value in summary["metrics"].values():
                self.assertEqual(value["S"], 1)
                self.assertIsNone(value["P"])
                self.assertFalse(value["intent_review_complete"])
            suite.write_json(root / "blocked.json", {"status": "interrupted"})
            with self.assertRaises(suite.SuiteBlocked):
                suite.summarize(root)

    def test_interruption_preserves_partial_artifacts_without_final_zero_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = {"case_id": "x", "tf_api": "tf.abs", "seed": 17, "source_preflight": {"status": "eligible"}}
            cfg = {"_migration": generation(), "_config_path": str(root / "suite.json")}
            with mock.patch.object(suite, "SUITE_ROOT", root), mock.patch.object(suite, "load_config", return_value=cfg), \
                 mock.patch.object(suite, "require_verification", return_value={"passed": True}), \
                 mock.patch.object(suite, "load_cases", return_value=[case]), mock.patch.object(suite, "fixture_matches", return_value=True), \
                 mock.patch.object(suite, "launch_worker", side_effect=KeyboardInterrupt), \
                 mock.patch.dict(os.environ, {generation()["key_environment"]: "unit-fixture"}):
                with self.assertRaises(KeyboardInterrupt):
                    suite.run_pilot("interrupted")
            directory = root / "results/interrupted"
            self.assertEqual(suite.read_json(directory / "blocked.json")["status"], "interrupted")
            self.assertFalse((directory / "summary.json").exists())
            self.assertEqual(list(directory.glob("tasks/*/*/record.json")), [])


class WorkerAndReadinessTests(unittest.TestCase):
    def test_craft_worker_restores_source_only_case_mapping_and_keeps_full_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = suite.source_only_case(fixture_case(root))
            path = root / "case.json"
            suite.write_json(path, case)
            docs = root / "docs.json"
            suite.write_json(docs, {"apis": {"tf.abs": {"doc": "source"}, "torch.abs": {"doc": "target"}}})
            cfg = {"_migration": generation(), "group_configs": {suite.GROUPS[0]: {"documentation": str(docs)}}}
            completion = SimpleNamespace(enriched_cases=lambda cases, **kwargs: [dict(item, pytorch_api="torch.abs") for item in cases])
            adapter = SimpleNamespace(run=mock.Mock(return_value={"status": "completed", "target_code_path": None}))
            factory = mock.Mock(return_value=adapter)
            with mock.patch.object(suite, "load_config", return_value=cfg), \
                 mock.patch.object(suite.importlib, "import_module", return_value=completion):
                result = suite.run_worker(path, suite.GROUPS[0], root / "out",
                    client_factory=lambda *a, **k: SimpleNamespace(accounting=lambda: {}), craft_factory=factory)
            self.assertEqual(adapter.run.call_args.args[0]["pytorch_api"], "torch.abs")
            self.assertEqual(factory.call_args.kwargs["repair_rounds"], 3)
            self.assertEqual(factory.call_args.kwargs["fuzz_rounds"], 3)
            self.assertEqual(result["method_target_api"], "torch.abs")
            self.assertNotIn("pytorch_api", suite.read_json(path))

    def test_cp_worker_uses_own_mapping_and_source_only_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = fixture_case(root)
            path = root / "case.json"
            suite.write_json(path, case)
            cfg = {"_migration": generation(), "group_configs": {suite.GROUPS[2]: {}}}
            client = SimpleNamespace(accounting=lambda: {"http_attempts": 0})
            adapter = mock.Mock()
            adapter.mapping = {"tf.abs": {"pytorch_api": "torch.auto_counterpart"}}
            adapter.generate.return_value = {"status": "generated", "code": "import torch\nx=torch.tensor([1])\n"}
            with mock.patch.object(suite, "load_config", return_value=cfg), \
                 mock.patch.object(suite, "build_source_intent_contract", side_effect=lambda c: c):
                result = suite.run_worker(path, suite.GROUPS[2], root / "out", client_factory=lambda *a, **k: client,
                                          adapter_factory=lambda *a: adapter)
            kwargs = adapter.generate.call_args.kwargs
            self.assertNotIn("pytorch_api", kwargs["intent"])
            self.assertNotIn("craft_mapping", kwargs["intent"])
            self.assertEqual(kwargs["model"], "qwen-plus-fixture")
            self.assertEqual(result["method_target_api"], "torch.auto_counterpart")
            self.assertEqual(result["method"], suite.GROUPS[2])
            self.assertTrue(Path(result["target_code_path"]).is_file())

    def test_transport_and_budget_failures_are_typed_incomplete_worker_outcomes(self):
        from qwen_client import BudgetExceeded, QwenRequestError
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case = fixture_case(root)
            path = root / "case.json"
            suite.write_json(path, case)
            cfg = {"_migration": generation(), "group_configs": {suite.GROUPS[3]: {}}}
            for index, (error, expected) in enumerate([(QwenRequestError("fixture"), "request_failed"), (BudgetExceeded("fixture"), "budget_exhausted")]):
                adapter = SimpleNamespace(generate=mock.Mock(side_effect=error), mapping={})
                with mock.patch.object(suite, "load_config", return_value=cfg), \
                     mock.patch.object(suite, "build_source_intent_contract", return_value={}):
                    result = suite.run_worker(path, suite.GROUPS[3], root / str(index),
                        client_factory=lambda *a, **k: SimpleNamespace(accounting=lambda: {}), adapter_factory=lambda *a: adapter)
                self.assertEqual(result["status"], expected)
                self.assertIsNone(result["target_code_path"])

    def test_verification_stamp_revoked_after_artifact_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            artifact = root / "mapping.csv"
            artifact.write_text("frozen", encoding="utf-8")
            suite.write_json(root / "results/preparation/verification.json", {
                "passed": True, "code_lock": {"fixture": "same"}, "artifact_lock": {str(artifact): suite.sha256(artifact)}})
            with mock.patch.object(suite, "SUITE_ROOT", root), mock.patch.object(suite, "code_lock", return_value={"fixture": "same"}):
                suite.require_verification({})
                artifact.write_text("changed", encoding="utf-8")
                with self.assertRaises(suite.SuiteBlocked):
                    suite.require_verification({})

    def test_diagnostic_semantic_failure_is_allowed_but_exact_pilot_scope_is_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = {"group_configs": {}}
            docs = root / "docs.json"
            suite.write_json(docs, {"apis": {}})
            for group in suite.GROUPS:
                directory = root / "inputs/crossprobe_alignment_v4" if group == suite.GROUPS[1] else root / group
                directory.mkdir(parents=True)
                mapping = directory / "mapping.csv"
                mapping.write_text("tf_api,pytorch_api,tf_doc,pytorch_doc\ntf.abs,torch.abs,source,target\n", encoding="utf-8")
                manifest = {"variant": group, "structural_completion": True, "csv_sha256": suite.sha256(mapping), "documentation_sha256": suite.sha256(docs),
                            "semantic_quality_passed": False, "structural_ready": True, "diagnostic_only": group == suite.GROUPS[3]}
                suite.write_json(directory / "manifest.json", manifest)
                if group in (suite.GROUPS[1], suite.GROUPS[2]):
                    apis = ["tf.abs", "tf.extra"] if group == suite.GROUPS[1] else ["tf.abs"]
                    suite.write_json(directory / "mapping_records.json", {"records": [{"source_api": api} for api in apis]})
                cfg["group_configs"][group] = {"mapping": str(mapping), "documentation": str(docs), "manifest": str(directory / "manifest.json"),
                    "adapter_kind": "craft_completed" if group == suite.GROUPS[0] else "plain" if group == suite.GROUPS[3] else "v4", "diagnostic": group == suite.GROUPS[3]}
            verify = mock.Mock(side_effect=lambda directory, expected_apis: dict(suite.read_json(Path(directory) / "manifest.json")))
            completion = SimpleNamespace(enriched_cases=lambda cases, **kwargs: [dict(case, pytorch_api="torch.abs") for case in cases])
            def modules(name):
                return SimpleNamespace(verify_variant=verify) if name == "matcher_variants" else completion
            with mock.patch.object(suite, "EXP_ROOT", root), mock.patch.object(suite, "_expected_source_apis", return_value=["tf.abs", "tf.extra"]), \
                 mock.patch.object(suite.importlib, "import_module", side_effect=modules), mock.patch.object(suite, "fixture_matches", return_value=True):
                locks, report = suite.validate_group_artifacts(cfg, [{"case_id": "x", "tf_api": "tf.abs"}])
            self.assertTrue(locks)
            self.assertFalse(report[suite.GROUPS[3]]["semantic_quality_passed"])
            self.assertFalse(report[suite.GROUPS[3]]["semantic_quality_blocks_execution"])
            self.assertEqual([call.kwargs["expected_apis"] for call in verify.call_args_list], [["tf.abs"], ["tf.abs"]])


if __name__ == "__main__":
    unittest.main()
