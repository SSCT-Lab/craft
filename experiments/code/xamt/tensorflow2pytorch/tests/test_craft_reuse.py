"""Synthetic evidence validation only: never executes CRAFT, TF/PT or a model."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("xamt_craft_reuse", Path(__file__).resolve().parents[1] / "code/craft_reuse.py")
reuse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reuse)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    source, out = root / "source", root / "output"
    full = source / "full3_20261117"
    pilot = source / "extensions/matcher_ablation_20261117/results/p1"
    cid = "synthetic-source"
    case = {"case_id": cid, "tf_api": "tf.abs", "seed": 7, "seed_index": 0,
            "original_case": {"x": -2}, "flat_case": {"x": -2, "api": "tf.abs"},
            "source_preflight": {"status": "eligible"}, "pytorch_api": "leaked-answer",
            "craft_mapping_status": "must-not-reach-baseline"}
    for field, hashed in reuse.FIXTURE_FIELDS:
        name = {"inputs_path": "frozen_inputs.npz", "frozen_case_path": "frozen_case.json",
                "source_code_path": "source.py", "source_inputs_path": "source.npz"}[field]
        path = source / "data/cases" / cid / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}" if name.endswith(".json") else b"synthetic archival evidence; never execute")
        case[field], case[hashed] = str(path), digest(path)
    excluded = {"case_id": "synthetic-excluded", "tf_api": "tf.bad", "seed": 8, "seed_index": 0,
                "original_case": {}, "source_preflight": {"status": "fixture_error"}, "pytorch_api": "private"}
    write(full / "data/all_materialized.json", [case, excluded])
    write(full / "data/manifest.json", {"universe_count": 2, "eligible_count": 1,
        "pending_count": 0, "all_sources_dispositioned": True})
    write(source / "data/input_lock.json", {"test_fixture": True})
    generation = {"repair_bound": 3, "fuzzing_bound": 3, "model": "qwen-plus-test"}
    write(pilot / "campaign.json", {"case_ids": [cid], "generation": generation})
    task = pilot / "tasks" / cid / "cf"
    write(task / "case.json", case)
    target = task / "target.py"
    target.write_text("# archival only\nresult = -2\n", encoding="utf-8")
    write(task / "trace.json", {"synthetic": True})
    write(task / "method_result.json", {"case_id": cid, "status": "completed"})
    record = {"case_id": cid, "method": reuse.METHOD, "terminal": True, "executable": True,
        "method_result_path": str(task / "method_result.json"), "execution": {
            "runtime_ok": True, "timed_out": False, "returncode": 0, "torch_operation_count": 1,
            "target_code_path": str(target), "code_sha256": hashlib.sha256(target.read_text(encoding="utf-8").encode("utf-8")).hexdigest(), "trace_path": str(task / "trace.json")}}
    write(task / "record.json", record)
    audit = {"case_id": cid, "method": reuse.METHOD, "executable": True, "label": "preserved",
             "counts_as_preserved": True, "review_status": "agreed",
             "reviewers": [{"reviewer": "independent-a"}, {"reviewer": "independent-b"}]}
    write(pilot / "audits_finalized.json", [audit])
    write(pilot / "summary.json", {"metrics": {reuse.METHOD: {"N": 1, "S": 1, "P": 1, "intent_reviews_pending": 0}}})
    write(pilot / "source_intent_contracts.json", [{"case_id": cid, "no_target_mapping_or_method_output_used": True}])
    write(full / "results/f1/campaign.json", {"generation": generation})
    write(full / "results/f1/records_all.json", [record])
    write(full / "results/f1/audits_finalized.json", [])
    write(full / "results/f1/source_intent_contracts.json", [{"case_id": cid, "target_api": "must-drop"}])
    return source, out


class ReuseTests(unittest.TestCase):
    def test_source_schema_does_not_leak_mapping(self):
        got = reuse.source_only({"case_id": "x", "pytorch_api": "torch.foo", "craft_mapping_status": "high",
            "original_case": {"axis": 0, "target_api": "torch.foo"}, "flat_case": {"dtype": "int32"}})
        self.assertNotIn("pytorch_api", got)
        self.assertNotIn("target_api", got["original_case"])
        self.assertEqual(got["original_case"]["axis"], 0)

    def test_pending_intent_is_null_and_not_zero(self):
        result = reuse.metrics([{"case_id": "a", "terminal": True, "executable": True}], [], ["a"])
        self.assertEqual(result["S"], 1)
        self.assertIsNone(result["P"])
        self.assertEqual(result["intent_reviews_pending"], 1)

    def test_single_reviewer_not_final(self):
        audit = {"case_id": "a", "executable": True, "review_status": "agreed", "label": "preserved",
                 "counts_as_preserved": True, "reviewers": [{"reviewer": "one"}]}
        result = reuse.metrics([{"case_id": "a", "terminal": True, "executable": True}], [audit], ["a"])
        self.assertIsNone(result["P"])

    def test_unfinished_record_rejected(self):
        with self.assertRaisesRegex(ValueError, "Pending"):
            reuse.metrics([{"case_id": "a", "terminal": False, "executable": False}], [], ["a"])

    def test_import_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = fixture(Path(temp))
            original_hash = digest(source / "extensions/matcher_ablation_20261117/results/p1/tasks/synthetic-source/cf/target.py")
            manifest = reuse.prepare_import(out, source_root=source)
            self.assertEqual((manifest["metrics"]["N"], manifest["metrics"]["S"], manifest["metrics"]["P"]), (1, 1, 1))
            self.assertEqual((manifest["original_universe_count"], manifest["eligible_count"], manifest["excluded_count"]), (2, 1, 1))
            self.assertFalse(manifest["full_comparison_ready"])
            self.assertIsNone(manifest["full_metrics_on_imported_records_only"]["P"])
            self.assertFalse(manifest["craft_executed"])
            self.assertTrue(reuse.validate_reuse(out)["valid"])
            neutral = json.loads((out / "data/pilot_cases.json").read_text())
            self.assertNotIn("pytorch_api", neutral[0])
            self.assertEqual(digest(source / "extensions/matcher_ablation_20261117/results/p1/tasks/synthetic-source/cf/target.py"), original_hash)
            Path(neutral[0]["inputs_path"]).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "evidence"):
                reuse.validate_reuse(out)

    def test_changed_frozen_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = fixture(Path(temp))
            cases = json.loads((source / "full3_20261117/data/all_materialized.json").read_text())
            Path(cases[0]["inputs_path"]).write_bytes(b"changed-after-freeze")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                reuse.prepare_import(out, source_root=source)


if __name__ == "__main__":
    unittest.main()
