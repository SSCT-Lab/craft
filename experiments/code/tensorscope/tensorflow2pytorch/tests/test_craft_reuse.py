"""Import provenance/denominator tests with synthetic, deliberately un-runnable fixtures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1] / "code/craft_reuse.py"
spec = importlib.util.spec_from_file_location("craft_reuse_under_test", MODULE)
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / "existing"
        self.output = Path(self.tmp.name) / "new"
        run = self.source / "results" / reuse.CANONICAL_RUN
        self.run = run
        corpus, audits = [], []
        for number in range(3):
            cid = f"case-{number}"
            original = {"case_id": cid, "tf_api": "tf.math.abs", "seed_index": number,
                        "seed": 100 + number, "original_case": {"inputs": {"x": number}},
                        "flat_case": {"x": number}, "pytorch_api": "secret_CRAFT_mapping",
                        "craft_mapping_status": "mapped", "source_preflight": {"status": "pending"}}
            corpus.append(original)
            if number == 2:
                continue
            case = dict(original)
            case["source_preflight"] = {"status": "eligible"}
            for name, path_key, hash_key in [
                ("source.py", "source_code_path", "source_sha256"),
                ("source.npz", "source_inputs_path", "source_inputs_sha256"),
                ("frozen_case.json", "frozen_case_path", "frozen_case_sha256"),
                ("frozen_inputs.npz", "inputs_path", "inputs_sha256"),
            ]:
                p = self.source / "data/cases" / cid / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"raise RuntimeError('must never run fixture')\r\n" if name.endswith(".py") else b"fixture-data")
                case[path_key], case[hash_key] = str(p), reuse._sha(p)
            method = run / "tasks" / cid / "craft"
            write_json(method / "case.json", case)
            record = {"case_id": cid, "method": "craft", "executable": number == 0,
                      "status": "completed" if number == 0 else "unmapped"}
            if number == 0:
                target = method / "execution/target.py"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"raise RuntimeError('must never run target')\r\n")
                record["execution"] = {"target_code_path": str(target), "code_sha256": reuse._text_sha(target)}
            write_json(method / "record.json", record)
            # Prove prompts and responses are excluded rather than copied.
            write_json(method / "request_01_fuzz.json", {"messages": ["excluded prompt"]})
            audits.append({"case_id": cid, "method": "craft", "executable": number == 0,
                           "review_status": "agreed" if number == 0 else "not_required",
                           "label": "preserved" if number == 0 else "uncertain",
                           "counts_as_preserved": number == 0})
        protocol = {"repair_bound": 3, "fuzzing_bound": 3, "method_python": "unused",
                    "model": "qwen-plus-2025-12-01", "temperature": 0, "enable_thinking": False,
                    "max_output_tokens": 4096, "execution_timeout_seconds": 60, "cpu_threads": 1, "seed": 1}
        write_json(run / "campaign.json", {"case_ids": ["case-0", "case-1"], "protocol": protocol,
                                          "verification": {"implementation_complete": True}})
        write_json(run / "summary.json", {"metrics": {"craft": {"N": 2, "S": 1, "P": 1, "intent_reviews_pending": 0}}})
        write_json(run / "audits_finalized.json", audits)
        write_json(run / "source_intent_contracts.json", {})
        write_json(self.source / "data/pilot_ids.json", {"case_ids": ["case-0", "case-1"]})
        all_file = self.source / "data/all_cases.jsonl"
        all_file.write_text("\n".join(json.dumps(c) for c in corpus), encoding="utf-8")
        seeds = self.source / "data/snapshots/tf_test_cases.json"
        write_json(seeds, {"synthetic": True})
        provenance = {"seeds": {"snapshot": str(seeds), "sha256": reuse._sha(seeds)}}
        write_json(self.source / "data/input_lock.json", {"universe_count": 3, "api_count": 1, "provenance": provenance})

    def prepare(self):
        return reuse.prepare_import(self.output, source_root=self.source)

    def test_import_preserves_failures_and_neutralizes_target_knowledge(self):
        manifest = self.prepare()
        self.assertEqual((manifest["metrics"]["N"], manifest["metrics"]["S"], manifest["metrics"]["P"]), (2, 1, 1))
        self.assertFalse(manifest["craft_executed"])
        self.assertFalse(manifest["full_comparison_ready"])
        self.assertEqual(manifest["missing_full_CRAFT_record_count"], 1)
        cases = reuse.load_imported_cases(self.output)
        self.assertEqual(len(cases), 2)
        self.assertFalse(any("pytorch_api" in c or "craft_mapping_status" in c for c in cases))
        self.assertEqual(len(reuse.load_imported_cases(self.output, "all")), 3)
        self.assertFalse(list((self.output / "inputs").rglob("request_*.json")))
        original = Path(cases[0]["source_code_path"])
        self.assertEqual(original.read_bytes(), (self.source / "data/cases/case-0/source.py").read_bytes())

    def test_import_is_idempotent_but_rejects_mutated_snapshot(self):
        first = self.prepare()
        self.assertEqual(first, self.prepare())
        path = Path(first["paths"]["records"])
        path.write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Derived import changed"):
            reuse.validate_reuse(self.output)

    def test_original_fixture_tampering_blocks_import(self):
        p = self.source / "data/cases/case-0/source.npz"
        p.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "fixture hash mismatch"):
            self.prepare()

    def test_summary_cherry_picking_is_rejected(self):
        write_json(self.run / "summary.json", {"metrics": {"craft": {"N": 1, "S": 1, "P": 1, "intent_reviews_pending": 0}}})
        with self.assertRaisesRegex(ValueError, "differs.*N"):
            self.prepare()

    def test_executed_target_normalized_text_hash_is_verified(self):
        target = self.run / "tasks/case-0/craft/execution/target.py"
        self.assertNotEqual(reuse._sha(target), reuse._text_sha(target))
        target.write_bytes(b"different_target\n")
        with self.assertRaisesRegex(ValueError, "executed target text hash mismatch"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
