"""Official-source recovery guards and offline preprocessing contracts."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baselines.mirror_data import prepare, run_step
from baselines.recovery import apply_recovery, inspect_recovery, recover, relative_path
from baselines.runtime import DEFAULT_CONFIG, ROOT, read_json


class RecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        def git(*args: str) -> str:
            return subprocess.check_output(["git", "-C", str(self.repo), *args], stderr=subprocess.DEVNULL, text=True).strip()
        git("init", "-q")
        (self.repo / "present.py").write_text("value = 1\n")
        blob = b"class Recovered:\n    pass\n"
        (self.repo / "missing.py").write_bytes(blob)
        git("add", ".")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "source")
        source = git("rev-parse", "HEAD")
        git("rm", "missing.py")
        git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
        base = git("rev-parse", "HEAD")
        self.spec = {"base_commit": base, "source_commit": source, "cache": str(self.root / "cache"),
                     "strategy": "add_missing_files_only", "note": "fixture", "files": [{"path": "missing.py", "sha256": hashlib.sha256(blob).hexdigest()}]}
        self.config = read_json(DEFAULT_CONFIG)
        self.config["tools"]["gandalf"]["root"] = str(self.repo)
        self.patcher = patch("baselines.recovery.spec_for", return_value=self.spec)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_recovery_is_exact_idempotent_and_does_not_modify_vendor(self) -> None:
        first = recover("gandalf", self.config)
        second = recover("gandalf", self.config)
        self.assertEqual(first["new_files"], 1)
        self.assertEqual(second["new_files"], 0)
        self.assertFalse((self.repo / "missing.py").exists())
        work = self.root / "work"
        work.mkdir()
        apply_recovery("gandalf", self.config, work, self.root)
        self.assertEqual((work / "missing.py").read_bytes(), (self.root / "cache/missing.py").read_bytes())
        self.assertEqual(inspect_recovery("gandalf", self.config)["issues"], [])

    def test_modified_overlay_and_existing_source_are_rejected(self) -> None:
        recover("gandalf", self.config)
        (self.root / "cache/missing.py").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "changed recovery"):
            recover("gandalf", self.config)
        self.assertEqual(inspect_recovery("gandalf", self.config)["issues"][0]["kind"], "recovery_hash_mismatch")
        (self.repo / "missing.py").write_text("local source\n")
        with self.assertRaisesRegex(ValueError, "shadow"):
            recover("gandalf", self.config)

    def test_wrong_base_and_path_traversal_are_rejected(self) -> None:
        self.spec["base_commit"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "base commit"):
            recover("gandalf", self.config)
        for value in ("../escape.py", "/absolute.py", ""):
            with self.assertRaises(ValueError):
                relative_path(value)


class MirrorPreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = read_json(DEFAULT_CONFIG)
        source = ROOT / "baselines/vendor/mirrorfuzz/MirrorFuzz/src"
        if not source.exists():
            self.skipTest("fetch pinned upstream to check actual preprocessing scripts")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "prepared"

    def test_preparation_keeps_cache_gap_and_separates_relocation_profile(self) -> None:
        result = prepare(self.config, self.output)
        self.assertFalse(result["native_cache_complete"])
        manifest = read_json(self.output / "pipeline.json")
        self.assertEqual(manifest["annotation_profile"], "craft-controlled")
        self.assertEqual(len(manifest["cache_blockers"]), 5)
        self.assertFalse(manifest["collection"]["automated"])
        ini = (self.output / "work/MirrorFuzz/src/config.ini").read_text()
        self.assertIn("similarity_algorithm = leven-tf", ini)
        self.assertNotIn("token =", ini)
        with self.assertRaisesRegex(ValueError, "input files"):
            run_step(self.output, "annotate", self.config)

    def test_changed_preprocessing_source_is_not_executed(self) -> None:
        prepare(self.config, self.output)
        path = self.output / "work/MirrorFuzz/src/IdentifyAPIs/locate_api.py"
        path.write_text("raise SystemExit(0)\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            run_step(self.output, "relocate", self.config)

    def test_issue_cutoff_is_checked_before_any_preprocessing(self) -> None:
        self.config["evaluation"]["historical_bug_cutoff"] = "2024-10-30"
        prepare(self.config, self.output)
        for fw in ("pytorch", "tensorflow"):
            p = self.output / f"work/MirrorFuzz/src/IdentifyAPIs/result/{fw}/craft-controlled/fixture.json"
            p.write_text(json.dumps([{"created_at": "2025-01-01T00:00:00Z", "annotation": []}]))
        with patch("baselines.mirror_data.execute") as execute:
            with self.assertRaisesRegex(ValueError, "cutoff"):
                run_step(self.output, "relocate", self.config)
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
