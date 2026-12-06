"""Restore exact official Git blobs into an additive, separately pinned overlay."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any

from .runtime import git, read_json, resolve, sha256, write_json

LOCK = Path(__file__).with_name("recovery.lock.json")


def spec_for(name: str) -> dict[str, Any] | None:
    return read_json(LOCK)["tools"].get(name)


def relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Invalid recovery path: {value}")
    return Path(*path.parts)


def inspect_recovery(name: str, config: dict[str, Any]) -> dict[str, Any]:
    spec = spec_for(name)
    if spec is None:
        return {"files": [], "issues": []}
    root, cache = resolve(config["tools"][name]["root"]), resolve(spec["cache"])
    files, issues = [], []
    for row in spec["files"]:
        rel = relative_path(row["path"])
        source = cache / rel
        if (root / rel).exists():
            issues.append({"kind": "recovery_would_shadow_source", "path": row["path"]})
        elif not source.is_file():
            issues.append({"kind": "recovery_file_missing", "path": row["path"]})
        elif source.is_symlink() or not source.resolve().is_relative_to(cache.resolve()) or sha256(source) != row["sha256"]:
            issues.append({"kind": "recovery_hash_mismatch", "path": row["path"]})
        else:
            files.append(row)
    return {"source_commit": spec["source_commit"], "base_commit": spec["base_commit"],
            "strategy": spec["strategy"], "files": files, "issues": issues}


def recover(name: str, config: dict[str, Any]) -> dict[str, Any]:
    spec = spec_for(name)
    if spec is None:
        return {"tool": name, "status": "no_verified_official_recovery", "restored_files": 0}
    root, cache = resolve(config["tools"][name]["root"]), resolve(spec["cache"])
    if git(root, "rev-parse", "HEAD") != spec["base_commit"]:
        raise ValueError("Recovery base commit differs; review the manifest before applying")
    commit = spec["source_commit"]
    present = subprocess.run(["git", "-C", str(root), "cat-file", "-e", commit + "^{commit}"], capture_output=True)
    if present.returncode:
        subprocess.run(["git", "-C", str(root), "fetch", "--filter=blob:none", spec["url"], commit], check=True)
    restored = 0
    for row in spec["files"]:
        rel = relative_path(row["path"])
        target = cache / rel
        if (root / rel).exists():
            raise ValueError(f"Refusing to shadow upstream source: {rel}")
        if target.exists():
            if target.is_symlink() or not target.resolve().is_relative_to(cache.resolve()) or sha256(target) != row["sha256"]:
                raise ValueError(f"Refusing to replace changed recovery file: {rel}")
            continue
        blob = subprocess.check_output(["git", "-C", str(root), "show", f"{commit}:{row['path']}"])
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"Official blob hash differs: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.parent.resolve().is_relative_to(cache.resolve()):
            raise ValueError(f"Recovery parent escapes cache: {rel}")
        with target.open("xb") as stream:
            stream.write(blob)
        restored += 1
    result = inspect_recovery(name, config)
    if result["issues"]:
        raise ValueError("Recovered overlay failed verification")
    return {"tool": name, "status": "sources_restored_runtime_unverified", "new_files": restored,
            "restored_files": len(result["files"]), "source_commit": commit,
            "recovery_lock_sha256": sha256(LOCK), "cache": str(cache), "note": spec["note"]}


def apply_recovery(name: str, config: dict[str, Any], destination: Path, output: Path) -> None:
    spec = spec_for(name)
    if spec is None:
        return
    # Synthetic test checkouts and explicitly changed revisions never inherit this overlay.
    root = resolve(config["tools"][name]["root"])
    if not (root / ".git").exists():
        return
    if git(root, "rev-parse", "HEAD") != spec["base_commit"]:
        raise ValueError("Recovery overlay requires its exact base commit")
    audit = inspect_recovery(name, config)
    if audit["issues"]:
        raise ValueError("Run `python -m baselines recover --tool " + name + "` before staging")
    cache = resolve(spec["cache"])
    for row in audit["files"]:
        rel = relative_path(row["path"])
        target = destination / rel
        if target.exists():
            raise ValueError(f"Recovery refuses to overwrite staged source: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / rel, target)
    write_json(output / "source_recovery.json", {**audit, "recovery_lock_sha256": sha256(LOCK)})
