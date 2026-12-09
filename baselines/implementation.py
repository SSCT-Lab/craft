"""Keep upstream, official historical recovery and local methods distinguishable."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .runtime import registry, resolve, sha256

LOCAL_FILES = {"dllens": ("reimplementations/dllens_core.py", "reimplementations/dllens_samples.py"),
               "gandalf": ("reimplementations/gandalf_core.py", "reimplementations/gandalf_replay.py"),
               "mirrorfuzz": ("mirror_cache.py", "mirror_data.py")}


def identity(name: str, config: dict) -> dict:
    profile = config["tools"][name].get("implementation_profile", "upstream")
    if profile not in ("upstream", "paper_reimplementation_v1"):
        raise ValueError("Unknown implementation_profile: " + profile)
    base = Path(__file__).parent
    record = {"profile": profile, "tool": name, "source_commit": registry()[name]["commit"],
              "origin": "official_source_with_portability_adapters", "local_sha256": {},
              "adapter_sha256": {filename: sha256(base / filename) for filename in ("runtime.py", "llm.py", "llm_adapters.py", "bootstrap.py")},
              "component_only": profile != "upstream" and name in ("dllens", "gandalf")}
    if name == "gandalf":
        record["origin"] = "official_main_plus_pinned_official_master_overlay"
        record["recovery_lock_sha256"] = sha256(base / "recovery.lock.json")
    if profile == "paper_reimplementation_v1":
        record["origin"] = "local_paper_reimplementation_not_author_artifact"
        record["local_sha256"] = {file: sha256(base / file) for file in LOCAL_FILES[name]}
        if name == "mirrorfuzz":
            cache = config["tools"][name].get("native_cache_dir")
            manifest = resolve(cache) / "cache_manifest.json" if cache else None
            record["cache_manifest_sha256"] = sha256(manifest) if manifest and manifest.is_file() else None
    record["digest"] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record


def report_identity(record: dict) -> dict:
    # Never reconstruct a historical run's identity using today's source/config.
    impl = record.get("implementation") or {}
    return {"implementation_profile": impl.get("profile", "legacy_unrecorded"),
            "implementation_origin": impl.get("origin", "legacy_unrecorded"),
            "implementation_digest": impl.get("digest")}
