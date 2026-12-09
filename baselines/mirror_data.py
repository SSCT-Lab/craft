"""Stage the published MirrorFuzz preprocessing scripts without inventing missing caches.

Preparation is offline. Explicit steps can be run later with supplied inputs and
server dependencies; a legacy pairwise cache is never labelled a native cache.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import os
import re
import shutil
import sys
from configparser import ConfigParser
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .llm import validate
from .llm_adapters import patch_llm
from .runtime import DEFAULT_CONFIG, execute, git, read_json, registry, resolve, sha256, write_json

STEPS = {
    "filter": ("ExtractIssues", "get_crash_code_filter.py"),
    "annotate": ("IdentifyAPIs", "identify_api_llm.py"),
    "relocate": ("IdentifyAPIs", "locate_api.py"),
    "legacy-pairwise-cache": ("APIsMatcher", "ApisMatcher.py"),
}
FRAMEWORKS = ("pytorch", "tensorflow")


def check_issue_revision(row: dict, cutoff: date) -> None:
    """Use UTC instants, so a later edit cannot enter via an old creation date."""
    times = []
    for key in ("created_at", "updated_at"):
        raw = row.get(key)
        if not isinstance(raw, str):
            raise ValueError(f"Missing {key} for historical cutoff check")
        instant = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if instant.tzinfo is None:
            raise ValueError(f"{key} needs a timezone for cutoff check")
        utc = instant.astimezone(timezone.utc)
        if utc.date() > cutoff:
            raise ValueError(f"Issue {key} exceeds the historical cutoff")
        times.append(utc)
    if times[1] < times[0]:
        raise ValueError("Issue update precedes creation")


def prepare(config: dict[str, Any], output: Path) -> dict[str, Any]:
    root = resolve(config["tools"]["mirrorfuzz"]["root"])
    spec = registry()["mirrorfuzz"]
    if git(root, "rev-parse", "HEAD") != spec["commit"] or git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("MirrorFuzz preprocessing requires the clean, pinned official checkout")
    cfg = config["tools"]["mirrorfuzz"].get("preprocessing", {})
    profile = cfg.get("annotation_profile", "craft-controlled")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", profile) or profile in (".", ".."):
        raise ValueError("annotation_profile must be a safe directory label")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    work = output / "work"
    source = root / "MirrorFuzz/src"
    staged = work / "MirrorFuzz/src"
    staged.mkdir(parents=True)
    for relative in ("ExtractIssues", "IdentifyAPIs", "APIsMatcher", "utils"):
        shutil.copytree(source / relative, staged / relative,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log", "test", "results", "result", "issues"))
    for fw in FRAMEWORKS:
        shutil.copytree(source / "CrawlerAPIs" / fw, staged / "CrawlerAPIs" / fw,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.log"))
    originals = {str(p.relative_to(staged)): sha256(p) for p in staged.rglob("*") if p.is_file()}
    diffs = [patch_llm("mirrorfuzz", work)]

    def replace(relative: str, before: str, after: str) -> None:
        p = staged / relative
        original = p.read_text()
        if before not in original:
            raise ValueError(f"Preprocessing patch anchor missing: {relative}")
        updated = original.replace(before, after)
        ast.parse(updated)
        p.write_text(updated)
        diffs.extend(difflib.unified_diff(original.splitlines(True), updated.splitlines(True), fromfile=relative, tofile=relative))

    replace("IdentifyAPIs/identify_api_llm.py", 'identify_model = "Qwen2.5-Coder-7B-Instruct-AWQ"',
            'identify_model = os.environ["CRAFT_MIRROR_ANNOTATION_PROFILE"]')
    replace("APIsMatcher/ApisMatcher.py", "'../LLMs/BAAI/bge-m3'", 'os.environ["CRAFT_MIRROR_EMBEDDING_PATH"]')
    # The original code-check helper executes snippets. Keep that native behaviour,
    # but bind it to the selected interpreter; do not silently use system Python.
    replace("utils/utils.py", 'cmd_args = ["python", script_name]', "import sys\n    cmd_args = [sys.executable, script_name]")
    for relative in ("ExtractIssues/log/filter/temp", "ExtractIssues/log/colab", "ExtractIssues/log/issues", "IdentifyAPIs/log"):
        (staged / relative).mkdir(parents=True, exist_ok=True)
    for fw in FRAMEWORKS:
        for relative in (f"ExtractIssues/issues/origin/{fw}", f"ExtractIssues/issues/filter/{fw}", f"IdentifyAPIs/result/{fw}/{profile}"):
            (staged / relative).mkdir(parents=True, exist_ok=True)
    # Keep data preprocessing's relocation algorithm separate from fuzzing's `both`.
    ini = ConfigParser()
    ini["run"] = {"identify_model": profile, "similarity_algorithm": "leven-tf"}
    with (staged / "config.ini").open("w") as stream:
        ini.write(stream)
    write_json(output / "experiment_config.json", config)
    manifest = {
        "kind": "official_preprocessing_recipe_partial_not_a_reproduced_corpus",
        "upstream_commit": spec["commit"], "annotation_profile": profile,
        "frameworks": list(FRAMEWORKS), "historical_bug_cutoff": config["evaluation"].get("historical_bug_cutoff"),
        "original_sha256": originals,
        "staged_sha256": {str(p.relative_to(staged)): sha256(p) for p in staged.rglob("*") if p.is_file()},
        "steps": {name: {"cwd": directory, "script": script} for name, (directory, script) in STEPS.items()},
        "collection": {"official_script": "ExtractIssues/crawler_all_issues.py", "automated": False,
            "reason": "Published crawler hard-codes 2024-10-30, has unbounded retries and unsorted 1000-result windows. A frozen, deduplicated issue snapshot is required."},
        "colab": {"official_script": "ExtractIssues/get_code_colab.py", "automated": False,
            "reason": "Historical notebooks are not published; availability and mutable contents require a separate snapshot."},
        "native_cache_complete": False,
        "cache_blockers": ["No published builder or snapshot for APIsMatcher/results/target_filtered.json",
            "ApisMatcher.py writes results/{source}_{target}/{api}.json with five nested score modes and concatenated metadata",
            "Mather.py reads results/{source}_{name,para,desc}/{target}/{api}.json containing API and one scalar similarity",
            "Published generator covers unordered cross-framework pairs, while consumer also needs reverse and within-framework scores",
            "No official field-wise builder; local paper-derived dense cosine pipeline is separately labelled in baselines.mirror_cache"],
        "generated_data_is_original_paper_snapshot": False,
    }
    write_json(output / "pipeline.json", manifest)
    (output / "preprocessing.patch").write_text("".join(diffs))
    return {"output": str(output), "profile": profile, "staged_files": len(manifest["staged_sha256"]),
            "steps": list(STEPS), "native_cache_complete": False, "network_contacted": False}


def run_step(output: Path, step: str, config: dict[str, Any]) -> dict[str, Any]:
    output = output.resolve()
    manifest = read_json(output / "pipeline.json")
    if config != read_json(output / "experiment_config.json"):
        raise ValueError("Prepared data configuration differs; prepare a new workspace")
    staged = output / "work/MirrorFuzz/src"
    for relative, expected in manifest["staged_sha256"].items():
        p = staged / relative
        if not p.is_file() or sha256(p) != expected:
            raise ValueError(f"Prepared source changed: {relative}")
    profile = manifest["annotation_profile"]
    inputs = {
        "filter": [staged / f"ExtractIssues/issues/origin/{fw}" for fw in FRAMEWORKS],
        "annotate": [staged / f"ExtractIssues/issues/filter/{fw}" for fw in FRAMEWORKS],
        "relocate": [staged / f"IdentifyAPIs/result/{fw}/{profile}" for fw in FRAMEWORKS],
        "legacy-pairwise-cache": [staged / f"CrawlerAPIs/{fw}" for fw in FRAMEWORKS],
    }[step]
    input_files = [p for folder in inputs for p in sorted(folder.glob("*.json"))]
    if any(not list(folder.glob("*.json")) for folder in inputs):
        raise ValueError("Each configured framework needs nonempty input files for " + step)
    if any(not read_json(p) for p in input_files):
        raise ValueError("Empty JSON is not a completed input dataset")
    if step != "legacy-pairwise-cache":
        cutoff = config["evaluation"].get("historical_bug_cutoff")
        if not cutoff:
            raise ValueError("Set evaluation.historical_bug_cutoff before processing issue snapshots")
        cutoff_date = date.fromisoformat(cutoff)
        seen = set()
        for p in input_files:
            rows = read_json(p)
            if step == "filter":
                rows = rows.get("items") if isinstance(rows, dict) else None
            if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
                raise ValueError(f"Missing nonempty issue records: {p.name}")
            for row in rows:
                check_issue_revision(row, cutoff_date)
                issue_id = row.get("id")
                if type(issue_id) is not int or issue_id <= 0 or issue_id in seen:
                    raise ValueError(f"Missing or duplicated GitHub issue ID in {p.name}")
                seen.add(issue_id)
                if step == "relocate" and (not isinstance(row.get("annotation"), list)
                    or any(not isinstance(a, dict) or not isinstance(a.get("api"), str) or not a["api"] for a in row["annotation"])):
                    raise ValueError(f"Invalid API annotations: {p.name}")
    if step == "annotate":
        issues = validate(config)
        if issues:
            raise ValueError("; ".join(issues))
    if step == "filter" and not all(config["frameworks"].values()):
        raise ValueError("Native filter executes issue snippets; configure the server frameworks first")
    embedding = config["tools"]["mirrorfuzz"].get("preprocessing", {}).get("embedding_model_path")
    if step == "legacy-pairwise-cache" and (not embedding or not resolve(embedding).is_dir()):
        raise ValueError("Set preprocessing.embedding_model_path to a local, revision-pinned BGE-M3 model")
    directory, script = STEPS[step]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join([str(staged.parent), str(staged)]),
               CRAFT_BASELINE_CONFIG=str(output / "experiment_config.json"),
               CRAFT_BASELINE_LLM_LOG=str(output / "llm_events.jsonl"),
               CRAFT_MIRROR_ANNOTATION_PROFILE=profile)
    if embedding:
        env["CRAFT_MIRROR_EMBEDDING_PATH"] = str(resolve(embedding))
    input_hashes = {str(p.relative_to(output)): sha256(p) for p in input_files}
    run_dir = output / "executions" / (step + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run_dir.mkdir(parents=True, exist_ok=False)
    result = execute([config["tools"]["mirrorfuzz"]["python"], script], staged / directory,
                     config["budget"]["wall_seconds_per_tool_per_seed"], run_dir / "execution.log", env)
    output_folder = {"filter": "ExtractIssues/issues/filter", "annotate": "IdentifyAPIs/result", "relocate": "IdentifyAPIs/result", "legacy-pairwise-cache": "APIsMatcher/results"}[step]
    artifacts = sorted((staged / output_folder).rglob("*.json"))
    record = {"step": step, "execution": result, "input_sha256": input_hashes,
              "output_sha256": {str(p.relative_to(output)): sha256(p) for p in artifacts},
              "native_cache_complete": False, "note": "A script exit is not validation of the paper corpus or native semantic cache."}
    if (output / "llm_events.jsonl").exists():
        from .llm import summary
        record["llm_usage_cumulative"] = summary(output / "llm_events.jsonl")
    write_json(run_dir / "execution.json", record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run-step"):
        p = commands.add_parser(action)
        p.add_argument("--output", type=Path, required=True)
        if action == "run-step":
            p.add_argument("--step", choices=STEPS, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    result = prepare(config, args.output) if args.action == "prepare" else run_step(args.output, args.step, config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.action == "prepare" or result["execution"]["status"] == "exited_zero" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"MirrorFuzz data preparation: {exc}") from exc
