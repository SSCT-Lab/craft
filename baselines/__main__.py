"""Run from the repository root: python -m baselines --help."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .evaluation import candidate_scope, comparison_report
from .runtime import DEFAULT_CONFIG, command, doctor, fetch, launch, probe, read_json, registry, resolve, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="CRAFT upstream baseline reproduction and evaluation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "recover", "probe", "plan", "run"):
        p = sub.add_parser(action)
        p.add_argument("--tool", choices=[*registry(), "all"], default="all")
        if action in ("probe", "run"):
            p.add_argument("--output", type=Path)
        if action == "probe":
            p.add_argument("--timeout", type=int, default=45)
        if action == "run":
            p.add_argument("--seed", type=int, help="Omit to run all seeds in the configuration")
    p = sub.add_parser("doctor")
    p.add_argument("--output", type=Path, default=resolve("baselines/reports/artifact_audit.json"))
    p = sub.add_parser("scope")
    p.add_argument("--output", type=Path, default=resolve("baselines/reports"))
    p = sub.add_parser("report")
    p.add_argument("--runs", type=Path, default=resolve("baselines/runs"))
    p.add_argument("--output", type=Path, default=resolve("baselines/reports"))
    p = sub.add_parser("env")
    p.add_argument("--output", type=Path, default=resolve("baselines/reports/environment_audit.json"))
    p = sub.add_parser("check-components", help="Check the candidate cache, released samples and published network")
    p.add_argument("--tool", choices=("mirrorfuzz", "dllens", "gandalf", "all"), default="all")
    p.add_argument("--scope", type=Path, default=resolve("baselines/reports/reimplementation/mirror_scope.candidate.json"))
    p.add_argument("--cache", type=Path, default=resolve("baselines/work/mirror-candidate-bge-m3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.action == "check-components":
        from .component_checks import run
        return run(args, config)
    exit_code = 0
    if args.action == "env":
        from .environment import environment_report
        result = environment_report(config)
        write_json(args.output, result)
        print(f"Saved {args.output}")
        for name, row in result["tools"].items():
            print(f"{name}: {row['status']}; missing={row.get('missing_imports', [])}")
        for name, row in result["mirrorfuzz_framework_runtimes"].items():
            print(f"mirrorfuzz {name} runtime: {row['status']}")
        print("LLM config: " + "; ".join(result["llm_configuration_issues"]))
        runtimes = [*result["tools"].values(), *result["mirrorfuzz_framework_runtimes"].values()]
        return 2 if result["llm_configuration_issues"] or any(r["status"] != "metadata_present_imports_not_executed" for r in runtimes) else 0
    if args.action == "doctor":
        result = doctor(config)
        write_json(args.output, result)
        print(f"Saved {args.output}")
        for name, audit in result["tools"].items():
            print(f"{name}: {audit['status']} ({len(audit['issues'])} issues)")
        return 2 if any(a["issues"] for a in result["tools"].values()) else 0
    if args.action == "scope":
        print(json.dumps(candidate_scope(config, args.output), ensure_ascii=False, indent=2))
        return 0
    if args.action == "report":
        result = comparison_report(config, args.runs, args.output)
        print(f"Saved {args.output / 'comparison.md'} ({len(result['historical_craft'])} historical directions)")
        return 0
    names = list(registry()) if args.tool == "all" else [args.tool]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for name in names:
        if args.action == "fetch":
            print(json.dumps(fetch(name, config)))
        elif args.action == "recover":
            from .recovery import recover
            result = recover(name, config)
            write_json(resolve(f"baselines/reports/recovery/{name}_recovery.json"), result)
            print(json.dumps(result, ensure_ascii=False))
        elif args.action == "plan":
            out = resolve(f"baselines/runs/{name}-SEED-TIMESTAMP")
            print(json.dumps({"tool": name, "argv": command(name, config, out / "work", out),
                              "status": "command_plan_only_see_doctor"}, indent=2))
        elif args.action == "probe":
            out = (args.output or resolve(f"baselines/reports/probes/{timestamp}")).resolve()
            result = probe(name, config, out, args.timeout)
            print(f"{name}: {result['execution']['status']}; {out / (name + '.json')}")
            if result["execution"]["status"] != "exited_zero":
                exit_code = 2
        else:
            seeds = [args.seed] if args.seed is not None else config["seeds"]
            if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 or s >= 2**32 for s in seeds):
                raise ValueError("seeds must be unique integers in [0, 2**32)")
            for seed in seeds:
                out = args.output
                if out and args.tool == "all":
                    out = out / name
                if out and len(seeds) > 1:
                    out = out / str(seed)
                out = out or resolve(f"baselines/runs/{name}-{seed}-{timestamp}")
                result = launch(name, config, seed, out.resolve())
                print(f"{name} seed={seed}: {result['status']}; {out / 'run.json'}")
                if result["status"] != "executed_unvalidated":
                    exit_code = 2
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"baseline error: {error}") from error
