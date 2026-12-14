"""Recount Table III and the PT-to-PD execution evidence for Tables VI and VII."""

import json
from pathlib import Path


# The ten input batches selected by the original two converter analysis scripts.
_BATCHES = {
    "tf": ("onnx", ("180018", "181045", "182151", "215822")),
    "pd": ("x2paddle", ("200933", "202914", "204447", "205130", "223503", "224210")),
}


def _flag(record, key):
    value = record[key]
    if type(value) is not bool:
        raise ValueError(f"Expected a boolean for {key}")
    return value


def _pt_conversion(root, target):
    tool, batches = _BATCHES[target]
    folder = root.parent / f"pt_{target}_test"
    seen = set()
    n = craft = baseline = 0
    for batch in batches:
        path = folder / f"llm_vs_{tool}_realtime_20260206_{batch}.jsonl"
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                case = row["operator"], row["case_number"]
                if case in seen:
                    raise ValueError(f"Duplicate conversion case in {path.name}: {case}")
                seen.add(case)
                if row["status"] in ("llm_skip", "skipped_deprecated"):
                    continue
                if row["status"] != "completed":
                    raise ValueError(f"Unknown conversion status for {case} in {path.name}")
                n += 1
                craft += _flag(row, f"llm_{target}_success")
                baseline += _flag(row, f"{tool}_run_success")
    return n, craft, baseline


def _tf_conversion(root, target):
    path = root / "conversion" / f"tf2{target}.json"
    stats = json.loads(path.read_bytes())["global_stats"]
    if stats["llm_total_cases"] != stats["onnx_total_cases"]:
        raise ValueError(f"Unequal case counts in {path.name}")
    return stats["llm_total_cases"], stats[f"llm_{target}_success"], stats["onnx_run_success"]


def _row(direction, n, craft, baseline):
    if n <= 0 or not (0 <= craft <= n and 0 <= baseline <= n):
        raise ValueError(f"Invalid conversion counts for {direction}")
    return dict(direction=direction, N=n, S_C=craft, S_B=baseline,
                gain_pp=round(100 * (craft - baseline) / n, 2))


def conversion_rows(root: Path) -> list[dict]:
    """Compute success counts and pooled gains from the selected run records."""
    rows = []
    for source, targets, read in (("pt", ("tf", "pd"), _pt_conversion),
                                  ("tf", ("pt", "pd"), _tf_conversion)):
        counts = [read(root, target) for target in targets]
        for target, values in zip(targets, counts):
            rows.append(_row(f"{source}2{target}", *values))
        rows.append(_row(f"Total ({source})", *map(sum, zip(*counts))))
    return rows


def _cases(path, results):
    """Iteration 1 starts a case. The archive retains at most three follow-ups."""
    case = []
    for record in results:
        if record["iteration"] == 1 and case:
            yield case
            case = []
        if record["iteration"] != len(case) + 1 or len(case) >= 4:
            raise ValueError(f"Invalid iteration sequence in {path.name}")
        case.append(record)
    if not case:
        raise ValueError(f"No execution records in {path.name}")
    yield case


def _succeeded(record):
    result = record["execution_result"]
    return all(_flag(result, key) for key in ("torch_success", "paddle_success"))


def pt2pd_counts(root: Path) -> dict[str, int]:
    """Count paired execution successes. Manual semantic review is a separate step."""
    paths = sorted((root.parent / "pt_pd_test" / "pt_pd_log_1").glob("llm_enhanced_*.json"))
    if len(paths) != 420:
        raise ValueError(f"Expected 420 PT-to-PD operator logs, found {len(paths)}")
    counts = dict.fromkeys(("F0", "R1", "R2", "R3", "VR1_count", "VR2_count",
                            "S0", "VS1_count", "VS2_count", "VS3_count"), 0)
    seen = set()
    for path in paths:
        data = json.loads(path.read_bytes())
        operator = data["operator"]
        if operator in seen:
            raise ValueError(f"Duplicate PT-to-PD operator: {operator}")
        seen.add(operator)
        for case in _cases(path, data["results"]):
            success = [_succeeded(record) for record in case]
            if success[0]:
                counts["S0"] += 1
                for i, ok in enumerate(success[1:], 1):
                    counts[f"VS{i}_count"] += ok
            elif len(case) > 1 and case[1]["llm_operation"]["operation"] != "skip":
                # Failures without an attempted repair are excluded from F0.
                counts["F0"] += 1
                if any(success):
                    repaired = success.index(True)
                    counts[f"R{repaired}"] += 1
                    for i, ok in enumerate(success[repaired + 1:], 1):
                        counts[f"VR{i}_count"] += ok
    return counts
