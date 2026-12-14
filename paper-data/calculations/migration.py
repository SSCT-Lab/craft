"""Rebuild fixed-source migration results and generation costs from archived records."""

import csv
import json
import re
from collections import Counter, defaultdict


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _execution_reviews(root):
    groups = defaultdict(dict)
    for row in _csv(root / "migration/execution_reviews.csv"):
        key = row["direction"], row["method"]
        case = row["case_id"]
        if case in groups[key] or not re.fullmatch(r"[a-f0-9]{64}", row["target_sha256"]):
            raise ValueError(f"Invalid or duplicate target: {key}, {case}")
        groups[key][case] = row["intent_label"]

    # Resolve the two historical labels using the final human decisions.
    decisions = root.parent / "experiments/craft_vs_crossprobe/tensorflow2pytorch/results/human_adjudication.json"
    names = {"craft": "CRAFT", "crossprobe_flash": "CrossProbe-Flash"}
    for decision in json.loads(decisions.read_bytes())["programs"]:
        key = decision["direction"], names[decision["method"]]
        case = decision["case_id"]
        if groups[key].get(case) != "uncertain":
            raise ValueError(f"Unexpected prior judgment: {key}, {case}")
        groups[key][case] = decision["label"]
    return groups


def migration_rows(root):
    """Table IV. Count each frozen source once, including non-executable targets."""
    reviews = _execution_reviews(root)
    output = []
    for group in json.loads((root / "migration/index.json").read_bytes()):
        direction, method = group["direction"], group["method"]
        rows = list(_csv(root / group["cases"]))
        if method in ("DLLens", "MirrorFuzz", "Gandalf"):
            path = root / "migration" / direction / "reviews" / (method.lower() + ".json")
            records = json.loads(path.read_bytes())
            labels = {r["case_id"]: r["label"] for r in records}
            if len(labels) != len(records):
                raise ValueError(f"Duplicate review in {path.name}")
        else:
            labels = reviews.pop((direction, method))
        if len(rows) != len({r["case_id"] for r in rows}):
            raise ValueError(f"Duplicate source in {group['cases']}")
        if labels.keys() - {r["case_id"] for r in rows}:
            raise ValueError(f"Unmatched target in {group['cases']}")
        for row in rows:
            label = labels.get(row["case_id"])
            if label is not None and (label not in ("preserved", "changed") or label != row["intent_label"]):
                raise ValueError(f"Unexpected label for {method}, {row['case_id']}")
            if (int(row["E"]), int(row["P"])) != (int(label is not None), int(label == "preserved")):
                raise ValueError(f"Outcome mismatch for {method}, {row['case_id']}")
        preserved = sum(label == "preserved" for label in labels.values())
        output.append(dict(direction=direction, method=method, N=len(rows), E=len(labels),
                           P=preserved, preservation_percent=round(100 * preserved / len(rows), 2)))
    if reviews:
        raise ValueError(f"Unexpected review groups: {list(reviews)}")
    return output


def cost_rows(root):
    """Table V. Count all dispatches and sum only reported token usage."""
    requests, tokens = Counter(), Counter()
    stages = {"CRAFT": {"repair", "mutation"}, "CrossProbe-Flash": {"matching", "translation"},
              "CrossProbe-BERT": {"translation"}}
    for row in _csv(root / "cost/request_usage.csv"):
        key = row["direction"], row["method"]
        if row["stage"] not in stages[row["method"]]:
            raise ValueError(f"Unexpected request stage: {key}")
        requests[key] += 1
        usage = row["prompt_tokens"], row["completion_tokens"]
        if row["status"] == "completed" and all(x.isdecimal() for x in usage):
            tokens[key] += sum(map(int, usage))
        elif row["status"] not in ("timeout", "http_400") or any(usage):
            raise ValueError(f"Inconsistent usage record: {key}")

    ledger = root.parent / "baselines/reports/task_usage/2026-12-09-audit/request_ledger.json"
    methods = {"dllens": "DLLens", "mirrorfuzz": "MirrorFuzz"}
    for call in json.loads(ledger.read_bytes())["generation"]:
        if call["bucket"] != "formal_campaign" or call["attempt"] != "attempt_1":
            continue
        key = call["direction"], methods[call["method"]]
        requests[key] += call["dispatch_attempts"]
        if call["usage"] is not None:
            tokens[key] += call["usage"]["total_tokens"]

    # Use the archived task names and display order only.
    output = []
    for task in json.loads((root / "cost/selected_usage.json").read_bytes()):
        key = task["direction"], task["method"]
        if task["method"] in ("TensorScope", "XAMT", "Gandalf"):
            # Local conversion, matching and native interpretation use no generative calls.
            n = total = 0
        else:
            n, total = requests.pop(key), tokens.pop(key)
        output.append(dict(direction=key[0], method=key[1], task=task["task"],
                           requests=n, tokens=total))
    if requests:
        raise ValueError(f"Unexpected usage groups: {list(requests)}")
    return output
