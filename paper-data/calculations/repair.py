"""Calculate repair and fuzzing rates (Table VI) and no-repair gains (Table VII)."""

import json
from itertools import groupby

from .execution import pt2pd_counts


def pool(rows):
    """Sum raw counts before computing any rates."""
    return {k: sum(row[k] for row in rows) for k in rows[0]}


def repair_counts(root, folders):
    batches = []
    for folder in folders:
        repair = json.loads((root / folder / "repair_stats_summary.json").read_bytes())["repair_stats"]
        mutate = json.loads((root / folder / "mutate_stats_summary.json").read_bytes())["mutate_stats"]
        counts = {"F0": repair["effective_failed_total"]}
        counts.update({f"R{i}": repair["repaired_at"][str(i)] for i in (1, 2, 3)})
        counts.update({f"VR{i}_count": repair["post_repair_mutation_success"][str(i)] for i in (1, 2)})
        counts["S0"] = mutate["initial_success_total"]
        counts.update({f"VS{i}_count": mutate["mutate_success_at"][str(i)] for i in (1, 2, 3)})
        batches.append(counts)
    return pool(batches)


def recovered(counts):
    return sum(counts[f"R{i}"] for i in (1, 2, 3))


def repair_row(direction, counts):
    row = dict(direction=direction, **counts)
    for i in (1, 2, 3):
        row[f"RR{i}_percent"] = round(100 * counts[f"R{i}"] / counts["F0"], 2)
    for i in (1, 2):
        row[f"VR{i}_percent"] = round(100 * counts[f"VR{i}_count"] / recovered(counts), 2)
    for i in (1, 2, 3):
        row[f"VS{i}_percent"] = round(100 * counts[f"VS{i}_count"] / counts["S0"], 2)
    return row


def ablation_row(direction, counts):
    n = counts["F0"] + counts["S0"]
    return dict(direction=direction, N=n, S_R=counts["S0"] + recovered(counts),
                S_NR=counts["S0"], gain_pp=round(100 * recovered(counts) / n, 2))


def repair_tables(root):
    """Tables VI and VII share the same attempts and effective failure counts."""
    counts = {}
    for group in json.loads((root / "repair/index.json").read_bytes()):
        direction = group["direction"]
        values = repair_counts(root, group["summary_directories"])
        components = group["component_summary_directories"]
        if components and repair_counts(root, components) != values:
            raise ValueError(f"Component batch mismatch: {direction}")
        if direction == "pt2pd" and pt2pd_counts(root) != values:
            raise ValueError("PT-to-PD operator logs disagree with the repair summary")
        counts[direction] = values
    repair = [repair_row(d, v) for d, v in counts.items()]
    repair.append(repair_row("Total", pool(list(counts.values()))))
    ablation = []
    for source, directions in groupby(counts, key=lambda d: d.split("2")[0]):
        pairs = list(directions)
        ablation.extend(ablation_row(d, counts[d]) for d in pairs)
        ablation.append(ablation_row(f"Total ({source})", pool([counts[d] for d in pairs])))
    return repair, ablation
