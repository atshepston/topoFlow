#!/usr/bin/env python3
"""Secondary ranking diagnostics on frozen predictions; never fit or reselect models."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def rank_metrics(records, tolerance=1e-6):
    """Treat machine-precision score differences as ties, including task-only pools."""
    import numpy as np

    tasks = defaultdict(lambda: defaultdict(list))
    for row in records:
        tasks[row["task"]][row["input_sha256"]].append(row)
    per_task, correct, pairs = {}, 0.0, 0
    for task, inputs in tasks.items():
        y = np.array([np.mean([r["target"] for r in v]) for v in inputs.values()])
        p = np.array([np.mean([r["probability"] for r in v]) for v in inputs.values()])
        quality = y[p.max() - p <= tolerance].mean()
        per_task[task] = {"top1": float(quality), "random": float(y.mean())}
        for i in range(len(y)):
            for j in range(i):
                if y[i] == y[j]:
                    continue
                pairs += 1
                correct += (
                    0.5
                    if abs(p[i] - p[j]) <= tolerance
                    else float((y[i] - y[j]) * (p[i] - p[j]) > 0)
                )
    return {
        "top1_quality": float(np.mean([v["top1"] for v in per_task.values()])),
        "random_quality": float(np.mean([v["random"] for v in per_task.values()])),
        "within_task_concordance": correct / pairs if pairs else None,
        "pairs": pairs,
        "per_task": per_task,
    }


def analyze(directory):
    import numpy as np

    from scripts.benchmark_probabilities import digest

    summary = json.loads((directory / "summary.json").read_text())
    models = {}
    for name in summary["models"]:
        paths = sorted(directory.glob(f"fold*/{name}_assessment.json"))
        records = [r for path in paths for r in json.loads(path.read_text())]
        models[name] = {
            "source_sha256": {str(p.relative_to(directory)): digest(p) for p in paths},
            "ranking": rank_metrics(records),
        }
    rows = [
        json.loads(s) for s in (ROOT / "data/raw/Coding-AF-train.jsonl").read_text().splitlines()
    ]
    fixed = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        key = json.dumps([row["source"], row["task_id"], row["task"], row["nodes"]], sort_keys=True)
        fixed[key][json.dumps(sorted(row["edge_index"]))].append(i)
    contrasts = [v for v in fixed.values() if len(v) > 1]
    contrast_quality = {}
    for name in ["selected_gat", "selected_no_edges", "selected_pooled", "cost_logistic"]:
        records = [
            r
            for p in directory.glob(f"fold*/{name}_assessment.json")
            for r in json.loads(p.read_text())
        ]
        by_row = {r["row"]: r for r in records}
        informative, correct, prediction_changes = 0, 0.0, []
        for variants in contrasts:
            values = list(variants.values())
            if len(values) != 2:
                raise ValueError("Unexpected number of fixed-node topology variants")
            a, b = values
            delta_y = np.mean([rows[i]["label"] for i in a]) - np.mean(
                [rows[i]["label"] for i in b]
            )
            delta_p = np.mean([by_row[i]["probability"] for i in a]) - np.mean(
                [by_row[i]["probability"] for i in b]
            )
            prediction_changes.append(abs(delta_p))
            if delta_y:
                informative += 1
                correct += 0.5 if abs(delta_p) <= 1e-6 else float(delta_y * delta_p > 0)
        contrast_quality[name] = {
            "nonzero_observed_contrasts": informative,
            "concordance": correct / informative if informative else None,
            "mean_absolute_probability_change": float(np.mean(prediction_changes)),
        }
    return {
        "protocol": "probability-ranking-diagnostics-v1",
        "models": models,
        "probability_tie_tolerance": 1e-6,
        "fixed_node_task_topology_groups": len(contrasts),
        "fixed_node_contrasts": contrast_quality,
        "source_summary_sha256": digest(directory / "summary.json"),
        "scope": "Post-hoc numerical-tie and sparse fixed-node diagnostics on DEVELOPMENT "
        "predictions. Corrects machine-precision ranking artifacts; task-only scores "
        "must tie within tasks. No primary loss, model selection, checkpoint, "
        "original prediction, or original summary is changed. Observed repeated "
        "labels are empirical outcomes, not known success probabilities.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "artifacts/probability_development_v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/probability_ranking_diagnostics_v1.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; use a new destination")
    value = analyze(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in value.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
