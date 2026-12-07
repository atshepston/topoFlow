#!/usr/bin/env python3
"""Exploratory calibration/uncertainty diagnostics, without adapting frozen policies."""

import argparse
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def analyze(directory):
    import numpy as np

    from topoflow.experiments.collector import digest, identity

    plan = json.loads((directory / "cohort_plan.json").read_text())
    frozen = json.loads((directory / "predictions_before_validation.json").read_text())
    evaluation = json.loads((directory / "evaluation.json").read_text())
    records = [
        json.loads((directory / "attempts" / f"{identity(item)}.json").read_text())
        for item in plan["schedule"]
    ]
    if any(r["status"] != "ok" for r in records):
        raise ValueError("Complete the frozen study before exploratory analysis")
    tasks = sorted(evaluation["per_task"])
    controls = {
        "source_prevalence": frozen["training_prevalence"],
        "always_success": 1.0,
        "always_failure": 0.0,
    }
    constants = {}
    for name, p in controls.items():
        y = np.array([r["score"] == 1 for r in records], dtype=float)
        c = np.clip(p, 1e-7, 1 - 1e-7)
        constants[name] = {
            "probability": p,
            "binary_brier": float(np.mean((y - p) ** 2)),
            "binary_log_loss": float(np.mean(-(y * np.log(c) + (1 - y) * np.log1p(-c)))),
        }
    calibration, comparisons, task_errors, concordance = {}, {}, {}, {}
    for policy in frozen["predictors"]:
        ps = np.array([policy["predictions"][str(r["task_id"])][r["topology_id"]] for r in records])
        ys = np.array([r["score"] == 1 for r in records], dtype=float)
        bins = []
        for i in range(5):
            mask = (ps >= i / 5) & ((ps <= 1) if i == 4 else (ps < (i + 1) / 5))
            if mask.any():
                bins.append(
                    {
                        "bin": i,
                        "count": int(mask.sum()),
                        "predicted": float(ps[mask].mean()),
                        "observed": float(ys[mask].mean()),
                    }
                )
        calibration[policy["family"]] = {
            "mean_predicted_success": float(ps.mean()),
            "observed_success": float(ys.mean()),
            "bins": bins,
        }
        task_errors[policy["family"]] = {}
        correct, pairs, informative_tasks = 0.0, 0, 0
        for tid in tasks:
            mask = np.array([str(r["task_id"]) == tid for r in records])
            task_errors[policy["family"]][tid] = float(np.mean((ys[mask] - ps[mask]) ** 2))
            quality = evaluation["per_task"][tid]["binary_candidate_means"]
            predictions = policy["predictions"][tid]
            if len(set(quality.values())) > 1:
                informative_tasks += 1
            for a, b in itertools.combinations(quality, 2):
                if quality[a] == quality[b]:
                    continue
                pairs += 1
                difference = predictions[a] - predictions[b]
                correct += (
                    0.5
                    if abs(difference) <= 1e-6
                    else float(difference * (quality[a] - quality[b]) > 0)
                )
        concordance[policy["family"]] = {
            "informative_tasks": informative_tasks,
            "unequal_quality_pairs": pairs,
            "concordance": correct / pairs if pairs else None,
        }
    gn = evaluation["policies"]["gnn"]["per_task"]
    for baseline in ["no_edge_gnn", "pooled", "cost_logistic", "direct"]:
        other = evaluation["policies"][baseline]["per_task"]
        delta = np.array([gn[t]["top1"] - other[t]["top1"] for t in tasks])
        rng = np.random.default_rng(20261205)
        draws = rng.choice(delta, size=(5000, len(delta))).mean(1)
        comparisons[baseline] = {
            "top1_gain_for_gnn": float(delta.mean()),
            "task_bootstrap_95_percent_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
            "task_differences": dict(zip(tasks, delta.tolist(), strict=True)),
        }
        if baseline in task_errors:
            brier_gain = np.array([task_errors[baseline][t] - task_errors["gnn"][t] for t in tasks])
            rng = np.random.default_rng(20261205)
            draws = rng.choice(brier_gain, size=(5000, len(tasks))).mean(1)
            comparisons[baseline]["brier_gain_for_gnn"] = float(brier_gain.mean())
            comparisons[baseline]["brier_gain_task_bootstrap_95_percent_interval"] = np.quantile(
                draws, [0.025, 0.975]
            ).tolist()
    selection_references = {}
    for k in [1, 2]:
        expected = []
        for tid in tasks:
            values = list(evaluation["per_task"][tid]["binary_candidate_means"].values())
            expected.append(np.mean([max(c) for c in itertools.combinations(values, k)]))
        selection_references[f"random_top{k}_best_measured_mean"] = float(np.mean(expected))
    selection_references["exhaustive_best_measured_mean"] = float(
        np.mean([v["oracle_top1"] for v in evaluation["per_task"].values()])
    )
    repeats, effects = [], {}
    for task in plan["partitions"]["test"]:
        tid = task["task_id"]
        by_name = {}
        for candidate in task["candidates"]:
            rows = [
                r
                for r in records
                if r["task_id"] == tid and r["topology_id"] == candidate["topology_id"]
            ]
            by_name[candidate["name"]] = float(np.mean([r["score"] == 1 for r in rows]))
            repeats.append(len({r["score"] for r in rows}) > 1)
        effects[str(tid)] = {
            "binary_review_chain_minus_bypass": by_name["review_chain"] - by_name["review_bypass"],
            "candidate_means": by_name,
        }
    return {
        "protocol": "qwen-transfer-posthoc-diagnostics-v1",
        "constant_baselines": constants,
        "calibration": calibration,
        "paired_top1_comparisons": comparisons,
        "per_task_binary_brier": task_errors,
        "within_task_candidate_concordance": concordance,
        "selection_references": selection_references,
        "fixed_prompt_edge_replacement": effects,
        "workflow_inputs_with_repeat_disagreement": sum(repeats),
        "evaluation_sha256": digest(directory / "evaluation.json"),
        "frozen_rankings_sha256": digest(directory / "predictions_before_validation.json"),
        "scope": "Exploratory diagnostics after the predeclared zero-shot assessment. "
        "Constants are descriptive controls, not fitted target-model calibrators. "
        "Only six task clusters; bootstrap intervals are unstable and not evidence "
        "of population generalization. No checkpoint, ranking, label, original "
        "evaluation, or generation setting is changed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/qwen_probability_transfer_v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/qwen_transfer_diagnostics_v1.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve it and choose a new destination")
    result = analyze(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
