#!/usr/bin/env python3
"""Evaluate frozen selection policies after all reserved-test measurements complete."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import numpy as np
    import torch

    from topoflow.experiments.budget import aggregate_repeats, budget_comparison
    from topoflow.experiments.collector import (
        accounted_tokens,
        authorize_phase,
        digest,
        load_graph,
        records_for_phase,
    )
    from topoflow.experiments.pilot import write_json
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.controlled import make_model, predict, static_test_policies, tie_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--output", type=Path, help="Write a separate reproduction result")
    args = parser.parse_args()
    directory = args.campaign
    configure_embedder()
    torch.set_num_threads(1)
    plan = json.loads((directory / "cohort_plan.json").read_text())
    freeze_path = directory / "frozen_test_rankings.json"
    authorize_phase(directory, plan, "test", freeze_path)
    frozen = json.loads(freeze_path.read_text())
    test_records = records_for_phase(directory, plan, "test")
    by_id = {task["task_id"]: task for task in plan["partitions"]["test"]}
    measured = []
    for _, record in test_records:
        candidate = next(
            c
            for c in by_id[record["task_id"]]["candidates"]
            if c["topology_id"] == record["topology_id"]
        )
        if record["graph"] != candidate["graph"]:
            raise ValueError("Reserved measurement differs from frozen candidate")
        graph = load_graph(deepcopy(candidate))
        graph.performance = record["score"]
        graph.label = int(graph.performance > 0.5)
        graph.metadata["measured_tokens"] = record["execution"]["total_tokens"]
        measured.append(graph)
    measured = aggregate_repeats(measured)
    # Cost estimates use development outputs only, never measured test usage.
    development = records_for_phase(directory, plan, "train")
    if static_test_policies(plan, development) != frozen["static_policies"]:
        raise ValueError("Static-policy replay differs from frozen predictions")
    reports = []
    for task_id, task in sorted(by_id.items()):
        candidates = sorted(
            task["candidates"], key=lambda c: c["graph"]["metadata"]["topology_name"]
        )
        identities = [c["topology_id"] for c in candidates]
        by_name = {
            g.metadata["topology_name"]: g for g in measured if g.metadata["task_id"] == task_id
        }
        pool = [by_name[c["graph"]["metadata"]["topology_name"]] for c in candidates]
        policy_predictions = {}
        for entry in frozen["predictors"]:
            path = directory / entry["checkpoint"]
            if digest(path) != entry["checkpoint_sha256"]:
                raise ValueError("Frozen checkpoint changed")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            estimates = []
            for state in checkpoint["states"]:
                model = make_model(checkpoint["recipe"], checkpoint["task_vectors"])
                model.load_state_dict(state)
                estimates.append(predict(model, [load_graph(deepcopy(c)) for c in candidates]))
            actual = np.mean(estimates, axis=0)
            expected = [entry["predictions"][str(task_id)][key] for key in identities]
            if not np.allclose(actual, expected, rtol=0, atol=1e-7):
                raise ValueError("Checkpoint replay differs from frozen predictions")
            policy_predictions[entry["name"]] = expected
        for name, estimates in frozen["static_policies"].items():
            policy_predictions[name] = [estimates[str(task_id)][key] for key in identities]
        estimated_costs = [-value for value in policy_predictions["estimated_context_cost"]]
        base = next(g.performance for g in pool if g.metadata["topology_name"] == "chain")
        curves = {
            name: budget_comparison(pool, values, [1, 2, 3], tie_seed(task_id))
            for name, values in policy_predictions.items()
        }
        reports.append(
            {
                "task_id": task_id,
                "topology_ids": identities,
                "topologies": [g.metadata["topology_name"] for g in pool],
                "targets": [g.performance for g in pool],
                "chain_score": base,
                "estimated_context_tokens": estimated_costs,
                "policies": curves,
            }
        )
    names = list(reports[0]["policies"])
    summary = {}
    for name in names:
        summary[name] = {
            str(k): {
                "mean_best_quality": float(
                    np.mean(
                        [
                            r["policies"][name]["curves"][str(k)]["gnn"]["best_score"]
                            for r in reports
                        ]
                    )
                ),
                "mean_regret": float(
                    np.mean(
                        [r["policies"][name]["curves"][str(k)]["gnn"]["regret"] for r in reports]
                    )
                ),
                "selected_measured_tokens": sum(
                    r["policies"][name]["curves"][str(k)]["gnn"]["measured_tokens"] for r in reports
                ),
            }
            for k in [1, 2, 3]
        }
    random = {
        str(k): float(
            np.mean(
                [
                    r["policies"][names[0]]["curves"][str(k)]["random"]["expected_best_score"]
                    for r in reports
                ]
            )
        )
        for k in [1, 2, 3]
    }
    tokens, uncertain = accounted_tokens(directory)
    value = {
        "protocol": "frozen-controlled-cohort-selection-evaluation-v1",
        "frozen_rankings_sha256": digest(freeze_path),
        "test_tasks": len(reports),
        "test_record_sha256": {str(p.relative_to(directory)): digest(p) for p, _ in test_records},
        "policies": summary,
        "random_expected_quality": random,
        "mean_chain_quality": float(np.mean([r["chain_score"] for r in reports])),
        "actual_campaign_tokens": tokens,
        "uncertain_calls": uncertain,
        "tasks": reports,
        "scope": "Fresh project-task holdout; no claim that MBPP was absent from LLM pretraining. "
        "Eight tasks and two repeats limit generalization. Selection budgets are "
        "retrospective estimates from exhaustive held-out reference measurements; "
        "all actual collection tokens are charged separately. Cost estimates use "
        "training outputs and are equivalent to edge-count ordering in fixed-node pools.",
    }
    write_json(args.output or directory / "evaluation.json", value)
    print(
        json.dumps(
            {
                "policies": summary,
                "random_expected_quality": random,
                "actual_campaign_tokens": tokens,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
