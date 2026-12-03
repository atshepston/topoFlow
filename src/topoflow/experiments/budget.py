"""Retrospective, task-held-out search curves from measured candidate pools.

Cached evaluation estimates selection budgets; it does not represent new live
API savings. Exhaustive collection and pilot costs must be reported separately.
"""

import math
import random
import statistics
from copy import deepcopy
from itertools import combinations

from topoflow.graph.topology import topology_key
from topoflow.predictor.splits import task_group


def aggregate_repeats(graphs):
    grouped = {}
    for graph in graphs:
        if not math.isfinite(graph.performance) or not 0 <= graph.performance <= 1:
            raise ValueError("Only measured, finite [0, 1] scores are allowed")
        key = (task_group(graph), topology_key(graph))
        grouped.setdefault(key, []).append(graph)
    result = []
    for group in grouped.values():
        graph = deepcopy(group[0])
        scores = [g.performance for g in group]
        graph.performance = statistics.mean(scores)
        graph.label = int(graph.performance > 0.5)
        graph.metadata["replicate_scores"] = scores
        graph.metadata["replicate_tokens"] = [g.metadata.get("measured_tokens") for g in group]
        result.append(graph)
    return result


def budget_comparison(graphs, predictions, k_values=(1, 3, 5), seed=42, trials=1000):
    """Compare equal workflow-validation budgets on one held-out task.

    Predictions must be generated before looking at these evaluation labels.
    Random intervals describe selection variability, not task uncertainty.
    """
    if not graphs or len(graphs) != len(predictions):
        raise ValueError("Need one prediction per candidate")
    if len({task_group(g) for g in graphs}) != 1:
        raise ValueError("Budget comparisons operate within one task")
    if len({topology_key(g) for g in graphs}) != len(graphs):
        raise ValueError("Aggregate repeated measurements before candidate selection")
    if not all(math.isfinite(p) for p in predictions):
        raise ValueError("Predictions must be finite")

    rng = random.Random(seed)
    # Random tie order avoids using graph order or real labels as a tie-breaker.
    tie_order = list(range(len(graphs)))
    rng.shuffle(tie_order)
    predicted_order = sorted(tie_order, key=lambda i: predictions[i], reverse=True)
    # Same formula as CostHeuristic without importing the PyTorch runtime.
    costs = [
        0.5 / (1 + math.exp(-g.total_token_cost / 50)) + 0.5 * min(g.num_nodes / 10, 1)
        for g in graphs
    ]
    cost_order = sorted(tie_order, key=lambda i: costs[i], reverse=True)
    scores = [g.performance for g in graphs]
    oracle = max(scores)
    base = next(
        (g.performance for g in graphs if g.metadata.get("topology_name") in (None, "base")), None
    )

    def metrics(indices):
        token_values = [
            value for i in indices for value in graphs[i].metadata.get("replicate_tokens", [])
        ]
        repeats = [len(graphs[i].metadata.get("replicate_scores", [0])) for i in indices]
        best = max(scores[i] for i in indices)
        return {
            "best_score": best,
            "mean_score": statistics.mean(scores[i] for i in indices),
            "regret": oracle - best,
            "gain_over_base": best - base if base is not None else None,
            "workflow_validations": len(indices),
            "selected": [topology_key(graphs[i]) for i in indices],
            "measured_workflow_runs": sum(repeats),
            "measured_tokens": (
                sum(token_values)
                if token_values and all(v is not None for v in token_values)
                else None
            ),
        }

    curves = {}
    for k in k_values:
        if k < 1:
            raise ValueError("Validation budgets must be positive")
        if k > len(graphs):
            continue
        count = math.comb(len(graphs), k)
        draws = (
            list(combinations(range(len(graphs)), k))
            if count <= 10000
            else [rng.sample(range(len(graphs)), k) for _ in range(trials)]
        )
        bests = sorted(max(scores[i] for i in draw) for draw in draws)
        curves[str(k)] = {
            "gnn": metrics(predicted_order[:k]),
            "cost": metrics(cost_order[:k]),
            "random": {
                "expected_best_score": statistics.mean(bests),
                "expected_regret": oracle - statistics.mean(bests),
                "selection_interval_95": [
                    bests[int(0.025 * (len(bests) - 1))],
                    bests[int(0.975 * (len(bests) - 1))],
                ],
                "draws": len(draws),
                "exact": count <= 10000,
                "workflow_validations": k,
            },
            "exhaustive": {"best_score": oracle, "workflow_validations": len(graphs)},
        }
    return {
        "candidate_count": len(graphs),
        "base_score": base,
        "cost_heuristic_unique_scores": len(set(costs)),
        "curves": curves,
    }


def leave_one_task_out(graphs, epochs=50, seed=42, k_values=(1, 3, 5)):
    import torch

    from topoflow.predictor.models import GCNPredictor, graph_to_pyg
    from topoflow.predictor.splits import assert_disjoint, seed_everything
    from topoflow.predictor.train import train_gnn

    graphs = aggregate_repeats(graphs)
    tasks = sorted({task_group(g) for g in graphs})
    if len(tasks) < 2:
        raise ValueError("Need at least two measured tasks for held-out search")
    rows = []
    for task in tasks:
        train = [g for g in graphs if task_group(g) != task]
        test = [g for g in graphs if task_group(g) == task]
        assert_disjoint(train, test)
        seed_everything(seed)
        model = GCNPredictor()
        train_gnn(model, train, epochs=epochs, verbose=False)
        model.eval()
        with torch.no_grad():
            predictions = [model(graph_to_pyg(g))[0].item() for g in test]
        rows.append(
            {
                "held_out_task": task,
                "train_tasks": sorted({task_group(g) for g in train}),
                **budget_comparison(test, predictions, k_values=k_values, seed=seed),
            }
        )
    return {
        "protocol": "retrospective-leave-one-task-out-v1",
        "seed": seed,
        "epochs": epochs,
        "feature_mode": "hash",
        "tasks": rows,
        "limitation": "Cached candidate scores; no new live search savings demonstrated.",
    }
