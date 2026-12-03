"""Combined experiment: FLORA-Bench + complex task data for GNN training.

Trains the GNN on the combined dataset (FLORA-Bench volume + complex task
topology signal) and compares against training on FLORA-Bench alone.
This is the key experiment: does the complex task data improve the GNN's
ability to predict topology-sensitive performance?
"""

from __future__ import annotations

import json
import os
import time

from topoflow.graph.combined_dataset import (
    build_combined_dataset,
    load_serialized_graphs,
)
from topoflow.graph.protocol import WorkflowGraph


def run_combined_experiment(
    flora_graphs: list[WorkflowGraph],
    complex_graphs: list[WorkflowGraph],
    epochs: int = 50,
    lr: float = 1e-3,
    seed: int = 42,
    evaluation_graphs: list[WorkflowGraph] | None = None,
) -> dict:
    """Train GNN on combined dataset and compare against FLORA-Bench alone.

    Args:
        flora_graphs: FLORA-Bench graphs.
        complex_graphs: Complex task graphs (LLM-judged scores).
        epochs: Training epochs.
        lr: Learning rate.

    Returns:
        Dict with metrics for both models and comparison.
    """
    import numpy as np

    from topoflow.predictor.models import GCNPredictor
    from topoflow.predictor.splits import (
        assert_disjoint,
        grouped_split,
        seed_everything,
        task_group,
    )
    from topoflow.predictor.train import (
        _compute_metrics,
        evaluate_baseline_mlp,
        evaluate_gnn,
        train_gnn,
    )

    if evaluation_graphs is None:
        # Split each source independently so the test set includes complex tasks.
        flora_graphs, _, flora_test = grouped_split(
            flora_graphs,
            seed=seed,
            validation_fraction=0,
        )
        complex_graphs, _, complex_test = grouped_split(
            complex_graphs,
            seed=seed,
            validation_fraction=0,
        )
        evaluation_graphs = flora_test + complex_test
    else:
        complex_test = [g for g in evaluation_graphs if g.task_domain == "complex"]
    all_graphs = flora_graphs + complex_graphs
    assert_disjoint(all_graphs, evaluation_graphs)
    if not flora_graphs or not evaluation_graphs:
        raise ValueError("Training and evaluation data must be nonempty")

    seed_everything(seed)
    model_flora = GCNPredictor()
    train_gnn(model_flora, flora_graphs, epochs=epochs, lr=lr, verbose=False)
    metrics_flora = evaluate_gnn(model_flora, evaluation_graphs)
    seed_everything(seed)
    model_combined = GCNPredictor()
    train_gnn(model_combined, all_graphs, epochs=epochs, lr=lr, verbose=False)
    metrics_combined = evaluate_gnn(model_combined, evaluation_graphs)
    mlp_combined = evaluate_baseline_mlp(
        evaluation_graphs,
        train_graphs=all_graphs,
        seed=seed,
    )
    train_mean = float(np.mean([g.performance for g in all_graphs]))
    return {
        "seed": seed,
        "dataset_stats": build_combined_dataset(flora_graphs, complex_graphs).stats(),
        "split": {
            "train_tasks": sorted({task_group(g) for g in all_graphs}),
            "test_tasks": sorted({task_group(g) for g in evaluation_graphs}),
            "test_graphs": len(evaluation_graphs),
        },
        "flora_only": metrics_flora,
        "combined": metrics_combined,
        "combined_mlp": mlp_combined,
        "train_mean": _compute_metrics(
            np.array([g.performance for g in evaluation_graphs]),
            np.full(len(evaluation_graphs), train_mean),
        ),
        "complex_test": (
            {
                "flora_only": evaluate_gnn(model_flora, complex_test),
                "combined": evaluate_gnn(model_combined, complex_test),
            }
            if complex_test
            else None
        ),
        "improvement": {
            "r2": metrics_combined["r2"] - metrics_flora["r2"],
            "mae": metrics_flora["mae"] - metrics_combined["mae"],
            "label_accuracy": metrics_combined["label_accuracy"] - metrics_flora["label_accuracy"],
        },
    }


def run_combined_experiment_cli(
    num_flora: int = 500,
    num_complex: int = 10,
    epochs: int = 50,
    seed: int = 42,
    results_dir: str = "results",
) -> dict:
    """Run the combined experiment from CLI.

    Args:
        num_flora: Number of FLORA-Bench graphs.
        num_complex: Number of complex tasks (from results dir).
        epochs: Training epochs.
        seed: Random seed.
        results_dir: Directory with complex task results.

    Returns:
        Dict with results.
    """
    from topoflow.graph.build import _load_from_hf

    print(f"Loading {num_flora} FLORA-Bench graphs...")
    flora_graphs = _load_from_hf("train", max_rows=num_flora)
    print(f"  Loaded {len(flora_graphs)} graphs")

    print(f"Loading complex task results from {results_dir}...")
    complex_graphs = []
    if os.path.isdir(results_dir):
        for fname in sorted(os.listdir(results_dir)):
            if fname.endswith(".json"):
                path = os.path.join(results_dir, fname)
                try:
                    graphs = load_serialized_graphs(path)
                    complex_graphs.extend(graphs)
                    print(f"  {fname}: {len(graphs)} graphs")
                except Exception as e:
                    print(f"  {fname}: failed ({e})")
    if not complex_graphs:
        raise ValueError("No measured complex-task results; run the pilot first")
    task_ids = sorted({g.task_id for g in complex_graphs})[:num_complex]
    complex_graphs = [g for g in complex_graphs if g.task_id in task_ids]

    print(f"  Total complex graphs: {len(complex_graphs)}")

    print(f"\nRunning combined experiment (epochs={epochs})...")
    t0 = time.time()
    result = run_combined_experiment(flora_graphs, complex_graphs, epochs=epochs, seed=seed)
    elapsed = time.time() - t0

    print(f"\n=== Combined Experiment Results ({elapsed:.1f}s) ===")
    print(f"Dataset: {result['dataset_stats']}")
    print(f"\nFLORA-Bench only: {result['flora_only']}")
    print(f"Combined:         {result['combined']}")
    print(f"Combined MLP:     {result['combined_mlp']}")
    print(f"\nImprovement (combined - flora): {result['improvement']}")

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "combined_metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def load_all_complex_results(results_dir: str = "results") -> list[WorkflowGraph]:
    """Load all complex task results from a directory.

    Args:
        results_dir: Directory containing result JSON files.

    Returns:
        List of WorkflowGraphs with performance scores.
    """
    graphs = []
    if not os.path.isdir(results_dir):
        return graphs

    for fname in sorted(os.listdir(results_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(results_dir, fname)
        try:
            loaded = load_serialized_graphs(path)
            graphs.extend(loaded)
        except Exception:
            continue

    return graphs
