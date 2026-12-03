"""Robustness and sensitivity analysis.

- Feature-set ablations: train/eval with different feature subsets.
- k-sweeps: vary the number of top-k candidates validated.
- Model-size sensitivity: vary hidden dim / num layers.
"""

from __future__ import annotations

from copy import deepcopy

from topoflow.graph.protocol import WorkflowGraph
from topoflow.predictor.models import GCNPredictor
from topoflow.predictor.splits import assert_disjoint, grouped_split, seed_everything
from topoflow.predictor.train import evaluate_gnn, train_gnn


def feature_ablation(
    graphs: list[WorkflowGraph],
    train_graphs: list[WorkflowGraph] | None = None,
    epochs: int = 20,
) -> dict[str, dict[str, float]]:
    """Compare full features and one-at-a-time feature removals on held-out tasks."""
    if train_graphs is None:
        train_graphs, _, graphs = grouped_split(graphs, validation_fraction=0)
    assert_disjoint(train_graphs, graphs)
    results = {}
    for mask in [None, "content", "turn", "cost", "role"]:
        train, test = deepcopy(train_graphs), deepcopy(graphs)
        if mask:
            for graph in train + test:
                graph.metadata["feature_mask"] = [mask]
        seed_everything(42)
        model = GCNPredictor()
        train_gnn(model, train, epochs=epochs, verbose=False)
        results[f"without_{mask}" if mask else "full_features"] = evaluate_gnn(model, test)
    return results


def k_sweep(
    model,
    base_graph: WorkflowGraph,
    k_values: list[int] | None = None,
    embed_dim: int = 64,
) -> dict[int, dict]:
    """Sweep over k values for topology search.

    Args:
        model: Trained predictor.
        base_graph: Base workflow graph.
        k_values: List of k values to sweep.
        embed_dim: Embedding dimension.

    Returns:
        Dict mapping k -> summary of search results.
    """
    from topoflow.search.score import search

    results = {}
    for k in k_values or [1, 3, 5, 10]:
        cands = search(model, base_graph, k=k, embed_dim=embed_dim)
        results[k] = {
            "num_candidates": len(cands),
            "top_surrogate_score": cands[0].surrogate_score if cands else float("nan"),
            "mean_surrogate_score": (
                sum(c.surrogate_score for c in cands) / len(cands) if cands else float("nan")
            ),
        }
    return results


def model_size_sensitivity(
    graphs: list[WorkflowGraph],
    train_graphs: list[WorkflowGraph] | None = None,
    epochs: int = 20,
) -> dict[str, dict[str, float]]:
    """Sweep over model sizes (hidden dim, num layers).

    Args:
        graphs: Evaluation graphs.
        train_graphs: Training graphs.
        epochs: Training epochs.

    Returns:
        Dict mapping model-size name -> metrics.
    """
    if train_graphs is None:
        train_graphs, _, graphs = grouped_split(graphs, validation_fraction=0)
    assert_disjoint(train_graphs, graphs)
    configs = {
        "small": {"hidden_dim": 32, "num_layers": 1},
        "medium": {"hidden_dim": 64, "num_layers": 2},
        "large": {"hidden_dim": 128, "num_layers": 3},
    }
    results = {}
    for name, cfg in configs.items():
        seed_everything(42)
        model = GCNPredictor(**cfg)
        train_gnn(model, train_graphs, epochs=epochs, verbose=False)
        results[name] = evaluate_gnn(model, graphs)
    return results
