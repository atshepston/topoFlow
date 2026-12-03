"""Topology-varied experiment runner.

The core scientific experiment:
1. Pick a fixed task (from FLORA-Bench).
2. Generate a variety of topologies (edge structures) over the same nodes.
3. Run each topology with the real LLM runner to get a performance score.
4. Train the GNN on (topology -> performance).
5. Show the GNN can rank topologies and the surrogate picks good ones.

This is exploratory data collection. Ranking training graphs does not establish
held-out search performance; use the budget experiment for that comparison.
"""

from __future__ import annotations

import time

from topoflow.experiments.topology_gen import generate_topologies, topology_summary
from topoflow.graph.protocol import WorkflowGraph
from topoflow.search.runner import MultiAgentRunner


def run_topology_experiment(
    base_graph: WorkflowGraph,
    runner: MultiAgentRunner,
    num_random: int = 5,
    edge_probs: list[float] | None = None,
    seed: int = 42,
) -> dict:
    """Run the full topology-varied experiment.

    Args:
        base_graph: Base graph (provides nodes + task).
        runner: MultiAgentRunner with real LLM config.
        num_random: Number of random DAG topologies.
        edge_probs: Edge probabilities for random topologies.
        seed: Random seed.

    Returns:
        Dict with results: topologies, scores, timing, summary.
    """
    if edge_probs is None:
        edge_probs = [0.1, 0.2, 0.3, 0.4, 0.5]

    topologies = generate_topologies(
        base_graph, num_random=num_random, edge_probs=edge_probs, seed=seed
    )
    print(f"Generated {len(topologies)} topologies: {topology_summary(topologies)}")

    results = []
    t0 = time.time()
    for i, topo in enumerate(topologies):
        name = topo.metadata.get("topology_name", f"topo_{i}")
        print(f"  [{i + 1}/{len(topologies)}] {name} (edges={topo.num_edges})...")
        score = runner.run(topo)
        topo.performance = score
        topo.label = 1 if score > 0.5 else 0
        results.append({"name": name, "edges": topo.num_edges, "score": score})
        print(f"    score={score:.4f}")

    elapsed = time.time() - t0
    print(f"\nExperiment completed in {elapsed:.1f}s")

    return {
        "topologies": topologies,
        "results": results,
        "elapsed": elapsed,
        "base_task": base_graph.task_id,
    }


def train_and_rank(
    topologies: list[WorkflowGraph],
    epochs: int = 50,
    lr: float = 1e-3,
) -> dict:
    """Train a GNN on the topology experiment results and rank topologies.

    Args:
        topologies: List of WorkflowGraphs with performance scores.
        epochs: Training epochs.
        lr: Learning rate.

    Returns:
        Dict with trained model, ranking, and predictions.
    """
    import torch

    from topoflow.predictor.models import GCNPredictor
    from topoflow.predictor.train import train_gnn

    model = GCNPredictor()
    metrics = train_gnn(model, topologies, epochs=epochs, lr=lr, batch_size=4, verbose=False)

    # Rank topologies by predicted score
    model.eval()
    from topoflow.predictor.models import graph_to_pyg

    predictions = []
    with torch.no_grad():
        for topo in topologies:
            d = graph_to_pyg(topo)
            score, _ = model(d)
            predictions.append(
                (
                    topo.metadata.get("topology_name", "?"),
                    score.item(),
                    topo.performance,
                    topo.num_edges,
                )
            )

    # Sort by predicted score
    predictions.sort(key=lambda x: x[1], reverse=True)

    return {
        "model": model,
        "evaluation_scope": "in-sample training diagnostic, not held-out evidence",
        "train_metrics": metrics,
        "predictions": predictions,
        "ranking": [(name, pred, actual, edges) for name, pred, actual, edges in predictions],
    }
