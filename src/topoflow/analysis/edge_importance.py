"""Edge importance analysis via single-edge removal.

For each edge in a workflow graph, remove it and re-score the graph
(either with the predictor surrogate or with a real runner). Rank edges
by the change in performance — edges whose removal hurts performance most
are the "load-bearing" edges.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from topoflow.graph.protocol import WorkflowGraph
from topoflow.predictor.models import prepare_model_graph
from topoflow.search.candidates import _clone_graph


@dataclass
class EdgeImportance:
    """Importance score for a single edge."""

    src: int
    dst: int
    edge_type: str
    base_score: float
    removed_score: float
    delta: float  # base_score - removed_score (positive = edge matters)

    def __repr__(self) -> str:
        return (
            f"EdgeImportance({self.src}->{self.dst} {self.edge_type!r}: "
            f"{self.base_score:.3f} -> {self.removed_score:.3f}, delta={self.delta:+.3f})"
        )


def score_graph(model: nn.Module, graph: WorkflowGraph, embed_dim: int = 64) -> float:
    """Score a single graph with the predictor."""
    model.eval()
    with torch.no_grad():
        d = prepare_model_graph(model, graph, embed_dim)
        score, _ = model(d)
        return score.item()


def edge_importance_scores(
    model: nn.Module,
    graph: WorkflowGraph,
    embed_dim: int = 64,
) -> list[EdgeImportance]:
    """Compute importance scores for all edges via single-edge removal.

    For each edge, remove it, re-score the graph, and record the delta.
    Edges with higher delta are more load-bearing.

    Args:
        model: Trained predictor.
        graph: The workflow graph.
        embed_dim: Embedding dimension.

    Returns:
        List of EdgeImportance, sorted by delta descending.
    """
    base_score = score_graph(model, graph, embed_dim)
    results = []
    for e in graph.edges:
        removed = _clone_graph(graph)
        removed.edges = [x for x in removed.edges if not (x.src == e.src and x.dst == e.dst)]
        removed_score = score_graph(model, removed, embed_dim)
        results.append(
            EdgeImportance(
                src=e.src,
                dst=e.dst,
                edge_type=e.edge_type,
                base_score=base_score,
                removed_score=removed_score,
                delta=base_score - removed_score,
            )
        )
    results.sort(key=lambda r: r.delta, reverse=True)
    return results


def importance_report(graph: WorkflowGraph, scores: list[EdgeImportance]) -> dict:
    """Summary report of edge importance analysis."""
    if not scores:
        return {"num_edges": 0}
    deltas = [s.delta for s in scores]
    return {
        "num_edges": len(scores),
        "most_load_bearing": f"{scores[0].src}->{scores[0].dst}",
        "least_load_bearing": f"{scores[-1].src}->{scores[-1].dst}",
        "mean_delta": sum(deltas) / len(deltas),
        "max_delta": max(deltas),
        "min_delta": min(deltas),
        "top3": [
            {"edge": f"{s.src}->{s.dst}", "type": s.edge_type, "delta": s.delta} for s in scores[:3]
        ],
    }


def validate_edge_importance(graph, runner, edges=None, repeats=3):
    """Measure edge-removal effects with paired, order-balanced real executions.

    These are observed score deltas, separate from surrogate importance scores.
    Raw outputs and judge responses are retained for auditing.
    """
    import statistics
    from dataclasses import asdict

    if repeats < 2:
        raise ValueError("Use repeated measurements for edge validation")
    rows = []
    selected = graph.edges if edges is None else edges
    pairs = {(e.src, e.dst) for e in graph.edges}
    for edge in selected:
        if (edge.src, edge.dst) not in pairs:
            raise ValueError("Selected edge is absent from the workflow")
        removed = _clone_graph(graph)
        removed.edges = [e for e in removed.edges if (e.src, e.dst) != (edge.src, edge.dst)]
        measurements = []
        for repeat in range(repeats):
            order = [graph, removed] if repeat % 2 == 0 else [removed, graph]
            results = [runner.run_full(g) for g in order]
            if repeat % 2:
                results.reverse()
            if any(r.error for r in results):
                raise RuntimeError("Edge validation failed; exclude this run from effect estimates")
            measurements.append(
                {
                    "repeat": repeat,
                    "base": asdict(results[0]),
                    "removed": asdict(results[1]),
                    "delta": results[0].score - results[1].score,
                }
            )
        deltas = [m["delta"] for m in measurements]
        rows.append(
            {
                "src": edge.src,
                "dst": edge.dst,
                "mean_delta": statistics.mean(deltas),
                "std_delta": statistics.stdev(deltas),
                "measurements": measurements,
            }
        )
    return sorted(rows, key=lambda r: r["mean_delta"], reverse=True)
