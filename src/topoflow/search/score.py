"""Surrogate scoring of topology candidates using the trained predictor.

Given a list of TopologyCandidates and a trained GNN, score each candidate
graph with the predictor and return them sorted by surrogate score.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from topoflow.graph.protocol import WorkflowGraph
from topoflow.predictor.models import prepare_model_graph
from topoflow.search.candidates import TopologyCandidate


def score_candidates(
    model: nn.Module,
    candidates: list[TopologyCandidate],
    embed_dim: int = 64,
) -> list[TopologyCandidate]:
    """Score all candidates with the predictor.

    Args:
        model: A trained GCNPredictor or GATPredictor.
        candidates: List of TopologyCandidate to score.
        embed_dim: Embedding dimension.

    Returns:
        The same list of candidates, with surrogate_score filled in,
        sorted in descending order of surrogate score.
    """
    model.eval()
    with torch.no_grad():
        for c in candidates:
            d = prepare_model_graph(model, c.graph, embed_dim)
            score, _ = model(d)
            c.surrogate_score = score.item()
    candidates.sort(key=lambda c: c.surrogate_score, reverse=True)
    return candidates


def top_k(candidates: list[TopologyCandidate], k: int) -> list[TopologyCandidate]:
    """Return the top-k candidates by surrogate score (sorted descending)."""
    sorted_cands = sorted(candidates, key=lambda c: c.surrogate_score, reverse=True)
    return sorted_cands[:k]


def search(
    model: nn.Module,
    base_graph: WorkflowGraph,
    k: int = 5,
    embed_dim: int = 64,
    allow_add: bool = True,
    allow_remove: bool = True,
) -> list[TopologyCandidate]:
    """Run the full topology search pipeline for one base graph.

    Args:
        model: Trained predictor.
        base_graph: The base workflow graph.
        k: Number of top candidates to validate.
        embed_dim: Embedding dimension.
        allow_add: Whether to generate add candidates.
        allow_remove: Whether to generate remove candidates.

    Returns:
        Top-k candidates (sorted by surrogate score), with surrogate_score set.
    """
    from topoflow.search.candidates import generate_add_candidates, generate_remove_candidates

    candidates = []
    if allow_add:
        candidates.extend(generate_add_candidates(base_graph))
    if allow_remove:
        candidates.extend(generate_remove_candidates(base_graph))

    if not candidates:
        return []

    score_candidates(model, candidates, embed_dim)
    return top_k(candidates, k)
