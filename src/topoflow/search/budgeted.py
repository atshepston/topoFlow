"""Baseline-first validation with a hard budget on planned agent turns.

The validator must execute each graph with at most one agent turn per node.
Transport retries, semantic embedding calls, and token budgets are separate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from topoflow.graph.protocol import WorkflowGraph


@dataclass(frozen=True)
class BudgetedResult:
    best_graph: WorkflowGraph
    best_score: float
    reserved_agent_turns: int
    validated_workflows: int
    stopped_on_success: bool


def input_key(graph):
    """Preserve runner message order; ignore outcome/provenance metadata."""
    return (
        graph.task_id,
        graph.metadata.get("task", ""),
        tuple((n.node_id, n.agent_id, n.content, n.turn_index, n.token_cost) for n in graph.nodes),
        tuple((e.src, e.dst, e.edge_type, e.content, e.token_cost) for e in graph.edges),
    )


def validate_baseline_first(
    baseline: WorkflowGraph,
    ranked_alternatives: Iterable[WorkflowGraph],
    validator: Callable[[WorkflowGraph], float],
    *,
    max_agent_turns: int,
):
    """Validate baseline first, then ranked alternatives while budget remains.

    Scores must be finite fractions in [0,1]. Stop at full success. A validation
    exception stops the policy rather than assuming uncharged/zero-quality work.
    Budget is a conservative reservation, not measured provider usage or savings.
    """
    if (
        isinstance(max_agent_turns, bool)
        or not isinstance(max_agent_turns, int)
        or max_agent_turns < 1
    ):
        raise ValueError("Agent-turn budget must be a positive integer")
    if not baseline.nodes or len(baseline.nodes) > max_agent_turns:
        raise ValueError("Budget must cover the complete baseline workflow")
    task = (baseline.task_id, baseline.metadata.get("task", ""))
    seen = set()
    used = validated = 0
    best = None
    quality = -1.0
    for graph in [baseline, *ranked_alternatives]:
        if (graph.task_id, graph.metadata.get("task", "")) != task:
            raise ValueError("Candidates belong to different tasks")
        if not graph.nodes:
            raise ValueError("Empty candidate workflow")
        key = input_key(graph)
        if key in seen:
            continue
        seen.add(key)
        if used + len(graph.nodes) > max_agent_turns:
            continue
        used += len(graph.nodes)
        score = validator(graph)
        if (
            isinstance(score, bool)
            or not isinstance(score, (float, int))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Validator must return a finite quality fraction")
        validated += 1
        if score > quality:
            quality = float(score)
            best = graph
        if score == 1:
            break
    return BudgetedResult(best, quality, used, validated, quality == 1)
