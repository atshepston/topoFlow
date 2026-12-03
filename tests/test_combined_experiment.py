"""Tests for combined experiment module."""

from __future__ import annotations

from topoflow.experiments.combined_experiment import (
    load_all_complex_results,
    run_combined_experiment,
)
from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def _make_graph(n=3, perf=0.5, task="train") -> WorkflowGraph:
    nodes = [
        Node(node_id=i, agent_id=f"agent_{i}", turn_index=i, content=f"prompt {i}", token_cost=10.0)
        for i in range(n)
    ]
    edges = [Edge(src=i, dst=i + 1, edge_type="dependency") for i in range(n - 1)]
    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=task,
        task_domain="test",
        performance=perf,
        label=1 if perf > 0.5 else 0,
        metadata={"task": task},
    )


def test_run_combined_experiment_small():
    """Train on small combined dataset (fast, no LLM)."""
    flora = [_make_graph(perf=0.8) for _ in range(5)] + [_make_graph(perf=0.2) for _ in range(5)]
    complex_g = [_make_graph(perf=0.6) for _ in range(3)] + [
        _make_graph(perf=0.4) for _ in range(3)
    ]

    result = run_combined_experiment(
        flora, complex_g, epochs=5, lr=1e-3, evaluation_graphs=[_make_graph(task="held_out")]
    )

    assert result["dataset_stats"]["total"] == 16
    assert result["dataset_stats"]["flora"] == 10
    assert result["dataset_stats"]["complex"] == 6
    assert "flora_only" in result
    assert "combined" in result
    assert "improvement" in result
    assert "r2" in result["improvement"]
    assert "mae" in result["improvement"]


def test_run_combined_experiment_improvement_keys():
    flora = [_make_graph(perf=0.5)]
    complex_g = [_make_graph(perf=0.5)]
    result = run_combined_experiment(
        flora, complex_g, epochs=3, evaluation_graphs=[_make_graph(task="held_out")]
    )
    for key in ["r2", "mae", "label_accuracy"]:
        assert key in result["improvement"]


def test_load_all_complex_results_empty_dir():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        assert load_all_complex_results(tmp) == []


def test_load_all_complex_results_nonexistent():
    assert load_all_complex_results("/nonexistent/xyz") == []


def test_combined_experiment_stats():
    """Verify dataset stats are computed correctly."""
    flora = [_make_graph(perf=0.8) for _ in range(4)]
    complex_g = [_make_graph(perf=0.2) for _ in range(2)]
    result = run_combined_experiment(
        flora, complex_g, epochs=3, evaluation_graphs=[_make_graph(task="held_out")]
    )
    stats = result["dataset_stats"]
    assert stats["total"] == 6
    assert stats["flora"] == 4
    assert stats["complex"] == 2
    # mean = (4*0.8 + 2*0.2) / 6 = 0.6
    assert abs(stats["mean_score"] - 0.6) < 1e-6
    assert stats["min_score"] == 0.2
    assert stats["max_score"] == 0.8


def test_combined_experiment_rejects_task_overlap():
    import pytest

    graphs = [_make_graph(perf=0.7)]
    with pytest.raises(ValueError, match="overlap"):
        run_combined_experiment(graphs, graphs, epochs=1, evaluation_graphs=graphs)
