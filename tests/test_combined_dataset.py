"""Tests for combined dataset module."""

from __future__ import annotations

import os
import tempfile

from topoflow.graph.combined_dataset import (
    _dict_to_graph,
    _graph_to_dict,
    build_combined_dataset,
    load_serialized_graphs,
    save_complex_task_results,
)
from topoflow.graph.complex_tasks import COMPLEX_TASKS, task_to_graph
from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def _make_graph(n=3, perf=0.5) -> WorkflowGraph:
    nodes = [
        Node(node_id=i, agent_id=f"agent_{i}", turn_index=i, content=f"prompt {i}", token_cost=10.0)
        for i in range(n)
    ]
    edges = [Edge(src=i, dst=i + 1, edge_type="dependency") for i in range(n - 1)]
    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id="t1",
        task_domain="test",
        performance=perf,
        label=1 if perf > 0.5 else 0,
        metadata={"task": "test task"},
    )


def test_combined_dataset_stats():
    flora = [_make_graph(perf=0.8) for _ in range(5)]
    complex_g = [_make_graph(perf=0.5) for _ in range(3)]
    ds = build_combined_dataset(flora, complex_g)
    assert ds.total == 8
    stats = ds.stats()
    assert stats["flora"] == 5
    assert stats["complex"] == 3
    assert stats["total"] == 8
    assert abs(stats["mean_score"] - (5 * 0.8 + 3 * 0.5) / 8) < 1e-9


def test_graph_dict_roundtrip():
    g = _make_graph(4, perf=0.7)
    d = _graph_to_dict(g)
    g2 = _dict_to_graph(d)
    assert g2.num_nodes == g.num_nodes
    assert g2.num_edges == g.num_edges
    assert g2.performance == g.performance
    assert g2.task_id == g.task_id
    assert g2.nodes[0].agent_id == g.nodes[0].agent_id
    assert g2.nodes[0].content == g.nodes[0].content
    assert g2.edges[0].src == g.edges[0].src
    assert g2.edges[0].dst == g.edges[0].dst


def test_save_and_load_results():
    with tempfile.TemporaryDirectory() as tmp:
        g = task_to_graph(COMPLEX_TASKS[0], num_agents=16)
        g.performance = 0.55
        g.label = 1
        g.metadata["topology_name"] = "chain"

        results = {
            "topologies": [g],
            "results": [{"name": "chain", "edges": 15, "score": 0.55}],
            "elapsed": 100.0,
            "base_task": "multi_file_refactor_1",
        }
        path = save_complex_task_results(results, output_dir=tmp, task_id="multi_file_refactor_1")
        assert os.path.exists(path)

        loaded = load_serialized_graphs(path)
        assert len(loaded) == 1
        assert loaded[0].num_nodes == 16
        assert loaded[0].num_edges == 15
        assert loaded[0].performance == 0.55
        assert loaded[0].metadata["topology_name"] == "chain"


def test_load_nonexistent_dir():
    assert load_serialized_graphs.__name__ == "load_serialized_graphs"
    from topoflow.graph.combined_dataset import load_complex_task_results

    assert load_complex_task_results("/nonexistent/dir/xyz") == []


def test_combined_dataset_all_graphs():
    flora = [_make_graph(perf=0.8)]
    complex_g = [_make_graph(perf=0.5)]
    ds = build_combined_dataset(flora, complex_g)
    all_g = ds.all_graphs()
    assert len(all_g) == 2
    assert all_g[0].performance == 0.8
    assert all_g[1].performance == 0.5
