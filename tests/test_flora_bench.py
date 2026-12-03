"""Tests for the FLORA-Bench data adapter."""

from __future__ import annotations

from topoflow.graph.build import (
    dataset_stats,
    estimate_tokens,
    infer_domain,
    row_to_graph,
)


def _sample_row():
    """A realistic FLORA-Bench row (matches the HuggingFace schema)."""
    return {
        "label": 1,
        "nodes": {
            "0": "This workflow starts with task initialization",
            "1": "Fill CodeBlock",
            "2": "Review the following code for correctness and best practices",
        },
        "edge_index": [[0, 1], [0, 2], [1, 2]],
        "task": "Write a function to find common elements from three lists.",
        "source": "mbpp_aflow",
        "model": "gpt-4o-mini",
        "task_id": 71,
        "workflow_id": 44,
    }


class TestRowToGraph:
    def test_basic_conversion(self):
        g = row_to_graph(_sample_row())
        assert g.num_nodes == 3
        assert g.num_edges == 3
        assert g.label == 1
        assert g.performance == 1.0
        assert g.task_domain == "coding"

    def test_node_content(self):
        g = row_to_graph(_sample_row())
        assert g.nodes[0].content == "This workflow starts with task initialization"
        assert g.nodes[0].token_cost > 0
        assert g.nodes[0].turn_index == 0

    def test_edges(self):
        g = row_to_graph(_sample_row())
        assert g.has_edge(0, 1)
        assert g.has_edge(0, 2)
        assert g.has_edge(1, 2)
        assert not g.has_edge(2, 0)

    def test_metadata(self):
        g = row_to_graph(_sample_row())
        assert g.metadata["source"] == "mbpp_aflow"
        assert g.metadata["model"] == "gpt-4o-mini"
        assert g.metadata["task_id"] == 71
        assert g.metadata["workflow_id"] == 44
        assert g.task_id == "mbpp_aflow_71_44"

    def test_label_zero(self):
        row = _sample_row()
        row["label"] = 0
        g = row_to_graph(row)
        assert g.label == 0
        assert g.performance == 0.0

    def test_node_ordering(self):
        # Nodes should be sorted by node_id even if dict order differs
        row = {
            "label": 1,
            "nodes": {"2": "c", "0": "a", "1": "b"},
            "edge_index": [[0, 1], [1, 2]],
            "task": "t",
            "source": "humaneval_aflow",
            "model": "gpt-4o-mini",
            "task_id": 1,
            "workflow_id": 1,
        }
        g = row_to_graph(row)
        assert g.nodes[0].node_id == 0
        assert g.nodes[1].node_id == 1
        assert g.nodes[2].node_id == 2

    def test_single_node_no_edges(self):
        row = {
            "label": 1,
            "nodes": {"0": "solo agent"},
            "edge_index": [],
            "task": "t",
            "source": "gsm8k_aflow",
            "model": "gpt-4o-mini",
            "task_id": 1,
            "workflow_id": 1,
        }
        g = row_to_graph(row)
        assert g.num_nodes == 1
        assert g.num_edges == 0
        assert g.task_domain == "math"


class TestHelpers:
    def test_estimate_tokens(self):
        assert estimate_tokens("abcd") == 1.0
        assert estimate_tokens("") == 0.0
        assert estimate_tokens("a" * 100) == 25.0

    def test_infer_domain(self):
        assert infer_domain("humaneval_aflow") == "coding"
        assert infer_domain("mbpp_aflow") == "coding"
        assert infer_domain("gsm8k_aflow") == "math"
        assert infer_domain("unknown_source") == "reasoning"


class TestDatasetStats:
    def test_stats(self):
        graphs = [row_to_graph(_sample_row())]
        stats = dataset_stats(graphs)
        assert stats["num_graphs"] == 1
        assert stats["num_nodes"]["max"] == 3
        assert stats["num_edges"]["mean"] == 3.0
        assert stats["label_distribution"]["pass"] == 1

    def test_empty_stats(self):
        stats = dataset_stats([])
        assert stats["num_graphs"] == 0


class TestIntegration:
    def test_graph_to_pyg(self):
        """A FLORA-Bench row should convert to a PyG Data object."""
        from topoflow.predictor.models import graph_to_pyg

        g = row_to_graph(_sample_row())
        d = graph_to_pyg(g)
        assert d.x.shape[0] == 3
        assert d.edge_index.shape[1] == 3
        assert d.y.item() == 1.0

    def test_gnn_forward(self):
        """A FLORA-Bench graph should work through a GNN forward pass."""
        import torch

        from topoflow.predictor.models import GCNPredictor, graph_to_pyg

        g = row_to_graph(_sample_row())
        model = GCNPredictor()
        d = graph_to_pyg(g)
        score, cls = model(d)
        assert torch.isfinite(score).item()
        assert cls.shape == (1, 2)
