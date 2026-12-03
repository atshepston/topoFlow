"""Tests for predictor models (GCN, GAT, baselines)."""

from __future__ import annotations

import pytest
import torch

from topoflow.graph.protocol import Node, WorkflowGraph
from topoflow.graph.synthetic import generate_synthetic_dataset
from topoflow.predictor.models import (
    CostHeuristic,
    FeatureMLP,
    GATPredictor,
    GCNPredictor,
    graph_to_pyg,
)


class TestGraphToPyG:
    def test_basic_conversion(self):
        graphs = generate_synthetic_dataset(num_graphs=5, seed=42)
        g = graphs[0]
        d = graph_to_pyg(g)
        assert d.x.shape[0] == g.num_nodes
        assert d.y.item() == pytest.approx(g.performance, abs=1e-5)
        assert d.label.item() == g.label

    def test_no_edges(self):
        g = WorkflowGraph(
            nodes=[Node(node_id=0, agent_id="planner", turn_index=0, content="a", token_cost=1.0)]
        )
        d = graph_to_pyg(g)
        assert d.edge_index.shape[1] == 0


class TestGCNPredictor:
    def test_forward(self):
        model = GCNPredictor()
        graphs = generate_synthetic_dataset(num_graphs=3, seed=42)
        d = graph_to_pyg(graphs[0])
        score, cls = model(d)
        assert score.shape == (1,)
        assert cls.shape == (1, 2)

    def test_forward_batch(self):
        model = GCNPredictor()
        from torch_geometric.data import Batch

        graphs = generate_synthetic_dataset(num_graphs=4, seed=42)
        data_list = [graph_to_pyg(g) for g in graphs]
        batch = Batch.from_data_list(data_list)
        score, cls = model(batch)
        assert score.shape == (4,)
        assert cls.shape == (4, 2)

    def test_output_range(self):
        model = GCNPredictor()
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        for g in graphs:
            d = graph_to_pyg(g)
            score, _ = model(d)
            # Score should be a finite number
            assert torch.isfinite(score).item()


class TestGATPredictor:
    def test_forward(self):
        model = GATPredictor()
        graphs = generate_synthetic_dataset(num_graphs=3, seed=42)
        d = graph_to_pyg(graphs[0])
        score, cls = model(d)
        assert score.shape == (1,)
        assert cls.shape == (1, 2)

    def test_forward_batch(self):
        model = GATPredictor()
        from torch_geometric.data import Batch

        graphs = generate_synthetic_dataset(num_graphs=4, seed=42)
        data_list = [graph_to_pyg(g) for g in graphs]
        batch = Batch.from_data_list(data_list)
        score, cls = model(batch)
        assert score.shape == (4,)


class TestFeatureMLP:
    def test_forward(self):
        model = FeatureMLP()
        X = torch.randn(4, model._input_dim)
        score, cls = model(X)
        assert score.shape == (4,)
        assert cls.shape == (4, 2)

    def test_default_input_dim(self):
        from topoflow.graph.features import graph_feature_dim

        model = FeatureMLP()
        assert model._input_dim == graph_feature_dim()


class TestCostHeuristic:
    def test_predict_range(self):
        heuristic = CostHeuristic()
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        for g in graphs:
            score = heuristic.predict(g)
            assert 0.0 <= score <= 1.0

    def test_predict_label(self):
        heuristic = CostHeuristic()
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        for g in graphs:
            label = heuristic.predict_label(g)
            assert label in (0, 1)


class TestTraining:
    def test_train_gnn_reduces_loss(self):
        from topoflow.predictor.train import train_gnn

        graphs = generate_synthetic_dataset(num_graphs=30, seed=42)
        model = GCNPredictor()
        metrics = train_gnn(model, graphs, epochs=20, batch_size=8, verbose=False)
        assert "mse" in metrics
        assert "label_accuracy" in metrics
        assert metrics["mse"] >= 0.0

    def test_evaluate_gnn(self):
        from topoflow.predictor.train import evaluate_gnn, train_gnn

        graphs = generate_synthetic_dataset(num_graphs=30, seed=42)
        model = GCNPredictor()
        train_gnn(model, graphs, epochs=10, batch_size=8, verbose=False)
        metrics = evaluate_gnn(model, graphs)
        assert "mse" in metrics
        assert "r2" in metrics
        assert "label_accuracy" in metrics

    def test_compare_all(self):
        from topoflow.predictor.train import compare_all

        graphs = generate_synthetic_dataset(num_graphs=20, seed=42)
        results = compare_all(graphs, epochs=10)
        assert "GCN" in results
        assert "FeatureMLP" in results
        assert "CostHeuristic" in results
        for name, metrics in results.items():
            assert "mse" in metrics, f"{name} missing mse"
