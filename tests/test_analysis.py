"""Tests for analysis module (edge importance, sensitivity) and config."""

from __future__ import annotations

from topoflow.analysis.edge_importance import (
    EdgeImportance,
    edge_importance_scores,
    importance_report,
    score_graph,
)
from topoflow.analysis.sensitivity import (
    feature_ablation,
    k_sweep,
    model_size_sensitivity,
)
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.graph.synthetic import generate_synthetic_dataset
from topoflow.predictor.models import GCNPredictor
from topoflow.predictor.train import train_gnn
from topoflow.utils.config import Config, default_config
from topoflow.utils.metrics import format_comparison_table, rank_models, summarize


def _make_graph():
    nodes = [
        Node(
            node_id=i,
            agent_id=f"agent_{i % 3}",
            turn_index=i,
            content=f"node {i}",
            token_cost=float(i + 1),
        )
        for i in range(4)
    ]
    edges = [Edge(src=i, dst=(i + 1) % 4, token_cost=1.0) for i in range(3)]
    return WorkflowGraph(nodes=nodes, edges=edges, task_id="test", performance=0.5, label=1)


class TestEdgeImportance:
    def test_score_graph(self):
        model = GCNPredictor()
        g = _make_graph()
        score = score_graph(model, g)
        assert isinstance(score, float)

    def test_edge_importance_scores(self):
        model = GCNPredictor()
        g = _make_graph()
        scores = edge_importance_scores(model, g)
        assert len(scores) == 3  # one per edge
        assert all(isinstance(s, EdgeImportance) for s in scores)
        # Sorted by delta descending
        deltas = [s.delta for s in scores]
        assert deltas == sorted(deltas, reverse=True)

    def test_importance_report(self):
        model = GCNPredictor()
        g = _make_graph()
        scores = edge_importance_scores(model, g)
        report = importance_report(g, scores)
        assert report["num_edges"] == 3
        assert "most_load_bearing" in report
        assert "top3" in report
        assert len(report["top3"]) == 3

    def test_importance_report_empty(self):
        g = WorkflowGraph()
        report = importance_report(g, [])
        assert report["num_edges"] == 0


class TestSensitivity:
    def test_feature_ablation(self):
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        results = feature_ablation(graphs, epochs=5)
        assert "full_features" in results
        assert "mse" in results["full_features"]

    def test_k_sweep(self):
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        model = GCNPredictor()
        train_gnn(model, graphs, epochs=5, verbose=False)
        base = _make_graph()
        results = k_sweep(model, base, k_values=[1, 2])
        assert 1 in results
        assert 2 in results
        assert "num_candidates" in results[1]

    def test_model_size_sensitivity(self):
        graphs = generate_synthetic_dataset(num_graphs=10, seed=42)
        results = model_size_sensitivity(graphs, epochs=5)
        assert "small" in results
        assert "medium" in results
        assert "large" in results
        for name in ["small", "medium", "large"]:
            assert "mse" in results[name]


class TestConfig:
    def test_default_config(self):
        config = default_config()
        assert config.model.model_type == "gcn"
        assert config.model.hidden_dim == 64
        assert config.training.epochs == 50
        assert config.search.k == 5
        assert config.llm.model == "openai/your-model"
        assert config.llm.api_base == ""
        assert config.llm.api_key == ""
        assert config.embeddings.api_base == ""
        assert config.seed == 42

    def test_config_custom(self):
        config = Config()
        config.model.model_type = "gat"
        config.search.k = 10
        assert config.model.model_type == "gat"
        assert config.search.k == 10


class TestMetrics:
    def test_format_comparison_table(self):
        results = {
            "GCN": {"mse": 0.1, "r2": 0.5, "label_accuracy": 0.8},
            "FeatureMLP": {"mse": 0.2, "r2": 0.3, "label_accuracy": 0.6},
        }
        table = format_comparison_table(results)
        assert "GCN" in table
        assert "FeatureMLP" in table
        assert "mse" in table
        assert "r2" in table

    def test_rank_models(self):
        results = {
            "GCN": {"r2": 0.5},
            "FeatureMLP": {"r2": 0.3},
            "CostHeuristic": {"r2": 0.1},
        }
        ranked = rank_models(results, "r2")
        assert ranked[0] == "GCN"
        assert ranked[-1] == "CostHeuristic"

    def test_rank_models_mse(self):
        results = {
            "GCN": {"mse": 0.1},
            "FeatureMLP": {"mse": 0.3},
        }
        ranked = rank_models(results, "mse")
        assert ranked[0] == "GCN"  # lower mse is better

    def test_summarize(self):
        results = {
            "GCN": {"mse": 0.1, "r2": 0.5},
            "FeatureMLP": {"mse": 0.2, "r2": 0.3},
        }
        summary = summarize(results)
        assert summary["num_models"] == 2
        assert summary["best_by_r2"] == "GCN"
        assert summary["metrics"]["mse"]["min"] == 0.1
        assert summary["metrics"]["mse"]["max"] == 0.2
