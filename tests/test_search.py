"""Tests for topology search: candidate generation, scoring, validation."""

from __future__ import annotations

from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.graph.synthetic import generate_synthetic_dataset
from topoflow.predictor.models import GCNPredictor
from topoflow.predictor.train import train_gnn
from topoflow.search.candidates import (
    TopologyCandidate,
    generate_add_candidates,
    generate_all_candidates,
    generate_remove_candidates,
)
from topoflow.search.score import score_candidates, search, top_k
from topoflow.search.validate import (
    LLMConfig,
    MockRunner,
    validate_candidates,
    validation_report,
)


def _make_graph(n_nodes=3, n_edges=2):
    """Create a small graph with n_nodes and n_edges."""
    nodes = [
        Node(
            node_id=i,
            agent_id=f"agent_{i % 3}",
            turn_index=i,
            content=f"node {i}",
            token_cost=float(i + 1),
        )
        for i in range(n_nodes)
    ]
    edges = [Edge(src=i, dst=(i + 1) % n_nodes, token_cost=1.0) for i in range(n_edges)]
    return WorkflowGraph(nodes=nodes, edges=edges, task_id="test", performance=0.5, label=1)


class TestAddCandidates:
    def test_add_candidates_count(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        # Chain 0->1->2 permits only 0->2 without a cycle
        candidates = generate_add_candidates(g)
        assert len(candidates) == 1
        assert all(c.operation == "add" for c in candidates)

    def test_add_candidates_no_self_loops(self):
        g = _make_graph(n_nodes=3, n_edges=0)
        candidates = generate_add_candidates(g)
        for c in candidates:
            assert c.edge.src != c.edge.dst

    def test_add_candidates_no_duplicates(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_add_candidates(g)
        pairs = set((c.edge.src, c.edge.dst) for c in candidates)
        assert len(pairs) == len(candidates)

    def test_add_candidate_graph_has_extra_edge(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_add_candidates(g)
        for c in candidates:
            assert c.graph.num_edges == g.num_edges + 1


class TestRemoveCandidates:
    def test_remove_candidates_count(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_remove_candidates(g)
        assert len(candidates) == 2
        assert all(c.operation == "remove" for c in candidates)

    def test_remove_candidate_graph_has_fewer_edge(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_remove_candidates(g)
        for c in candidates:
            assert c.graph.num_edges == g.num_edges - 1

    def test_remove_no_edges(self):
        g = _make_graph(n_nodes=3, n_edges=0)
        candidates = generate_remove_candidates(g)
        assert len(candidates) == 0


class TestAllCandidates:
    def test_all_candidates_combined(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        all_cands = generate_all_candidates(g)
        add_cands = generate_add_candidates(g)
        remove_cands = generate_remove_candidates(g)
        assert len(all_cands) == len(add_cands) + len(remove_cands)


class TestScoring:
    def test_score_candidates(self):
        model = GCNPredictor()
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_all_candidates(g)
        score_candidates(model, candidates)
        assert all(c.surrogate_score != float("nan") for c in candidates)
        # Sorted descending
        scores = [c.surrogate_score for c in candidates]
        assert scores == sorted(scores, reverse=True)

    def test_top_k(self):
        candidates = [
            TopologyCandidate("t", "add", Edge(0, 1), _make_graph(), surrogate_score=float(i))
            for i in range(10)
        ]
        top3 = top_k(candidates, 3)
        assert len(top3) == 3
        assert top3[0].surrogate_score == 9.0

    def test_top_k_larger_than_list(self):
        candidates = [
            TopologyCandidate("t", "add", Edge(0, 1), _make_graph(), surrogate_score=float(i))
            for i in range(3)
        ]
        top5 = top_k(candidates, 5)
        assert len(top5) == 3


class TestSearch:
    def test_search_pipeline(self):
        model = GCNPredictor()
        g = _make_graph(n_nodes=3, n_edges=2)
        results = search(model, g, k=3)
        assert len(results) <= 3
        assert all(c.surrogate_score != float("nan") for c in results)

    def test_search_no_candidates(self):
        model = GCNPredictor()
        g = _make_graph(n_nodes=1, n_edges=0)
        results = search(model, g, k=3, allow_add=False, allow_remove=False)
        assert len(results) == 0


class TestValidation:
    def test_mock_runner(self):
        runner = MockRunner(base_score=0.5)
        g = _make_graph(n_nodes=3, n_edges=2)
        score = runner.run(g)
        assert 0.0 <= score <= 1.0

    def test_validate_candidates(self):
        runner = MockRunner(base_score=0.5)
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_all_candidates(g)
        for c in candidates:
            c.surrogate_score = float(c.graph.num_edges)
        validate_candidates(candidates, runner, k=2)
        assert candidates[0].validated
        assert candidates[1].validated
        assert not candidates[2].validated
        assert candidates[0].real_score != float("nan")

    def test_validation_report(self):
        runner = MockRunner(base_score=0.5)
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_all_candidates(g)
        for c in candidates:
            c.surrogate_score = float(c.graph.num_edges)
        validate_candidates(candidates, runner, k=2)
        report = validation_report(candidates, g)
        assert report["num_validated"] == 2
        assert report["llm_invocations"] == 2
        assert "best_real_score" in report
        assert "improvement" in report

    def test_validation_report_no_validated(self):
        g = _make_graph(n_nodes=3, n_edges=2)
        candidates = generate_all_candidates(g)
        report = validation_report(candidates, g)
        assert report["num_validated"] == 0


class TestLLMConfig:
    def test_default_config(self):
        config = LLMConfig()
        assert config.model == "openai/your-model"
        assert config.api_base == ""
        assert config.api_key == ""
        assert config.temperature == 0.0
        assert config.reasoning_effort == "low"
        assert config.max_tokens == 2000


class TestEndToEnd:
    def test_full_pipeline(self):
        """End-to-end: train GNN, search, validate with mock runner."""
        graphs = generate_synthetic_dataset(num_graphs=30, seed=42)
        model = GCNPredictor()
        train_gnn(model, graphs, epochs=10, batch_size=8, verbose=False)

        # Use a base graph with enough candidates (5 nodes, 3 edges)
        base = _make_graph(n_nodes=5, n_edges=3)
        # Search
        results = search(model, base, k=3)
        assert len(results) == 3
        # Validate with mock
        runner = MockRunner(base_score=0.5)
        validate_candidates(results, runner, k=3)
        report = validation_report(results, base)
        assert report["num_validated"] == 3
        assert report["llm_invocations"] == 3
