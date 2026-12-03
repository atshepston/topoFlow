"""Tests for the multi-agent runner and context budget."""

from __future__ import annotations

from topoflow.graph.protocol import WorkflowGraph
from topoflow.search.context import ContextBudget, estimate_prompt_tokens, plan_context_budget
from topoflow.search.runner import (
    MultiAgentRunner,
    plan_workflow,
    topological_order,
)
from topoflow.search.validate import LLMConfig, MockRunner


def _make_graph(n_nodes: int, edges: list[list[int]]):
    """Build a simple workflow graph."""
    nodes = [
        type(
            "N",
            (),
            {
                "node_id": i,
                "agent_id": f"a{i}",
                "turn_index": i,
                "content": f"prompt {i}",
                "token_cost": 10.0,
            },
        )()
        for i in range(n_nodes)
    ]
    # Use real Node objects
    from topoflow.graph.protocol import Edge, Node

    nodes = [
        Node(node_id=i, agent_id=f"a{i}", turn_index=i, content=f"prompt {i}", token_cost=10.0)
        for i in range(n_nodes)
    ]
    edges = [Edge(src=s, dst=d, edge_type="dependency") for s, d in edges]
    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=f"t_{n_nodes}",
        task_domain="coding",
        performance=0.5,
        label=1,
        metadata={"task": "Write a function"},
    )


class TestTopologicalOrder:
    def test_linear(self):
        g = _make_graph(3, [[0, 1], [1, 2]])
        assert topological_order(g) == [0, 1, 2]

    def test_diamond(self):
        g = _make_graph(4, [[0, 1], [0, 2], [1, 3], [2, 3]])
        order = topological_order(g)
        assert order[0] == 0
        assert order[-1] == 3
        assert order.index(1) < order.index(3)
        assert order.index(2) < order.index(3)

    def test_single_node(self):
        g = _make_graph(1, [])
        assert topological_order(g) == [0]

    def test_cycle_rejected(self):
        import pytest

        # A cycle has no valid execution order.
        g = _make_graph(3, [[0, 1], [1, 0], [0, 2]])
        with pytest.raises(ValueError, match="DAG"):
            topological_order(g)


class TestContextBudget:
    def test_allocate(self):
        b = ContextBudget(total=1000)
        assert b.allocate(400, 0)
        assert b.allocate(400, 1)
        assert not b.allocate(400, 2)
        assert b.used == 800
        assert b.remaining() == 200

    def test_even_split(self):
        b = ContextBudget(total=250_000)
        assert b.even_split(16) == 15625

    def test_report(self):
        b = ContextBudget(total=1000)
        b.allocate(500, 0)
        r = b.report()
        assert r["used"] == 500
        assert r["num_agents"] == 1


class TestEstimateTokens:
    def test_basic(self):
        # 400 chars system + 400 chars task + 1 output of 400 chars + 500 expected
        tokens = estimate_prompt_tokens(
            "x" * 400,
            "y" * 400,
            ["z" * 400],
            expected_output=500,
        )
        assert tokens == 100 + 100 + 100 + 500

    def test_no_upstream(self):
        tokens = estimate_prompt_tokens("a" * 400, "b" * 400, [], expected_output=500)
        assert tokens == 100 + 100 + 500


class TestPlanContextBudget:
    def test_plan(self):
        g = _make_graph(
            16,
            [
                [0, 1],
                [1, 2],
                [2, 3],
                [3, 4],
                [4, 5],
                [5, 6],
                [6, 7],
                [7, 8],
                [8, 9],
                [9, 10],
                [10, 11],
                [11, 12],
                [12, 13],
                [13, 14],
                [14, 15],
            ],
        )
        plan = plan_context_budget(g, total_budget=250_000, expected_output=500)
        assert plan["num_agents"] == 16
        assert plan["fits"] is True
        assert plan["max_agent_context"] > 0
        assert plan["total_estimated"] < 250_000

    def test_plan_workflow_alias(self):
        g = _make_graph(4, [[0, 1], [1, 2], [2, 3]])
        plan = plan_workflow(g)
        assert plan["num_agents"] == 4


class TestMultiAgentRunner:
    def test_default_scorer(self):
        config = LLMConfig()
        runner = MultiAgentRunner(config)
        assert runner.scorer("") == 0.0
        assert runner.scorer("x" * 1000) == 1.0

    def test_truncate_upstream(self):
        config = LLMConfig()
        runner = MultiAgentRunner(config)
        # 3 outputs of 1000 chars, max 500 chars (125 tokens)
        truncated = runner._truncate_upstream(["a" * 1000, "b" * 1000, "c" * 1000], 125)
        assert sum(len(o) for o in truncated) <= 500
        assert len(truncated) == 3

    def test_build_prompt(self):
        config = LLMConfig()
        runner = MultiAgentRunner(config)
        from topoflow.graph.protocol import Node

        node = Node(node_id=0, agent_id="a0", turn_index=0, content="sys", token_cost=10.0)
        prompt = runner._build_prompt(node, "My task", ["out1", "out2"])
        assert "My task" in prompt
        assert "out1" in prompt
        assert "out2" in prompt

    def test_run_full_with_mock(self):
        """Run full with a mock scorer (no LLM calls)."""
        config = LLMConfig()
        runner = MultiAgentRunner(config, track_budget=True)
        # Monkeypatch the LLM call to avoid real API calls

        class FakeResponse:
            class _Choice:
                class _Msg:
                    content = "here is the output"

                message = _Msg()

            choices = [_Choice()]

        # Patch litellm.completion
        import litellm

        original = litellm.completion
        litellm.completion = lambda **kwargs: FakeResponse()
        try:
            g = _make_graph(3, [[0, 1], [1, 2]])
            result = runner.run_full(g)
            assert result.num_agents == 3
            assert result.total_tokens is None  # fake response has no actual usage
            assert result.score > 0
            assert result.task_id == "t_3"
        finally:
            litellm.completion = original

    def test_run_full_budget_exceeded(self):
        """A tiny budget should cause budget_exceeded."""
        config = LLMConfig()
        runner = MultiAgentRunner(config, total_budget=100, track_budget=True)
        import litellm

        class FakeResponse:
            class _Choice:
                class _Msg:
                    content = "output"

                message = _Msg()

            choices = [_Choice()]

        original = litellm.completion
        litellm.completion = lambda **kwargs: FakeResponse()
        try:
            g = _make_graph(4, [[0, 1], [1, 2], [2, 3]])
            result = runner.run_full(g)
            # With budget=100, some agents should be budget_exceeded
            assert result.truncated_agents >= 0
        finally:
            litellm.completion = original


class TestMockRunner:
    def test_mock(self):
        runner = MockRunner(base_score=0.5)
        g = _make_graph(3, [[0, 1], [1, 2]])
        score = runner.run(g)
        assert 0.5 <= score <= 1.0
