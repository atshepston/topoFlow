"""Tests for the graph protocol (Node, Edge, WorkflowGraph)."""

from __future__ import annotations

import pytest

from topoflow.graph.protocol import (
    Edge,
    Node,
    WorkflowGraph,
    empty_graph,
    single_node_graph,
)


class TestNode:
    def test_basic_creation(self):
        n = Node(node_id=0, agent_id="planner", turn_index=0, content="hello", token_cost=5.0)
        assert n.node_id == 0
        assert n.agent_id == "planner"
        assert n.turn_index == 0
        assert n.content == "hello"
        assert n.token_cost == 5.0
        assert n.embedding is None

    def test_repr(self):
        n = Node(node_id=0, agent_id="planner", turn_index=0, content="hi", token_cost=3.0)
        r = repr(n)
        assert "planner" in r
        assert "id=0" in r


class TestEdge:
    def test_basic_creation(self):
        e = Edge(src=0, dst=1, edge_type="message", token_cost=2.0)
        assert e.src == 0
        assert e.dst == 1
        assert e.edge_type == "message"
        assert e.token_cost == 2.0

    def test_default_edge_type(self):
        e = Edge(src=0, dst=1)
        assert e.edge_type == "message"
        assert e.token_cost == 0.0


class TestWorkflowGraph:
    def test_empty_graph(self):
        g = empty_graph()
        assert g.num_nodes == 0
        assert g.num_edges == 0
        assert g.total_token_cost == 0.0
        assert g.num_agents == 0

    def test_single_node_graph(self):
        g = single_node_graph(agent_id="coder", content="write code", cost=10.0)
        assert g.num_nodes == 1
        assert g.num_edges == 0
        assert g.total_token_cost == 10.0
        assert g.num_agents == 1
        assert g.label == 1

    def test_node_by_id(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="a", token_cost=1.0),
                Node(node_id=1, agent_id="coder", turn_index=1, content="b", token_cost=2.0),
            ]
        )
        assert g.node_by_id(0).agent_id == "planner"
        assert g.node_by_id(1).agent_id == "coder"
        with pytest.raises(KeyError):
            g.node_by_id(99)

    def test_neighbors(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="a", token_cost=1.0),
                Node(node_id=1, agent_id="coder", turn_index=1, content="b", token_cost=1.0),
                Node(node_id=2, agent_id="reviewer", turn_index=2, content="c", token_cost=1.0),
            ],
            edges=[
                Edge(src=0, dst=1),
                Edge(src=0, dst=2),
                Edge(src=1, dst=2),
            ],
        )
        assert g.neighbors(0) == [1, 2]
        assert g.neighbors(1) == [2]
        assert g.neighbors(2) == []

    def test_has_edge(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="a", turn_index=0, content="x", token_cost=1.0),
                Node(node_id=1, agent_id="b", turn_index=1, content="y", token_cost=1.0),
            ],
            edges=[Edge(src=0, dst=1)],
        )
        assert g.has_edge(0, 1) is True
        assert g.has_edge(1, 0) is False
        assert g.has_edge(0, 0) is False

    def test_total_token_cost(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="a", turn_index=0, content="x", token_cost=10.0),
                Node(node_id=1, agent_id="b", turn_index=1, content="y", token_cost=20.0),
            ]
        )
        assert g.total_token_cost == 30.0

    def test_num_agents(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="x", token_cost=1.0),
                Node(node_id=1, agent_id="coder", turn_index=1, content="y", token_cost=1.0),
                Node(node_id=2, agent_id="coder", turn_index=2, content="z", token_cost=1.0),
            ]
        )
        assert g.num_agents == 2  # planner + coder

    def test_repr(self):
        g = single_node_graph()
        r = repr(g)
        assert "WorkflowGraph" in r
        assert "test" in r
