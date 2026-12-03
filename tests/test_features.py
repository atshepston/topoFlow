"""Tests for feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from topoflow.graph.features import (
    build_edge_features,
    build_graph_features,
    build_node_features,
    compute_embeddings,
    edge_feature_dim,
    hash_content_embedding,
    node_feature_dim,
)
from topoflow.graph.protocol import Edge, Node, WorkflowGraph


class TestHashContentEmbedding:
    def test_deterministic(self):
        e1 = hash_content_embedding("hello world")
        e2 = hash_content_embedding("hello world")
        assert np.allclose(e1, e2)

    def test_l2_normalized(self):
        e = hash_content_embedding("some content here")
        norm = np.linalg.norm(e)
        assert abs(norm - 1.0) < 1e-5 or norm == 0.0

    def test_different_content_differs(self):
        e1 = hash_content_embedding("the cat sat on the mat")
        e2 = hash_content_embedding("a completely different sentence")
        assert not np.allclose(e1, e2)

    def test_empty_string(self):
        e = hash_content_embedding("")
        assert e.shape == (64,)
        assert np.allclose(e, 0.0)

    def test_custom_dim(self):
        e = hash_content_embedding("test", dim=32)
        assert e.shape == (32,)


class TestNodeFeatures:
    def test_shape(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="a", token_cost=1.0),
                Node(node_id=1, agent_id="coder", turn_index=1, content="b", token_cost=2.0),
            ]
        )
        feat = build_node_features(g)
        assert feat.shape == (2, node_feature_dim())
        assert feat.shape[0] == g.num_nodes

    def test_empty_graph(self):
        g = WorkflowGraph()
        feat = build_node_features(g)
        assert feat.shape == (0, node_feature_dim())

    def test_with_precomputed_embedding(self):
        g = WorkflowGraph(
            nodes=[
                Node(
                    node_id=0,
                    agent_id="planner",
                    turn_index=0,
                    content="a",
                    token_cost=1.0,
                    embedding=np.ones(64, dtype=np.float32) / 8,
                )
            ]
        )
        feat = build_node_features(g)
        # The embedding portion should be the precomputed one
        assert feat.shape[0] == 1

    def test_compute_embeddings_in_place(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="hello", token_cost=1.0),
            ]
        )
        assert g.nodes[0].embedding is None
        compute_embeddings(g)
        assert g.nodes[0].embedding is not None
        assert g.nodes[0].embedding.shape == (64,)


class TestEdgeFeatures:
    def test_shape(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="a", turn_index=0, content="x", token_cost=1.0),
                Node(node_id=1, agent_id="b", turn_index=1, content="y", token_cost=1.0),
            ],
            edges=[
                Edge(src=0, dst=1, token_cost=3.0),
                Edge(src=0, dst=1, edge_type="feedback", token_cost=1.0),
            ],
        )
        feat = build_edge_features(g)
        assert feat.shape == (2, edge_feature_dim())

    def test_empty(self):
        g = WorkflowGraph()
        feat = build_edge_features(g)
        assert feat.shape == (0, edge_feature_dim())


class TestGraphFeatures:
    def test_values(self):
        g = WorkflowGraph(
            nodes=[
                Node(node_id=0, agent_id="planner", turn_index=0, content="a", token_cost=10.0),
                Node(node_id=1, agent_id="coder", turn_index=1, content="b", token_cost=20.0),
                Node(node_id=2, agent_id="coder", turn_index=2, content="c", token_cost=30.0),
            ],
            edges=[Edge(src=0, dst=1), Edge(src=1, dst=2)],
        )
        feat = build_graph_features(g)
        assert feat.shape == (72,)  # 8 base + 64 task embedding
        assert feat[0] == 2.0  # num_edges
        assert feat[1] == pytest.approx(2.0 / (3 * 2))  # edge_density
        assert feat[2] == __import__("math").log1p(60.0)  # log cost
        assert feat[3] == 3.0  # num_nodes
        assert feat[4] == 0.0  # task_words (no task in metadata)
        assert feat[5] == 1.0  # mean_depth (0->1->2 chain)
        assert feat[6] == 1.0  # num_sources
        assert feat[7] == 1.0  # num_sinks
        assert feat[8:].sum() == 0.0  # task embedding zero (no task)
