"""Unified graph protocol for agentic workflow execution graphs.

This module defines the core data model:
- Node: an agent-turn (one LLM invocation by one agent)
- Edge: a message/dependency between two agent-turns
- WorkflowGraph: a directed graph of nodes + edges with features

The design is framework-agnostic (pydantic) so it can be serialized,
inspected, and converted to PyTorch Geometric for training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Node:
    """A single agent-turn: one LLM invocation by one agent.

    Attributes:
        node_id: Unique identifier within the workflow graph.
        agent_id: Which agent this turn belongs to (e.g. "planner", "coder").
        turn_index: Position of this turn in the workflow (0-indexed).
        content: The text content of the turn (prompt or response).
        token_cost: Number of tokens consumed by this turn.
        embedding: Precomputed content embedding (optional, computed later).
    """

    node_id: int
    agent_id: str
    turn_index: int
    content: str
    token_cost: float
    embedding: np.ndarray | None = None

    def __repr__(self) -> str:
        return (
            f"Node(id={self.node_id}, agent={self.agent_id!r}, "
            f"turn={self.turn_index}, cost={self.token_cost:.1f})"
        )


@dataclass
class Edge:
    """A message/dependency between two agent-turns.

    Attributes:
        src: Source node id (sender).
        dst: Destination node id (receiver).
        edge_type: Kind of dependency ("message", "dependency", "feedback").
        token_cost: Tokens consumed by the message.
        content: The message content (optional).
    """

    src: int
    dst: int
    edge_type: str = "message"
    token_cost: float = 0.0
    content: str = ""

    def __repr__(self) -> str:
        return f"Edge({self.src} -> {self.dst}, type={self.edge_type!r})"


@dataclass
class WorkflowGraph:
    """A directed graph representing one agentic workflow execution.

    Attributes:
        nodes: List of agent-turn nodes.
        edges: List of message/dependency edges.
        task_id: Identifier for the task this workflow was run on.
        task_domain: Domain of the task ("coding", "math", "reasoning").
        performance: Ground-truth performance metric (accuracy, pass/fail).
        label: Binary label (1 = pass, 0 = fail) for classification.
        metadata: Arbitrary extra fields.
    """

    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    task_id: str = ""
    task_domain: str = "reasoning"
    performance: float = 0.0
    label: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    # ---- Convenience accessors ----

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def total_token_cost(self) -> float:
        return sum(n.token_cost for n in self.nodes)

    @property
    def num_agents(self) -> int:
        return len({n.agent_id for n in self.nodes})

    def node_by_id(self, node_id: int) -> Node:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        raise KeyError(f"Node {node_id} not found")

    def neighbors(self, node_id: int) -> list[int]:
        """Out-neighbors of a node (edges it sends to)."""
        return [e.dst for e in self.edges if e.src == node_id]

    def has_edge(self, src: int, dst: int) -> bool:
        return any(e.src == src and e.dst == dst for e in self.edges)

    def __repr__(self) -> str:
        return (
            f"WorkflowGraph(task={self.task_id!r}, nodes={self.num_nodes}, "
            f"edges={self.num_edges}, perf={self.performance:.3f}, "
            f"label={self.label})"
        )


def empty_graph() -> WorkflowGraph:
    """Create an empty workflow graph."""
    return WorkflowGraph()


def single_node_graph(
    agent_id: str = "agent", content: str = "", cost: float = 1.0
) -> WorkflowGraph:
    """Create a trivial single-node graph (useful for tests)."""
    return WorkflowGraph(
        nodes=[Node(node_id=0, agent_id=agent_id, turn_index=0, content=content, token_cost=cost)],
        task_id="test",
        performance=1.0,
        label=1,
    )
