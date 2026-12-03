"""Topology search: candidate generation, surrogate scoring, and validation.

The core idea: use the trained GNN predictor as a cheap surrogate objective
over communication-topology candidates. We generate candidate topologies by
adding/removing edges, score them with the predictor, and validate only the
top-k with real LLM runs.

Pipeline:
1. candidates.py: generate edge add/remove candidates
2. score.py: score candidates with the predictor
3. validate.py: validate top-k with real LLM runs (litellm, swappable)
"""

from __future__ import annotations

from dataclasses import dataclass

from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.graph.topology import topological_order


@dataclass
class TopologyCandidate:
    """A candidate topology: a modified version of a base workflow graph.

    Attributes:
        base_task_id: The task id of the base graph.
        operation: "add" or "remove".
        edge: The edge being added or removed.
        graph: The resulting workflow graph.
        surrogate_score: Score from the predictor (filled in later).
        real_score: Score from a real LLM run (filled in later).
        validated: Whether this candidate was validated with a real LLM run.
    """

    base_task_id: str
    operation: str
    edge: Edge
    graph: WorkflowGraph
    surrogate_score: float = float("nan")
    real_score: float = float("nan")
    validated: bool = False

    def __repr__(self) -> str:
        return (
            f"TopologyCandidate(task={self.base_task_id!r}, op={self.operation!r}, "
            f"edge={self.edge.src}->{self.edge.dst}, surrogate={self.surrogate_score:.3f})"
        )


def generate_add_candidates(graph: WorkflowGraph) -> list[TopologyCandidate]:
    """Generate candidates by adding a single edge between non-adjacent nodes.

    For every pair of nodes (i, j) where i != j and there is no edge i->j,
    create a candidate with that edge added.

    Args:
        graph: The base workflow graph.

    Returns:
        List of TopologyCandidate with operation="add".
    """
    candidates = []
    topological_order(graph)
    node_ids = [node.node_id for node in graph.nodes]
    for i in node_ids:
        for j in node_ids:
            if i == j:
                continue
            if graph.has_edge(i, j):
                continue
            # Add edge i -> j
            new_graph = _clone_graph(graph)
            new_graph.edges.append(Edge(src=i, dst=j, edge_type="dependency"))
            try:
                topological_order(new_graph)
            except ValueError:
                continue
            candidates.append(
                TopologyCandidate(
                    base_task_id=graph.task_id,
                    operation="add",
                    edge=Edge(src=i, dst=j),
                    graph=new_graph,
                )
            )
    return candidates


def generate_remove_candidates(graph: WorkflowGraph) -> list[TopologyCandidate]:
    """Generate candidates by removing a single edge.

    For every edge in the graph, create a candidate with that edge removed.

    Args:
        graph: The base workflow graph.

    Returns:
        List of TopologyCandidate with operation="remove".
    """
    topological_order(graph)
    candidates = []
    for e in graph.edges:
        new_graph = _clone_graph(graph)
        new_graph.edges = [x for x in new_graph.edges if not (x.src == e.src and x.dst == e.dst)]
        candidates.append(
            TopologyCandidate(
                base_task_id=graph.task_id,
                operation="remove",
                edge=e,
                graph=new_graph,
            )
        )
    return candidates


def generate_all_candidates(graph: WorkflowGraph) -> list[TopologyCandidate]:
    """Generate all add and remove candidates for a graph."""
    return generate_add_candidates(graph) + generate_remove_candidates(graph)


def _clone_graph(graph: WorkflowGraph) -> WorkflowGraph:
    """Create a deep copy of a WorkflowGraph (nodes shared, edges copied)."""
    new_nodes = [
        Node(
            node_id=n.node_id,
            agent_id=n.agent_id,
            turn_index=n.turn_index,
            content=n.content,
            token_cost=n.token_cost,
            embedding=n.embedding,
        )
        for n in graph.nodes
    ]
    new_edges = [
        Edge(
            src=e.src, dst=e.dst, edge_type=e.edge_type, token_cost=e.token_cost, content=e.content
        )
        for e in graph.edges
    ]
    return WorkflowGraph(
        nodes=new_nodes,
        edges=new_edges,
        task_id=graph.task_id,
        task_domain=graph.task_domain,
        performance=graph.performance,
        label=graph.label,
        metadata=dict(graph.metadata),
    )
