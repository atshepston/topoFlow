"""Topology generation for the topology-varied experiment.

Given a fixed set of nodes (agents), we generate a variety of valid DAG
topologies (edge structures) that vary in connectivity. This lets us study
how topology affects workflow performance — the core claim of the project.

All generated topologies are guaranteed to be DAGs (topologically sortable)
so the multi-agent runner can execute them.
"""

from __future__ import annotations

import random

from topoflow.graph.protocol import Edge, WorkflowGraph
from topoflow.graph.topology import unique_topologies


def _is_dag(nodes: list[int], edges: list[tuple[int, int]]) -> bool:
    """Check if a graph is a DAG (no cycles) using Kahn's algorithm."""
    if not nodes:
        return True
    in_deg = {n: 0 for n in nodes}
    adj = {n: [] for n in nodes}
    for s, d in edges:
        adj[s].append(d)
        in_deg[d] += 1
    queue = [n for n in nodes if in_deg[n] == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for nb in adj[node]:
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                queue.append(nb)
    return visited == len(nodes)


def generate_chain(nodes: list[int], rng: random.Random) -> list[Edge]:
    """Generate a linear chain topology: 0 -> 1 -> 2 -> ... -> N-1."""
    return [
        Edge(src=nodes[i], dst=nodes[i + 1], edge_type="dependency") for i in range(len(nodes) - 1)
    ]


def generate_star(nodes: list[int], rng: random.Random) -> list[Edge]:
    """Generate a star topology: node 0 is a hub, all others connect to it."""
    edges = []
    for i in range(1, len(nodes)):
        edges.append(Edge(src=nodes[0], dst=nodes[i], edge_type="dependency"))
    return edges


def generate_layered(nodes: list[int], rng: random.Random, num_layers: int = 4) -> list[Edge]:
    """Generate a layered topology: nodes divided into layers, edges between adjacent layers."""
    n = len(nodes)
    layer_size = n // num_layers
    edges = []
    for layer in range(num_layers - 1):
        start = layer * layer_size
        end = min((layer + 1) * layer_size, n)
        next_start = (layer + 1) * layer_size
        next_end = min((layer + 2) * layer_size, n)
        for i in range(start, end):
            for j in range(next_start, next_end):
                if rng.random() < 0.5:
                    edges.append(Edge(src=nodes[i], dst=nodes[j], edge_type="dependency"))
    return edges


def generate_random_dag(nodes: list[int], rng: random.Random, edge_prob: float) -> list[Edge]:
    """Generate a random DAG with a given edge probability.

    Only edges from lower-indexed to higher-indexed nodes are considered
    (guarantees DAG).
    """
    edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if rng.random() < edge_prob:
                edges.append(Edge(src=nodes[i], dst=nodes[j], edge_type="dependency"))
    return edges


def generate_topologies(
    base_graph: WorkflowGraph,
    num_random: int = 5,
    edge_probs: list[float] | None = None,
    seed: int = 42,
) -> list[WorkflowGraph]:
    """Generate a variety of topologies for a fixed set of nodes.

    Args:
        base_graph: The base graph (provides the nodes).
        num_random: Number of random DAG topologies to generate.
        edge_probs: Edge probabilities for the random topologies.
        seed: Random seed.

    Returns:
        List of WorkflowGraphs with the same nodes but different topologies.
    """
    if edge_probs is None:
        edge_probs = [0.1, 0.2, 0.3, 0.4, 0.5]
    if num_random < 0:
        raise ValueError("num_random must be nonnegative")
    rng = random.Random(seed)
    node_ids = [n.node_id for n in base_graph.nodes]

    topologies = []

    # 1. Original topology
    topologies.append(_make_graph(base_graph, list(base_graph.edges), "base"))

    # 2. Chain
    chain_edges = generate_chain(node_ids, rng)
    topologies.append(_make_graph(base_graph, chain_edges, "chain"))

    # 3. Star
    star_edges = generate_star(node_ids, rng)
    topologies.append(_make_graph(base_graph, star_edges, "star"))

    # 4. Layered
    layered_edges = generate_layered(node_ids, rng, num_layers=4)
    topologies.append(_make_graph(base_graph, layered_edges, "layered"))

    # 5. Random DAGs with varying edge density
    for prob in edge_probs[:num_random]:
        edges = generate_random_dag(node_ids, rng, prob)
        topologies.append(_make_graph(base_graph, edges, f"random_{prob}"))

    return unique_topologies(topologies)


def _make_graph(base: WorkflowGraph, edges: list[Edge], name: str) -> WorkflowGraph:
    """Create a new graph with the same nodes but different edges."""
    return WorkflowGraph(
        nodes=base.nodes,
        edges=edges,
        task_id=base.task_id,
        task_domain=base.task_domain,
        performance=0.0,
        label=0,
        metadata=dict(base.metadata, topology_name=name),
    )


def topology_summary(topologies: list[WorkflowGraph]) -> dict:
    """Summarize a list of topologies."""
    return {
        "num_topologies": len(topologies),
        "num_edges": [g.num_edges for g in topologies],
        "names": [g.metadata.get("topology_name", "unknown") for g in topologies],
    }
