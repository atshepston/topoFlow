"""Graph validation and stable identities shared by search and experiments."""

import hashlib
import json
from collections import deque

from topoflow.graph.protocol import WorkflowGraph


def topological_order(graph: WorkflowGraph) -> list[int]:
    ids = [n.node_id for n in graph.nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Node IDs must be unique")
    degree = dict.fromkeys(ids, 0)
    adjacent = {i: [] for i in ids}
    pairs = set()
    for edge in graph.edges:
        if edge.src not in degree or edge.dst not in degree:
            raise ValueError("Edge references an unknown node")
        if (edge.src, edge.dst) in pairs:
            raise ValueError("Duplicate directed edge")
        pairs.add((edge.src, edge.dst))
        adjacent[edge.src].append(edge.dst)
        degree[edge.dst] += 1
    queue = deque(i for i in ids if degree[i] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for neighbor in adjacent[node]:
            degree[neighbor] -= 1
            if degree[neighbor] == 0:
                queue.append(neighbor)
    if len(order) != len(ids):
        raise ValueError("Workflow must be a DAG; cycles cannot be executed")
    return order


def topology_key(graph: WorkflowGraph) -> str:
    """Identity of communication structure, independent of labels and names."""
    value = [sorted(n.node_id for n in graph.nodes), sorted((e.src, e.dst) for e in graph.edges)]
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def unique_topologies(graphs: list[WorkflowGraph]) -> list[WorkflowGraph]:
    result, seen = [], set()
    for graph in graphs:
        topological_order(graph)
        key = topology_key(graph)
        if key not in seen:
            result.append(graph)
            seen.add(key)
    return result
