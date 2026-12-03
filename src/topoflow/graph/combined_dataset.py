"""Combined dataset builder: FLORA-Bench + complex task results.

Combines two sources of training data:
1. FLORA-Bench: real execution graphs with ground-truth 0/1 labels (500+ graphs).
2. Complex task results: LLM-judged scores for role-based topologies
   (10 tasks × 9 topologies = 90 graphs).

The combined dataset gives the GNN both:
- Real-world distribution (FLORA-Bench)
- Topology-sensitive signal (complex tasks where topology matters)

This is the key to improving the GNN predictor: FLORA-Bench provides volume,
complex tasks provide the topology signal.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from topoflow.graph.protocol import WorkflowGraph


@dataclass
class CombinedDataset:
    """Combined FLORA-Bench + complex task dataset."""

    flora_graphs: list[WorkflowGraph]
    complex_graphs: list[WorkflowGraph]
    total: int = 0

    def __post_init__(self):
        self.total = len(self.flora_graphs) + len(self.complex_graphs)

    def all_graphs(self) -> list[WorkflowGraph]:
        return self.flora_graphs + self.complex_graphs

    def stats(self) -> dict:
        """Summary statistics of the combined dataset."""
        all_g = self.all_graphs()
        scores = [g.performance for g in all_g]
        return {
            "total": self.total,
            "flora": len(self.flora_graphs),
            "complex": len(self.complex_graphs),
            "mean_score": sum(scores) / len(scores) if scores else 0,
            "min_score": min(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "score_std": (sum((s - sum(scores) / len(scores)) ** 2 for s in scores) / len(scores))
            ** 0.5
            if scores
            else 0,
        }


def load_complex_task_results(
    results_dir: str = "results",
    max_graphs: int = 100,
) -> list[WorkflowGraph]:
    """Load complex task results from JSON files.

    Each complex task experiment produces a JSON file with topology results.
    This function parses them into WorkflowGraphs with performance scores.

    Args:
        results_dir: Directory containing result JSON files.
        max_graphs: Maximum number of graphs to load.

    Returns:
        List of WorkflowGraphs with performance scores.
    """
    graphs = []
    if not os.path.isdir(results_dir):
        return graphs

    for fname in sorted(os.listdir(results_dir)):
        if not fname.endswith(".json"):
            continue
        path = os.path.join(results_dir, fname)
        try:
            with open(path) as f:
                data = json.load(f)
            for entry in data.get("topologies", []):
                g = entry.get("graph")
                if g is None:
                    continue
                graphs.append(g)
                if len(graphs) >= max_graphs:
                    return graphs
        except (json.JSONDecodeError, KeyError):
            continue

    return graphs


def build_combined_dataset(
    flora_graphs: list[WorkflowGraph],
    complex_graphs: list[WorkflowGraph],
) -> CombinedDataset:
    """Build a combined dataset from FLORA-Bench and complex task graphs.

    Args:
        flora_graphs: FLORA-Bench graphs (real execution graphs).
        complex_graphs: Complex task graphs (LLM-judged scores).

    Returns:
        CombinedDataset with all graphs.
    """
    return CombinedDataset(flora_graphs=flora_graphs, complex_graphs=complex_graphs)


def save_complex_task_results(
    results: dict,
    output_dir: str = "results",
    task_id: str = "complex_task",
) -> str:
    """Save complex task experiment results to a JSON file.

    Args:
        results: Dict from run_topology_experiment (topologies, results, etc.).
        output_dir: Directory to save the file.
        task_id: Task identifier (used in filename).

    Returns:
        Path to the saved JSON file.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{task_id}.json")

    # Convert WorkflowGraphs to serializable dicts
    serializable = {
        "task_id": task_id,
        "elapsed": results.get("elapsed", 0),
        "base_task": results.get("base_task", ""),
        "topologies": [],
        "results": results.get("results", []),
    }

    for topo in results.get("topologies", []):
        serializable["topologies"].append(
            {
                "graph": _graph_to_dict(topo),
                "name": topo.metadata.get("topology_name", "?"),
                "edges": topo.num_edges,
                "score": topo.performance,
            }
        )

    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    return path


def _graph_to_dict(g: WorkflowGraph) -> dict:
    """Convert a WorkflowGraph to a serializable dict."""
    return {
        "nodes": [
            {
                "node_id": n.node_id,
                "agent_id": n.agent_id,
                "turn_index": n.turn_index,
                "content": n.content,
                "token_cost": n.token_cost,
            }
            for n in g.nodes
        ],
        "edges": [
            {
                "src": e.src,
                "dst": e.dst,
                "edge_type": e.edge_type,
                "token_cost": e.token_cost,
            }
            for e in g.edges
        ],
        "task_id": g.task_id,
        "task_domain": g.task_domain,
        "performance": g.performance,
        "label": g.label,
        "metadata": g.metadata,
    }


def _dict_to_graph(d: dict) -> WorkflowGraph:
    """Convert a dict to a WorkflowGraph."""
    from topoflow.graph.protocol import Edge, Node

    nodes = [
        Node(
            node_id=n["node_id"],
            agent_id=n["agent_id"],
            turn_index=n["turn_index"],
            content=n["content"],
            token_cost=n["token_cost"],
        )
        for n in d["nodes"]
    ]
    edges = [
        Edge(
            src=e["src"],
            dst=e["dst"],
            edge_type=e["edge_type"],
            token_cost=e["token_cost"],
        )
        for e in d["edges"]
    ]
    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=d["task_id"],
        task_domain=d["task_domain"],
        performance=d["performance"],
        label=d["label"],
        metadata=d["metadata"],
    )


def load_serialized_graphs(path: str) -> list[WorkflowGraph]:
    """Load WorkflowGraphs from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    graphs = []
    for entry in data.get("topologies", []):
        g = entry.get("graph")
        if g is not None:
            graphs.append(_dict_to_graph(g))
    return graphs
