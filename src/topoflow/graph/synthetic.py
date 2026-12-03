"""Synthetic workflow graph generation for testing and development.

Before FLORA-Bench data is available, we generate synthetic workflow graphs
with realistic structure (multi-agent, directed, with performance labels)
to develop and test the pipeline end-to-end.

The synthetic generator creates graphs where performance is a function of
graph structure (num edges, connectivity, agent diversity) so that the
GNN has something real to learn.
"""

from __future__ import annotations

import random

from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def generate_synthetic_graph(
    num_agents: int = 3,
    turns_per_agent: int = 2,
    edge_prob: float = 0.4,
    task_id: str = "",
    rng: random.Random | None = None,
) -> WorkflowGraph:
    """Generate a single synthetic workflow graph.

    The graph structure is:
    - num_agents * turns_per_agent nodes (one per agent-turn)
    - Random edges between agents (respecting turn order: an edge can only
      go from an earlier turn to a later turn)
    - Performance is a function of connectivity + agent diversity

    Args:
        num_agents: Number of distinct agents.
        turns_per_agent: Number of turns per agent.
        edge_prob: Probability of an edge between any valid pair.
        task_id: Task identifier.
        rng: Random number generator (for reproducibility).

    Returns:
        A WorkflowGraph with performance label.
    """
    if rng is None:
        rng = random.Random()

    agent_names = ["planner", "coder", "reviewer", "critic", "coordinator", "user"]
    agents = rng.sample(agent_names, num_agents)

    nodes = []
    for a, agent in enumerate(agents):
        for t in range(turns_per_agent):
            turn_index = a * turns_per_agent + t
            nodes.append(
                Node(
                    node_id=turn_index,
                    agent_id=agent,
                    turn_index=turn_index,
                    content=f"{agent} turn {t} content",
                    token_cost=rng.uniform(10.0, 100.0),
                )
            )

    # Generate edges: only from earlier turn to later turn
    edges = []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i == j:
                continue
            if nodes[i].turn_index >= nodes[j].turn_index:
                continue
            if rng.random() < edge_prob:
                edges.append(
                    Edge(
                        src=i,
                        dst=j,
                        edge_type=rng.choice(["message", "dependency", "feedback"]),
                        token_cost=rng.uniform(5.0, 50.0),
                    )
                )

    # Performance: function of connectivity + agent diversity
    # More edges (communication) -> higher performance, up to a point
    # More agents -> higher performance
    n = len(nodes)
    max_edges = n * (n - 1) // 2
    connectivity = len(edges) / max_edges if max_edges > 0 else 0.0
    diversity = num_agents / 6.0  # normalize by max agents
    # Performance = 0.4 * connectivity + 0.3 * diversity + noise
    noise = rng.gauss(0, 0.05)
    performance = max(0.0, min(1.0, 0.4 * connectivity + 0.3 * diversity + noise))
    label = 1 if performance > 0.5 else 0

    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=task_id or f"synthetic_{len(nodes)}n_{len(edges)}e",
        task_domain=rng.choice(["coding", "math", "reasoning"]),
        performance=performance,
        label=label,
        metadata={
            "task": (
                f"Synthetic task {task_id}: implement a "
                f"{rng.choice(['sorting', 'parsing', 'scoring', 'routing'])} "
                f"function with {rng.randint(2, 8)} constraints"
            )
        },
    )


def generate_synthetic_dataset(
    num_graphs: int = 100,
    num_agents: int = 3,
    turns_per_agent: int = 2,
    edge_prob: float = 0.4,
    seed: int = 42,
) -> list[WorkflowGraph]:
    """Generate a synthetic dataset of workflow graphs.

    Args:
        num_graphs: Number of graphs to generate.
        num_agents: Number of agents per graph.
        turns_per_agent: Turns per agent.
        edge_prob: Edge probability.
        seed: Random seed.

    Returns:
        List of WorkflowGraphs.
    """
    rng = random.Random(seed)
    graphs = []
    for i in range(num_graphs):
        # Vary the parameters for diversity
        na = rng.randint(2, min(num_agents + 2, 6))
        tp = rng.randint(1, turns_per_agent + 1)
        ep = rng.uniform(0.2, 0.6)
        g = generate_synthetic_graph(
            num_agents=na,
            turns_per_agent=tp,
            edge_prob=ep,
            task_id=f"synthetic_{i}",
            rng=rng,
        )
        graphs.append(g)
    return graphs
