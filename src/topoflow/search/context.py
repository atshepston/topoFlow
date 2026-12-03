"""Context budget management for multi-agent workflow execution.

The 250k context budget is spread across all agents in a workflow. Each
agent call consumes context = system_prompt + task + upstream_outputs +
expected_output. The budget tracks cumulative usage and enforces limits.

Context sizing for a 16-node FLORA-Bench workflow (250k total):
- System prompts: ~200 tokens each (agent subtask descriptions)
- Task: ~150 tokens (problem statement)
- Upstream outputs: ~400 tokens each (agent responses)
- Expected output: ~500 tokens per agent

Per-agent context (grows with upstream accumulation):
- Agent 1:  200 + 150 + 0    = 350 tokens
- Agent 2:  200 + 150 + 400  = 750 tokens
- Agent 3:  200 + 150 + 800  = 1150 tokens
- ...
- Agent 16: 200 + 150 + 6000 = 6350 tokens

Total ≈ 250k / 16 agents ≈ 15.6k average (well within budget).
Worst case (last agent sees all 15 upstream): ~6.4k tokens.
250k budget supports ~40-60 node workflows before truncation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ContextBudget:
    """Tracks context token usage across a multi-agent workflow.

    Args:
        total: Total context budget in tokens (default 250,000).
    """

    total: int = 250_000
    used: int = 0
    per_agent: dict[int, int] = field(default_factory=dict)

    def remaining(self) -> int:
        return self.total - self.used

    def can_allocate(self, amount: int) -> bool:
        return self.used + amount <= self.total

    def allocate(self, amount: int, agent_id: int) -> bool:
        """Allocate tokens to an agent. Returns False if budget exceeded."""
        if not self.can_allocate(amount):
            return False
        self.used += amount
        self.per_agent[agent_id] = self.per_agent.get(agent_id, 0) + amount
        return True

    def even_split(self, n_agents: int) -> int:
        """Even per-agent allocation (for planning)."""
        return self.total // max(1, n_agents)

    def report(self) -> dict:
        return {
            "total": self.total,
            "used": self.used,
            "remaining": self.remaining(),
            "utilization": self.used / self.total if self.total else 0.0,
            "per_agent": dict(self.per_agent),
            "num_agents": len(self.per_agent),
        }


def estimate_prompt_tokens(
    system_prompt: str,
    task: str,
    upstream_outputs: list[str],
    expected_output: int = 500,
) -> int:
    """Estimate total context tokens for an agent call.

    Args:
        system_prompt: The agent's system prompt (subtask description).
        task: The problem statement.
        upstream_outputs: Outputs from predecessor agents.
        expected_output: Expected output tokens (default 500).

    Returns:
        Estimated total tokens for this agent call.
    """
    # ~4 chars per token
    system_tokens = len(system_prompt) // 4
    task_tokens = len(task) // 4
    upstream_tokens = sum(len(o) // 4 for o in upstream_outputs)
    return system_tokens + task_tokens + upstream_tokens + expected_output


def plan_context_budget(
    graph,
    total_budget: int = 250_000,
    expected_output: int = 500,
) -> dict:
    """Plan context allocation for a workflow graph.

    Estimates per-agent context usage and total budget consumption.

    Args:
        graph: A WorkflowGraph.
        total_budget: Total context budget in tokens.
        expected_output: Expected output tokens per agent.

    Returns:
        Dict with per-agent estimates and total.
    """
    from topoflow.search.runner import topological_order

    order = topological_order(graph)
    task = graph.metadata.get("task", "")
    per_agent = {}
    upstream_count = {}

    for node_id in order:
        node = graph.node_by_id(node_id)
        # Count predecessors
        preds = [e.src for e in graph.edges if e.dst == node_id]
        upstream_outputs = [
            "x" * expected_output  # placeholder for estimation
            for _ in preds
        ]
        tokens = estimate_prompt_tokens(
            node.content or "",
            task,
            upstream_outputs,
            expected_output,
        )
        per_agent[node_id] = tokens
        upstream_count[node_id] = len(preds)

    total_estimated = sum(per_agent.values())
    return {
        "total_budget": total_budget,
        "total_estimated": total_estimated,
        "utilization": total_estimated / total_budget if total_budget else 0.0,
        "num_agents": len(order),
        "per_agent": per_agent,
        "max_agent_context": max(per_agent.values()) if per_agent else 0,
        "fits": total_estimated <= total_budget,
        "upstream_counts": upstream_count,
    }
