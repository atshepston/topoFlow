"""Real multi-agent workflow runner.

Executes a workflow graph by running each agent in topological order,
feeding each agent the outputs of its predecessors (upstream context).
Context usage is tracked against a 250k budget spread across all agents.

Architecture:
- Topological order: agents run in dependency order (predecessors first).
- Upstream context: each agent receives the outputs of its predecessors.
- Context budget: 250k total, tracked per-agent, truncation when exceeded.
- Scoring: configurable (length-based, ground-truth, or custom).

Context sizing for 250k budget (16-node FLORA-Bench workflow):
- Per-agent: system_prompt (~200) + task (~150) + upstream (grows) + output (~500)
- Last agent (sees all 15 upstream): ~6.4k tokens
- Total: ~250k / 16 ≈ 15.6k average → fits comfortably
- 250k supports ~40-60 node workflows before truncation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from topoflow.graph.topology import topological_order
from topoflow.search.context import ContextBudget, estimate_prompt_tokens, plan_context_budget
from topoflow.search.validate import LLMConfig


class JudgeScorer:
    """Strict quality scorer retaining the judge response and actual usage."""

    def __init__(self, config: LLMConfig, task: str):
        self.config, self.task = config, task
        self.last_result: dict = {}

    def __call__(self, outputs: str | list[str]) -> float:
        import json
        import math

        import litellm

        self.last_result = {}
        if isinstance(outputs, str):
            outputs = [outputs]
        combined = "\n\n".join(f"[Agent {i}]: {o}" for i, o in enumerate(outputs) if o)
        if not combined:
            raise ValueError("Cannot judge an empty workflow")
        prompt = (
            f"Task: {self.task}\n\nComplete solution (all agent outputs):\n{combined}\n\n"
            "Rate correctness, completeness, and relevance from 0 to 1. "
            'Reply ONLY with JSON: {"score": 0.0, "reason": "one sentence, at most 25 words"}.'
        )
        response = litellm.completion(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            api_base=self.config.api_base,
            api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_tokens=512,
            extra_body={"reasoning_effort": "none"},
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "workflow_score",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                            "reason": {"type": "string", "maxLength": 240},
                        },
                        "required": ["score", "reason"],
                        "additionalProperties": False,
                    },
                },
            },
        )
        raw = response.choices[0].message.content or ""
        self.last_result = {"response": raw, "usage": response_usage(response)}
        parsed = json.loads(raw)
        score = parsed["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("Judge score must be numeric")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Judge score must be in [0, 1]")
        self.last_result.update(parsed)
        return float(score)


def llm_judge_scorer(config: LLMConfig, task: str) -> JudgeScorer:
    return JudgeScorer(config, task)


def response_usage(response) -> dict:
    usage = getattr(response, "usage", None)
    return {
        key: getattr(usage, key, None)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


class _DummyBudget:
    """No-op budget for when budget tracking is disabled."""

    total = float("inf")
    used = 0

    def allocate(self, amount: int, agent_id: int) -> bool:
        self.used += amount
        return True

    def remaining(self) -> float:
        return float("inf")


@dataclass
class AgentResult:
    """Result of a single agent execution."""

    node_id: int
    output: str
    tokens_used: int | None
    tokens_allocated: int
    truncated: bool = False
    error: str | None = None
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass
class WorkflowResult:
    """Result of a full workflow execution."""

    task_id: str
    score: float
    agent_results: list[AgentResult] = field(default_factory=list)
    budget: ContextBudget | None = None
    total_tokens: int | None = None
    num_agents: int = 0
    truncated_agents: int = 0
    error: str | None = None

    judge_result: dict = field(default_factory=dict)

    def report(self) -> dict:
        return {
            "task_id": self.task_id,
            "score": self.score,
            "num_agents": self.num_agents,
            "total_tokens": self.total_tokens,
            "truncated_agents": self.truncated_agents,
            "budget": self.budget.report() if self.budget else None,
            "error": self.error,
        }


class MultiAgentRunner:
    """Real multi-agent workflow runner.

    Executes a workflow graph by running each agent in topological order,
    feeding each agent the outputs of its predecessors. Context usage is
    tracked against a configurable budget.

    Args:
        config: LLM configuration (litellm).
        total_budget: Total context budget in tokens (default 250,000).
        expected_output: Expected output tokens per agent (default 500).
        scorer: Scoring function (final_output -> float in [0,1]).
        max_context_per_agent: Max tokens per agent call (default 10,000).
        track_budget: Whether to track context budget (default True).
    """

    def __init__(
        self,
        config: LLMConfig,
        total_budget: int = 250_000,
        expected_output: int = 500,
        scorer: Callable[[str | list[str]], float] | None = None,
        max_context_per_agent: int = 10_000,
        track_budget: bool = True,
    ):
        self.config = config
        self.total_budget = total_budget
        self.expected_output = expected_output
        self.scorer = scorer or self._default_scorer
        self.max_context_per_agent = max_context_per_agent
        self.track_budget = track_budget

    def _default_scorer(self, final_output: str | list[str]) -> float:
        """Default scorer: length-based (proxy for output quality)."""
        if isinstance(final_output, list):
            text = "\n".join(final_output)
        else:
            text = final_output
        return min(1.0, len(text) / 1000.0)

    def run(self, graph) -> float:
        """Execute the workflow graph and return a performance score.

        Args:
            graph: A WorkflowGraph.

        Returns:
            Performance score in [0, 1].
        """
        result = self.run_full(graph)
        if result.error:
            raise RuntimeError(result.error)
        return result.score

    def run_full(self, graph) -> WorkflowResult:
        """Execute the workflow and return a full result with details.

        Args:
            graph: A WorkflowGraph.

        Returns:
            WorkflowResult with agent results, budget, and score.
        """

        order = topological_order(graph)
        budget = ContextBudget(self.total_budget) if self.track_budget else _DummyBudget()
        outputs: dict[int, str] = {}
        results: list[AgentResult] = []
        task = graph.metadata.get("task", "")

        for node_id in order:
            import logging

            logging.getLogger(__name__).info("Executing %s agent %s", graph.task_id, node_id)
            node = graph.node_by_id(node_id)
            preds = [e.src for e in graph.edges if e.dst == node_id]
            upstream_outputs = [outputs.get(p, "") for p in preds]

            prompt_tokens = estimate_prompt_tokens(
                node.content or "",
                task,
                upstream_outputs,
                self.config.max_tokens,
            )
            truncated = prompt_tokens > self.max_context_per_agent
            if truncated:
                overhead = estimate_prompt_tokens(
                    node.content or "", task, [], self.config.max_tokens
                )
                upstream_outputs = self._truncate_upstream(
                    upstream_outputs,
                    max(0, self.max_context_per_agent - overhead),
                )
                prompt_tokens = estimate_prompt_tokens(
                    node.content or "",
                    task,
                    upstream_outputs,
                    self.config.max_tokens,
                )
            if prompt_tokens > self.max_context_per_agent or not budget.allocate(
                prompt_tokens, node_id
            ):
                results.append(
                    AgentResult(
                        node_id=node_id,
                        output="",
                        tokens_used=0,
                        tokens_allocated=prompt_tokens,
                        truncated=True,
                        error="budget_exceeded",
                    )
                )
                break

            prompt = self._build_prompt(node, task, upstream_outputs)
            try:
                response = self._call_llm(node, prompt)
                output = response.choices[0].message.content or ""
                if not output.strip():
                    raise ValueError("Agent returned empty content")
                outputs[node_id] = output
                results.append(
                    AgentResult(
                        node_id=node_id,
                        output=output,
                        tokens_used=response_usage(response)["total_tokens"],
                        tokens_allocated=prompt_tokens,
                        truncated=truncated,
                        usage=response_usage(response),
                        finish_reason=getattr(response.choices[0], "finish_reason", None),
                    )
                )
            except Exception as e:
                outputs[node_id] = ""
                results.append(
                    AgentResult(
                        node_id=node_id,
                        output="",
                        tokens_used=0,
                        tokens_allocated=prompt_tokens,
                        truncated=truncated,
                        error=str(e),
                    )
                )

        all_outputs = [outputs.get(nid, "") for nid in order]
        errors = [r.error for r in results if r.error]
        score = float("nan")
        judge_result = {}
        if not errors:
            try:
                score = self.scorer(all_outputs)
            except Exception as exc:
                errors.append(f"judge_failed: {exc}")
            judge_result = dict(getattr(self.scorer, "last_result", {}))
        usage_values = [r.tokens_used for r in results]
        if judge_result:
            usage_values.append(judge_result.get("usage", {}).get("total_tokens"))
        total_tokens = sum(usage_values) if all(v is not None for v in usage_values) else None
        return WorkflowResult(
            task_id=graph.task_id,
            score=score,
            agent_results=results,
            budget=budget if isinstance(budget, ContextBudget) else None,
            total_tokens=total_tokens,
            num_agents=len(order),
            truncated_agents=sum(1 for r in results if r.truncated or r.finish_reason == "length"),
            error="; ".join(errors) if errors else None,
            judge_result=judge_result,
        )

    def _call_llm(self, node, prompt: str):
        """Call the LLM for one agent. Shared by run() and run_full().

        Uses reasoning_effort (low for reproducibility) and handles
        reasoning models where content may be None (all tokens went
        to reasoning).
        """
        import litellm

        kwargs = dict(
            model=self.config.model,
            messages=[
                {"role": "system", "content": node.content or "You are an agent."},
                {"role": "user", "content": prompt},
            ],
            api_base=self.config.api_base,
            api_key=self.config.api_key,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        if self.config.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.config.reasoning_effort}
        return litellm.completion(**kwargs)

    def _build_prompt(self, node, task: str, upstream_outputs: list[str]) -> str:
        """Build the prompt for an agent.

        Args:
            node: The agent's Node.
            task: The problem statement.
            upstream_outputs: Outputs from predecessor agents.

        Returns:
            The prompt string.
        """
        parts = [f"Task: {task}"]
        if upstream_outputs:
            parts.append("\nUpstream outputs:")
            for i, out in enumerate(upstream_outputs):
                parts.append(f"  [Agent {i}]: {out}")
        parts.append("\nPlease complete your subtask based on the above context.")
        return "\n".join(parts)

    def _truncate_upstream(self, upstream_outputs: list[str], max_tokens: int) -> list[str]:
        """Truncate upstream outputs to fit within max_tokens.

        Distributes the token budget across all outputs proportionally so
        every output is present (most recent get priority). Returns the
        same number of outputs, each truncated to fit.

        Args:
            upstream_outputs: List of upstream output strings.
            max_tokens: Max tokens for the upstream section.

        Returns:
            List of upstream outputs, truncated to fit within max_tokens.
        """
        max_chars = max_tokens * 4  # ~4 chars per token
        total_chars = sum(len(o) for o in upstream_outputs)
        if total_chars <= max_chars:
            return upstream_outputs
        # Distribute budget across all outputs (proportional, min 1 char each)
        n = len(upstream_outputs)
        if n == 0:
            return []
        per = max_chars // n
        truncated = []
        for out in upstream_outputs:
            if len(out) <= per:
                truncated.append(out)
            else:
                truncated.append(out[:per])
        return truncated


def plan_workflow(graph, total_budget: int = 250_000, expected_output: int = 500) -> dict:
    """Plan context budget for a workflow graph.

    Args:
        graph: A WorkflowGraph.
        total_budget: Total context budget in tokens.
        expected_output: Expected output tokens per agent.

    Returns:
        Dict with per-agent estimates and total.
    """
    return plan_context_budget(graph, total_budget, expected_output)
