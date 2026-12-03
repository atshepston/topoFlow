"""Validation of top-k topology candidates with real LLM runs.

Uses litellm (provider-agnostic) so the LLM backend is swappable.
For initial testing, a locally deployed Qwen3 27B (e.g. via OpenAI-compatible
server) is configured; the provider/model can be changed in config.

The validation function is intentionally a thin wrapper: it takes a
TopologyCandidate, runs the workflow with the modified topology, and returns
a performance score. The actual workflow execution logic is abstracted
behind a `WorkflowRunner` protocol so it can be swapped for the real
benchmark runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from topoflow.search.candidates import TopologyCandidate


class WorkflowRunner(Protocol):
    """Protocol for a workflow runner that executes a workflow graph.

    Implementations:
    - LLMWorkflowRunner: runs the workflow via a real LLM (litellm).
    - MockRunner: returns a deterministic score (for testing).
    """

    def run(self, graph) -> float:
        """Execute the workflow graph and return a performance score in [0, 1]."""
        ...


@dataclass
class LLMConfig:
    """Configuration for the LLM backend (litellm).

    Supply the served model, endpoint, and API key from local configuration.
    """

    model: str = "openai/your-model"
    api_base: str = ""
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 2000
    reasoning_effort: str = "low"


class LLMWorkflowRunner:
    """Workflow runner that uses a real LLM via litellm.

    The actual workflow execution (prompt construction, multi-turn
    orchestration) is a placeholder — the real implementation would
    reconstruct the workflow from the graph and run it. Here we provide
    a minimal single-shot completion to demonstrate the litellm path.
    """

    def __init__(self, config: LLMConfig):
        self.config = config

    def run(self, graph) -> float:
        """Run a workflow and return a performance score.

        Placeholder: sends a single prompt to the LLM and returns a
        heuristic score. The real implementation would orchestrate the
        full multi-agent workflow from the graph structure.
        """
        import litellm

        prompt = self._build_prompt(graph)
        try:
            response = litellm.completion(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                api_base=self.config.api_base,
                api_key=self.config.api_key,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            text = response.choices[0].message.content
            # Placeholder scoring: return a deterministic value based on
            # response length (real impl would evaluate against ground truth).
            return min(1.0, len(text) / 1000.0)
        except Exception as e:
            print(f"LLM run failed: {e}")
            return 0.0

    def _build_prompt(self, graph) -> str:
        """Build a prompt from the workflow graph structure."""
        lines = [f"Task: {graph.task_id}"]
        for n in graph.nodes:
            lines.append(f"  [{n.agent_id} turn {n.turn_index}]: {n.content[:100]}")
        for e in graph.edges:
            lines.append(f"  edge: {e.src} -> {e.dst} ({e.edge_type})")
        return "\n".join(lines)


class MockRunner:
    """Mock workflow runner for testing (no LLM calls).

    Returns a deterministic score based on graph structure so tests
    are reproducible.
    """

    def __init__(self, base_score: float = 0.5):
        self.base_score = base_score

    def run(self, graph) -> float:
        """Return a deterministic score: base + small bonus for more edges."""
        # More edges -> slightly more communication -> slightly higher score
        bonus = min(0.2, graph.num_edges * 0.01)
        return min(1.0, self.base_score + bonus)


def validate_candidates(
    candidates: list[TopologyCandidate],
    runner: WorkflowRunner,
    k: int = 5,
) -> list[TopologyCandidate]:
    """Validate the top-k candidates with real LLM runs.

    Args:
        candidates: List of TopologyCandidate (already scored + sorted).
        runner: A WorkflowRunner (LLMWorkflowRunner or MockRunner).
        k: Number of candidates to validate.

    Returns:
        The candidates with real_score and validated set for the top-k.
    """
    for c in candidates[:k]:
        c.real_score = runner.run(c.graph)
        c.validated = True
    return candidates


def validation_report(
    candidates: list[TopologyCandidate],
    base_graph,
) -> dict:
    """Generate a summary report of the validation.

    Args:
        candidates: Validated candidates.
        base_graph: The base workflow graph (for comparison).

    Returns:
        Dict with summary stats.
    """
    validated = [c for c in candidates if c.validated]
    if not validated:
        return {"num_validated": 0, "base_score": base_graph.performance}

    real_scores = [c.real_score for c in validated]
    surrogate_scores = [c.surrogate_score for c in validated]
    return {
        "num_validated": len(validated),
        "base_score": base_graph.performance,
        "best_real_score": max(real_scores),
        "mean_real_score": sum(real_scores) / len(real_scores),
        "mean_surrogate_score": sum(surrogate_scores) / len(surrogate_scores),
        "improvement": max(real_scores) - base_graph.performance,
        "llm_invocations": len(real_scores),
    }
