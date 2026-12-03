"""Topology search: candidate generation, surrogate scoring, and validation."""

from topoflow.search.candidates import (
    TopologyCandidate,
    generate_add_candidates,
    generate_all_candidates,
    generate_remove_candidates,
)
from topoflow.search.context import ContextBudget, estimate_prompt_tokens, plan_context_budget
from topoflow.search.runner import MultiAgentRunner, plan_workflow, topological_order
from topoflow.search.validate import (
    LLMConfig,
    LLMWorkflowRunner,
    MockRunner,
    WorkflowRunner,
    validate_candidates,
    validation_report,
)

__all__ = [
    "TopologyCandidate",
    "generate_add_candidates",
    "generate_remove_candidates",
    "generate_all_candidates",
    "score_candidates",
    "top_k",
    "search",
    "LLMConfig",
    "LLMWorkflowRunner",
    "MockRunner",
    "WorkflowRunner",
    "validate_candidates",
    "validation_report",
    "MultiAgentRunner",
    "topological_order",
    "plan_workflow",
    "ContextBudget",
    "estimate_prompt_tokens",
    "plan_context_budget",
]


def __getattr__(name):
    # Graph validation and LLM execution do not require the PyTorch runtime.
    if name in {"score_candidates", "top_k", "search"}:
        from importlib import import_module

        return getattr(import_module("topoflow.search.score"), name)
    raise AttributeError(name)
