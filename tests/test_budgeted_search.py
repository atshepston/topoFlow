"""Budget enforcement and stopping behavior without model calls."""

import copy

import pytest

from topoflow.graph.protocol import Node, WorkflowGraph
from topoflow.search.budgeted import validate_baseline_first


def graph(name, size=1, task="t"):
    return WorkflowGraph(
        nodes=[Node(i, name, i, name, 0) for i in range(size)],
        task_id=task,
        metadata={"task": task},
    )


def test_baseline_success_stops_before_spending_on_alternatives():
    seen = []
    baseline = graph("direct")

    def validate(g):
        seen.append(g)
        return 1.0

    result = validate_baseline_first(baseline, [graph("other", 4)], validate, max_agent_turns=5)
    assert seen == [baseline]
    assert result.best_graph is baseline and result.stopped_on_success
    assert result.reserved_agent_turns == result.validated_workflows == 1


def test_duplicates_are_free_and_unaffordable_candidates_do_not_block_smaller_ones():
    baseline, large, small = graph("direct"), graph("large", 4), graph("small", 2)
    duplicate = copy.deepcopy(baseline)
    duplicate.performance = 1
    duplicate.metadata["outcome"] = "ignored"
    seen = []

    def validate(g):
        seen.append(g)
        return 0.2 if g is baseline else 0.7

    result = validate_baseline_first(
        baseline, [duplicate, large, small], validate, max_agent_turns=3
    )
    assert seen == [baseline, small]
    assert result.best_graph is small and result.best_score == 0.7
    assert result.reserved_agent_turns == 3 and result.validated_workflows == 2
    assert not result.stopped_on_success


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, True, "1"])
def test_invalid_quality_never_becomes_a_search_result(score):
    with pytest.raises(ValueError, match="finite quality"):
        validate_baseline_first(graph("direct"), [], lambda _: score, max_agent_turns=1)


def test_budget_and_task_mismatch_are_rejected_and_validation_errors_propagate():
    with pytest.raises(ValueError, match="complete baseline"):
        validate_baseline_first(graph("direct", 4), [], lambda _: 0, max_agent_turns=1)
    with pytest.raises(ValueError, match="different tasks"):
        validate_baseline_first(
            graph("direct"), [graph("other", task="other")], lambda _: 0, max_agent_turns=2
        )

    def failure(_):
        raise RuntimeError("request failed after reservation")

    with pytest.raises(RuntimeError, match="request failed"):
        validate_baseline_first(graph("direct"), [], failure, max_agent_turns=1)
