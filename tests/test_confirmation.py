"""Confirmation contracts, fixed controls, and paired uncertainty boundaries."""

import numpy as np
import pytest

from scripts.confirmation_4b import choose_fixed, make_plan
from scripts.confirmation_analysis import paired_interval
from topoflow.experiments.confirmation_contracts import (
    contracts,
    crossing_oracle,
    flow_oracle,
    game_oracle,
    partition_oracle,
    quorum_oracle,
    superstring_oracle,
)


def test_confirmation_oracles_cover_distinctive_semantics():
    assert flow_oracle(2, [(0, 1, 1, -3), (1, 0, 1, -4)], 0, 1, 0) == -7
    assert flow_oracle(2, [(0, 0, 2, -4)], 0, 1, 0) == -8
    assert quorum_oracle([1, 1], [(1, 2), (1, 2)], 1) == (3, 4)
    assert quorum_oracle([], [], 0) == (1, 1)
    assert game_oracle(3, [(0, 0), (0, 1), (1, 2)]) == [0, 1, -1]
    assert crossing_oracle(2, 2, [(0, 0, 2), (0, 1, 3), (1, 0, 5), (1, 1, 7)]) == 14
    assert superstring_oracle(["aab", "aba", "baa"]) == 5
    assert superstring_oracle(["a", "bab"]) == 3
    assert partition_oracle(3, [(0, 1), (1, 2)], [1, 9, 1], 2) == 10


def test_confirmation_plan_is_evaluation_only_complete_and_has_no_effect_filter():
    fixtures = contracts()
    plan = make_plan(fixtures)
    assert plan == make_plan(fixtures)
    assert plan["evaluation_only"]
    assert plan["workflow_runs"] == 48 and plan["agent_calls_upper_bound"] == 156
    assert sum(len(f["test_list"]) for f in fixtures.values()) == 269
    assert sum(len(f["mutants"]) for f in fixtures.values()) == 12
    assert len({(r["task_id"], r["topology"], r["repeat"]) for r in plan["schedule"]}) == 48
    assert plan["continuation_gate"]["minimum_direct_rescued_families"] == 0
    assert plan["continuation_gate"]["minimum_variable_families"] == 0
    assert set(fixtures) == set(range(940001, 940007))


def test_fixed_policy_is_chosen_on_development_quality_then_cost_then_name():
    rows = [
        dict(
            budget_agent_turns=5,
            policy="fixed_chain_bypass_fan_in",
            mean_success=0.6,
            mean_estimated_tokens=100,
        ),
        dict(
            budget_agent_turns=5,
            policy="fixed_fan_in_chain_bypass",
            mean_success=0.7,
            mean_estimated_tokens=200,
        ),
        dict(
            budget_agent_turns=5,
            policy="fixed_fan_in_bypass_chain",
            mean_success=0.7,
            mean_estimated_tokens=200,
        ),
        dict(budget_agent_turns=5, policy="learned", mean_success=1, mean_estimated_tokens=1),
    ]
    assert choose_fixed(rows) == "fixed_fan_in_bypass_chain"


def test_paired_bootstrap_is_deterministic_and_resamples_whole_family_differences():
    equal = paired_interval([0] * 6)
    assert equal["lower_95"] == equal["upper_95"] == equal["mean_difference"] == 0
    constant = paired_interval([0.25] * 6)
    assert constant["lower_95"] == constant["upper_95"] == 0.25
    differences = [-0.5, 0, 0.5, 0, 1, -1]
    first = paired_interval(differences, 1000, 7)
    assert first == paired_interval(differences, 1000, 7)
    assert first["mean_difference"] == np.mean(differences)
    assert first["families"] == 6
    with pytest.raises(ValueError):
        paired_interval([])
