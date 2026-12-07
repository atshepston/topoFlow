"""Boundary semantics and unbiased inclusion for the new two-repeat cohort."""

from collections import Counter

import pytest

from scripts.collect_diverse_4b import make_plan
from topoflow.experiments.diverse_contracts import (
    alignment_oracle,
    chain_oracle,
    contracts,
    orders_oracle,
    segmentation_oracle,
    steiner_oracle,
    toggle_oracle,
)


def test_independent_oracles_cover_problem_defining_edge_cases():
    assert alignment_oracle("", "aaa", 5, 4, 1) == 7
    assert alignment_oracle("a", "b", 9, 1, 1) == 4
    assert chain_oracle([2, 3, 4], 25) is None
    assert chain_oracle([2, 3, 4], 26) == 24
    assert chain_oracle([2, 3], 5) is None
    assert steiner_oracle(4, [(0, 1, 1), (1, 2, 1)], [0, 2]) == 2
    assert steiner_oracle(3, [], [1, 1]) == 0
    assert toggle_oracle(1, [(1, -3), (1, -4)], 0) == -7
    assert toggle_oracle(0, [(0, -2)], 0) == -2
    assert orders_oracle(0, [], [], 1) == 0
    assert orders_oracle(2, [(0, 1)], [[1], [0]], 7) == 0
    assert orders_oracle(1, [(0, 0)], [[0]], 7) == 0
    assert segmentation_oracle("aa", [("?", -3), ("aa", 9)], 2) == -6
    assert segmentation_oracle("a", [("a", 1)], 2) is None


def test_all_families_and_two_full_repeats_are_included_without_outcome_filtering():
    fixtures = contracts()
    plan = make_plan(fixtures)
    assert plan == make_plan(fixtures)
    assert sum(len(f["test_list"]) for f in fixtures.values()) == 267
    assert sum(len(f["mutants"]) for f in fixtures.values()) == 12
    assert plan["workflow_runs"] == 48 and plan["agent_calls_upper_bound"] == 156
    assert len(plan["schedule"]) == 48
    assert set(
        plan["continuation_gate"][key]
        for key in [
            "minimum_variable_families",
            "minimum_fixed_node_variable_families",
            "minimum_direct_rescued_families",
        ]
    ) == {0}
    counts = Counter((r["task_id"], r["topology"]) for r in plan["schedule"])
    assert len(counts) == 24 and set(counts.values()) == {2}
    assert plan["partitions"]["validation"] == plan["partitions"]["test"] == []
    for task in plan["partitions"]["train"]:
        designs = {c["name"]: c["graph"] for c in task["candidates"]}
        assert designs["chain"]["nodes"] == designs["bypass"]["nodes"] == designs["fan_in"]["nodes"]
        for graph in designs.values():
            assert graph["metadata"]["task"] == fixtures[task["task_id"]]["public_task"]
            assert not {"test_list", "mutants", "code", "score", "performance"} & graph.keys()


def test_budget_analysis_pairs_repeat_outcomes_and_preserves_early_stopping_costs():
    from scripts.diverse_4b_analysis import benchmark_pool
    from topoflow.experiments.transfer import checksum

    task = make_plan(contracts())["partitions"]["train"][0]
    records, probabilities = [], []
    for repeat in range(2):
        for candidate in task["candidates"]:
            name = candidate["name"]
            success = (repeat == 0 and name == "chain") or (repeat == 1 and name == "direct")
            records.append(
                dict(
                    task_id=task["task_id"],
                    trial=f"trial{repeat}",
                    design=name,
                        graph=dict(candidate["graph"], performance=0, label=0),
                    input_sha256=checksum(candidate["graph"]),
                    partial_score=float(success),
                    measured_tokens=10 * (repeat + 1),
                )
            )
            probabilities.append(0.9 if name == "chain" else 0.1)
    tables = benchmark_pool(dict(records=records), {"learned": probabilities})
    rows = {r["policy"]: r for r in tables["policy_summary.csv"] if r["budget_agent_turns"] == 5}
    assert rows["learned"]["mean_success"] == 1
    assert rows["learned"]["mean_estimated_tokens"] == 20
    assert rows["learned"]["mean_reserved_agent_turns"] == 3
    assert rows["uniform_random_alternatives"]["mean_success"] == pytest.approx(2 / 3)
    assert (
        len(
            [
                r
                for r in tables["policy_by_trial.csv"]
                if r["budget_agent_turns"] == 5 and r["policy"] == "learned"
            ]
        )
        == 2
    )
