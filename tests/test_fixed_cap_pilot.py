"""Keep the next pilot's oracle and connectivity comparison honest."""

from scripts.prepare_fixed_cap_pilot import make_plan
from topoflow.experiments.fixed_cap_contracts import (
    contracts,
    cover_oracle,
    route_oracle,
    schedule_oracle,
)


def test_exhaustive_oracles_cover_constraints_not_just_unconstrained_optima():
    assert route_oracle(3, [(0, 1, 1, 9), (1, 2, 1, 9)], 0, 2, 2, 1) == 13
    assert route_oracle(2, [(0, 1, 2, 7)], 0, 1, 1, 2) is None
    assert schedule_oracle([2, 1], [0, 0], [1, 10], []) == 13
    assert schedule_oracle([2, 1], [0, 0], [1, 10], [(0, 1)]) == 32
    assert schedule_oracle([0], [0], [1], [(0, 0)]) is None
    assert cover_oracle(3, [([0, 1], 1), ([1, 2], 1)]) is None
    assert cover_oracle(2, [([0, 1], 7), ([0], 2), ([1], 2)]) == 4


def test_plan_holds_agent_prompts_and_edge_count_fixed_without_oracle_leaks():
    fixtures = contracts()
    plan = make_plan(fixtures)
    assert plan == make_plan(fixtures)
    assert plan["agent_calls_upper_bound"] == sum(
        len(c["graph"]["nodes"]) for t in plan["partitions"]["train"] for c in t["candidates"]
    )
    assert plan["partitions"]["validation"] == plan["partitions"]["test"] == []
    for task in plan["partitions"]["train"]:
        candidates = {c["name"]: c for c in task["candidates"]}
        fixed = [candidates[name]["graph"] for name in ["chain", "bypass", "fan_in"]]
        assert fixed[0]["nodes"] == fixed[1]["nodes"] == fixed[2]["nodes"]
        assert all(len(g["edges"]) == 3 for g in fixed)
        assert len({c["topology_id"] for c in candidates.values()}) == 4
        assert len(candidates["direct"]["graph"]["nodes"]) == 1
        for c in candidates.values():
            graph = c["graph"]
            assert graph["metadata"]["task"] == fixtures[task["task_id"]]["public_task"]
            assert not {"code", "test_list", "mutants", "performance", "label"} & graph.keys()
            assert not {"code", "test_list", "mutants"} & graph["metadata"].keys()


def test_pilot_gate_requires_multiple_variable_families_and_reliable_delivery(tmp_path):
    import json

    from scripts.run_fixed_cap_pilot import summarize
    from topoflow.experiments.collector import identity

    plan = make_plan(contracts())
    (tmp_path / "cohort_plan.json").write_text(json.dumps(plan))
    (tmp_path / "attempts").mkdir()
    for item in plan["schedule"]:
        row = dict(
            status="ok",
            artifact="def f(): return 0",
            score=1,
            execution=dict(
                total_tokens=0,
                agent_results=[dict(node_id=99, finish_reason="stop", truncated=False)],
            ),
        )
        (tmp_path / "attempts" / f"{identity(item)}.json").write_text(json.dumps(row))
    tied = summarize(tmp_path)
    assert not tied["continuation_gate_passed"]
    assert tied["tasks_with_binary_workflow_variation"] == 0
    changed = [r for r in plan["schedule"] if r["topology"] == "direct"][:2]
    for item in changed:
        path = tmp_path / "attempts" / f"{identity(item)}.json"
        row = json.loads(path.read_text())
        row["score"] = 0
        path.write_text(json.dumps(row))
    variable = summarize(tmp_path)
    assert variable["continuation_gate_passed"]
    assert variable["tasks_with_binary_workflow_variation"] == 2
    # Variation in one-call versus four-call execution is not edge-specific evidence.
    assert variable["tasks_with_fixed_node_binary_variation"] == 0
    for item in changed:
        path = tmp_path / "attempts" / f"{identity(item)}.json"
        row = json.loads(path.read_text())
        row["artifact"] = None
        row["execution"]["agent_results"][0]["finish_reason"] = "length"
        path.write_text(json.dumps(row))
    invalid = summarize(tmp_path)
    assert invalid["format_valid"] == 10 and invalid["final_length_limited"] == 2
    assert not invalid["continuation_gate_passed"]


def test_model_comparison_cannot_default_to_the_original_study(monkeypatch):
    import sys

    import pytest

    from scripts.run_fixed_cap_pilot import main

    monkeypatch.setattr(sys, "argv", ["run_fixed_cap_pilot.py", "--run", "--model", "smaller"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_model_comparison_rejects_changed_conditions_and_incomplete_workflows():
    import copy

    import pytest

    from scripts.compare_fixed_cap_models import compare

    plan = make_plan(contracts())
    result = dict(
        tasks={
            str(t["task_id"]): {
                c["name"]: dict(
                    binary_success=1,
                    score=1.0,
                    tokens=1,
                    delivery_valid=True,
                    final_length_limited=False,
                )
                for c in t["candidates"]
            }
            for t in plan["partitions"]["train"]
        },
        tasks_with_binary_workflow_variation=0,
        tasks_with_fixed_node_binary_variation=0,
        format_valid=12,
        final_length_limited=0,
        actual_tokens=12,
        continuation_gate_passed=False,
    )
    paired = compare(plan, result, plan, result)
    assert len(paired["paired_workflows"]) == 12
    assert paired["task_families"] == 3
    assert paired["reference"]["direct_successes"] == 3
    assert paired["reference"]["fixed_node_successes"] == 9
    assert not paired["gnn_predictions_evaluated"]
    modified = copy.deepcopy(plan)
    modified["completion_cap_per_agent"] = 1024
    with pytest.raises(ValueError, match="identical frozen"):
        compare(plan, result, modified, result)
    incomplete = copy.deepcopy(result)
    del incomplete["tasks"]["910001"]["direct"]
    with pytest.raises(ValueError, match="incomplete or extra"):
        compare(plan, result, plan, incomplete)
