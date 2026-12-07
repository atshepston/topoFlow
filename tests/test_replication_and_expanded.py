"""Predeclared replication criteria and independent follow-up oracle invariants."""

import copy
import json
from pathlib import Path

import pytest

from scripts.prepare_expanded_pilot import make_plan
from scripts.replicate_fixed_cap import compare, protocol
from topoflow.experiments.expanded_contracts import (
    bottleneck_oracle,
    contracts,
    cycle_oracle,
    feedback_oracle,
    interval_oracle,
    matching_oracle,
    tree_oracle,
)

ROOT = Path(__file__).resolve().parents[1]


def test_replication_gate_requires_both_agreement_and_original_route_ordering():
    path = ROOT / "results/fixed_cap_qwen4b_pilot_v1/evaluation.json"
    if not path.exists():
        pytest.skip("Original 4B measurements not available")
    original = json.loads(path.read_text())
    rules = protocol()
    assert compare(original, original, rules)["stability_gate_passed"]
    partial = copy.deepcopy(original)
    partial["tasks"]["910003"]["chain"]["score"] = 29 / 42
    stability = compare(original, partial, rules)
    assert stability["binary_agreements"] == 12
    assert stability["stability_gate_passed"]
    assert any(row["absolute_score_change"] > 0 for row in stability["comparisons"])
    changed = copy.deepcopy(original)
    changed["tasks"]["910001"]["chain"].update(score=1.0, binary_success=1)
    result = compare(original, changed, rules)
    assert result["binary_agreements"] == 11
    assert not result["route_ordering_preserved"]
    assert not result["stability_gate_passed"]


def test_independent_expanded_oracles_cover_defining_constraints():
    assert matching_oracle(2, 2, [(0, 0, 8), (0, 1, 7), (1, 0, 7)], 2) == 14
    assert matching_oracle(2, 2, [(0, 0, -3), (1, 1, -4)], 2) == -7
    jobs = [(0, 1, 8, 1), (1, 2, 9, 1)]
    assert interval_oracle(jobs, 2, 2, 0) == 17
    assert interval_oracle(jobs, 2, 1, 0) is None
    assert cycle_oracle([[0, 0, 9]] * 4, 3) == 9
    assert cycle_oracle([[1]], 1) is None
    assert tree_oracle(3, [(0, 1, 5), (0, 2, 5), (1, 2, -4), (2, 1, -4)], 0) == 1
    assert tree_oracle(2, [(1, 0, 1)], 0) is None
    assert feedback_oracle(4, [(0, 1), (1, 0), (2, 3), (3, 2)], [1, 9, 2, 9]) == 3
    edges = [(0, 2, 9, 0), (0, 1, 3, 1), (1, 2, 4, 0)]
    assert bottleneck_oracle(3, edges, 0, 2, 0) == 9
    assert bottleneck_oracle(3, edges, 0, 2, 1) == 4


def test_follow_up_plan_is_complete_development_and_holds_workflow_inputs_fixed():
    fixtures = contracts()
    plan = make_plan(fixtures)
    assert plan == make_plan(fixtures)
    assert plan["workflow_runs"] == 24 and plan["agent_calls_upper_bound"] == 78
    assert plan["partitions"]["validation"] == plan["partitions"]["test"] == []
    assert plan["continuation_gate"]["minimum_direct_rescued_families"] == 1
    assert len(plan["schedule"]) == 24
    for task in plan["partitions"]["train"]:
        graphs = {c["name"]: c["graph"] for c in task["candidates"]}
        assert graphs["chain"]["nodes"] == graphs["bypass"]["nodes"] == graphs["fan_in"]["nodes"]
        assert all(len(graphs[name]["edges"]) == 3 for name in ["chain", "bypass", "fan_in"])
        for graph in graphs.values():
            assert graph["metadata"]["task"] == fixtures[task["task_id"]]["public_task"]
            assert not {"code", "test_list", "mutants"} & graph["metadata"].keys()


def test_follow_up_gate_requires_a_multi_agent_rescue_of_direct_execution(tmp_path):
    from scripts.collect_expanded_pilot import summarize
    from topoflow.experiments.collector import identity

    plan = make_plan(contracts())
    (tmp_path / "cohort_plan.json").write_text(json.dumps(plan))
    (tmp_path / "attempts").mkdir()
    for item in plan["schedule"]:
        row = dict(
            status="ok",
            score=int(item["topology"] == "direct"),
            artifact="def f(): return 0",
            execution=dict(
                total_tokens=0,
                agent_results=[dict(node_id=99, finish_reason="stop", truncated=False)],
            ),
        )
        (tmp_path / "attempts" / f"{identity(item)}.json").write_text(json.dumps(row))
    result = summarize(tmp_path)
    assert result["variable_task_families"] == 6
    assert result["direct_rescued_families"] == 0
    assert not result["continuation_gate_passed"]
    first = plan["partitions"]["train"][0]["task_id"]
    for item in plan["schedule"]:
        if item["task_id"] == first and item["topology"] in ["direct", "fan_in"]:
            path = tmp_path / "attempts" / f"{identity(item)}.json"
            row = json.loads(path.read_text())
            row["score"] = int(item["topology"] == "fan_in")
            path.write_text(json.dumps(row))
    result = summarize(tmp_path)
    assert result["direct_rescued_families"] == 1
    assert result["fixed_node_variable_families"] == 1
    assert result["continuation_gate_passed"]


def test_follow_up_cannot_contact_model_when_replication_gate_fails(tmp_path, monkeypatch):
    import requests

    import scripts.replicate_fixed_cap as replication
    from scripts.collect_expanded_pilot import collect

    monkeypatch.setattr(replication, "verify", lambda *a, **kw: dict(stability_gate_passed=False))

    def unexpected_request(*args, **kwargs):
        pytest.fail("The model must not be contacted after a failed replication screen")

    monkeypatch.setattr(requests, "get", unexpected_request)
    output = tmp_path / "not_collected"
    with pytest.raises(ValueError, match="screen did not pass"):
        collect(output, root=tmp_path)
    assert not output.exists()


def test_held_out_calibration_predictions_do_not_use_held_out_labels():
    import numpy as np

    from scripts.assess_followup_calibration import assess

    records = []
    designs = ["direct", "chain", "bypass", "fan_in"]
    for group in range(3):
        for i, design in enumerate(designs):
            records.append(
                dict(
                    group=f"g{group}",
                    task_id=group,
                    design=design,
                    input_sha256=f"{group}:{design}",
                    target=int(i in [0, 3]),
                    weight=1.0,
                    partial_score=float(i in [0, 3]),
                    measured_tokens=100 + i,
                )
            )
    data = dict(records=records, groups=["g0", "g1", "g2"])
    rules = dict(
        calibration_C=0.1,
        primary_recipe="gat_runner",
        scope="unit test",
        recipes=[
            "training_prevalence",
            "smoothed_workflow_prior",
            "runner_only",
            "task_only_runner",
            "gat_runner",
            "no_edge_runner",
            "pooled_runner",
            "selected_gat_runner",
            "frozen_task_gat",
        ],
    )
    features = np.random.default_rng(7).normal(size=(12, 10))
    probabilities = {
        name: np.linspace(0.2, 0.8, 12)
        for name in ["gat", "task_only", "no_edge", "pooled", "original_selection"]
    }
    original = assess(data, features, probabilities, rules)
    changed = copy.deepcopy(data)
    for row in changed["records"][:4]:
        row["target"] = 1 - row["target"]
    alternate = assess(changed, features, probabilities, rules)
    for name in rules["recipes"]:
        np.testing.assert_allclose(
            original["probabilities"][name][:4], alternate["probabilities"][name][:4]
        )
    assert original["folds"][0]["training_families"] == ["g1", "g2"]
    assert original["folds"][0]["assessment_rows"] == [0, 1, 2, 3]


def test_feature_collision_floor_is_variance_not_a_model_accuracy_claim():
    from scripts.diagnose_followup_inputs import floor

    result = floor(["same", "same", "other"], [0, 1, 1], [1.0, 1.0, 1.0])
    assert result["conflicting_classes"] == 1 and result["input_classes"] == 2
    assert result["empirical_minimum_brier"] == pytest.approx(1 / 6)
    assert floor(["a", "b", "c"], [0, 1, 1], [1.0, 1.0, 1.0])["empirical_minimum_brier"] == 0


def test_nested_kernel_selection_excludes_outer_family_labels():
    import numpy as np

    from scripts.assess_followup_kernels import assess

    records = [
        dict(
            group=f"g{g}",
            task_id=g,
            design=d,
            target=int(i % 2),
            weight=1.0,
            partial_score=float(i % 2),
            measured_tokens=100,
        )
        for g in range(3)
        for i, d in enumerate(["direct", "chain", "bypass", "fan_in"])
    ]
    data = dict(records=records, groups=["g0", "g1", "g2"])
    rules = dict(
        protocol="test",
        scope="test",
        primary="gat_semantic_runner",
        recipes={name: ["x"] for name in ["gat_semantic_runner", "semantic_runner", "runner_only"]},
        alphas=[0.1, 1.0],
        gammas=[0.1],
    )
    blocks = {"x": np.random.default_rng(7).normal(size=(12, 3))}
    original = assess(data, blocks, rules)
    changed = copy.deepcopy(data)
    for row in changed["records"][:4]:
        row["target"] = 1 - row["target"]
    alternate = assess(changed, blocks, rules)
    for name in rules["recipes"]:
        np.testing.assert_allclose(
            original["predictions"][name][:4], alternate["predictions"][name][:4]
        )
    fold = original["folds"][0]
    assert fold["training_families"] == ["g1", "g2"]
    for trials in fold["trials"].values():
        for trial in trials:
            for inner in trial["inner"]:
                assert inner["held_out_family"] != "g0"
                assert "g0" not in inner["training_families"]
                assert inner["held_out_family"] not in inner["training_families"]
