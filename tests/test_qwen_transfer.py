"""Freshness, fixed inputs, frozen rankings, and binary-target transfer checks."""

import copy
import json

import pytest

from scripts.prepare_qwen_development import prepare
from scripts.qwen_transfer import write_once
from scripts.resume_qwen_transfer import effective_budget, record_allowance
from topoflow.experiments.collector import identity, load_graph
from topoflow.experiments.transfer import checksum, make_plan, ranked_ids, summarize
from topoflow.experiments.transfer_contracts import TASK_IDS, fixtures


@pytest.fixture
def inputs():
    rows = [
        {
            "nodes": {str(i): f"Public role {i}" for i in range(n)},
            "edge_index": [[i, i + 1] for i in range(n - 1)],
            "label": 0,
            "task": "Old task",
            "source": "mbpp_aflow",
            "task_id": 1,
            "workflow_id": n,
        }
        for n in [2, 4, 6]
    ]
    return rows, fixtures()


def test_transfer_plan_excludes_exposure_and_contains_no_hidden_oracle_material(inputs):
    rows, data = inputs
    with pytest.raises(ValueError, match="prior project exposure"):
        make_plan(rows, data, [239])
    plan = make_plan(rows, data, [1])
    assert plan["workflow_runs"] == 48 and plan["agent_calls_upper_bound"] == 192
    assert plan["partitions"]["train"] == plan["partitions"]["validation"] == []
    assert set(data) == set(TASK_IDS)
    assert len({identity(r) for r in plan["schedule"]}) == 48
    for task in plan["partitions"]["test"]:
        assert task["fixture_sha256"] == checksum(data[task["task_id"]])
        candidates = task["candidates"]
        for candidate in candidates:
            graph = candidate["graph"]
            assert "label" not in graph and "performance" not in graph
            assert candidate["workflow_input_sha256"] == checksum(graph)
            assert load_graph(copy.deepcopy(candidate)).node_by_id(99)
            text = json.dumps(graph)
            assert "assert " not in text
            assert data[task["task_id"]]["code"] not in text
        a, b = candidates[1]["graph"], candidates[2]["graph"]
        assert a["nodes"] == b["nodes"]
        assert a["metadata"]["task"] == b["metadata"]["task"]
        assert a["edges"] != b["edges"]


def test_write_once_handles_integer_fixture_keys_and_rejects_changes(tmp_path):
    path = tmp_path / "fixtures.json"
    write_once(path, {239: {"value": 1}})
    write_once(path, {239: {"value": 1}})
    with pytest.raises(ValueError, match="Frozen input differs"):
        write_once(path, {239: {"value": 2}})


def test_rankings_are_outcome_independent_and_numerically_tied(inputs):
    rows, data = inputs
    task = make_plan(rows, data, [])["partitions"]["test"][0]
    scores = {c["topology_id"]: 0.6 for c in task["candidates"]}
    first = ranked_ids(task, scores, 7)
    scores[first[0]] -= 1e-8
    assert ranked_ids(task, scores, 7) == first
    scores[first[-1]] = 0.9
    assert ranked_ids(task, scores, 7)[0] == first[-1]


def test_transfer_scores_binary_success_separately_from_partial_quality(tmp_path, inputs):
    rows, data = inputs
    plan = make_plan(rows, {239: data[239]}, [])
    task = plan["partitions"]["test"][0]
    predictions = {"239": {c["topology_id"]: 0.6 for c in task["candidates"]}}
    frozen = {"predictors": [{"family": "gnn", "predictions": predictions}]}
    for item in plan["schedule"]:
        path = tmp_path / "attempts" / (identity(item) + ".json")
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps({**item, "score": 0.5, "status": "ok", "execution": {"total_tokens": 20}})
        )
        call = tmp_path / "calls" / identity(item) / "0.json"
        call.parent.mkdir(parents=True)
        call.write_text(json.dumps({"status": "completed", "usage": {"total_tokens": 20}}))
    result = summarize(tmp_path, plan, frozen)
    assert result["probability_metrics"]["gnn"]["binary_brier"] == pytest.approx(0.36)
    assert result["policies"]["gnn"]["mean_top1"] == 0
    assert set(result["per_task"]["239"]["partial_candidate_means"].values()) == {0.5}
    assert result["actual_tokens"] == 160 and result["uncertain_calls"] == 0


def test_budget_extension_preserves_frozen_inputs_and_requires_authorization_reason(tmp_path):
    plan = {"campaign_token_limit": 220000}
    manifest = {"frozen_rankings_sha256": "frozen-test-predictions"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    original = path.read_bytes()
    assert effective_budget(tmp_path, plan, manifest) == 220000
    with pytest.raises(ValueError, match="explicit authorization reason"):
        record_allowance(tmp_path, plan, manifest, 350000, None)
    assert not (tmp_path / "campaign_allowance.json").exists()
    assert record_allowance(tmp_path, plan, manifest, 350000, "Test fixture approval") == 350000
    assert effective_budget(tmp_path, plan, manifest) == 350000
    assert path.read_bytes() == original and plan == {"campaign_token_limit": 220000}
    with pytest.raises(ValueError, match="Cannot lower"):
        record_allowance(tmp_path, plan, manifest, 220000, "unused")
    with pytest.raises(ValueError, match="does not match"):
        effective_budget(tmp_path, {"campaign_token_limit": 230000}, manifest)


def test_development_preparation_uses_binary_trial_targets_and_preserves_evidence(tmp_path, inputs):
    import hashlib

    rows, data = inputs
    plan = make_plan(rows, {239: data[239]}, [])
    (tmp_path / "cohort_plan.json").write_text(json.dumps(plan))
    (tmp_path / "manifest.json").write_text(json.dumps({"llm": {"model": "openai/test"}}))
    evidence, originals = {}, {}
    task = plan["partitions"]["test"][0]
    for item in plan["schedule"]:
        graph = next(
            c["graph"] for c in task["candidates"] if c["topology_id"] == item["topology_id"]
        )
        passed = 2 if item["repeat"] else 1
        row = {
            **item,
            "status": "ok",
            "graph": graph,
            "score": passed / 2,
            "evaluation": {"passed": passed, "total": 2, "status": "evaluated"},
            "artifact": "def example(): pass",
            "execution": {
                "agent_results": [{"node_id": 99, "finish_reason": "stop", "output": "public code"}]
            },
        }
        path = tmp_path / "attempts" / f"{identity(item)}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(row))
        originals[path] = path.read_bytes()
        evidence[str(path.relative_to(tmp_path))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "evaluation.json").write_text(json.dumps({"evidence_sha256": evidence}))
    result = prepare(tmp_path)
    assert len(result["trial_graphs"]) == 8
    assert len(result["empirical_mean_graphs"]) == 4
    assert {g["performance"] for g in result["trial_graphs"]} == {0.0, 1.0}
    assert all(g["performance"] == 0.5 for g in result["empirical_mean_graphs"])
    assert result["future_holdout_exclusions"] == [239]
    assert all(path.read_bytes() == value for path, value in originals.items())
