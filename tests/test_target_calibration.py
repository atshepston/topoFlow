"""Target calibration must keep task outcomes out of features and selection folds."""

import copy
import json

import numpy as np
import pytest

from scripts.benchmark_qwen_calibration import assess, fit_recipe, predict_recipe, select
from scripts.qwen_budget_pairs import request_hash
from topoflow.experiments.transfer import make_plan
from topoflow.experiments.transfer_contracts import fixtures
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.predictor.target_calibration import (
    fit_calibrator,
    predict_calibrator,
    runner_features,
)
from topoflow.search.validate import LLMConfig


def graph():
    return WorkflowGraph(
        nodes=[
            Node(0, "planner", 0, "Make a plan", 5),
            Node(99, "coder", 1, "Analyze and return only Python code", 12),
        ],
        edges=[Edge(0, 99)],
        task_id="private-id",
        metadata={"task": "Sort values"},
    )


def test_runner_features_ignore_outcomes_identifiers_and_actual_usage():
    first = graph()
    second = copy.deepcopy(first)
    second.performance, second.label, second.task_id = 1.0, 1, "other"
    second.metadata.update(
        task_id=999,
        model="another",
        usage=99999,
        finish_reason="length",
        output="failed code",
        label=1,
        repeat=3,
    )
    for node in second.nodes:
        node.token_cost = 99999
    np.testing.assert_array_equal(
        runner_features(first, 99, 1024, 1024), runner_features(second, 99, 1024, 1024)
    )
    full = runner_features(first, 99, 1024, 1024)
    doubled = runner_features(first, 99, 1024, 2048)
    assert doubled[7] == full[7] / 2
    np.testing.assert_array_equal(doubled[:7], full[:7])
    with pytest.raises(ValueError, match="positive integers"):
        runner_features(first, 99, 1024, 0)


def test_offset_is_monotonic_and_parameters_replay_from_json():
    p = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    x = np.arange(12).reshape(6, 2)
    y = np.array([0, 1, 1, 1, 1, 1])
    fitted = fit_calibrator("offset", p, x, y, np.ones(6), 0.01)
    predicted = predict_calibrator(fitted, p, x)
    assert (np.diff(predicted) > 0).all()
    np.testing.assert_array_equal(
        predicted, predict_calibrator(json.loads(json.dumps(fitted)), p, x)
    )
    with pytest.raises(ValueError, match="binary"):
        fit_calibrator("runner", p, x, y / 2, np.ones(6), 1)


def test_scaling_is_training_only_and_single_class_fallback_is_explicit():
    p = np.array([0.2, 0.5, 0.8, 0.6])
    x = np.array([[1, 0], [3, 0], [5, 0], [7, 0]], dtype=float)
    fitted = fit_calibrator("runner", p, x, [0, 0, 1, 1], [1, 1, 1, 1], 0.1)
    assert fitted["mean"] == [4, 0] and fitted["scale"][1] == 1
    before = copy.deepcopy(fitted)
    result = predict_calibrator(fitted, [0.9], [[10000, -2000]])
    assert fitted == before and 0 <= result[0] <= 1
    constant = fit_calibrator("source_runner", p, x, [1, 1, 1, 1], [2, 2, 2, 2], 1)
    assert constant["reason"] == "single_class_training"
    assert constant["probability"] == pytest.approx(9 / 10)
    with pytest.raises(ValueError, match="dimension"):
        predict_calibrator(fitted, [0.2], [[1]])


def test_outer_task_features_and_targets_cannot_affect_inner_selection():
    groups = [f"t{g}" for g in range(6) for _ in range(4)]
    data = {
        "groups": groups,
        "features": np.arange(48, dtype=float).reshape(24, 2),
        "y": np.array([0, 1, 1, 1] * 3 + [1, 1, 1, 1] * 3, dtype=float),
        "weights": np.full(24, 2),
        "p": {"gnn": np.tile([0.2, 0.4, 0.6, 0.8], 6)},
        "size": ["2", "4", "4", "6"] * 6,
        "topology": ["a", "b", "c", "d"] * 6,
    }
    recipe = {"kind": "source_runner", "family": "gnn", "parameters": [0.1, 1]}
    allowed = set(groups) - {"t5"}
    parameter, trials = select(recipe, allowed, data)
    ids = [i for i, g in enumerate(groups) if g in allowed]
    model = fit_recipe(recipe, parameter, ids, data)
    altered = copy.deepcopy(data)
    altered["features"][-4:] *= 100000
    altered["y"][-4:] = 0
    altered["p"]["gnn"][-4:] = 0.999
    assert select(recipe, allowed, altered) == (parameter, trials)
    assert fit_recipe(recipe, parameter, ids, altered) == model
    assert all(
        "t5" not in f["training_groups"] and f["validation_group"] != "t5"
        for trial in trials
        for f in trial["folds"]
    )


def test_unseen_topology_prior_falls_back_to_training_prevalence():
    data = {
        "y": np.array([1, 0, 1]),
        "weights": np.array([2, 2, 2]),
        "size": ["2", "4", "6"],
        "topology": ["a", "b", "new"],
    }
    recipe = {"kind": "topology_prior", "family": "gnn"}
    model = fit_recipe(recipe, 1, [0, 1], data)
    assert predict_recipe(recipe, model, [2], data)[0] == 0.5


def test_paired_caps_are_separate_candidate_pools_for_selection():
    rows = [
        {
            "nodes": {str(i): "Plan" for i in range(n)},
            "edge_index": [[i, i + 1] for i in range(n - 1)],
            "task": "Old task",
            "source": "mbpp_aflow",
            "task_id": 1,
            "workflow_id": n,
            "label": 0,
        }
        for n in [2, 4, 6]
    ]
    data_fixture = fixtures()
    plan = make_plan(rows, {239: data_fixture[239]}, [])
    topology = [c["topology_id"] for c in plan["partitions"]["test"][0]["candidates"]]
    data = {
        "groups": ["mbpp_aflow:239"] * 8,
        "topology": topology * 2,
        "caps": [1024] * 4 + [2048] * 4,
        "y": np.array([0, 1, 1, 1, 1, 1, 1, 1]),
        "weights": np.ones(8),
    }
    result = assess(np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.5, 0.6, 0.7]), data, plan)
    assert result["mean_top1"] == 0.5
    assert set(result["by_final_cap"]) == {"1024", "2048"}
    assert set(result["per_task"]["mbpp_aflow:239"]["ranking"]) == {"1024", "2048"}


def test_request_fingerprint_changes_only_with_actual_request_inputs():
    config = LLMConfig()
    node = graph().node_by_id(99)
    baseline = request_hash(config, node, "public upstream context", 1024)
    assert request_hash(config, node, "public upstream context", 1024) == baseline
    assert request_hash(config, node, "public upstream context", 2048) != baseline
    assert request_hash(config, node, "different upstream", 1024) != baseline
