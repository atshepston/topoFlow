"""Measured-data boundaries and validation-only policy selection."""

import json
from copy import deepcopy

import pytest
import torch

from scripts.plan_controlled_cohort import prepare_cohort
from topoflow.experiments.collector import CollectionPaused, identity
from topoflow.experiments.pilot import write_json
from topoflow.graph.features import configure_embedder, hash_content_embedding
from topoflow.predictor.controlled import (
    development_data,
    ensure_test_unexecuted,
    make_model,
    predict,
    recipes,
    selection_key,
    static_test_policies,
    validation_metrics,
)


def plan_and_records(tmp_path):
    fixtures = [
        {
            "task_id": i,
            "prompt": f"Public task {i}",
            "code": "def solve(x): return x",
            "test_list": ["assert solve(1)==1"],
        }
        for i in [11, 12, 13]
    ]
    plan = prepare_cohort(fixtures, set(), counts=(1, 1, 1))
    candidates = {
        (part, task["task_id"], c["topology_id"]): c
        for part, tasks in plan["partitions"].items()
        for task in tasks
        for c in task["candidates"]
    }
    for row in plan["schedule"]:
        if row["partition"] == "test":
            continue
        candidate = candidates[row["partition"], row["task_id"], row["topology_id"]]
        score = 0.0 if row["topology"] == "chain" else 1.0
        write_json(
            tmp_path / "attempts" / f"{identity(row)}.json",
            dict(
                row,
                status="ok",
                score=score,
                graph=candidate["graph"],
                execution={
                    "total_tokens": 100,
                    "agent_results": [
                        {"output": "Public training output", "usage": {"completion_tokens": 20}}
                    ],
                },
            ),
        )
    return plan


def test_only_complete_measured_development_phases_supply_targets(tmp_path):
    plan = plan_and_records(tmp_path)
    frozen_plan = deepcopy(plan)
    parts, bindings = development_data(tmp_path, plan)
    assert plan == frozen_plan
    assert len(parts["train"]) == len(parts["validation"]) == 3
    assert len(bindings) == 12
    assert sorted(g.performance for g in parts["train"]) == [0, 1, 1]
    assert all(len(g.metadata["replicate_scores"]) == 2 for g in parts["train"])
    one = next((tmp_path / "attempts").glob("train_*.json"))
    value = json.loads(one.read_text())
    value.update(status="generation_error", score=None)
    write_json(one, value)
    with pytest.raises(CollectionPaused, match="unsuccessful"):
        development_data(tmp_path, plan)


def test_training_reselection_is_blocked_as_soon_as_test_generation_starts(tmp_path):
    (tmp_path / "calls/test_11_chain_r0").mkdir(parents=True)
    with pytest.raises(ValueError, match="reselection"):
        ensure_test_unexecuted(tmp_path)


def test_validation_selection_prioritizes_workflow_quality_over_regression_error():
    first = {"key": "a", "validation": {"mean_top1_quality": 0.9, "task_macro_mse": 0.2}}
    second = {"key": "b", "validation": {"mean_top1_quality": 0.8, "task_macro_mse": 0.1}}
    assert min([first, second], key=selection_key) == first


def test_static_controls_use_training_outcomes_and_public_test_graphs(tmp_path):
    from topoflow.experiments.collector import records_for_phase

    plan = plan_and_records(tmp_path)
    records = records_for_phase(tmp_path, plan, "train")
    for _, record in records:
        record["execution"]["agent_results"] = [
            {"output": "Visible training output", "usage": {"completion_tokens": 20}}
        ]
    controls = static_test_policies(plan, records)
    task = plan["partitions"]["test"][0]
    chain = next(
        c for c in task["candidates"] if c["graph"]["metadata"]["topology_name"] == "chain"
    )
    key, tid = chain["topology_id"], str(task["task_id"])
    assert controls["base_chain"][tid][key] == 1
    assert controls["training_topology_prior"][tid][key] == 0
    assert controls["edge_count"][tid][key] == max(controls["edge_count"][tid].values())
    assert controls["estimated_context_cost"][tid][key] == max(
        controls["estimated_context_cost"][tid].values()
    )


def test_validation_ties_are_deterministic_and_independent_of_graph_order(tmp_path):
    plan = plan_and_records(tmp_path)
    parts, _ = development_data(tmp_path, plan)
    graphs = parts["validation"]
    before = validation_metrics(graphs, [0.5] * 3)
    after = validation_metrics(list(reversed(graphs)), [0.5] * 3)
    assert before == after


@pytest.mark.parametrize("family", ["gnn", "no_edge_gnn", "pooled", "task_only"])
def test_frozen_recipe_checkpoint_restores_predictions(family, tmp_path):
    configure_embedder()
    plan = plan_and_records(tmp_path)
    parts, _ = development_data(tmp_path, plan)
    vectors = {
        g.metadata["task"]: hash_content_embedding(g.metadata["task"]).tolist()
        for graphs in parts.values()
        for g in graphs
    }
    recipe = next(r for r in recipes() if r["family"] == family)
    model = make_model(recipe, vectors)
    if recipe["scaling"]:
        model.fit(parts["train"])
    expected = predict(model, parts["validation"])
    path = tmp_path / "model.pt"
    torch.save({"recipe": recipe, "state": model.state_dict(), "vectors": vectors}, path)
    saved = torch.load(path, weights_only=True)
    restored = make_model(saved["recipe"], saved["vectors"])
    restored.load_state_dict(saved["state"])
    assert predict(restored, parts["validation"]) == expected


def test_final_evaluation_replays_frozen_models_and_static_controls(tmp_path, monkeypatch):
    import hashlib

    from scripts.evaluate_controlled_cohort import main
    from topoflow.experiments.collector import (
        authorize_phase,
        digest,
        load_graph,
        records_for_phase,
    )

    configure_embedder()
    plan = plan_and_records(tmp_path)
    parts, bindings = development_data(tmp_path, plan)
    vectors = {
        c["graph"]["metadata"]["task"]: hash_content_embedding(
            c["graph"]["metadata"]["task"]
        ).tolist()
        for tasks in plan["partitions"].values()
        for task in tasks
        for c in task["candidates"]
    }
    frozen = {
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "development_records_sha256": bindings,
        "predictors": [],
        "static_policies": static_test_policies(plan, records_for_phase(tmp_path, plan, "train")),
    }
    task = plan["partitions"]["test"][0]
    candidates = sorted(task["candidates"], key=lambda c: c["graph"]["metadata"]["topology_name"])
    for family in ["gnn", "no_edge_gnn", "pooled", "task_only"]:
        recipe = next(r for r in recipes() if r["family"] == family)
        model = make_model(recipe, vectors)
        if recipe["scaling"]:
            model.fit(parts["train"])
        estimates = predict(model, [load_graph(deepcopy(c)) for c in candidates])
        checkpoint = tmp_path / f"{family}.pt"
        torch.save(
            {"recipe": recipe, "task_vectors": vectors, "states": [model.state_dict()]}, checkpoint
        )
        frozen["predictors"].append(
            {
                "name": family,
                "family": family,
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": digest(checkpoint),
                "predictions": {
                    str(task["task_id"]): {
                        c["topology_id"]: p for c, p in zip(candidates, estimates, strict=True)
                    }
                },
            }
        )
    write_json(tmp_path / "cohort_plan.json", plan)
    write_json(tmp_path / "rankings.json", frozen)
    authorize_phase(tmp_path, plan, "test", tmp_path / "rankings.json")
    for row in plan["schedule"]:
        if row["partition"] != "test":
            continue
        candidate = next(c for c in candidates if c["topology_id"] == row["topology_id"])
        write_json(
            tmp_path / "attempts" / f"{identity(row)}.json",
            dict(
                row,
                status="ok",
                score=float(row["topology"] != "chain"),
                graph=candidate["graph"],
                execution={"total_tokens": 100},
            ),
        )
    monkeypatch.setattr("sys.argv", ["evaluate_controlled_cohort.py", "--campaign", str(tmp_path)])
    threads = torch.get_num_threads()
    try:
        main()
    finally:
        torch.set_num_threads(threads)
    result = json.loads((tmp_path / "evaluation.json").read_text())
    assert result["test_tasks"] == 1
    assert result["mean_chain_quality"] == 0
    assert result["policies"]["training_topology_prior"]["1"]["mean_best_quality"] == 1
    assert result["random_expected_quality"]["1"] == pytest.approx(2 / 3)
