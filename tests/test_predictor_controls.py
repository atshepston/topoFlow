"""Information boundaries, train-only scaling, and checkpoint persistence."""

from copy import deepcopy

import pytest
import torch
from torch_geometric.data import Batch

from scripts.audit_topology_supervision import audit_graphs
from scripts.diagnose_conditioning import grouped_metrics
from scripts.plan_controlled_cohort import prepare_cohort
from topoflow.graph.features import configure_embedder
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.predictor.baselines import PooledNodePredictor, TaskOnlyPredictor
from topoflow.predictor.conditioned import TaskConditionedPredictor
from topoflow.predictor.models import prepare_model_graph
from topoflow.predictor.scaling import ScaledPredictor
from topoflow.predictor.train import train_gnn


@pytest.fixture(autouse=True)
def hash_features():
    configure_embedder()


def graph(cost=10.0, task="Sort numbers", edges=True):
    return WorkflowGraph(
        nodes=[Node(0, "coder", 0, "Plan", cost), Node(1, "critic", 1, "Review", cost * 2)],
        edges=[Edge(0, 1, token_cost=cost)] if edges else [],
        task_id=task,
        metadata={"task": task},
        performance=0.8,
        label=1,
    )


def test_task_only_ignores_nodes_edges_ids_and_labels():
    model = TaskOnlyPredictor(dropout=0).eval()
    first, second = graph(), graph(cost=10000, edges=False)
    second.nodes[0].content = "Completely different workflow"
    second.task_id, second.performance, second.label = "private id", 0.1, 0
    with torch.no_grad():
        a = model(model.prepare_graph(first))[0]
        b = model(model.prepare_graph(second))[0]
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="requires"):
        model.prepare_graph(graph(task=""))


def test_pooled_control_ignores_edges_and_node_order():
    model = PooledNodePredictor(dropout=0).eval()
    first, second = graph(), graph(edges=False)
    second.nodes.reverse()
    with torch.no_grad():
        a = model(model.prepare_graph(first))[0]
        b = model(model.prepare_graph(second))[0]
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("constructor", [PooledNodePredictor, TaskOnlyPredictor])
def test_control_batching_and_training(constructor):
    model = constructor(dropout=0)
    graphs = [graph(), graph(task="Match patterns", cost=20)]
    metrics = train_gnn(model, graphs, epochs=2, verbose=False)
    assert metrics["mse"] >= 0
    data = [prepare_model_graph(model, g) for g in graphs]
    scores, classes = model(Batch.from_data_list(data))
    torch.testing.assert_close(scores, torch.cat([model(d)[0] for d in data]))
    assert classes.shape == (2, 2)


def test_scaler_fits_training_only_and_never_mutates_statistics_at_prediction():
    model = ScaledPredictor(TaskConditionedPredictor(dropout=0))
    with pytest.raises(ValueError, match="Fit scaling"):
        model.prepare_graph(graph())
    train = [graph(), graph(cost=30)]
    raw = [prepare_model_graph(model.predictor, g) for g in train]
    expected = torch.cat([d.x for d in raw])
    expected[:, 64:66] = torch.log1p(expected[:, 64:66])
    model.fit(train)
    torch.testing.assert_close(model.node_mean[:66], expected[:, :66].mean(0))
    before = deepcopy(model.state_dict())
    output = model.prepare_graph(graph(cost=100000))
    assert torch.isfinite(output.x).all()
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])
    with pytest.raises(ValueError, match="already fitted"):
        model.fit([graph(cost=100000)])


def test_scaler_restores_statistics_and_predictions_from_checkpoint(tmp_path):
    model = ScaledPredictor(PooledNodePredictor(dropout=0)).fit([graph(), graph(cost=30)])
    model.eval()
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = ScaledPredictor(PooledNodePredictor(dropout=0))
    restored.load_state_dict(torch.load(path, weights_only=True))
    restored.eval()
    test = graph(cost=100)
    torch.testing.assert_close(
        model(model.prepare_graph(test))[0], restored(restored.prepare_graph(test))[0]
    )


def test_scaler_handles_constant_features_edgeless_graphs_and_rejects_bad_costs():
    model = ScaledPredictor(PooledNodePredictor(use_task=False))
    model.fit([graph(edges=False)])
    prepared = model.prepare_graph(graph(edges=False))
    assert torch.isfinite(prepared.x).all()
    assert prepared.edge_attr.shape == (0, 4)
    bad = graph(cost=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        model.prepare_graph(bad)
    with pytest.raises(ValueError, match="training graphs"):
        ScaledPredictor(PooledNodePredictor()).fit([])


def test_validation_metrics_weight_tasks_equally_and_count_prediction_ties():
    graphs = [graph(), graph(), graph(task="Other task")]
    graphs[0].performance, graphs[1].performance, graphs[2].performance = 0, 1, 1
    metrics = grouped_metrics(graphs, [0.5, 0.5, 0])
    assert metrics["task_macro_mse"] == pytest.approx(0.625)
    assert metrics["task_centered_mse"] == pytest.approx(0.125)
    assert metrics["within_task_pairs"] == 1
    assert metrics["within_task_concordance"] == 0.5


def test_supervision_audit_separates_edge_contrasts_and_conflicting_duplicates():
    first, second, duplicate, changed_nodes = graph(), graph(edges=False), graph(), graph()
    first.performance, second.performance, duplicate.performance = 0, 1, 1
    changed_nodes.nodes[0].content = "Different prompt"
    result = audit_graphs([first, second, duplicate, changed_nodes])
    assert result["fixed_node_cross_topology_pairs"] == 2
    assert result["fixed_node_cross_topology_pairs_with_different_outcomes"] == 1
    assert result["tasks_with_fixed_node_topology_outcome_contrasts"] == 1
    assert result["conflicting_exact_input_groups"] == 1
    assert result["graphs_in_conflicting_exact_input_groups"] == 2
    assert result["empirical_exact_input_mse_floor"] == pytest.approx(0.125)


def test_fresh_cohort_is_disjoint_controlled_and_contains_no_labels_or_reference_code():
    fixtures = [
        {
            "task_id": i,
            "prompt": f"Public task {i}",
            "code": f"def f_{i}(x):\n    return 'SECRET_REFERENCE_{i}'",
            "test_list": [f"assert f_{i}(1) == 'SECRET_REFERENCE_{i}'"],
        }
        for i in range(11, 43)
    ]
    plan = prepare_cohort(fixtures, {11, 12}, counts=(3, 2, 2), seed=8)
    assert plan == prepare_cohort(fixtures, {11, 12}, counts=(3, 2, 2), seed=8)
    ids = [t["task_id"] for part in plan["partitions"].values() for t in part]
    assert len(ids) == len(set(ids)) == 7
    assert not set(ids) & {11, 12}
    assert plan["workflow_runs"] == 7 * 3 * 2
    assert plan["agent_calls"] == 7 * 3 * 2 * 4
    for part in plan["partitions"].values():
        for task in part:
            candidates = task["candidates"]
            assert len({c["topology_id"] for c in candidates}) == 3
            nodes = [c["graph"]["nodes"] for c in candidates]
            assert nodes[0] == nodes[1] == nodes[2]
            for candidate in candidates:
                assert "performance" not in candidate["graph"]
                assert "label" not in candidate["graph"]
    import json

    assert "SECRET_REFERENCE" not in json.dumps(plan)
    with pytest.raises(ValueError, match="Not enough fresh"):
        prepare_cohort(fixtures, set(range(11, 43)))
