"""Task context, batching, ablations, and integration with the research pipeline."""

from copy import deepcopy

import pytest
import torch
from torch_geometric.data import Batch

from topoflow.analysis.edge_importance import edge_importance_scores
from topoflow.graph.features import configure_embedder
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.predictor.conditioned import TaskConditionedPredictor
from topoflow.predictor.models import GCNPredictor, graph_to_pyg, prepare_model_graph
from topoflow.predictor.splits import seed_everything
from topoflow.predictor.train import evaluate_gnn, train_gnn
from topoflow.search.score import search


def graph(task="Implement a sorting function.", star=False, score=0.8):
    return WorkflowGraph(
        nodes=[Node(i, "coder", i, f"Agent role {i}", i + 2.0) for i in range(4)],
        edges=([Edge(0, i) for i in range(1, 4)] if star else [Edge(i, i + 1) for i in range(3)]),
        task_id=task,
        performance=score,
        label=int(score > 0.5),
        metadata={"task": task},
    )


@pytest.fixture(autouse=True)
def hash_features():
    configure_embedder()


@pytest.mark.parametrize("backbone", ["gcn", "gat"])
def test_different_tasks_with_identical_nodes_have_distinct_conditioned_inputs(backbone):
    seed_everything(42)
    first, second = graph(), graph("Design a distributed rate limiter.")
    model = TaskConditionedPredictor(backbone=backbone, dropout=0)
    model.eval()
    a, b = prepare_model_graph(model, first), prepare_model_graph(model, second)
    assert torch.equal(a.x, b.x)
    assert not torch.equal(a.task_embedding, b.task_embedding)
    assert not torch.equal(model(a)[0], model(b)[0])


@pytest.mark.parametrize("backbone", ["gcn", "gat"])
def test_batch_predictions_match_individual_task_assignments(backbone):
    seed_everything(42)
    model = TaskConditionedPredictor(backbone=backbone, dropout=0)
    model.eval()
    data = [
        prepare_model_graph(model, graph()),
        prepare_model_graph(model, graph("Find matching string patterns.", star=True)),
    ]
    batch = Batch.from_data_list(data)
    assert batch.task_embedding.shape == (2, 64)
    scores, classes = model(batch)
    torch.testing.assert_close(scores, torch.cat([model(d)[0] for d in data]), atol=1e-6, rtol=1e-5)
    assert classes.shape == (2, 2)


def test_ablation_preserves_parameter_count_and_removes_task_information():
    full = TaskConditionedPredictor()
    masked = TaskConditionedPredictor(use_task=False, use_edges=False)
    assert sum(p.numel() for p in full.parameters()) == sum(p.numel() for p in masked.parameters())
    a, b = masked.prepare_graph(graph()), masked.prepare_graph(graph("A different task."))
    masked.eval()
    assert torch.equal(a.task_embedding, b.task_embedding)
    torch.testing.assert_close(masked(a)[0], masked(b)[0])


def test_no_edge_control_ignores_only_structure_and_does_not_mutate_batches():
    model = TaskConditionedPredictor(use_edges=False, dropout=0)
    model.eval()
    a, b = model.prepare_graph(graph()), model.prepare_graph(graph(star=True))
    original_x, original_edges = a.x.clone(), a.edge_index.clone()
    torch.testing.assert_close(model(a)[0], model(b)[0])
    assert torch.equal(a.x, original_x)
    assert torch.equal(a.edge_index, original_edges)


def test_target_values_and_task_ids_never_enter_task_features():
    model = TaskConditionedPredictor(dropout=0)
    model.eval()
    first = graph()
    second = deepcopy(first)
    second.task_id, second.performance, second.label = "secret_target_id", 0.0, 0
    second.metadata["expected_solution"] = "Hidden reference and tests"
    a, b = model.prepare_graph(first), model.prepare_graph(second)
    assert torch.equal(a.task_embedding, b.task_embedding)
    torch.testing.assert_close(model(a)[0], model(b)[0])


def test_missing_task_and_incorrect_preparation_fail_explicitly():
    model = TaskConditionedPredictor()
    missing = graph()
    missing.metadata.clear()
    with pytest.raises(ValueError, match="requires"):
        model.prepare_graph(missing)
    with pytest.raises(ValueError, match="prepare_model_graph"):
        model(graph_to_pyg(graph()))


def test_legacy_models_keep_the_same_features_and_predictions():
    model = GCNPredictor(dropout=0)
    model.eval()
    original, generic = graph_to_pyg(graph()), prepare_model_graph(model, graph())
    assert torch.equal(original.x, generic.x)
    torch.testing.assert_close(model(original)[0], model(generic)[0])


def test_training_search_and_edge_analysis_use_task_preparation():
    seed_everything(3)
    model = TaskConditionedPredictor(hidden_dim=16, dropout=0)
    data = [graph(), graph("Plan a web service.", star=True, score=0.4)]
    train_gnn(model, data, epochs=2, verbose=False)
    assert evaluate_gnn(model, data)["mse"] >= 0
    assert len(search(model, graph(), k=2)) == 2
    assert len(edge_importance_scores(model, graph())) == 3


def test_can_fit_opposite_topology_preferences_for_different_tasks():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed_everything(7)
        graphs = [
            graph("Sequential reasoning task.", score=0.1),
            graph("Sequential reasoning task.", star=True, score=0.9),
            graph("Independent parallel task.", score=0.9),
            graph("Independent parallel task.", star=True, score=0.1),
        ]
        model = TaskConditionedPredictor(hidden_dim=32, dropout=0)
        train_gnn(model, graphs, epochs=300, lr=0.005, batch_size=4, weight_decay=0, verbose=False)
        assert evaluate_gnn(model, graphs)["mse"] < 0.02
    finally:
        torch.set_num_threads(previous_threads)
