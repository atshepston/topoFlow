"""Information boundaries and optimization invariants for target-trained models."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.predictor.task_conditioned import (
    TaskConditionedPredictor,
    fit_target,
    ranking_loss,
    ranking_pairs,
    target_data,
)


def fixture():
    graph = WorkflowGraph(
        nodes=[Node(3, "planner", 0, "plan", 5), Node(99, "final", 1, "code", 5)],
        edges=[Edge(3, 99)],
        metadata={"task": "sort"},
    )
    vectors = {
        text: np.random.default_rng(i).normal(size=8)
        for i, text in enumerate(["plan", "code", "sort"])
    }
    return graph, vectors


def test_target_inputs_exclude_outcomes_provenance_and_generated_text():
    graph, vectors = fixture()
    original = target_data(graph, vectors, 8)
    graph.performance = graph.label = 1
    graph.task_id = "private_identifier"
    graph.metadata.update(output="correct answer", tokens_used=123, score=1, source="private")
    altered = target_data(graph, vectors, 8)
    assert "y" not in original and "y" not in altered
    assert set(original.keys()) == set(altered.keys())
    for key in original.keys():
        torch.testing.assert_close(original[key], altered[key])
    with pytest.raises(ValueError, match="final output node"):
        target_data(graph, vectors, 8, final_node_id=100)


def test_task_conditioning_changes_message_representation_before_readout():
    graph, vectors = fixture()
    data = target_data(graph, vectors, 8)
    torch.manual_seed(7)
    model = TaskConditionedPredictor(embedding_dim=8, hidden_dim=8, dropout=0)
    model.fit_scaling([data], [1])
    observed = []

    def capture(_, args):
        observed.append(args[0].detach().clone())

    hook = model.incoming[0].register_forward_pre_hook(capture)
    model(data)
    altered = data.clone()
    altered.task_embedding = -altered.task_embedding
    model(altered)
    hook.remove()
    assert not torch.allclose(observed[0], observed[1])


def test_matched_no_edge_control_and_checkpoint_batch_invariance():
    graph, vectors = fixture()
    data = target_data(graph, vectors, 8)
    reversed_edges = data.clone()
    reversed_edges.edge_index = data.edge_index.flip(0)
    torch.manual_seed(7)
    model = TaskConditionedPredictor(embedding_dim=8, hidden_dim=8, dropout=0).eval()
    with pytest.raises(ValueError, match="normalization"):
        model(data)
    model.fit_scaling([data], [1])
    control = TaskConditionedPredictor(
        use_edges=False, embedding_dim=8, hidden_dim=8, dropout=0
    ).eval()
    control.load_state_dict(model.state_dict())
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in control.parameters()
    )
    torch.testing.assert_close(control(data), control(reversed_edges))
    assert not torch.allclose(model(data), model(reversed_edges))
    batch = Batch.from_data_list([data, reversed_edges])
    torch.testing.assert_close(model(batch)[0], model(data)[0])
    before = model.runner_mean.clone()
    altered = data.clone()
    altered.runner *= 100
    model(altered)
    torch.testing.assert_close(before, model.runner_mean)
    with pytest.raises(ValueError, match="already fitted"):
        model.fit_scaling([altered], [1])


def test_ranking_loss_is_family_local_repeat_invariant_and_correctly_directed():
    pairs = ranking_pairs(["a", "a", "b"], ["x", "y", "z"], [1, 0, 0], [1, 1, 1])
    logits = torch.tensor([1.0, -1.0, 99.0], requires_grad=True)
    loss = ranking_loss(logits, pairs, torch.ones(3))
    repeated = ranking_pairs(
        ["a", "a", "a", "b"], ["x", "x", "y", "z"], [1, 1, 0, 0], [0.5, 0.5, 1, 1]
    )
    repeat_loss = ranking_loss(
        torch.tensor([1.0, 1.0, -1.0, 99.0]), repeated, torch.tensor([0.5, 0.5, 1, 1])
    )
    torch.testing.assert_close(loss, repeat_loss)
    loss.backward()
    assert logits.grad[0] < 0 and logits.grad[1] > 0 and logits.grad[2] == 0
    assert not ranking_pairs(["a", "b"], ["x", "y"], [1, 0], [1, 1])


def test_fixed_seed_training_updates_encoder_and_never_reads_data_y():
    graph, vectors = fixture()
    data = target_data(graph, vectors, 8)
    second = deepcopy(data)
    second.runner[:, 0] += 1
    config = dict(embedding_dim=8, hidden_dim=8, dropout=0, layers=1)
    training = dict(epochs=3, learning_rate=0.003, weight_decay=0.01, ranking_weight=0.5)
    inputs = [data, second]
    model, _ = fit_target(inputs, [1, 0], [1, 1], ["a", "a"], ["x", "y"], config, training, 7)
    for item in inputs:
        item.y = torch.tensor([1000.0])
    repeated, _ = fit_target(inputs, [1, 0], [1, 1], ["a", "a"], ["x", "y"], config, training, 7)
    torch.manual_seed(7)
    initial = TaskConditionedPredictor(**config)
    assert not torch.equal(model.task_projection.weight, initial.task_projection.weight)
    assert not torch.equal(model.incoming[0].lin.weight, initial.incoming[0].lin.weight)
    for name, state in model.state_dict().items():
        torch.testing.assert_close(state, repeated.state_dict()[name])


def test_training_path_matches_fixed_duration_fit_without_validation_updates():
    from scripts.regularize_target_gnn import fit_path

    graph, vectors = fixture()
    data = target_data(graph, vectors, 8)
    second = data.clone()
    second.runner[:, 0] += 1
    config = dict(embedding_dim=8, hidden_dim=8, dropout=0.1, layers=1)
    training = dict(epochs=3, learning_rate=0.003, weight_decay=0.01, ranking_weight=0.5)
    args = ([data, second], [1, 0], [1, 1], ["a", "a"], ["x", "y"])
    path = fit_path(*args, config, training, 7, [data], [1, 3])
    model, _ = fit_target(*args, config, training, 7)
    np.testing.assert_allclose(path["3"], model(data).sigmoid().detach().numpy(), atol=1e-7)


def test_inner_selection_uses_only_inner_labels_and_falls_back_when_neural_is_harmful():
    from scripts.regularize_target_gnn import select_inner

    records = [dict(target=y, weight=1.0) for y in [1, 0, 1, 0, 1, 0]]
    rules = dict(epoch_candidates=[5], neural_weights=[0.5, 1.0], seeds=[7, 21, 42])
    inner = [
        dict(
            training_rows=[2, 3],
            validation_rows=[4, 5],
            seed_predictions={str(s): {"5": [0.01, 0.99]} for s in rules["seeds"]},
        )
    ]
    selected, _ = select_inner(records, inner, rules)
    assert selected["epochs"] == selected["neural_weight"] == 0
    changed = deepcopy(records)
    changed[0]["target"], changed[1]["target"] = 0, 1
    assert select_inner(changed, inner, rules)[0] == selected
    inner[0]["seed_predictions"] = {str(s): {"5": [0.99, 0.01]} for s in rules["seeds"]}
    assert select_inner(records, inner, rules)[0]["neural_weight"] == 1
