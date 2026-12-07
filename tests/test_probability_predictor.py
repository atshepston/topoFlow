"""Boundaries that matter for honest probability-surrogate assessment."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from scripts.analyze_probability_rankings import rank_metrics
from scripts.benchmark_probabilities import input_key, make_splits, metrics
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.predictor.probabilistic import ProbabilityPredictor, probability_data
from topoflow.predictor.probability_surrogate import (
    ProbabilitySurrogate,
    load_probability_surrogate,
)


def fixture():
    graph = WorkflowGraph(
        nodes=[Node(3, "coder", 0, "Plan", 10), Node(9, "critic", 1, "Review", 20)],
        edges=[Edge(3, 9)],
        task_id="excluded-id",
        metadata={"task": "Sort"},
        performance=1,
        label=1,
    )
    vectors = {
        s: np.random.default_rng(i).normal(size=8) for i, s in enumerate(["Plan", "Review", "Sort"])
    }
    return graph, vectors


def test_probability_features_exclude_ids_outcomes_and_require_frozen_vectors():
    graph, vectors = fixture()
    a = probability_data(graph, vectors, 8)
    graph.performance, graph.label, graph.task_id = 0, 0, "new-private-id"
    graph.metadata.update(source="private-source", task_id=999)
    b = probability_data(graph, vectors, 8)
    for key in ["x", "scalars", "task_embedding", "edge_index"]:
        torch.testing.assert_close(a[key], b[key])
    with pytest.raises(KeyError):
        probability_data(graph, {}, 8)
    with pytest.raises(ValueError, match="Invalid frozen"):
        probability_data(graph, {**vectors, "Plan": [float("nan")] * 8}, 8)


@pytest.mark.parametrize(
    "family,use_edges", [("gat", True), ("gat", False), ("pooled", False), ("task_only", False)]
)
def test_probability_batch_checkpoint_and_permutation_invariance(family, use_edges):
    torch.manual_seed(42)
    graph, vectors = fixture()
    a = probability_data(graph, vectors, 8)
    other = deepcopy(graph)
    other.nodes.reverse()
    b = probability_data(other, vectors, 8)
    model = ProbabilityPredictor(
        family, use_edges=use_edges, embedding_dim=8, hidden_dim=8, dropout=0
    ).eval()
    with pytest.raises(ValueError, match="Fit normalization"):
        model(a)
    model.fit_scaling([a])
    with pytest.raises(ValueError, match="already"):
        model.fit_scaling([b])
    batch = Batch.from_data_list([a, b])
    p, classes = model(batch)
    assert torch.all((p > 0) & (p < 1))
    torch.testing.assert_close(p[0], p[1])
    torch.testing.assert_close(p, classes.softmax(1)[:, 1])
    torch.testing.assert_close(p[:1], model(a)[0])
    restored = ProbabilityPredictor(
        family, use_edges=use_edges, embedding_dim=8, hidden_dim=8, dropout=0
    ).eval()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored(batch)[0], p)
    before = model.scalar_mean.clone()
    a.scalars *= 100
    model(a)
    torch.testing.assert_close(before, model.scalar_mean)


def test_matched_edge_ablation_ignores_edges_but_graph_model_uses_direction():
    torch.manual_seed(7)
    graph, vectors = fixture()
    a = probability_data(graph, vectors, 8)
    b = a.clone()
    b.edge_index = b.edge_index.flip(0)
    model = ProbabilityPredictor(embedding_dim=8, hidden_dim=8, dropout=0).eval()
    model.fit_scaling([a])
    assert not torch.allclose(model(a)[0], model(b)[0], atol=1e-7, rtol=0)
    control = ProbabilityPredictor(use_edges=False, embedding_dim=8, hidden_dim=8, dropout=0).eval()
    control.load_state_dict(model.state_dict())
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in control.parameters()
    )
    torch.testing.assert_close(control(a)[0], control(b)[0])


def test_nested_task_splits_cover_once_and_have_no_task_overlap():
    groups = [f"{source}:{i}" for source in ["mbpp", "human"] for i in range(40)] * 3
    splits = make_splits(groups)
    assert splits == make_splits(groups)
    outer = []
    for split in splits:
        a, b, c = (set(split[k]) for k in ["train", "validation", "assessment"])
        assert not a & b and not a & c and not b & c
        assert a | b | c == set(groups)
        outer.extend(c)
    assert sorted(outer) == sorted(set(groups))


def test_recorded_pool_metrics_deduplicate_trials_and_average_prediction_ties():
    m = metrics([0, 1, 1], [0.5, 0.5, 0.5], ["a"] * 3, ["same", "same", "other"])
    assert m["brier"] == 0.25
    assert m["recorded_pool_top1_quality"] == 0.75
    assert m["recorded_pool_random_quality"] == 0.75
    assert m["within_task_concordance"] == 0.5
    with pytest.raises(ValueError, match="Invalid probability"):
        metrics([0], [1.1], ["a"], ["x"])
    row = {"task": "x", "nodes": {"0": "a", "1": "b"}, "edge_index": [[0, 1]], "label": 0}
    assert input_key(row) == input_key({**row, "label": 1, "workflow_id": 999})


def test_secondary_ranking_treats_roundoff_as_ties():
    records = [
        {"task": "a", "input_sha256": "x", "target": 0, "probability": 0.5},
        {"task": "a", "input_sha256": "y", "target": 1, "probability": 0.50000001},
    ]
    result = rank_metrics(records)
    assert result["within_task_concordance"] == 0.5
    assert result["top1_quality"] == result["random_quality"] == 0.5


def test_probability_ensemble_search_hook_and_checkpoint_bindings(tmp_path):
    import hashlib
    import json

    from topoflow.predictor.models import prepare_model_graph

    graph, _ = fixture()
    vectors = {
        s: np.random.default_rng(i).normal(size=1024).tolist()
        for i, s in enumerate(["Plan", "Review", "Sort"])
    }
    data = probability_data(graph, vectors)
    members = [
        ProbabilityPredictor(hidden_dim=8, dropout=0).fit_scaling([data]).eval() for _ in range(2)
    ]
    ensemble = ProbabilitySurrogate(members, vectors)
    p, logits = ensemble(prepare_model_graph(ensemble, graph))
    torch.testing.assert_close(p, torch.stack([m(data)[0] for m in members]).mean(0))
    torch.testing.assert_close(p, logits.softmax(1)[:, 1])
    unknown = deepcopy(graph)
    unknown.metadata["task"] = "Uncached task"
    with pytest.raises(ValueError, match="strict full-dimensional"):
        ensemble.prepare_graph(unknown)

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    protocol = tmp_path / "protocol.json"
    cache = tmp_path / "embeddings.json"
    write(protocol, {"protocol": "full-source-probability-development-v1", "folds": [{}, {}]})
    write(cache, vectors)
    write(tmp_path / "embedding_manifest.json", {"sha256": digest(cache)})
    for fold, member in enumerate(members):
        checkpoint = tmp_path / f"model{fold}.pt"
        torch.save(
            {
                "state_dict": member.state_dict(),
                "config": {"hidden_dim": 8, "dropout": 0},
                "protocol_sha256": digest(protocol),
                "embedding_sha256": digest(cache),
            },
            checkpoint,
        )
        write(
            tmp_path / f"fold{fold}/selection.json",
            {"selected_gat": {"checkpoint": checkpoint.name, "sha256": digest(checkpoint)}},
        )
    restored = load_probability_surrogate(tmp_path)
    torch.testing.assert_close(restored(restored.prepare_graph(graph))[0], p)
    cache.write_text("{}")
    with pytest.raises(ValueError, match="cache changed"):
        load_probability_surrogate(tmp_path)
