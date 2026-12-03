"""Training and evaluation for workflow performance predictors.

Provides a simple train/eval loop for GCN/GAT predictors and baselines,
with standard metrics (MSE, MAE, R^2 for regression; accuracy, F1 for
classification).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch

from topoflow.graph.protocol import WorkflowGraph
from topoflow.predictor.models import (
    CostHeuristic,
    FeatureMLP,
    GCNPredictor,
    prepare_model_graph,
)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics: MSE, MAE, R^2."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mse": mse, "mae": mae, "r2": r2}


def _compute_clf_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute classification metrics: accuracy, F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    acc = float(np.mean(y_true == y_pred))
    # F1 for the positive class
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"accuracy": acc, "f1": f1}


def train_gnn(
    model: nn.Module,
    graphs: list[WorkflowGraph],
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 16,
    embed_dim: int = 64,
    weight_decay: float = 1e-4,
    verbose: bool = True,
) -> dict[str, float]:
    """Train a GCN/GAT predictor on a list of workflow graphs.

    Args:
        model: A GCNPredictor or GATPredictor.
        graphs: List of WorkflowGraphs with performance labels.
        epochs: Number of training epochs.
        lr: Learning rate.
        batch_size: Batch size.
        embed_dim: Embedding dimension.
        weight_decay: L2 regularization.
        verbose: Print progress.

    Returns:
        Final training metrics dict.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    clf_loss_fn = nn.CrossEntropyLoss()

    data_list = [prepare_model_graph(model, g, embed_dim) for g in graphs]
    y_true = np.array([g.performance for g in graphs])
    labels_true = np.array([g.label for g in graphs])

    final_metrics = {}
    for epoch in range(epochs):
        model.train()
        # Shuffle
        perm = torch.randperm(len(data_list))
        total_loss = 0.0
        for start in range(0, len(data_list), batch_size):
            idx = perm[start : start + batch_size]
            batch = Batch.from_data_list([data_list[i] for i in idx])
            optimizer.zero_grad()
            score, cls = model(batch)
            # batch.y is the performance label
            loss = loss_fn(score, batch.y)
            # Classification loss
            if batch.label is not None:
                loss = loss + clf_loss_fn(cls, batch.label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        avg_loss = total_loss / len(data_list)
        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"Epoch {epoch}: loss={avg_loss:.4f}")

    # Final evaluation
    model.eval()
    with torch.no_grad():
        all_scores = []
        all_cls = []
        for d in data_list:
            score, cls = model(d)
            all_scores.append(score.item())
            all_cls.append(cls.argmax(dim=-1).item())
    final_metrics = _compute_metrics(y_true, np.array(all_scores))
    final_metrics["label_accuracy"] = _compute_clf_metrics(labels_true, np.array(all_cls))[
        "accuracy"
    ]
    return final_metrics


def evaluate_gnn(
    model: nn.Module,
    graphs: list[WorkflowGraph],
    embed_dim: int = 64,
) -> dict[str, float]:
    """Evaluate a trained GNN on a list of workflow graphs."""
    model.eval()
    with torch.no_grad():
        all_scores = []
        all_cls = []
        for g in graphs:
            d = prepare_model_graph(model, g, embed_dim)
            score, cls = model(d)
            all_scores.append(score.item())
            all_cls.append(cls.argmax(dim=-1).item())
    y_true = np.array([g.performance for g in graphs])
    labels_true = np.array([g.label for g in graphs])
    metrics = _compute_metrics(y_true, np.array(all_scores))
    metrics["label_accuracy"] = _compute_clf_metrics(labels_true, np.array(all_cls))["accuracy"]
    return metrics


def evaluate_baseline_mlp(
    graphs: list[WorkflowGraph],
    hidden_dim: int = 32,
    train_graphs: list[WorkflowGraph] | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Fit on training tasks and score only the held-out evaluation graphs."""
    from topoflow.graph.features import build_graph_features, graph_feature_dim
    from topoflow.predictor.splits import assert_disjoint, grouped_split, seed_everything

    if train_graphs is None:
        train_graphs, _, graphs = grouped_split(graphs, seed=seed, validation_fraction=0)
    assert_disjoint(train_graphs, graphs)
    seed_everything(seed)
    X_train = np.stack([build_graph_features(g) for g in train_graphs])
    X = np.stack([build_graph_features(g) for g in graphs])
    # Fit normalization on training data only.
    mean, scale = X_train.mean(axis=0), X_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    X_train = (X_train - mean) / scale
    X = (X - mean) / scale
    y_train = np.array([g.performance for g in train_graphs])
    y = np.array([g.performance for g in graphs])
    X_t = torch.tensor(X, dtype=torch.float32)
    train_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    model = FeatureMLP(input_dim=graph_feature_dim(), hidden_dim=hidden_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for _ in range(100):
        model.train()
        optimizer.zero_grad()
        pred, _ = model(train_t)
        loss = loss_fn(pred, y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred, _ = model(X_t)
    metrics = _compute_metrics(y, pred.numpy())
    labels_true = np.array([g.label for g in graphs])
    labels_pred = (pred.numpy() > 0.5).astype(int)
    metrics["label_accuracy"] = _compute_clf_metrics(labels_true, labels_pred)["accuracy"]
    return metrics


def evaluate_cost_heuristic(graphs: list[WorkflowGraph]) -> dict[str, float]:
    """Evaluate the CostHeuristic baseline on a list of workflow graphs."""
    heuristic = CostHeuristic()
    y_true = np.array([g.performance for g in graphs])
    y_pred = np.array([heuristic.predict(g) for g in graphs])
    metrics = _compute_metrics(y_true, y_pred)
    labels_true = np.array([g.label for g in graphs])
    labels_pred = np.array([heuristic.predict_label(g) for g in graphs])
    metrics["label_accuracy"] = _compute_clf_metrics(labels_true, labels_pred)["accuracy"]
    return metrics


def compare_all(
    graphs: list[WorkflowGraph],
    train_graphs: list[WorkflowGraph] | None = None,
    epochs: int = 50,
) -> dict[str, dict[str, float]]:
    """Train and evaluate all models/baselines, return a comparison table.

    Args:
        graphs: Evaluation graphs.
        train_graphs: Training graphs (defaults to graphs if None).
        epochs: Number of training epochs for the GNN.

    Returns:
        Dict mapping model name -> metrics dict.
    """
    from topoflow.predictor.splits import assert_disjoint, grouped_split, seed_everything

    if train_graphs is None:
        train_graphs, _, graphs = grouped_split(graphs, validation_fraction=0)
    assert_disjoint(train_graphs, graphs)
    seed_everything(42)
    results = {}

    # GNN
    gnn = GCNPredictor()
    train_gnn(gnn, train_graphs, epochs=epochs, verbose=False)
    results["GCN"] = evaluate_gnn(gnn, graphs)

    # Baselines
    results["FeatureMLP"] = evaluate_baseline_mlp(graphs, train_graphs=train_graphs)
    results["CostHeuristic"] = evaluate_cost_heuristic(graphs)

    mean_score = float(np.mean([g.performance for g in train_graphs]))
    results["TrainMean"] = _compute_metrics(
        np.array([g.performance for g in graphs]), np.full(len(graphs), mean_score)
    )
    return results
