"""Task-only and pooled-node controls for task-conditioned graph predictors."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import global_max_pool, global_mean_pool

from topoflow.graph.features import get_embedder, node_feature_dim
from topoflow.predictor.conditioned import TaskConditionedPredictor
from topoflow.predictor.models import graph_to_pyg


class TaskOnlyPredictor(nn.Module):
    """Predict task difficulty from public problem text, ignoring the workflow."""

    def __init__(self, task_dim=64, hidden_dim=32, dropout=0.1, task_embedder=None):
        super().__init__()
        self.task_dim = task_dim
        self.task_embedder = task_embedder
        self.shared = nn.Sequential(
            nn.Linear(task_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.regressor = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 2)

    def prepare_graph(self, graph, embed_dim=64):
        text = graph.metadata.get("task")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Task-only prediction requires metadata['task'] text")
        vector = torch.as_tensor(
            (self.task_embedder or get_embedder()).embed(text), dtype=torch.float32
        )
        if vector.shape != (self.task_dim,) or not torch.isfinite(vector).all():
            raise ValueError("Invalid task embedding")
        data = graph_to_pyg(graph, embed_dim)
        data.task_embedding = vector.unsqueeze(0)
        return data

    def forward(self, data):
        features = self.shared(data.task_embedding)
        return self.regressor(features).reshape(-1), self.classifier(features)


class _PooledEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.nodes = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.regressor = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Linear(2 * hidden_dim, 2)

    def forward(self, data):
        features = self.nodes(data.x)
        batch = data.batch
        if batch is None:
            batch = torch.zeros(features.size(0), dtype=torch.long, device=features.device)
        pooled = torch.cat(
            [global_mean_pool(features, batch), global_max_pool(features, batch)], dim=-1
        )
        return self.regressor(pooled).reshape(-1), self.classifier(pooled)


class PooledNodePredictor(TaskConditionedPredictor):
    """Apply shared node transforms and mean/max pooling, ignoring every edge.

    Task context is broadcast before node transforms, matching the conditioned
    GNN's inputs. This control tests task/node interactions without message passing.
    Parameter counts differ from the GNN and must be reported in comparisons.
    """

    def __init__(
        self,
        input_dim: int = node_feature_dim(),
        task_dim=64,
        context_dim=16,
        hidden_dim=64,
        dropout=0.1,
        use_task=True,
        task_embedder=None,
    ):
        super().__init__(
            input_dim=input_dim,
            task_dim=task_dim,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_task=use_task,
            use_edges=False,
            task_embedder=task_embedder,
        )
        self.encoder = _PooledEncoder(input_dim + context_dim, hidden_dim, dropout)
