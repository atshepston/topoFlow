"""Task-conditioned graph prediction with capacity-matched feature controls."""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data

from topoflow.graph.embedder import SemanticEmbedder
from topoflow.graph.features import get_embedder, node_feature_dim
from topoflow.graph.protocol import WorkflowGraph
from topoflow.predictor.models import GATPredictor, GCNPredictor, graph_to_pyg


class TaskConditionedPredictor(nn.Module):
    """Broadcast task context to nodes before graph message passing.

    ``use_task=False`` zeros the task vector while retaining the architecture.
    ``use_edges=False`` removes communication edges while preserving node/task
    features and parameter count. Together they isolate task and graph effects.
    Task features contain the public problem statement, never IDs or outcomes.
    """

    def __init__(
        self,
        backbone: str = "gcn",
        input_dim: int = node_feature_dim(),
        task_dim: int = 64,
        context_dim: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_task: bool = True,
        use_edges: bool = True,
        task_embedder: SemanticEmbedder | None = None,
    ):
        super().__init__()
        if backbone not in {"gcn", "gat"}:
            raise ValueError("backbone must be gcn or gat")
        if min(task_dim, context_dim) < 1:
            raise ValueError("Task/context dimensions must be positive")
        self.task_dim = task_dim
        self.input_dim = input_dim
        self.use_task = use_task
        self.use_edges = use_edges
        self.task_embedder = task_embedder
        self.context = nn.Sequential(
            nn.Linear(task_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.Tanh(),
        )
        encoder = GCNPredictor if backbone == "gcn" else GATPredictor
        self.encoder = encoder(
            input_dim=input_dim + context_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    def prepare_graph(self, graph: WorkflowGraph, embed_dim: int = 64) -> Data:
        data = graph_to_pyg(graph, embed_dim)
        if self.use_task:
            text = graph.metadata.get("task")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Task-conditioned prediction requires metadata['task'] text")
            embedder = self.task_embedder or get_embedder()
            embedding = torch.as_tensor(embedder.embed(text), dtype=torch.float32)
            if embedding.shape != (self.task_dim,) or not torch.isfinite(embedding).all():
                raise ValueError(f"Task embedding must be finite with shape ({self.task_dim},)")
        else:
            embedding = torch.zeros(self.task_dim, dtype=torch.float32)
        # PyG concatenates this graph-level row to (batch_size, task_dim).
        data.task_embedding = embedding.unsqueeze(0)
        return data

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = getattr(data, "task_embedding", None)
        if embedding is None:
            raise ValueError("Use prepare_model_graph() to include task context")
        if data.x.size(0) == 0 or data.x.size(1) != self.input_dim:
            raise ValueError("Unexpected or empty node feature matrix")
        batch = data.batch
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        num_graphs = int(batch.max().item()) + 1
        if embedding.shape != (num_graphs, self.task_dim):
            raise ValueError("Expected one task embedding row per graph")
        # Enforce the ablation in forward too, for callers with prebuilt batches.
        context_input = embedding if self.use_task else torch.zeros_like(embedding)
        context = self.context(context_input.to(device=data.x.device, dtype=data.x.dtype))
        conditioned = data.clone()
        conditioned.x = torch.cat([data.x, context[batch]], dim=-1)
        if not self.use_edges:
            conditioned.edge_index = data.edge_index.new_empty((2, 0))
            conditioned.edge_attr = data.x.new_empty((0, data.edge_attr.size(-1)))
        return self.encoder(conditioned)
