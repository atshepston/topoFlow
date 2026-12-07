"""Bounded workflow success probabilities with directional residual message passing.

This is a separate development model; historical regressors are unchanged.
Only public task text, pre-execution node prompts, and declared edges are inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool


def probability_data(graph, vectors, embedding_dim=1024):
    """Use a frozen text cache, never silently fall back to hash embeddings."""

    def vector(text):
        value = np.asarray(vectors[text], dtype=np.float32)
        if value.shape != (embedding_dim,) or not np.isfinite(value).all():
            raise ValueError("Invalid frozen embedding")
        return value

    nodes = graph.nodes
    if not nodes:
        raise ValueError("Cannot predict an empty workflow")
    index = {n.node_id: i for i, n in enumerate(nodes)}
    if len(index) != len(nodes):
        raise ValueError("Duplicate node IDs")
    scalars = np.array([[n.turn_index, n.token_cost] for n in nodes], dtype=np.float32)
    if not np.isfinite(scalars).all() or (scalars < 0).any():
        raise ValueError("Invalid pre-execution node scalars")
    return Data(
        x=torch.tensor(np.stack([vector(n.content) for n in nodes])),
        scalars=torch.tensor(np.log1p(scalars)),
        edge_index=torch.tensor(
            [[index[e.src] for e in graph.edges], [index[e.dst] for e in graph.edges]],
            dtype=torch.long,
        ).reshape(2, -1),
        task_embedding=torch.tensor(vector(graph.metadata["task"])).unsqueeze(0),
        y=torch.tensor([graph.performance], dtype=torch.float32),
    )


class ProbabilityPredictor(nn.Module):
    """Residual directed GAT or pooled/task controls, trained with binary log loss.

    Separate forward/reverse channels retain edge direction. Mean/max pooling
    retains node diversity; late task fusion avoids mixing the same task vector
    repeatedly through graph convolutions. The no-edge GAT has identical capacity.
    """

    def __init__(
        self,
        family="gat",
        use_task=True,
        use_edges=True,
        embedding_dim=1024,
        hidden_dim=32,
        dropout=0.2,
    ):
        super().__init__()
        if family not in {"gat", "pooled", "task_only"}:
            raise ValueError("Unknown model family")
        self.family, self.use_task, self.use_edges = family, use_task, use_edges
        self.dropout = dropout
        self.register_buffer("scalar_mean", torch.zeros(2))
        self.register_buffer("scalar_scale", torch.ones(2))
        self.register_buffer("fitted", torch.tensor(False))
        self.node_projection = nn.Linear(embedding_dim + 2, hidden_dim)
        self.context = nn.Sequential(nn.Linear(embedding_dim, hidden_dim), nn.Tanh())
        if family == "gat":
            self.incoming = nn.ModuleList(
                [GATConv(hidden_dim, hidden_dim, heads=2, concat=False) for _ in range(2)]
            )
            self.outgoing = nn.ModuleList(
                [GATConv(hidden_dim, hidden_dim, heads=2, concat=False) for _ in range(2)]
            )
        else:
            self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(2)])
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def fit_scaling(self, training_data):
        if bool(self.fitted):
            raise ValueError("Normalization has already been fitted")
        values = torch.cat([d.scalars for d in training_data])
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite training features")
        self.scalar_mean.copy_(values.mean(0))
        self.scalar_scale.copy_(values.std(0, unbiased=False).clamp_min(1e-6))
        self.fitted.fill_(True)
        return self

    def logits(self, data):
        if not bool(self.fitted):
            raise ValueError("Fit normalization on training inputs first")
        batch = data.batch
        if batch is None:
            batch = torch.zeros(len(data.x), dtype=torch.long, device=data.x.device)
        task = data.task_embedding
        context = self.context(task if self.use_task else torch.zeros_like(task))
        if self.family == "task_only":
            pooled = context.new_zeros((len(context), 2 * context.shape[1] + 1))
        else:
            x = F.relu(
                self.node_projection(
                    torch.cat(
                        [
                            data.x,
                            (data.scalars - self.scalar_mean) / self.scalar_scale,
                        ],
                        dim=1,
                    )
                )
            )
            edges = data.edge_index if self.use_edges else data.edge_index.new_empty((2, 0))
            for layer, norm in enumerate(self.norms):
                if self.family == "gat":
                    update = (
                        self.incoming[layer](x, edges) + self.outgoing[layer](x, edges.flip(0))
                    ) / 2
                else:
                    update = self.layers[layer](x)
                x = norm(x + F.dropout(F.relu(update), self.dropout, self.training))
            pooled = torch.cat(
                [
                    global_mean_pool(x, batch),
                    global_max_pool(x, batch),
                    torch.bincount(batch, minlength=len(context)).float().log1p().unsqueeze(1),
                ],
                dim=1,
            )
        return self.head(torch.cat([pooled, context], dim=1)).reshape(-1)

    def forward(self, data):
        logits = self.logits(data)
        # Compatible with search APIs, without a separate classification objective.
        return logits.sigmoid(), torch.stack([torch.zeros_like(logits), logits], dim=1)
