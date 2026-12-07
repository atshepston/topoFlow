"""Small target-trained predictors with task-conditioned message passing.

Uses public pre-execution inputs only. All variants receive the same declared
runner summaries, including topology summaries; the no-edge control isolates
message passing beyond those summaries. Historical source models are unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool

from topoflow.predictor.probabilistic import probability_data
from topoflow.predictor.target_calibration import runner_features


def target_data(graph, vectors, embedding_dim=1024, final_node_id=99):
    data = probability_data(graph, vectors, embedding_dim)
    del data.y
    if sum(n.node_id == final_node_id for n in graph.nodes) != 1:
        raise ValueError("Declare exactly one final output node")
    data.final_mask = torch.tensor([n.node_id == final_node_id for n in graph.nodes])
    data.runner = torch.tensor(
        runner_features(graph, final_node_id, 2048, 2048), dtype=torch.float32
    ).unsqueeze(0)
    return data


class TaskConditionedPredictor(nn.Module):
    def __init__(
        self, family="gat", use_edges=True, embedding_dim=1024, hidden_dim=16, layers=3, dropout=0.1
    ):
        super().__init__()
        if family not in {"gat", "pooled"}:
            raise ValueError("Unknown target model family")
        self.config = dict(
            family=family,
            use_edges=use_edges,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            layers=layers,
            dropout=dropout,
        )
        self.family, self.use_edges, self.dropout = family, use_edges, dropout
        self.register_buffer("scalar_mean", torch.zeros(2))
        self.register_buffer("scalar_scale", torch.ones(2))
        self.register_buffer("runner_mean", torch.zeros(10))
        self.register_buffer("runner_scale", torch.ones(10))
        self.register_buffer("fitted", torch.tensor(False))
        self.task_projection = nn.Linear(embedding_dim, hidden_dim)
        self.node_projection = nn.Linear(embedding_dim + 3, hidden_dim)
        self.task_updates = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        if family == "gat":
            self.incoming = nn.ModuleList(
                [GATConv(hidden_dim, hidden_dim, heads=2, concat=False) for _ in range(layers)]
            )
            self.outgoing = nn.ModuleList(
                [GATConv(hidden_dim, hidden_dim, heads=2, concat=False) for _ in range(layers)]
            )
        else:
            self.updates = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(4 * hidden_dim + 10, 16), nn.ReLU(), nn.Linear(16, 1))

    def fit_scaling(self, data, weights):
        if bool(self.fitted):
            raise ValueError("Normalization already fitted")
        if not data or len(data) != len(weights) or any(w <= 0 for w in weights):
            raise ValueError("Expected training graphs and positive weights")

        def moments(values, row_weights):
            w = torch.tensor(row_weights, dtype=torch.float32)
            w = w / w.sum()
            mean = (values * w[:, None]).sum(0)
            scale = ((values - mean).square() * w[:, None]).sum(0).sqrt()
            return mean, torch.where(scale < 1e-6, torch.ones_like(scale), scale)

        values = torch.cat([d.scalars for d in data])
        node_weights = [
            w / d.num_nodes for d, w in zip(data, weights, strict=True) for _ in range(d.num_nodes)
        ]
        self.scalar_mean.copy_(moments(values, node_weights)[0])
        self.scalar_scale.copy_(moments(values, node_weights)[1])
        mean, scale = moments(torch.cat([d.runner for d in data]), weights)
        self.runner_mean.copy_(mean)
        self.runner_scale.copy_(scale)
        self.fitted.fill_(True)
        return self

    def forward(self, data):
        if not bool(self.fitted):
            raise ValueError("Fit training normalization before prediction")
        batch = data.batch
        if batch is None:
            batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
        task = torch.tanh(self.task_projection(data.task_embedding))
        features = torch.cat(
            [
                data.x,
                (data.scalars - self.scalar_mean) / self.scalar_scale,
                data.final_mask[:, None].float(),
            ],
            dim=1,
        )
        x = F.relu(self.node_projection(features) + task[batch])
        edges = data.edge_index if self.use_edges else data.edge_index.new_empty((2, 0))
        for i, norm in enumerate(self.norms):
            if self.family == "gat":
                update = (self.incoming[i](x, edges) + self.outgoing[i](x, edges.flip(0))) / 2
            else:
                update = self.updates[i](x)
            update = F.relu(update + self.task_updates[i](task)[batch])
            x = norm(x + F.dropout(update, self.dropout, self.training))
        final = global_mean_pool(x[data.final_mask], batch[data.final_mask], size=len(task))
        pooled = torch.cat(
            [
                global_mean_pool(x, batch),
                global_max_pool(x, batch),
                final,
                task,
                (data.runner - self.runner_mean) / self.runner_scale,
            ],
            dim=1,
        )
        return self.head(pooled).reshape(-1)


def ranking_pairs(groups, keys, targets, weights):
    """Construct comparisons from training inputs only; repeats share one vote.

    Each variable family contributes total weight one to the ranking objective.
    Tied empirical outcomes contribute no ranking constraint.
    """
    result = []
    for group in sorted(set(groups)):
        inputs = {}
        for i, (g, key) in enumerate(zip(groups, keys, strict=True)):
            if g == group:
                inputs.setdefault(key, []).append(i)
        means = {
            key: float(np.average([targets[i] for i in ids], weights=[weights[i] for i in ids]))
            for key, ids in inputs.items()
        }
        pairs = [
            (inputs[a], inputs[b])
            for a in sorted(inputs)
            for b in sorted(inputs)
            if means[a] > means[b]
        ]
        if pairs:
            result.append(pairs)
    return result


def ranking_loss(logits, pairs, weights):
    if not pairs:
        return logits.sum() * 0
    values = []
    for family in pairs:
        comparisons = []
        for better, worse in family:
            a = (logits[better] * weights[better]).sum() / weights[better].sum()
            b = (logits[worse] * weights[worse]).sum() / weights[worse].sum()
            comparisons.append(F.softplus(b - a))
        values.append(torch.stack(comparisons).mean())
    return torch.stack(values).mean()


def fit_target(data, targets, weights, groups, keys, config, training, seed):
    """Train only supplied rows. No validation/assessment labels or early stopping."""
    torch.manual_seed(seed)
    model = TaskConditionedPredictor(**config).fit_scaling(data, weights)
    batch = Batch.from_data_list(data)
    y = torch.tensor(targets, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    pairs = ranking_pairs(groups, keys, targets, weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    history = []
    model.train()
    for epoch in range(training["epochs"]):
        optimizer.zero_grad()
        logits = model(batch)
        bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum()
        rank = ranking_loss(logits, pairs, w)
        loss = bce + training["ranking_weight"] * rank
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite target-training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if epoch in {0, training["epochs"] - 1}:
            history.append(
                dict(
                    epoch=epoch + 1,
                    bce=float(bce.detach()),
                    rank=float(rank.detach()),
                    loss=float(loss.detach()),
                )
            )
    return model.eval(), history
