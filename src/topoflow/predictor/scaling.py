"""Train-fitted feature scaling that travels with a predictor's state dict."""

from __future__ import annotations

import torch
from torch import nn

from topoflow.graph.features import node_feature_dim
from topoflow.predictor.models import prepare_model_graph


class ScaledPredictor(nn.Module):
    """Log-transform nonnegative turn/cost features, then standardize on training nodes.

    Content embeddings are standardized too; role one-hots stay unchanged. Edge
    categories stay unchanged and edge cost is log-transformed/standardized.
    Task vectors keep their existing L2 normalization. Fit only on training graphs.
    """

    def __init__(self, predictor, embed_dim=64):
        super().__init__()
        self.predictor = predictor
        self.embed_dim = embed_dim
        self.register_buffer("node_mean", torch.zeros(node_feature_dim(embed_dim)))
        self.register_buffer("node_scale", torch.ones(node_feature_dim(embed_dim)))
        self.register_buffer("edge_mean", torch.tensor(0.0))
        self.register_buffer("edge_scale", torch.tensor(1.0))
        self.register_buffer("fitted", torch.tensor(False))

    def _log_nodes(self, x):
        result = x.clone()
        numeric = result[:, self.embed_dim : self.embed_dim + 2]
        if not torch.isfinite(result).all() or (numeric < 0).any():
            raise ValueError("Scaling requires finite features and nonnegative turns/costs")
        result[:, self.embed_dim : self.embed_dim + 2] = torch.log1p(numeric)
        return result

    @staticmethod
    def _log_edges(edge_attr):
        cost = edge_attr[:, -1]
        if not torch.isfinite(cost).all() or (cost < 0).any():
            raise ValueError("Scaling requires finite nonnegative edge costs")
        return torch.log1p(cost)

    @torch.no_grad()
    def fit(self, train_graphs):
        if bool(self.fitted):
            raise ValueError("Scaler already fitted; create a new predictor to refit")
        if not train_graphs:
            raise ValueError("Need training graphs to fit scaling")
        data = [prepare_model_graph(self.predictor, g, self.embed_dim) for g in train_graphs]
        nodes = torch.cat([self._log_nodes(d.x) for d in data])
        if not nodes.size(0):
            raise ValueError("Need nonempty training nodes")
        count = self.embed_dim + 2
        self.node_mean[:count] = nodes[:, :count].mean(0)
        scale = nodes[:, :count].std(0, unbiased=False)
        self.node_scale[:count] = torch.where(scale < 1e-6, 1.0, scale)
        edges = torch.cat([self._log_edges(d.edge_attr) for d in data])
        if edges.numel():
            self.edge_mean.copy_(edges.mean())
            scale = edges.std(unbiased=False)
            self.edge_scale.copy_(torch.where(scale < 1e-6, 1.0, scale))
        self.fitted.fill_(True)
        return self

    def prepare_graph(self, graph, embed_dim=64):
        if not bool(self.fitted):
            raise ValueError("Fit scaling on training graphs before prediction")
        if embed_dim != self.embed_dim:
            raise ValueError("Embedding dimension differs from fitted scaler")
        data = prepare_model_graph(self.predictor, graph, embed_dim)
        data.x = (self._log_nodes(data.x) - self.node_mean.cpu()) / self.node_scale.cpu()
        data.edge_attr = data.edge_attr.clone()
        data.edge_attr[:, -1] = (
            self._log_edges(data.edge_attr) - self.edge_mean.cpu()
        ) / self.edge_scale.cpu()
        return data

    def forward(self, data):
        return self.predictor(data)
