"""GNN predictor models: GCN and GAT for graph-level performance prediction.

We implement lightweight GCN/GAT graph-level networks using PyTorch Geometric.
Each model takes a batch of workflow graphs (node features, edge index,
edge features) and predicts a scalar performance score (regression) and/or
a binary pass/fail label (classification).

We also provide non-graph baselines:
- FeatureMLP: an MLP on graph-level aggregate features (no graph structure).
- CostHeuristic: a simple rule-based predictor from token cost / size.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool

from topoflow.graph.features import edge_feature_dim, graph_feature_dim, node_feature_dim


def graph_to_pyg(g, embed_dim: int = 64) -> Data:
    """Convert a WorkflowGraph to a PyTorch Geometric Data object.

    Args:
        g: A WorkflowGraph.
        embed_dim: Embedding dimension for node features.

    Returns:
        A PyG Data object with node features, edge index, edge features,
        and the performance label.
    """

    from topoflow.graph.features import build_edge_features, build_node_features

    x = torch.tensor(build_node_features(g, embed_dim), dtype=torch.float32)
    node_index = {node.node_id: i for i, node in enumerate(g.nodes)}
    edge_index = torch.tensor(
        [[node_index[e.src] for e in g.edges], [node_index[e.dst] for e in g.edges]],
        dtype=torch.long,
    )
    if g.edges:
        edge_attr = torch.tensor(build_edge_features(g), dtype=torch.float32)
    else:
        edge_attr = torch.zeros((0, edge_feature_dim()), dtype=torch.float32)

    for feature in g.metadata.get("feature_mask", []):
        if feature == "content":
            x[:, :embed_dim] = 0
        elif feature == "turn":
            x[:, embed_dim] = 0
        elif feature == "cost":
            x[:, embed_dim + 1] = 0
            edge_attr[:, -1] = 0
        elif feature == "role":
            x[:, embed_dim + 2 :] = 0
        else:
            raise ValueError(f"Unknown feature mask: {feature}")
    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(g.performance, dtype=torch.float32),
        label=torch.tensor(g.label, dtype=torch.long),
    )
    return data


def prepare_model_graph(model: nn.Module, graph, embed_dim: int = 64) -> Data:
    """Use a model's feature preparation hook, preserving legacy converters."""
    prepare = getattr(model, "prepare_graph", None)
    return prepare(graph, embed_dim) if prepare is not None else graph_to_pyg(graph, embed_dim)


class GCNPredictor(nn.Module):
    """Graph-level GCN predictor for workflow performance.

    Architecture:
    - GCNConv layers (with edge features as input to the first layer)
    - Global mean pooling
    - MLP head for regression + classification
    """

    def __init__(
        self,
        input_dim: int = node_feature_dim(),
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        # First layer takes edge features into account via a linear projection
        # into node-feature space (input_dim) so it can be added to x.
        self.edge_proj = nn.Linear(edge_feature_dim(), input_dim)
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        # Project edge features into node space (add to source nodes)
        if edge_attr is not None and edge_attr.numel() > 0:
            edge_emb = self.edge_proj(edge_attr)
            # Scatter-add edge embeddings to source nodes
            node_emb = torch.zeros_like(x)
            node_emb.index_add_(0, edge_index[0], edge_emb)
            x = x + node_emb
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        # Global mean pooling (per-graph, handles batches correctly)
        batch = (
            data.batch
            if data.batch is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )
        pooled = global_mean_pool(x, batch)
        score = self.head(pooled).reshape(-1)
        cls = self.classifier(pooled)
        return score, cls


class GATPredictor(nn.Module):
    """Graph-level GAT predictor with multi-head attention.

    Architecture:
    - GATConv layers
    - Global mean pooling
    - MLP head for regression + classification
    """

    def __init__(
        self,
        input_dim: int = node_feature_dim(),
        hidden_dim: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        for _ in range(num_layers - 1):
            self.convs.append(
                GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
            )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, data: Data) -> tuple[torch.Tensor, torch.Tensor]:
        x, edge_index = data.x, data.edge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        # Global mean pooling (per-graph, handles batches correctly)
        batch = (
            data.batch
            if data.batch is not None
            else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        )
        pooled = global_mean_pool(x, batch)
        score = self.head(pooled).reshape(-1)
        cls = self.classifier(pooled)
        return score, cls


class FeatureMLP(nn.Module):
    """Non-graph baseline: MLP on graph-level aggregate features.

    Uses graph-level features (num_edges, edge_density, log_cost, num_nodes,
    task_words, mean_depth, num_sources, num_sinks, task_embedding) — no
    graph structure.
    """

    def __init__(
        self, input_dim: int = graph_feature_dim(), hidden_dim: int = 32, dropout: float = 0.1
    ):
        super().__init__()
        self._input_dim = input_dim
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, graph_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # graph_features: (batch, 4)
        h = self.shared(graph_features)  # (batch, hidden_dim)
        score = self.regressor(h).squeeze(-1)
        cls = self.classifier(h)
        return score, cls


class CostHeuristic:
    """Non-graph baseline: rule-based predictor from token cost and graph size.

    Predicts performance as a simple function of total cost and node count.
    This is the "cost/size heuristic" baseline from the proposal.
    """

    def __init__(self, cost_scale: float = 100.0):
        self.cost_scale = cost_scale

    def predict(self, graph) -> float:
        """Predict performance in [0, 1] from graph statistics."""
        import math

        # Simple heuristic: more cost -> more work -> potentially better,
        # but diminishing returns. Use a sigmoid-like function.
        cost = graph.total_token_cost / self.cost_scale
        size = graph.num_nodes
        # Normalize: assume ~10 nodes is "full"
        size_norm = min(size / 10.0, 1.0)
        # Combine: 0.5 * cost signal + 0.5 * size signal
        cost_signal = 1.0 / (1.0 + math.exp(-cost * 2))
        score = 0.5 * cost_signal + 0.5 * size_norm
        return max(0.0, min(1.0, score))

    def predict_label(self, graph) -> int:
        return 1 if self.predict(graph) > 0.5 else 0


def create_batch(graphs, embed_dim: int = 64) -> Batch:
    """Convert a list of WorkflowGraphs to a PyG Batch."""
    data_list = [graph_to_pyg(g, embed_dim) for g in graphs]
    return Batch.from_data_list(data_list)
