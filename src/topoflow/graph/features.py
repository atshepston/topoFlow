"""Feature extraction for workflow graphs.

Converts a WorkflowGraph into numeric feature vectors suitable for GNN
training. We produce:
- Node features: [content_embedding, turn_index, token_cost, agent_onehot]
- Edge features: [edge_type_onehot, token_cost]
- Graph-level features: [num_nodes, num_edges, total_cost, num_agents]

The content embedding is optional (computed lazily). When absent, we fall
back to a deterministic content-hashing scheme so the pipeline runs without
an external embedding model.
"""

from __future__ import annotations

import hashlib

import numpy as np

from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
from topoflow.graph.protocol import WorkflowGraph

# Module-level embedder (lazy, hash fallback by default). Replace with
# get_embedder_with_config() to use a semantic endpoint.
_embedder: SemanticEmbedder | None = None


def configure_embedder(config: EmbeddingConfig | None = None) -> SemanticEmbedder:
    """Set the module-level embedder (e.g. from the top-level config)."""
    global _embedder
    _embedder = SemanticEmbedder(config)
    return _embedder


def get_embedder() -> SemanticEmbedder:
    """Get the module-level embedder (hash fallback if not configured)."""
    global _embedder
    if _embedder is None:
        _embedder = SemanticEmbedder()  # hash fallback (api_base empty)
    return _embedder


# Dimension of the default content embedding.
DEFAULT_EMBED_DIM = 64

# Fixed set of agent roles we one-hot encode (unknown agents -> 0 vector).
KNOWN_AGENTS = ["planner", "coder", "reviewer", "critic", "coordinator", "user"]

# Fixed set of edge types we one-hot encode.
KNOWN_EDGE_TYPES = ["message", "dependency", "feedback"]


def hash_content_embedding(content: str, dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """Deterministic content embedding via hashing.

    A cheap, dependency-free stand-in for a sentence-transformer embedding.
    Hashes character n-grams into a fixed-size vector and L2-normalizes.
    Deterministic so the same content always yields the same vector.
    """
    vec = np.zeros(dim, dtype=np.float32)
    # Use character bigrams for a bit more signal than single chars.
    if len(content) < 2:
        grams = [content] if content else []
    else:
        grams = [content[i : i + 2] for i in range(len(content) - 1)]
    for gram in grams:
        h = hashlib.md5(gram.encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % dim
        sign = 1.0 if h[4] % 2 == 0 else -1.0
        vec[idx] += sign
    # L2 normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def agent_onehot(agent_id: str) -> np.ndarray:
    """One-hot encode an agent role against the known set."""
    vec = np.zeros(len(KNOWN_AGENTS), dtype=np.float32)
    if agent_id in KNOWN_AGENTS:
        vec[KNOWN_AGENTS.index(agent_id)] = 1.0
    return vec


def edge_type_onehot(edge_type: str) -> np.ndarray:
    """One-hot encode an edge type against the known set."""
    vec = np.zeros(len(KNOWN_EDGE_TYPES), dtype=np.float32)
    if edge_type in KNOWN_EDGE_TYPES:
        vec[KNOWN_EDGE_TYPES.index(edge_type)] = 1.0
    return vec


def node_feature_dim(embed_dim: int = DEFAULT_EMBED_DIM) -> int:
    """Total dimension of a single node feature vector."""
    return embed_dim + 2 + len(KNOWN_AGENTS)  # embed + turn + cost + agent onehot


def edge_feature_dim() -> int:
    """Total dimension of a single edge feature vector."""
    return len(KNOWN_EDGE_TYPES) + 1  # edge type onehot + cost


def build_node_features(graph: WorkflowGraph, embed_dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """Build a (num_nodes, node_feature_dim) array of node features.

    Node feature = [content_embedding, turn_index, token_cost, agent_onehot].
    Content embedding uses the module-level embedder (semantic if configured,
    hash fallback otherwise).
    """
    embedder = get_embedder()
    rows = []
    for n in graph.nodes:
        if n.embedding is not None:
            emb = n.embedding.astype(np.float32)
        else:
            emb = embedder.embed(n.content)
        row = np.concatenate(
            [
                emb,
                np.array([n.turn_index, n.token_cost], dtype=np.float32),
                agent_onehot(n.agent_id),
            ]
        )
        rows.append(row)
    return np.stack(rows, axis=0) if rows else np.zeros((0, node_feature_dim(embed_dim)))


def build_edge_features(graph: WorkflowGraph) -> np.ndarray:
    """Build a (num_edges, edge_feature_dim) array of edge features.

    Edge feature = [edge_type_onehot, token_cost].
    """
    rows = []
    for e in graph.edges:
        row = np.concatenate(
            [edge_type_onehot(e.edge_type), np.array([e.token_cost], dtype=np.float32)]
        )
        rows.append(row)
    return np.stack(rows, axis=0) if rows else np.zeros((0, edge_feature_dim()))


def build_graph_features(graph: WorkflowGraph, embed_dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """Build a graph-level feature vector (for baseline models + GNN context).

    Improved feature set (drops zero-variance features, adds task content):
    - num_edges (varies 1-21)
    - edge_density = num_edges / (num_nodes * (num_nodes-1))
    - log_total_cost (log1p of total token cost)
    - num_nodes (kept for cross-dataset generality)
    - task_words (word count of task problem statement)
    - task_embedding (hash of task content — the actual varying signal)
    - mean_depth (avg topological depth)
    - num_sources / num_sinks (nodes with in/out-degree 0)
    """
    import math
    from collections import deque

    task = graph.metadata.get("task", "")
    num_nodes = graph.num_nodes
    num_edges = graph.num_edges

    # Topology features (with variance)
    max_possible_edges = max(num_nodes * (num_nodes - 1), 1)
    edge_density = num_edges / max_possible_edges

    # Task content features (the actual varying signal)
    task_words = len(task.split()) if task else 0
    task_emb = get_embedder().embed(task) if task else np.zeros(embed_dim, dtype=np.float32)

    # Topological depth (avg) — longest path from any source
    in_deg = {n.node_id: 0 for n in graph.nodes}
    out_deg = {n.node_id: 0 for n in graph.nodes}
    adj = {n.node_id: [] for n in graph.nodes}
    for e in graph.edges:
        adj[e.src].append(e.dst)
        in_deg[e.dst] += 1
        out_deg[e.src] += 1
    depth = {n.node_id: 0 for n in graph.nodes}
    num_sources = sum(1 for v in in_deg.values() if v == 0)
    queue = deque([nid for nid, deg in in_deg.items() if deg == 0])
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for nb in adj[node]:
            depth[nb] = max(depth[nb], depth[node] + 1)
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                queue.append(nb)
    mean_depth = float(np.mean(list(depth.values()))) if visited == len(graph.nodes) else 0.0
    num_sinks = sum(1 for v in out_deg.values() if v == 0) if visited == len(graph.nodes) else 0

    # Base statistics (log-scaled cost)
    log_cost = math.log1p(graph.total_token_cost)

    base = np.array(
        [
            num_edges,
            edge_density,
            log_cost,
            num_nodes,
            task_words,
            mean_depth,
            num_sources,
            num_sinks,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, task_emb])


def graph_feature_dim(embed_dim: int = DEFAULT_EMBED_DIM) -> int:
    """Total dimension of the graph feature vector (8 base + embed_dim task)."""
    return 8 + embed_dim


def compute_embeddings(graph: WorkflowGraph, embed_dim: int = DEFAULT_EMBED_DIM) -> None:
    """Fill in node embeddings in-place using the hash embedding (or precomputed)."""
    for n in graph.nodes:
        if n.embedding is None:
            n.embedding = hash_content_embedding(n.content, embed_dim)
