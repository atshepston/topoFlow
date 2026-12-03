"""FLORA-Bench data adapter.

Converts the FLORA-Bench dataset (YuanshuoZhang/FLORA-Bench on HuggingFace)
into our unified WorkflowGraph protocol.

FLORA-Bench schema (648k rows, splits: train/val/test):
- label: int (0/1) — workflow success
- nodes: dict[str, str] — node id -> agent system prompt (subtask)
- edge_index: list[[src, dst]] — directed edges
- task: str — problem statement
- source: str — e.g. "humaneval_aflow", "mbpp_aflow"
- model: str — e.g. "gpt-4o-mini"
- task_id: int
- workflow_id: int

Note: FLORA-Bench has no token costs or per-node content beyond the agent
system prompts. We derive:
- node content = agent system prompt
- turn_index = node id (graph is topologically ordered)
- token_cost = len(prompt) / 4 (approximate tokens)
- edge_type = "dependency" (all edges are task dependencies)
- performance = label (binary success)
"""

from __future__ import annotations

from pathlib import Path

from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def estimate_tokens(text: str) -> float:
    """Rough token estimate: ~4 characters per token."""
    return len(text) / 4.0


def infer_domain(source: str) -> str:
    """Infer task domain from the FLORA-Bench source name."""
    source_lower = source.lower()
    if "humaneval" in source_lower or "mbpp" in source_lower:
        return "coding"
    if "math" in source_lower or "gsm" in source_lower:
        return "math"
    return "reasoning"


def row_to_graph(row: dict) -> WorkflowGraph:
    """Convert a single FLORA-Bench row to a WorkflowGraph.

    Args:
        row: A dict with keys: label, nodes, edge_index, task, source,
             model, task_id, workflow_id.

    Returns:
        A WorkflowGraph in our protocol.
    """
    nodes_dict: dict[str, str] = row["nodes"]
    edge_index: list[list[int]] = row["edge_index"]
    label: int = int(row["label"])
    source: str = row.get("source", "")
    task: str = row.get("task", "")
    task_id: int = row.get("task_id", 0)
    workflow_id: int = row.get("workflow_id", 0)
    model: str = row.get("model", "")

    # Build nodes
    nodes = []
    for node_id_str, content in nodes_dict.items():
        node_id = int(node_id_str)
        content = content if content is not None else ""
        nodes.append(
            Node(
                node_id=node_id,
                agent_id=f"agent_{node_id}",
                turn_index=node_id,
                content=content,
                token_cost=estimate_tokens(content),
            )
        )
    # Sort by node_id for consistent ordering
    nodes.sort(key=lambda n: n.node_id)

    # Build edges
    edges = []
    for src, dst in edge_index:
        edges.append(
            Edge(
                src=int(src),
                dst=int(dst),
                edge_type="dependency",
                token_cost=0.0,
            )
        )

    return WorkflowGraph(
        nodes=nodes,
        edges=edges,
        task_id=f"{source}_{task_id}_{workflow_id}",
        task_domain=infer_domain(source),
        performance=float(label),
        label=label,
        metadata={
            "source": source,
            "task": task,
            "model": model,
            "task_id": task_id,
            "workflow_id": workflow_id,
        },
    )


def load_flora_bench(
    data_dir: str | Path = "data/raw",
    split: str = "train",
    max_rows: int | None = None,
    sources: list[str] | None = None,
) -> list[WorkflowGraph]:
    """Load FLORA-Bench data and convert to WorkflowGraphs.

    Args:
        data_dir: Directory containing the FLORA-Bench data
            (parquet files or a datasets directory).
        split: Which split to load ("train", "validation", "test").
        max_rows: Maximum number of rows to load (None = all).
        sources: Optional filter to specific source datasets
            (e.g. ["humaneval_aflow", "mbpp_aflow"]).

    Returns:
        List of WorkflowGraphs.
    """
    data_dir = Path(data_dir)

    # Try loading from a local parquet directory first
    parquet_files = sorted(data_dir.glob("*.parquet"))
    if parquet_files:
        return _load_parquet(parquet_files, split, max_rows, sources)

    # Try loading from a HuggingFace datasets directory
    if (data_dir / "data").exists():
        return _load_hf_dataset(data_dir, split, max_rows, sources)

    # Try loading directly from HuggingFace
    return _load_from_hf(split, max_rows, sources)


def _load_parquet(
    files: list[Path],
    split: str,
    max_rows: int | None,
    sources: list[str] | None,
) -> list[WorkflowGraph]:
    """Load from local parquet files."""
    import pyarrow.parquet as pq

    graphs = []
    for f in files:
        table = pq.read_table(f)
        rows = table.to_pydict()
        n = len(rows["label"])
        for i in range(n):
            if max_rows is not None and len(graphs) >= max_rows:
                return graphs
            row = {k: rows[k][i] for k in rows}
            if sources is not None and row.get("source") not in sources:
                continue
            graphs.append(row_to_graph(row))
    return graphs


def _load_hf_dataset(
    data_dir: Path,
    split: str,
    max_rows: int | None,
    sources: list[str] | None,
) -> list[WorkflowGraph]:
    """Load from a local HuggingFace datasets directory."""
    from datasets import load_from_disk

    ds = load_from_disk(data_dir)
    return _convert_dataset(ds, split, max_rows, sources)


def _load_from_hf(
    split: str,
    max_rows: int | None = None,
    sources: list[str] | None = None,
) -> list[WorkflowGraph]:
    """Load directly from HuggingFace (downloads if needed)."""
    from datasets import load_dataset

    ds = load_dataset("YuanshuoZhang/FLORA-Bench", split=split)
    return _convert_dataset(ds, split, max_rows, sources)


def _convert_dataset(
    ds,
    split: str,
    max_rows: int | None,
    sources: list[str] | None,
) -> list[WorkflowGraph]:
    """Convert a HuggingFace dataset to WorkflowGraphs."""
    graphs = []
    for row in ds:
        if max_rows is not None and len(graphs) >= max_rows:
            break
        if sources is not None and row.get("source") not in sources:
            continue
        graphs.append(row_to_graph(row))
    return graphs


def download_flora_bench(
    data_dir: str | Path = "data/raw",
    max_rows: int | None = None,
) -> list[WorkflowGraph]:
    """Download FLORA-Bench from HuggingFace and convert to WorkflowGraphs.

    Args:
        data_dir: Where to store the downloaded data.
        max_rows: Maximum number of rows to download (for dev use).

    Returns:
        List of WorkflowGraphs.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    return _load_from_hf("train", max_rows, None)


def dataset_stats(graphs: list[WorkflowGraph]) -> dict:
    """Compute basic statistics for a list of WorkflowGraphs.

    Args:
        graphs: List of WorkflowGraphs.

    Returns:
        Dict with summary stats.
    """
    if not graphs:
        return {"num_graphs": 0}
    num_nodes = [g.num_nodes for g in graphs]
    num_edges = [g.num_edges for g in graphs]
    labels = [g.label for g in graphs]
    domains = {}
    for g in graphs:
        domains[g.task_domain] = domains.get(g.task_domain, 0) + 1
    return {
        "num_graphs": len(graphs),
        "num_nodes": {
            "min": min(num_nodes),
            "max": max(num_nodes),
            "mean": sum(num_nodes) / len(num_nodes),
        },
        "num_edges": {
            "min": min(num_edges),
            "max": max(num_edges),
            "mean": sum(num_edges) / len(num_edges),
        },
        "label_distribution": {"pass": sum(labels), "fail": len(labels) - sum(labels)},
        "domains": domains,
    }
