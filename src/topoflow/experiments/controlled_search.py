"""Freeze held-out candidate predictions before collecting exhaustive reference scores."""

import hashlib
import json
import random
from pathlib import Path

from topoflow.experiments.budget import aggregate_repeats, budget_comparison
from topoflow.experiments.pilot import run_pilot, write_json
from topoflow.graph.combined_dataset import _dict_to_graph
from topoflow.graph.complex_tasks import COMPLEX_TASKS, task_to_graph
from topoflow.graph.topology import topology_key
from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
from topoflow.search.candidates import generate_all_candidates


def load_measurements(directory):
    """Load only successful repeated measurements, preserving replicate costs."""
    latest = {}
    for path in sorted((Path(directory) / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        latest[(row["task_id"], row["topology_id"], row["repeat"])] = row
    graphs = []
    for row in latest.values():
        if row["status"] != "ok":
            continue
        graph = _dict_to_graph(row["graph"])
        graph.performance = row["score"]
        graph.label = int(graph.performance > 0.5)
        graph.metadata["measured_tokens"] = row["execution"]["total_tokens"]
        graphs.append(graph)
    return graphs


def run_controlled_search(
    train_graphs,
    task_ids,
    config_path="config/default.yaml",
    output_dir="results/controlled_search",
    pool_size=8,
    repeats=2,
    epochs=50,
    seed=42,
    k_values=(1, 3, 5),
):
    """Predictions precede new LLM labels; exhaustive reference cost is explicit.

    The bounded candidate pool is a seeded, score-blind subset of single-edge
    edits. This measures budget performance within that pool, not all DAGs.
    """
    import torch

    from topoflow.graph.features import get_embedder
    from topoflow.predictor.models import CostHeuristic, GCNPredictor, graph_to_pyg
    from topoflow.predictor.train import train_gnn

    if pool_size < 1 or not train_graphs:
        raise ValueError("Need training measurements and a positive candidate pool size")
    train_graphs = aggregate_repeats(train_graphs)
    tasks = {t.task_id: t for t in COMPLEX_TASKS}
    pools = {}
    for task_id in task_ids:
        base = task_to_graph(tasks[task_id], num_agents=16)
        assert_disjoint(train_graphs, [base])
        base.metadata["topology_name"] = "base"
        candidates = generate_all_candidates(base)
        random.Random(seed).shuffle(candidates)
        pools[task_id] = [base] + [c.graph for c in candidates[:pool_size]]
        for i, graph in enumerate(pools[task_id][1:]):
            graph.metadata["topology_name"] = f"edge_edit_{i}"
    seed_everything(seed)
    model = GCNPredictor()
    train_gnn(model, train_graphs, epochs=epochs, verbose=False)
    model.eval()
    frozen = {}
    with torch.no_grad():
        for task_id, pool in pools.items():
            frozen[task_id] = [
                {
                    "topology_id": topology_key(g),
                    "prediction": model(graph_to_pyg(g))[0].item(),
                    "cost_prediction": CostHeuristic().predict(g),
                }
                for g in pool
            ]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_payload = [[task_group(g), topology_key(g), g.performance] for g in train_graphs]
    prediction_manifest = {
        "protocol": "prospective-frozen-ranking-with-exhaustive-reference-v1",
        "seed": seed,
        "epochs": epochs,
        "pool_size": pool_size,
        "repeats": repeats,
        "k_values": list(k_values),
        "training_tasks": sorted({task_group(g) for g in train_graphs}),
        "training_sha256": hashlib.sha256(json.dumps(train_payload).encode()).hexdigest(),
        "embedding_config": vars(get_embedder().config),
        "predictions": frozen,
    }
    path = output / "predictions_before_validation.json"
    if path.exists() and json.loads(path.read_text()) != prediction_manifest:
        raise ValueError("Frozen predictions differ; use a fresh output directory")
    if not path.exists():
        write_json(path, prediction_manifest)
        torch.save(model.state_dict(), output / "predictor.pt")
    run_pilot(
        config_path=config_path,
        output_dir=output,
        task_ids=task_ids,
        repeats=repeats,
        seed=seed,
        prepared_graphs=pools,
    )
    measured = aggregate_repeats(load_measurements(output))
    comparisons = []
    for task_id, pool in pools.items():
        by_id = {topology_key(g): g for g in measured if g.task_id == task_id}
        test = [by_id[topology_key(g)] for g in pool]
        predictions = [row["prediction"] for row in frozen[task_id]]
        comparisons.append(
            {"task_id": task_id, **budget_comparison(test, predictions, k_values, seed)}
        )
    report = {
        "protocol": prediction_manifest["protocol"],
        "tasks": comparisons,
        "exhaustive_reference_workflow_runs": sum(len(p) for p in pools.values()) * repeats,
        "scope": "Budget estimates within a fixed pool; reference collection cost is not a saving.",
    }
    write_json(output / "budget_comparison.json", report)
    return report
