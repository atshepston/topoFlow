"""Test whether edges help when all node features and model capacity are retained."""

import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import torch

    from topoflow.experiments.pilot import write_json
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.models import GATPredictor, GCNPredictor
    from topoflow.predictor.splits import seed_everything, task_group
    from topoflow.predictor.train import evaluate_gnn, train_gnn

    torch.set_num_threads(1)
    configure_embedder()
    rows = [
        json.loads(line)
        for line in (ROOT / "data/raw/Coding-AF-train.jsonl").read_text().splitlines()
    ]
    result = []
    for name in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        source = json.loads((ROOT / "artifacts" / name).read_text())
        original = [row_to_graph(rows[i]) for i in source["sampled_row_indices"]]
        graphs = deepcopy(original)
        for graph in graphs:
            graph.edges = []
        train_groups, test_groups = (
            set(source["split"]["train"]["tasks"]),
            set(source["split"]["test"]["tasks"]),
        )
        train = [g for g in graphs if task_group(g) in train_groups]
        test = [g for g in graphs if task_group(g) in test_groups]
        for label, cls in [("GCN", GCNPredictor), ("GAT", GATPredictor)]:
            seed_everything(source["seed"])
            model = cls()
            train_gnn(model, train, epochs=source["epochs"], verbose=False)
            metrics = evaluate_gnn(model, test)
            result.append(
                {
                    "seed": source["seed"],
                    "model": label,
                    "without_edges": metrics,
                    "full": source["metrics"][label],
                }
            )
            print(source["seed"], label, "no-edge R2", metrics["r2"], flush=True)
    write_json(
        ROOT / "artifacts/topology_ablation.json",
        {
            "protocol": "same-node-features-same-capacity-no-edges-v1",
            "results": result,
            "scope": (
                "Edges and edge attributes removed; "
                "node features, split, seed and epochs unchanged."
            ),
        },
    )


if __name__ == "__main__":
    main()
