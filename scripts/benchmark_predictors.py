#!/usr/bin/env python3
"""Task-held-out benchmark on a pinned public FLORA-Bench JSONL snapshot."""

import argparse
import hashlib
import importlib.metadata
import json
import random
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-graphs", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-mode", choices=["hash", "semantic"], default="hash")
    parser.add_argument("--output", default="artifacts/predictor_hash.json")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--combined", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch

    from topoflow.graph.build import row_to_graph
    from topoflow.graph.embedder import EmbeddingConfig
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.models import GATPredictor, GCNPredictor
    from topoflow.predictor.splits import grouped_split, seed_everything, task_group
    from topoflow.predictor.train import (
        _compute_metrics,
        evaluate_baseline_mlp,
        evaluate_cost_heuristic,
        evaluate_gnn,
        train_gnn,
    )
    from topoflow.utils.config import load_config

    torch.set_num_threads(1)
    config = load_config(str(ROOT / "config/default.yaml"))
    embed_config = EmbeddingConfig(
        api_base=config.embeddings.api_base if args.feature_mode == "semantic" else "",
        model=config.embeddings.model,
        dim=config.embeddings.dim,
        strict=True,
    )
    embedder = configure_embedder(embed_config)
    embedder.embed("preflight fixed feature mode")
    data_path = ROOT / "data/raw/Coding-AF-train.jsonl"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    source = "https://huggingface.co/datasets/YuanshuoZhang/FLORA-Bench/resolve/5551f248f2d9fc66fc9a65dde0ddd6fa6cb42160/Coding-AF/train.jsonl"
    if not data_path.exists():
        with urlopen(source, timeout=60) as response:
            data_path.write_bytes(response.read())
    if (
        hashlib.sha256(data_path.read_bytes()).hexdigest()
        != "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866"
    ):
        raise ValueError("Benchmark snapshot hash mismatch")
    rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    indices = random.Random(args.seed).sample(range(len(rows)), min(args.num_graphs, len(rows)))
    graphs = [row_to_graph(rows[i]) for i in indices]
    train, validation, test = grouped_split(graphs, seed=args.seed)
    results = {}
    predictions = {}
    for name, cls in [("GCN", GCNPredictor), ("GAT", GATPredictor)]:
        print(
            f"Training {name}: {len(train)} train, {len(validation)} validation, {len(test)} test",
            flush=True,
        )
        seed_everything(args.seed)
        model = cls()
        train_gnn(model, train, epochs=args.epochs, verbose=False)
        results[name] = evaluate_gnn(model, test)
        from topoflow.predictor.models import graph_to_pyg

        model.eval()
        with torch.no_grad():
            predictions[name] = [model(graph_to_pyg(g))[0].item() for g in test]
    results["FeatureMLP"] = evaluate_baseline_mlp(test, train_graphs=train, seed=args.seed)
    results["CostHeuristic"] = evaluate_cost_heuristic(test)
    results["TrainMean"] = _compute_metrics(
        np.array([g.performance for g in test]),
        np.full(len(test), np.mean([g.performance for g in train])),
    )
    report = {
        "protocol": "task-grouped-held-out-v1",
        "seed": args.seed,
        "epochs": args.epochs,
        "feature_mode": args.feature_mode,
        "embedding_config": vars(embed_config),
        "source": source,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "sampled_row_indices": indices,
        "split": {
            name: {"graphs": len(part), "tasks": sorted({task_group(g) for g in part})}
            for name, part in [("train", train), ("validation", validation), ("test", test)]
        },
        "validation_use": "Reserved; no hyperparameter tuning in this fixed-epoch protocol.",
        "metrics": results,
        "predictions": predictions,
        "test_targets": [g.performance for g in test],
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["torch", "torch-geometric", "numpy", "scikit-learn"]
        },
    }
    if args.sensitivity:
        from topoflow.analysis.sensitivity import feature_ablation, model_size_sensitivity

        report["feature_ablation"] = feature_ablation(test, train_graphs=train, epochs=args.epochs)
        report["model_size"] = model_size_sensitivity(test, train_graphs=train, epochs=args.epochs)
    if args.combined:
        from research import measured_graphs

        from topoflow.experiments.combined_experiment import run_combined_experiment

        report["legacy_combined"] = run_combined_experiment(
            graphs,
            measured_graphs(ROOT / "results"),
            epochs=args.epochs,
            seed=args.seed,
        )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
