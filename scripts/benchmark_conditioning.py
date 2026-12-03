#!/usr/bin/env python3
"""Fixed task-conditioning ablations; writes only the new experiment directory."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-mode", choices=["hash", "semantic"], default="hash")
    args = parser.parse_args()

    import numpy as np
    import torch

    from topoflow.graph.build import row_to_graph
    from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.conditioned import TaskConditionedPredictor
    from topoflow.predictor.models import prepare_model_graph
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import evaluate_gnn, train_gnn
    from topoflow.utils.config import load_config

    torch.set_num_threads(1)
    configure_embedder()  # Keep node features identical in both task modes.
    config = load_config(str(ROOT / "config/default.yaml"))
    embedding = EmbeddingConfig(
        api_base=config.embeddings.api_base if args.task_mode == "semantic" else "",
        model=config.embeddings.model,
        dim=64,
        strict=True,
    )
    embedder = SemanticEmbedder(embedding)
    embedder.embed("task-conditioning preflight")
    data = ROOT / "data/raw/Coding-AF-train.jsonl"
    expected = "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866"
    if digest(data) != expected:
        raise ValueError("Pinned dataset hash mismatch")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    output = ROOT / "artifacts/task_conditioning" / args.task_mode
    source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [Path(__file__)]
    provenance = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    protocol = {
        "protocol": "task-conditioning-capacity-matched-v1",
        "task_mode": args.task_mode,
        "node_mode": "hash",
        "task_embedding_config": vars(embedding),
        "epochs": 50,
        "lr": 0.001,
        "batch_size": 16,
        "weight_decay": 0.0001,
        "model_defaults": {"hidden_dim": 64, "context_dim": 16, "dropout": 0.1},
        "data_sha256": expected,
        "source_sha256": provenance,
        "versions": {
            name: importlib.metadata.version(name) for name in ["torch", "torch-geometric", "numpy"]
        },
        "selection_rule": (
            "Fixed 50 epochs; no tuning on test outcomes. Any subsequent backbone/task-mode "
            "selection uses mean validation MSE of task-on/edges-on across seeds only. "
            "Existing held-out tests have been inspected in earlier experiments."
        ),
    }
    write(output / "protocol.json", protocol)
    with zipfile.ZipFile(output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, str(path.relative_to(ROOT)))
    results = []
    for filename in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        path = ROOT / "artifacts" / filename
        reference = json.loads(path.read_text())
        graphs = [row_to_graph(rows[i]) for i in reference["sampled_row_indices"]]
        parts = {
            name: [g for g in graphs if task_group(g) in set(split["tasks"])]
            for name, split in reference["split"].items()
        }
        for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            assert_disjoint(parts[left], parts[right])
        if sum(map(len, parts.values())) != len(graphs):
            raise ValueError("Split does not cover sampled graphs exactly once")
        if [g.performance for g in parts["test"]] != reference["test_targets"]:
            raise ValueError("Test ordering changed")
        for backbone in ["gcn", "gat"]:
            for use_task, use_edges in [(True, True), (False, True), (True, False), (False, False)]:
                model_config = {"backbone": backbone, "use_task": use_task, "use_edges": use_edges}
                seed = reference["seed"]
                name = f"{backbone}_task{int(use_task)}_edges{int(use_edges)}_seed{seed}"
                print(f"Training {args.task_mode}/{name}", flush=True)
                seed_everything(seed)
                model = TaskConditionedPredictor(**model_config, task_embedder=embedder)
                train_gnn(model, parts["train"], epochs=50, verbose=False)
                metrics = {
                    part: evaluate_gnn(model, parts[part]) for part in ["validation", "test"]
                }
                with torch.no_grad():
                    predictions = {
                        part: [model(prepare_model_graph(model, g))[0].item() for g in parts[part]]
                        for part in ["validation", "test"]
                    }
                result = {
                    "name": name,
                    "seed": seed,
                    "model_config": model_config,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "source_split": filename,
                    "source_split_sha256": digest(path),
                    "split": reference["split"],
                    "sampled_row_indices": reference["sampled_row_indices"],
                    "metrics": metrics,
                    "predictions": predictions,
                    "targets": {p: [g.performance for g in parts[p]] for p in predictions},
                }
                write(output / f"{name}.json", result)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model_config": model_config,
                        "node_mode": "hash",
                        "task_embedding_config": vars(embedding),
                        "seed": seed,
                        "protocol": protocol,
                    },
                    output / f"{name}.pt",
                )
                results.append(result)
                print(
                    f"  validation MSE={metrics['validation']['mse']:.4f}; "
                    f"test R2={metrics['test']['r2']:.4f}",
                    flush=True,
                )
    summaries = {}
    for backbone in ["gcn", "gat"]:
        for task, edges in [(True, True), (False, True), (True, False), (False, False)]:
            subset = [
                r
                for r in results
                if r["model_config"] == {"backbone": backbone, "use_task": task, "use_edges": edges}
            ]
            label = f"{backbone}_task{int(task)}_edges{int(edges)}"
            summaries[label] = {
                part: {
                    key: float(np.mean([r["metrics"][part][key] for r in subset]))
                    for key in ["mse", "mae", "r2"]
                }
                for part in ["validation", "test"]
            }
    write(output / "summary.json", {"protocol": protocol, "mean_across_seeds": summaries})
    # Preserve the actual vectors used, including semantic responses, for offline audit.
    write(
        output / "task_embeddings.json",
        {text: vector.tolist() for text, vector in embedder._cache.items()},
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
