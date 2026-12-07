#!/usr/bin/env python3
"""Validation-only task/pooled/GNN comparison, scaling and regularization ablations."""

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


def variants():
    """Fixed small grid, declared before training or reading validation outcomes."""
    choices = []
    for family in ["task_only", "pooled", "gcn", "gat"]:
        for use_task in [True] if family == "task_only" else [True, False]:
            for scaling in [False] if family == "task_only" else [False, True]:
                for weight_decay in [0.0001, 0.01]:
                    choices.append(
                        {
                            "family": family,
                            "use_task": use_task,
                            "scaling": scaling,
                            "weight_decay": weight_decay,
                        }
                    )
    return choices


def grouped_metrics(graphs, predictions):
    import numpy as np

    from topoflow.predictor.splits import task_group
    from topoflow.predictor.train import _compute_metrics

    groups = {}
    for graph, prediction in zip(graphs, predictions, strict=True):
        groups.setdefault(task_group(graph), []).append((graph.performance, prediction))
    per_task = {}
    correct, pairs, centered_errors = 0.0, 0, []
    for task, values in groups.items():
        target, pred = np.array(values).T
        per_task[task] = _compute_metrics(target, pred)
        centered_errors.append(
            float(np.mean(((target - target.mean()) - (pred - pred.mean())) ** 2))
        )
        for i in range(len(values)):
            for j in range(i):
                if target[i] == target[j]:
                    continue
                pairs += 1
                product = (target[i] - target[j]) * (pred[i] - pred[j])
                correct += 0.5 if product == 0 else float(product > 0)
    return {
        "task_macro_mse": float(np.mean([m["mse"] for m in per_task.values()])),
        "task_centered_mse": float(np.mean(centered_errors)),
        "within_task_pairs": pairs,
        "within_task_concordance": correct / pairs if pairs else None,
        "per_task": per_task,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/conditioning_validation")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.output.exists():
        parser.error("Output already exists; choose a new directory to preserve prior results")

    import numpy as np
    import torch

    from topoflow.graph.build import row_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.graph.features import hash_content_embedding as hash_embedding
    from topoflow.predictor.baselines import PooledNodePredictor, TaskOnlyPredictor
    from topoflow.predictor.conditioned import TaskConditionedPredictor
    from topoflow.predictor.models import prepare_model_graph
    from topoflow.predictor.scaling import ScaledPredictor
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import _compute_metrics, evaluate_gnn, train_gnn

    class CachedEmbedder:
        def __init__(self, vectors):
            self.vectors = vectors

        def embed(self, text):
            if text not in self.vectors:
                raise ValueError("Task embedding missing from frozen cache; no fallback permitted")
            return np.array(self.vectors[text], dtype=np.float32)

    torch.set_num_threads(1)
    configure_embedder()
    dataset = ROOT / "data/raw/Coding-AF-train.jsonl"
    expected = "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866"
    if digest(dataset) != expected:
        raise ValueError("Pinned dataset hash mismatch")
    rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    cache_path = ROOT / "artifacts/task_conditioning/semantic/task_embeddings.json"
    semantic_cache = json.loads(cache_path.read_text())
    splits = []
    for filename in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        path = ROOT / "artifacts" / filename
        source = json.loads(path.read_text())
        # Convert only training and validation rows; test graphs are never scored.
        graphs = []
        allowed = set(source["split"]["train"]["tasks"]) | set(
            source["split"]["validation"]["tasks"]
        )
        for index in source["sampled_row_indices"]:
            row = rows[index]
            key = f"{row['source']}:{row['task_id']}"
            if key in allowed:
                graphs.append(row_to_graph(row))
        parts = {
            part: [g for g in graphs if task_group(g) in set(source["split"][part]["tasks"])]
            for part in ["train", "validation"]
        }
        assert_disjoint(parts["train"], parts["validation"])
        for part, values in parts.items():
            if len(values) != source["split"][part]["graphs"]:
                raise ValueError("Split coverage changed")
        if {task_group(g) for g in graphs} & set(source["split"]["test"]["tasks"]):
            raise ValueError("Test graph reached diagnostic inputs")
        for graph in graphs:
            if graph.metadata["task"] not in semantic_cache:
                raise ValueError("Frozen semantic embedding cache incomplete")
        splits.append((source, parts, filename, digest(path)))

    source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [Path(__file__)]
    protocol = {
        "protocol": "validation-only-conditioning-diagnostics-v1",
        "epochs": args.epochs,
        "lr": 0.001,
        "batch_size": 16,
        "variants": variants(),
        "task_modes": ["hash", "semantic"],
        "seeds": [source["seed"] for source, *_ in splits],
        "node_mode": "hash",
        "hidden_dim": 64,
        "context_dim": 16,
        "dropout": 0.1,
        "task_only_hidden_dim": 32,
        "selection_rule": "Minimum mean task-macro validation MSE across all three splits.",
        "scope": (
            "Development on existing validation tasks; no fresh generalization claim. "
            "Test graphs are not converted or scored, and old test artifacts are unchanged. "
            "Each seeded split is internally task-disjoint; tasks may cross partitions "
            "between seeds, so seeds are correlated repetitions, not independent cohorts. "
            "Task-only and pooled architectures have different parameter counts from GNNs. "
            "All fits retain the existing regression plus classification training objective."
        ),
        "data_sha256": expected,
        "semantic_cache_sha256": digest(cache_path),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "versions": {
            name: importlib.metadata.version(name) for name in ["torch", "torch-geometric", "numpy"]
        },
    }
    write(args.output / "protocol.json", protocol)
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, str(path.relative_to(ROOT)))
    records = []
    for source, parts, filename, split_sha in splits:
        hash_cache = {
            g.metadata["task"]: hash_embedding(g.metadata["task"])
            for part in parts.values()
            for g in part
        }
        for mode, cache in [("hash", hash_cache), ("semantic", semantic_cache)]:
            for choice in variants():
                seed_everything(source["seed"])
                family = choice["family"]
                embedder = CachedEmbedder(cache)
                if family == "task_only":
                    model = TaskOnlyPredictor(task_embedder=embedder)
                elif family == "pooled":
                    model = PooledNodePredictor(use_task=choice["use_task"], task_embedder=embedder)
                else:
                    model = TaskConditionedPredictor(
                        backbone=family, use_task=choice["use_task"], task_embedder=embedder
                    )
                if choice["scaling"]:
                    model = ScaledPredictor(model).fit(parts["train"])
                name = (
                    f"{mode}_{family}_task{int(choice['use_task'])}_scale{int(choice['scaling'])}"
                    f"_wd{choice['weight_decay']}_seed{source['seed']}"
                )
                print(name, flush=True)
                training = train_gnn(
                    model,
                    parts["train"],
                    epochs=args.epochs,
                    weight_decay=choice["weight_decay"],
                    verbose=False,
                )
                validation = evaluate_gnn(model, parts["validation"])
                with torch.no_grad():
                    predictions = [
                        model(prepare_model_graph(model, g))[0].item() for g in parts["validation"]
                    ]
                grouped = grouped_metrics(parts["validation"], predictions)
                mean_score = float(np.mean([g.performance for g in parts["train"]]))
                mean_predictions = [mean_score] * len(parts["validation"])
                result = {
                    "name": name,
                    "choice": choice,
                    "task_mode": mode,
                    "seed": source["seed"],
                    "source_split": filename,
                    "source_split_sha256": split_sha,
                    "split": {p: source["split"][p] for p in ["train", "validation"]},
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "training": training,
                    "validation": validation,
                    "grouped_validation": grouped,
                    "train_mean_validation": _compute_metrics(
                        np.array([g.performance for g in parts["validation"]]),
                        np.array(mean_predictions),
                    ),
                    "train_mean_grouped_validation": grouped_metrics(
                        parts["validation"], mean_predictions
                    ),
                    "validation_targets": [g.performance for g in parts["validation"]],
                    "validation_tasks": [task_group(g) for g in parts["validation"]],
                    "validation_predictions": predictions,
                }
                write(args.output / f"{name}.json", result)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "choice": choice,
                        "task_mode": mode,
                        "seed": source["seed"],
                        "protocol": protocol,
                    },
                    args.output / f"{name}.pt",
                )
                records.append(result)
                print(
                    f"  train MSE={training['mse']:.4f}; "
                    f"validation task MSE={grouped['task_macro_mse']:.4f}",
                    flush=True,
                )
    summaries = []
    for mode in ["hash", "semantic"]:
        for choice in variants():
            subset = [r for r in records if r["choice"] == choice and r["task_mode"] == mode]
            summaries.append(
                {
                    "choice": choice,
                    "task_mode": mode,
                    "parameters": subset[0]["parameters"],
                    "mean_training_mse": float(np.mean([r["training"]["mse"] for r in subset])),
                    "mean_validation_mse": float(np.mean([r["validation"]["mse"] for r in subset])),
                    "mean_task_macro_mse": float(
                        np.mean([r["grouped_validation"]["task_macro_mse"] for r in subset])
                    ),
                    "mean_task_centered_mse": float(
                        np.mean([r["grouped_validation"]["task_centered_mse"] for r in subset])
                    ),
                    "per_seed_task_macro_mse": {
                        str(r["seed"]): r["grouped_validation"]["task_macro_mse"] for r in subset
                    },
                    "per_seed_concordance": {
                        str(r["seed"]): r["grouped_validation"]["within_task_concordance"]
                        for r in subset
                    },
                }
            )
    summaries.sort(key=lambda row: row["mean_task_macro_mse"])
    write(
        args.output / "summary.json",
        {
            "protocol": protocol,
            "ranked_variants": summaries,
            "selected": summaries[0],
            "fits": len(records),
        },
    )
    print(json.dumps(summaries[:5], indent=2))


if __name__ == "__main__":
    main()
