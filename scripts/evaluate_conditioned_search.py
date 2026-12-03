#!/usr/bin/env python3
"""Retrospective whole-task holdouts, with configuration selected on source validation."""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark_conditioning import digest, write  # noqa: E402


def main():
    import torch

    from topoflow.experiments.budget import aggregate_repeats, budget_comparison
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
    from topoflow.graph.features import configure_embedder
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.conditioned import TaskConditionedPredictor
    from topoflow.predictor.models import prepare_model_graph
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import evaluate_gnn, train_gnn

    torch.set_num_threads(1)
    configure_embedder()
    output = ROOT / "artifacts/task_conditioning/search"
    choices = []
    for mode in ["hash", "semantic"]:
        summary = json.loads((output.parent / mode / "summary.json").read_text())
        for backbone in ["gcn", "gat"]:
            metric = summary["mean_across_seeds"][f"{backbone}_task1_edges1"]["validation"]["mse"]
            choices.append((metric, mode, backbone, summary["protocol"]))
    mse, mode, backbone, source_protocol = min(choices, key=lambda entry: entry[:3])
    embedding = EmbeddingConfig(**source_protocol["task_embedding_config"])
    embedder = SemanticEmbedder(embedding)
    vectors = json.loads((output.parent / mode / "task_embeddings.json").read_text())
    import numpy as np

    embedder._cache.update({text: np.array(vec, dtype=np.float32) for text, vec in vectors.items()})
    provenance = {}
    measured = []
    for directory in ["published_search_20261203", "published_search_adapted_20261203"]:
        for path in sorted((ROOT / "results" / directory / "attempts").glob("*.json")):
            provenance[str(path.relative_to(ROOT))] = digest(path)
            row = json.loads(path.read_text())
            if row["status"] != "ok":
                raise ValueError("Failed measurements must be resolved before evaluation")
            graph = _dict_to_graph(row["graph"])
            graph.performance = float(row["score"])
            graph.label = int(graph.performance > 0.5)
            graph.metadata["measured_tokens"] = row["execution"].get("total_tokens")
            measured.append(graph)
    if len(measured) != 84:
        raise ValueError("Expected exactly the original 84 measured workflows")
    measured = aggregate_repeats(measured)
    tasks = sorted({task_group(g) for g in measured})
    if len(tasks) != 6 or len(measured) != 42:
        raise ValueError("Expected six tasks with seven unique topologies each")
    path = ROOT / "data/raw/Coding-AF-train.jsonl"
    if digest(path) != source_protocol["data_sha256"]:
        raise ValueError("Pinned dataset hash mismatch")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    reference = json.loads((ROOT / "artifacts/predictor_hash.json").read_text())
    sampled = [row_to_graph(rows[i]) for i in reference["sampled_row_indices"]]
    # Remove all six evaluation tasks from source data, not only the current fold.
    excluded = set(tasks)
    flora = [g for g in sampled if task_group(g) not in excluded]
    protocol = {
        "protocol": "retrospective-conditioned-search-six-task-holdouts-v1",
        "selection": {"task_mode": mode, "backbone": backbone, "validation_mse": mse},
        "selection_candidates": [
            {"validation_mse": m, "task_mode": t, "backbone": b} for m, t, b, _ in choices
        ],
        "epochs": 50,
        "seed": 42,
        "source_graphs": len(flora),
        "excluded_source_graphs": len(sampled) - len(flora),
        "source_sample_indices": reference["sampled_row_indices"],
        "measurement_sha256": provenance,
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "src/topoflow").rglob("*.py")) + [Path(__file__)]
        },
        "scope": (
            "Cached outcomes already inspected in earlier work. Each test task is excluded "
            "from both source training and measured adaptation data. No prospective claims "
            "or new LLM calls. Configuration selected using source validation only; "
            "small six-task cohort and source-model/domain shift limit generalization."
        ),
    }
    write(output / "protocol.json", protocol)
    with zipfile.ZipFile(output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in protocol["source_sha256"]:
            archive.write(ROOT / path, path)
    results = []
    for task in tasks:
        adaptation = [g for g in measured if task_group(g) != task]
        train = flora + adaptation
        test = sorted([g for g in measured if task_group(g) == task], key=topology_key)
        assert_disjoint(train, test)
        for use_task, use_edges in [(True, True), (False, True), (True, False), (False, False)]:
            print(f"{task}: task={use_task}, edges={use_edges}", flush=True)
            seed_everything(42)
            model = TaskConditionedPredictor(
                backbone=backbone, use_task=use_task, use_edges=use_edges, task_embedder=embedder
            )
            train_gnn(model, train, epochs=50, verbose=False)
            model.eval()
            with torch.no_grad():
                predictions = [model(prepare_model_graph(model, g))[0].item() for g in test]
            result = {
                "held_out_task": task,
                "use_task": use_task,
                "use_edges": use_edges,
                "parameters": sum(p.numel() for p in model.parameters()),
                "adaptation_tasks": sorted({task_group(g) for g in adaptation}),
                "adaptation_graphs": len(adaptation),
                "topology_ids": [topology_key(g) for g in test],
                "targets": [g.performance for g in test],
                "predictions": predictions,
                "regression": evaluate_gnn(model, test),
                "budgets": budget_comparison(test, predictions, [1, 3, 5], 42),
            }
            results.append(result)
            write(output / "folds.json", {"protocol": protocol, "folds": results})
    means = {}
    for task, edges in [(True, True), (False, True), (True, False), (False, False)]:
        subset = [r for r in results if r["use_task"] == task and r["use_edges"] == edges]
        means[f"task{int(task)}_edges{int(edges)}"] = {
            str(k): {
                "gnn_best_score": float(
                    np.mean([r["budgets"]["curves"][str(k)]["gnn"]["best_score"] for r in subset])
                ),
                "random_best_score": float(
                    np.mean(
                        [
                            r["budgets"]["curves"][str(k)]["random"]["expected_best_score"]
                            for r in subset
                        ]
                    )
                ),
            }
            for k in [1, 3, 5]
        }
    write(output / "summary.json", {"protocol": protocol, "means": means})
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
