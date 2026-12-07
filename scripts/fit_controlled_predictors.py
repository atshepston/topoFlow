#!/usr/bin/env python3
"""Fit controlled training data, select on validation, freeze all reserved-test rankings."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import numpy as np
    import torch

    from topoflow.experiments.collector import (
        authorize_phase,
        digest,
        load_graph,
        records_for_phase,
    )
    from topoflow.experiments.pilot import write_json
    from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.controlled import (
        development_data,
        ensure_test_unexecuted,
        make_model,
        predict,
        recipe_key,
        recipes,
        selection_key,
        static_test_policies,
        validation_metrics,
    )
    from topoflow.predictor.splits import seed_everything
    from topoflow.predictor.train import train_gnn
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    directory = args.campaign
    output = args.output or directory / "models/controlled_v1"
    if not output.resolve().is_relative_to(directory.resolve()):
        parser.error("Checkpoints must be inside the campaign directory")
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "prepare.lock" if args.prepare_only else directory / "collector.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_test_unexecuted(directory)
        torch.set_num_threads(1)
        configure_embedder()  # Fixed node features; semantic vectors condition on task only.
        plan = json.loads((directory / "cohort_plan.json").read_text())
        output.mkdir(parents=True, exist_ok=True)
        vector_path = output / "task_vectors.json"
        if not vector_path.exists():
            config = load_config(str(args.config))
            embedder = SemanticEmbedder(
                EmbeddingConfig(
                    api_base=config.embeddings.api_base,
                    model=config.embeddings.model,
                    dim=64,
                    strict=True,
                )
            )
            if not config.embeddings.api_base:
                raise ValueError(
                    "This protocol requires semantic task embeddings; no hash fallback"
                )
            tasks = sorted(
                {
                    c["graph"]["metadata"]["task"]
                    for part in plan["partitions"].values()
                    for task in part
                    for c in task["candidates"]
                }
            )
            vectors = {task: embedder.embed(task).tolist() for task in tasks}
            write_json(vector_path, {"model": config.embeddings.model, "vectors": vectors})
        cached = json.loads(vector_path.read_text())
        vectors = cached["vectors"]
        source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [Path(__file__)]
        protocol = {
            "protocol": "controlled-predictor-selection-v1",
            "epochs": 200,
            "seeds": [7, 21, 42],
            "recipes": recipes(),
            "lr": 0.001,
            "batch_size": 16,
            "hidden_dim": 64,
            "task_only_hidden_dim": 32,
            "context_dim": 16,
            "dropout": 0.1,
            "node_features": "hash",
            "task_features": cached["model"],
            "task_vectors_sha256": digest(vector_path),
            "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
            "selection": "Three-seed ensemble. Maximum mean validation top-1 quality, "
            "then minimum task-macro MSE, then deterministic recipe key.",
            "tie_policy": "Shuffle topology_name-sorted candidates with SHA256(42:task_id) seed.",
            "training_scope": "Controlled target-model training data only; two repetitions "
            "averaged within each task/topology. No source-label mixing.",
            "controls": "GNN, exactly matched no-edge GNN, independently tuned no-edge GNN, "
            "pooled-node and task-only predictors. Keep all validation results.",
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
            "versions": {
                name: importlib.metadata.version(name)
                for name in ["torch", "torch-geometric", "numpy"]
            },
        }
        protocol_path = output / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Training protocol/source changed; use a separate output directory")
        if not protocol_path.exists():
            write_json(protocol_path, protocol)
            with zipfile.ZipFile(
                output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED
            ) as archive:
                for source in source_paths:
                    archive.write(source, str(source.relative_to(ROOT)))
        if args.prepare_only:
            print(
                json.dumps(
                    {
                        "protocol_prepared": True,
                        "recipes": len(recipes()),
                        "task_vectors": len(vectors),
                    }
                )
            )
            return
        parts, bindings = development_data(directory, plan)
        data_manifest = {
            "development_records_sha256": bindings,
            "campaign_manifest_sha256": digest(directory / "manifest.json"),
            "reconciliation_policy_sha256": digest(directory / "reconciliation_policy.json"),
        }
        data_path = output / "development_data.json"
        if data_path.exists() and json.loads(data_path.read_text()) != data_manifest:
            raise ValueError("Measured development data changed")
        write_json(data_path, data_manifest)
        results = []
        for recipe in recipes():
            key = recipe_key(recipe)
            result_path, checkpoint_path = output / f"{key}.json", output / f"{key}.pt"
            if result_path.exists() and checkpoint_path.exists():
                result = json.loads(result_path.read_text())
                if result["checkpoint_sha256"] != digest(checkpoint_path):
                    raise ValueError("Saved candidate checkpoint changed")
                results.append(result)
                continue
            states, predictions, training = [], [], []
            for seed in protocol["seeds"]:
                print(f"{key} {recipe} seed={seed}", flush=True)
                seed_everything(seed)
                model = make_model(recipe, vectors)
                if recipe["scaling"]:
                    model.fit(parts["train"])
                training.append(
                    train_gnn(
                        model,
                        parts["train"],
                        epochs=protocol["epochs"],
                        weight_decay=recipe["weight_decay"],
                        verbose=False,
                    )
                )
                predictions.append(predict(model, parts["validation"]))
                states.append(model.state_dict())
            values = np.mean(predictions, axis=0).tolist()
            checkpoint = {
                "recipe": recipe,
                "seeds": protocol["seeds"],
                "states": states,
                "task_vectors": vectors,
                "protocol_sha256": digest(protocol_path),
                "development_data_sha256": digest(data_path),
            }
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(checkpoint_path)
            result = {
                "key": key,
                "recipe": recipe,
                "training": training,
                "validation": validation_metrics(parts["validation"], values),
                "validation_predictions": values,
                "validation_targets": [g.performance for g in parts["validation"]],
                "parameters_per_seed": sum(p.numel() for p in model.parameters()),
                "checkpoint_sha256": digest(checkpoint_path),
            }
            write_json(result_path, result)
            results.append(result)
        best = {
            family: min((r for r in results if r["recipe"]["family"] == family), key=selection_key)
            for family in ["gnn", "no_edge_gnn", "pooled", "task_only"]
        }
        matched_recipe = dict(best["gnn"]["recipe"], family="no_edge_gnn")
        matched = next(r for r in results if r["recipe"] == matched_recipe)
        selected = [
            ("gnn", best["gnn"]),
            ("matched_no_edge_gnn", matched),
            ("tuned_no_edge_gnn", best["no_edge_gnn"]),
            ("pooled", best["pooled"]),
            ("task_only", best["task_only"]),
        ]
        frozen_predictors = []
        for name, result in selected:
            path = output / f"{result['key']}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            task_predictions = {}
            for task in plan["partitions"]["test"]:
                candidates = sorted(
                    task["candidates"], key=lambda c: c["graph"]["metadata"]["topology_name"]
                )
                graphs = [load_graph(c) for c in candidates]
                estimates = []
                for state in checkpoint["states"]:
                    model = make_model(checkpoint["recipe"], checkpoint["task_vectors"])
                    model.load_state_dict(state)
                    estimates.append(predict(model, graphs))
                task_predictions[str(task["task_id"])] = {
                    c["topology_id"]: float(value)
                    for c, value in zip(candidates, np.mean(estimates, axis=0), strict=True)
                }
            frozen_predictors.append(
                {
                    "name": name,
                    "family": result["recipe"]["family"],
                    "recipe": result["recipe"],
                    "checkpoint": str(path.relative_to(directory)),
                    "checkpoint_sha256": digest(path),
                    "predictions": task_predictions,
                    "validation": result["validation"],
                }
            )
        frozen = {
            "protocol": "controlled-test-rankings-v1",
            "plan_sha256": protocol["plan_sha256"],
            "development_records_sha256": bindings,
            "predictors": frozen_predictors,
            "training_protocol_sha256": digest(protocol_path),
            "development_data_sha256": digest(data_path),
            "tie_seed": 42,
            "candidate_order": "topology_name ascending",
            "static_policies": static_test_policies(
                plan, records_for_phase(directory, plan, "train")
            ),
        }
        frozen_path = output / "test_rankings.json"
        write_json(frozen_path, frozen)
        authorize_phase(directory, plan, "test", frozen_path)
        write_json(
            output / "selection.json",
            {
                "selected": {name: result for name, result in selected},
                "all_candidates": sorted(results, key=selection_key),
            },
        )
        print(
            json.dumps({"frozen_rankings": str(frozen_path), "predictors": len(frozen_predictors)})
        )


if __name__ == "__main__":
    main()
