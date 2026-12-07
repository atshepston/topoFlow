#!/usr/bin/env python3
"""Fit regularized task/budget target adapters; reserve all prospective test labels."""

import argparse
import importlib.metadata
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def training_task_pca(vectors, groups, training_ids, components=4):
    import numpy as np
    from sklearn.decomposition import PCA

    unique = {groups[i]: i for i in training_ids}
    for i in training_ids:
        if not np.array_equal(vectors[i], vectors[unique[groups[i]]]):
            raise ValueError("One task group has inconsistent public task vectors")
    model = PCA(n_components=components, svd_solver="full")
    model.fit(vectors[list(unique.values())])
    return model, unique


def main():
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from scripts.benchmark_qwen_calibration import losses, write
    from scripts.prepare_broader_training import prepare
    from scripts.verify_qwen_development import digest
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.predictor.target_calibration import (
        FEATURE_NAMES,
        fit_calibrator,
        predict_calibrator,
        runner_features,
    )
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/broader_target_adapters_v1"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output; preserve fitted studies")
    input_path = ROOT / "artifacts/broader_qwen_training_data_v1.json"
    prepared = json.loads(input_path.read_text())
    if prepare(ROOT / "results/broader_qwen_training_v1") != prepared:
        raise ValueError("Target data changed")
    train_values = prepared["training_graphs"] + prepared["auxiliary_training_graphs"]
    val_values = prepared["validation_graphs"]
    values = train_values + val_values
    groups = [f"{v['metadata']['source']}:{v['metadata']['task_id']}" for v in values]
    n_train = len(train_values)
    train_ids = list(range(n_train))
    val_ids = list(range(n_train, len(values)))
    train_groups = {groups[i] for i in train_ids}
    val_groups = {groups[i] for i in val_ids}
    reserved = set(prepared["reserved_test_task_ids"])
    if train_groups & val_groups or any(v["metadata"]["task_id"] in reserved for v in values):
        raise ValueError("Reserved/validation task leakage")
    policies = {
        "gnn_selected": "selected_gat",
        "gnn_task": "gat_task1_edges1",
        "no_edge_task": "gat_task1_edges0",
        "pooled_task": "pooled_task1_edges0",
    }
    recipe_grid = {
        "runner": ("runner", "gnn_selected", False),
        "runner_semantic": ("runner", "gnn_selected", True),
        "gnn_selected_runner": ("source_runner", "gnn_selected", False),
        "gnn_task_runner": ("source_runner", "gnn_task", False),
        "gnn_task_semantic": ("source_runner", "gnn_task", True),
        "no_edge_task_semantic": ("source_runner", "no_edge_task", True),
        "pooled_task_semantic": ("source_runner", "pooled_task", True),
    }
    source_study = ROOT / "artifacts/probability_development_v1"
    source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        ROOT / "scripts/prepare_broader_training.py",
        ROOT / "scripts/benchmark_qwen_calibration.py",
    ]
    protocol = {
        "protocol": "task-budget-target-adapters-v1",
        "data_sha256": digest(input_path),
        "source_predictor_protocol_sha256": digest(source_study / "protocol.json"),
        "source_predictor_selections_sha256": {
            f"fold{i}": digest(source_study / f"fold{i}/selection.json") for i in range(3)
        },
        "training_groups": sorted(train_groups),
        "validation_groups": sorted(val_groups),
        "reserved_test_task_ids": sorted(reserved),
        "source_policies": policies,
        "recipes": {k: list(v) for k, v in recipe_grid.items()},
        "C_grid": [0.001, 0.01, 0.1, 1.0, 10.0],
        "PCA_components": 4,
        "feature_names": FEATURE_NAMES,
        "selection": "Minimum validation binary log loss per recipe, smaller C breaks ties",
        "gate": "GNN-task-semantic must beat cap prior, topology/cap prior, and runner-semantic "
        "on both validation Brier and log loss before a prospective test is justified.",
        "scope": "Target adapter TRAINING/VALIDATION only. Frozen source ensembles supply graph "
        "scores; task PCA fits unique training task vectors only. Source GNN weights "
        "are not fine-tuned. Full-task partitions include every cap/workflow. Two "
        "validation task groups are used for selection, not an independent test. "
        "Four prospective tasks remain unmeasured; no test features or labels are loaded.",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "versions": {
            p: importlib.metadata.version(p) for p in ["numpy", "scipy", "torch", "scikit-learn"]
        },
    }
    write(args.output / "protocol.json", protocol)
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, str(path.relative_to(ROOT)))
    torch.set_num_threads(1)
    config = load_config(str(ROOT / "config/default.yaml")).embeddings
    embedder = SemanticEmbedder(
        EmbeddingConfig(
            api_base=config.api_base, model=config.model, dim=1024, strict=True, timeout=60
        )
    )
    graphs = [_dict_to_graph(v) for v in values]
    probabilities = {}
    vectors = None
    for name, policy in policies.items():
        model = load_probability_surrogate(source_study, policy, embedder)
        if vectors is not None:
            model.vectors = vectors
        with torch.no_grad():
            p = [float(model(model.prepare_graph(g))[0].item()) for g in graphs]
        probabilities[name] = np.array(p)
        vectors = model.vectors
        print("Frozen features:", name, flush=True)
    write(args.output / "embeddings.json", vectors)
    write(
        args.output / "embedding_manifest.json",
        {
            "model": config.model,
            "dim": 1024,
            "sha256": digest(args.output / "embeddings.json"),
            "hash_fallback": False,
        },
    )
    task_vectors = np.stack([vectors[g.metadata["task"]] for g in graphs])
    pca, unique = training_task_pca(task_vectors, groups, train_ids)
    semantic = pca.transform(task_vectors)
    feature = np.stack(
        [
            runner_features(
                g, 99, g.metadata["intermediate_completion_cap"], g.metadata["final_completion_cap"]
            )
            for g in graphs
        ]
    )
    y = np.array([g.performance for g in graphs])
    weights = np.ones(len(graphs))
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary target outcomes")
    write(
        args.output / "task_PCA.json",
        {
            "mean": pca.mean_.tolist(),
            "components": pca.components_.tolist(),
            "training_task_groups": sorted(unique),
            "fit_unique_task_count": len(unique),
        },
    )
    topology = [topology_key(g) for g in graphs]
    caps = [g.metadata["final_completion_cap"] for g in graphs]
    keys = {
        "cap_prior": [str(v) for v in caps],
        "topology_cap_prior": [f"{key}:{cap}" for key, cap in zip(topology, caps, strict=True)],
    }
    validation = {}
    fitted = {}
    predictions = {}
    for name, group_keys in keys.items():
        fallback = float((y[train_ids].sum() + 1) / (len(train_ids) + 2))
        by_key = {}
        for key in set(group_keys[i] for i in train_ids):
            ids = [i for i in train_ids if group_keys[i] == key]
            by_key[key] = float((y[ids].sum() + 1) / (len(ids) + 2))
        p = np.array([by_key.get(group_keys[i], fallback) for i in val_ids])
        fitted[name] = {"kind": name, "values": by_key, "fallback": fallback}
        predictions[name] = p
        validation[name] = losses(y[val_ids], p, weights[val_ids])
    with threadpool_limits(limits=1):
        for name, (kind, source_family, use_semantic) in recipe_grid.items():
            x = np.column_stack([feature, semantic]) if use_semantic else feature
            trials = []
            for c in protocol["C_grid"]:
                model = fit_calibrator(
                    kind,
                    probabilities[source_family][train_ids],
                    x[train_ids],
                    y[train_ids],
                    weights[train_ids],
                    c,
                )
                p = predict_calibrator(model, probabilities[source_family][val_ids], x[val_ids])
                trials.append(
                    {
                        "C": c,
                        "validation": losses(y[val_ids], p, weights[val_ids]),
                        "model": model,
                        "probabilities": p.tolist(),
                    }
                )
            selected = min(trials, key=lambda r: (r["validation"]["log_loss"], r["C"]))
            fitted[name] = {
                "model": selected["model"],
                "recipe": list(recipe_grid[name]),
                "selected_C": selected["C"],
            }
            predictions[name] = np.array(selected["probabilities"])
            validation[name] = selected["validation"]
            write(args.output / f"trials/{name}.json", trials)
    for name, model in fitted.items():
        write(
            args.output / f"models/{name}.json",
            {
                "fit": model,
                "training_groups": sorted(train_groups),
                "validation_used_for_selection": name in recipe_grid,
                "supported_final_caps": [128, 1024],
                "delivery_contract": "single-python-block-v2",
                "protocol_sha256": digest(args.output / "protocol.json"),
            },
        )
    for name, p in probabilities.items():
        validation[f"frozen_{name}"] = losses(y[val_ids], p[val_ids], weights[val_ids])
    rows = [
        {
            "input_sha256": graphs[i].metadata["input_sha256"],
            "task_group": groups[i],
            "target": float(y[i]),
            "final_cap": caps[i],
            "probabilities": {name: float(p[j]) for name, p in predictions.items()},
        }
        for j, i in enumerate(val_ids)
    ]
    write(args.output / "validation_predictions.json", rows)
    chosen = validation["gnn_task_semantic"]
    comparators = ["cap_prior", "topology_cap_prior", "runner_semantic"]
    gate = all(chosen[k] < validation[b][k] for b in comparators for k in ["brier", "log_loss"])
    summary = {
        "protocol": protocol["protocol"],
        "scope": protocol["scope"],
        "training_inputs": n_train,
        "validation_inputs": len(val_ids),
        "training_task_groups": len(train_groups),
        "validation_task_groups": len(val_groups),
        "reserved_test_measurements": 0,
        "validation": validation,
        "prospective_readiness_gate_passed": gate,
        "readiness_interpretation": "Provisional validation screen; not proof of generalization. "
        "No test collection is performed by this script.",
    }
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
