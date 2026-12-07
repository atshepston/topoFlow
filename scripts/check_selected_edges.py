#!/usr/bin/env python3
"""Capacity-matched no-edge check of the validation-selected GNN configuration."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/conditioning_validation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import numpy as np
    import torch
    from diagnose_conditioning import digest, grouped_metrics, write

    from topoflow.graph.build import row_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.conditioned import TaskConditionedPredictor
    from topoflow.predictor.models import prepare_model_graph
    from topoflow.predictor.scaling import ScaledPredictor
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import evaluate_gnn, train_gnn

    torch.set_num_threads(1)
    configure_embedder()
    directory = args.input
    summary = json.loads((directory / "summary.json").read_text())
    selected = summary["selected"]
    choice = selected["choice"]
    if choice["family"] not in {"gcn", "gat"} or choice["use_task"]:
        raise ValueError("This check expects a selected GNN without task features")
    output = args.output or directory / "edge_control"
    if output.exists():
        raise ValueError("Edge control already exists; preserve the frozen results")
    data = ROOT / "data/raw/Coding-AF-train.jsonl"
    if digest(data) != summary["protocol"]["data_sha256"]:
        raise ValueError("Pinned dataset hash mismatch")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    protocol = {
        "protocol": "validation-selected-gnn-no-edge-control-v1",
        "selected": selected,
        "selection_sha256": digest(directory / "summary.json"),
        "epochs": summary["protocol"]["epochs"],
        "scope": "Validation-only diagnostic follow-up; no test graphs scored or fresh claims.",
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "src/topoflow").rglob("*.py"))
            + [Path(__file__), Path(__file__).with_name("diagnose_conditioning.py")]
        },
    }
    write(output / "protocol.json", protocol)
    with zipfile.ZipFile(output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in protocol["source_sha256"]:
            archive.write(ROOT / path, path)
    results = []
    for filename in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        source = json.loads((ROOT / "artifacts" / filename).read_text())
        parts = {}
        for part in ["train", "validation"]:
            allowed = set(source["split"][part]["tasks"])
            parts[part] = [
                row_to_graph(rows[i])
                for i in source["sampled_row_indices"]
                if f"{rows[i]['source']}:{rows[i]['task_id']}" in allowed
            ]
        assert_disjoint(parts["train"], parts["validation"])
        assert not {task_group(g) for part in parts.values() for g in part} & set(
            source["split"]["test"]["tasks"]
        )
        seed_everything(source["seed"])
        model = TaskConditionedPredictor(
            backbone=choice["family"],
            use_task=False,
            use_edges=False,
        )
        if choice["scaling"]:
            model = ScaledPredictor(model).fit(parts["train"])
        print(f"No-edge {choice['family']}, seed {source['seed']}", flush=True)
        training = train_gnn(
            model,
            parts["train"],
            epochs=protocol["epochs"],
            weight_decay=choice["weight_decay"],
            verbose=False,
        )
        metrics = evaluate_gnn(model, parts["validation"])
        with torch.no_grad():
            predictions = [
                model(prepare_model_graph(model, g))[0].item() for g in parts["validation"]
            ]
        record = {
            "seed": source["seed"],
            "training": training,
            "validation": metrics,
            "parameters": sum(p.numel() for p in model.parameters()),
            "grouped_validation": grouped_metrics(parts["validation"], predictions),
            "targets": [g.performance for g in parts["validation"]],
            "predictions": predictions,
        }
        assert record["parameters"] == selected["parameters"]
        results.append(record)
        write(output / f"seed{source['seed']}.json", record)
        torch.save(model.state_dict(), output / f"seed{source['seed']}.pt")
    mean = float(np.mean([r["grouped_validation"]["task_macro_mse"] for r in results]))
    value = {
        "protocol": protocol,
        "no_edge_task_macro_mse": mean,
        "with_edge_task_macro_mse": selected["mean_task_macro_mse"],
        "folds": results,
    }
    write(output / "summary.json", value)
    print(
        json.dumps(
            {key: value[key] for key in ["no_edge_task_macro_mse", "with_edge_task_macro_mse"]}
        )
    )


if __name__ == "__main__":
    main()
