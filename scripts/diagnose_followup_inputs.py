#!/usr/bin/env python3
"""Empirical feature-collision diagnostics, not fitted or held-out model performance."""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def floor(keys, targets, weights):
    groups = {}
    for key, y, w in zip(keys, targets, weights, strict=True):
        groups.setdefault(key, []).append((y, w))
    error = 0.0
    conflicts = 0
    for values in groups.values():
        total = sum(w for _, w in values)
        mean = sum(y * w for y, w in values) / total
        error += sum(w * (y - mean) ** 2 for y, w in values)
        conflicts += len({y for y, _ in values}) > 1
    return dict(
        input_classes=len(groups),
        conflicting_classes=conflicts,
        empirical_minimum_brier=error / sum(weights),
    )


def views(row):
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.predictor.target_calibration import runner_features

    graph = row["graph"]
    task = graph["metadata"]["task"]
    nodes = graph["nodes"]
    index = {n["node_id"]: i for i, n in enumerate(nodes)}
    node_input = [(n["content"], n["turn_index"], n["token_cost"]) for n in nodes]
    edges = sorted(
        (index[e["src"]], index[e["dst"]], e["edge_type"], e["token_cost"]) for e in graph["edges"]
    )
    variants = dict(
        task_only=task,
        nodes_only=node_input,
        graph_without_task=(node_input, edges),
        task_and_nodes=(task, node_input),
        task_and_graph=(task, node_input, edges),
        task_and_runner_features=(
            task,
            runner_features(_dict_to_graph(graph), 99, 2048, 2048).tolist(),
        ),
    )
    return {name: checksum(value) for name, value in variants.items()}


def diagnostics(data):
    rows = data["records"]
    projected = [views(r) for r in rows]
    return [
        dict(
            view=name,
            **floor(
                [p[name] for p in projected],
                [r["target"] for r in rows],
                [r["weight"] for r in rows],
            ),
            scope="In-sample information bound for this exact input projection; "
            "not CV error or a GNN guarantee",
        )
        for name in projected[0]
    ]


def csv_data(rows):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def verify(directory, root=ROOT):
    from scripts.assess_followup_calibration import prepare
    from scripts.verify_qwen_development import archived_sources, digest, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Input diagnostic changed")
    data = read(directory / "data.json")
    require(data == prepare(root, require_signal=False), "Input diagnostic data changed")
    require(
        (directory / "input_floors.csv").read_bytes() == csv_data(diagnostics(data)),
        "Empirical input-projection floors differ",
    )
    return dict(
        task_families=9,
        views=6,
        model_performance_claimed=False,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    from scripts.assess_followup_calibration import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/followup_input_diagnostics_v1"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior diagnostics; choose a new output")
    data = prepare(require_signal=False)
    rows = diagnostics(data)
    args.output.mkdir(parents=True)
    (args.output / "data.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.output / "input_floors.csv").write_bytes(csv_data(rows))
    (args.output / "README.txt").write_text(
        "Exact finite-sample identity: within each equal-input class, squared error is minimized\n"
        "by the weighted mean label; the minimum is within-class weighted label variance.\n"
        "This is an in-sample information diagnostic, not achieved/held-out prediction error.\n"
        "Raw graph projections include public role text, turn/cost scalars, "
        "and optionally edges/task.\n"
        "Identical raw views imply identical features for deterministic encoders "
        "using only that view.\n"
        "Different raw views can still collide after embedding/message passing.\n"
        "Task+runner features retain handcrafted topology information; they are not edge-blind.\n"
        "Observed conflicts can reflect generation noise as well as missing features.\n"
        "Single-trial views must not be used to infer population noise floors "
        "or topology causality.\n"
        "A zero floor does not establish learnability, model capacity, or generalization.\n"
        "These results cannot be applied to calibrated models with additional input features.\n"
        "No graph-predictor advantage follows solely from resolving feature collisions.\n"
    )
    paths = [Path(__file__), ROOT / "scripts/assess_followup_calibration.py"]
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    manifest = dict(
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        files={
            str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.output.rglob("*")
            if p.is_file()
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
