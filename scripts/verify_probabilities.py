#!/usr/bin/env python3
"""Verify frozen probability study provenance and optionally replay checkpoints offline."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def verify(directory, replay=False, root=ROOT):
    import numpy as np
    import torch

    from scripts.benchmark_probabilities import (
        DATA_SHA,
        digest,
        input_key,
        make_splits,
        metrics,
        predict,
    )
    from topoflow.graph.build import row_to_graph
    from topoflow.predictor.probabilistic import ProbabilityPredictor, probability_data

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def read(path):
        return json.loads(path.read_text())

    def close(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
        if isinstance(a, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, float):
            return isinstance(b, (int, float)) and np.isclose(a, b, rtol=1e-6, atol=1e-7)
        return a == b

    torch.set_num_threads(1)
    protocol = read(directory / "protocol.json")
    require(protocol["protocol"] == "full-source-probability-development-v1", "Unknown study")
    require(protocol["dataset_sha256"] == DATA_SHA, "Dataset identity changed")
    with zipfile.ZipFile(directory / "executed_source.zip") as archive:
        for name, sha in protocol["source_sha256"].items():
            require(
                hashlib.sha256(archive.read(name)).hexdigest() == sha,
                "Executed source archive mismatch",
            )
    dataset = root / "data/raw/Coding-AF-train.jsonl"
    require(digest(dataset) == DATA_SHA, "Local source dataset differs")
    rows = [json.loads(s) for s in dataset.read_text().splitlines() if s.strip()]
    groups = [f"{r['source']}:{r['task_id']}" for r in rows]
    keys = [input_key(r) for r in rows]
    require(protocol["folds"] == make_splits(groups, protocol["seed"]), "Split changed")
    embedding_manifest = read(directory / "embedding_manifest.json")
    require(
        embedding_manifest["sha256"] == digest(directory / "embeddings.json"),
        "Frozen embeddings changed",
    )
    vectors = read(directory / "embeddings.json")
    require(
        all(len(v) == 1024 and np.isfinite(v).all() for v in vectors.values()),
        "Invalid embedding cache",
    )
    data = [probability_data(row_to_graph(r), vectors) for r in rows] if replay else None
    collected, replayed = {}, 0
    summary = read(directory / "summary.json")
    for fold, split in enumerate(protocol["folds"]):
        train, val, test = (set(split[p]) for p in ["train", "validation", "assessment"])
        require(
            not train & val and not train & test and not val & test,
            "Task leakage across model partitions",
        )
        selection = read(directory / f"fold{fold}/selection.json")
        require(selection == summary["selections"][fold], "Selected model identities changed")
        for name, recipe in protocol["recipes"].items():
            trials = []
            for wd in protocol["weight_decay"]:
                path = directory / f"fold{fold}/{name}_wd{wd}.json"
                result = read(path)
                checkpoint = path.with_suffix(".pt")
                require(result["config"] == {**recipe, "weight_decay": wd}, "Trial changed")
                require(digest(checkpoint) == result["checkpoint_sha256"], "Checkpoint changed")
                trials.append((result["validation_task_macro_log_loss"], checkpoint))
            best_loss, best_path = min(trials, key=lambda t: (t[0], str(t[1])))
            require(
                selection[name]["checkpoint"] == str(best_path.relative_to(directory))
                and best_loss == selection[name]["validation_loss"],
                "Inner selection differs",
            )
        for name, candidates in {
            "selected_gat": [
                k for k in protocol["recipes"] if k.startswith("gat_") and "edges1" in k
            ],
            "selected_no_edges": [
                k for k in protocol["recipes"] if k.startswith("gat_") and "edges0" in k
            ],
            "selected_pooled": [k for k in protocol["recipes"] if k.startswith("pooled_")],
        }.items():
            best = min(
                (selection[k] for k in candidates),
                key=lambda v: (v["validation_loss"], v["checkpoint"]),
            )
            require(selection[name] == best, "Task-feature selection differs")
        fold_metrics = read(directory / f"fold{fold}/assessment_metrics.json")
        replay_cache = {}
        for name, expected_metrics in fold_metrics.items():
            records = read(directory / f"fold{fold}/{name}_assessment.json")
            ids = [r["row"] for r in records]
            require(
                ids == [i for i, group in enumerate(groups) if group in test],
                "Outer row coverage differs",
            )
            for record in records:
                i = record["row"]
                require(
                    record["task"] == groups[i]
                    and record["input_sha256"] == keys[i]
                    and record["target"] == rows[i]["label"]
                    and record["fold"] == fold,
                    "Outer record changed",
                )
            actual = metrics(
                [r["target"] for r in records],
                np.asarray(
                    [r["probability"] for r in records],
                    dtype=np.float32 if name in selection else np.float64,
                ),
                [r["task"] for r in records],
                [r["input_sha256"] for r in records],
            )
            require(close(actual, expected_metrics), "Fold metric arithmetic differs")
            collected.setdefault(name, []).extend(records)
            if replay and name in selection:
                entry = selection[name]
                checkpoint = directory / entry["checkpoint"]
                require(digest(checkpoint) == entry["sha256"], "Selected checkpoint changed")
                if entry["checkpoint"] not in replay_cache:
                    saved = torch.load(checkpoint, weights_only=True)
                    require(
                        saved["protocol_sha256"] == digest(directory / "protocol.json")
                        and saved["embedding_sha256"] == embedding_manifest["sha256"],
                        "Checkpoint provenance differs",
                    )
                    model = ProbabilityPredictor(**saved["config"])
                    model.load_state_dict(saved["state_dict"])
                    scalars = torch.cat(
                        [data[i].scalars for i, g in enumerate(groups) if g in train]
                    )
                    torch.testing.assert_close(model.scalar_mean, scalars.mean(0))
                    torch.testing.assert_close(
                        model.scalar_scale, scalars.std(0, unbiased=False).clamp_min(1e-6)
                    )
                    replay_cache[entry["checkpoint"]] = predict(model, [data[i] for i in ids])
                require(
                    np.allclose(
                        replay_cache[entry["checkpoint"]],
                        [r["probability"] for r in records],
                        atol=1e-7,
                        rtol=1e-6,
                    ),
                    "Checkpoint replay differs",
                )
                replayed += len(records)
    for name, records in collected.items():
        require(
            sorted(r["row"] for r in records) == list(range(len(rows))),
            "Source assessment coverage is not exactly once",
        )
        actual = metrics(
            [r["target"] for r in records],
            [r["probability"] for r in records],
            [r["task"] for r in records],
            [r["input_sha256"] for r in records],
        )
        require(close(actual, summary["models"][name]), "Combined metric arithmetic differs")
    return {
        "scope": protocol["scope"],
        "rows_per_model": len(rows),
        "models": len(collected),
        "checkpoint_prediction_replays": replayed,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "artifacts/probability_development_v1"
    )
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.replay), indent=2))


if __name__ == "__main__":
    main()
