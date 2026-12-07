#!/usr/bin/env python3
"""Full-source, nested task-grouped DEVELOPMENT assessment of success probabilities.

All local tasks have historical exposure. Outer folds are model-disjoint, not a
new untouched benchmark. No target-model generation or report writing occurs.
"""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA_SHA = "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def input_key(row):
    # Ignore workflow IDs, labels, and edge/node dictionary ordering.
    value = {
        "task": row["task"],
        "nodes": row["nodes"],
        "edges": sorted(map(tuple, row["edge_index"])),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_splits(groups, seed=20261204):
    import numpy as np

    rng = np.random.default_rng(seed)
    sources = defaultdict(list)
    for group in sorted(set(groups)):
        sources[group.split(":")[0]].append(group)
    blocks = {}
    for source, values in sources.items():
        rng.shuffle(values)
        blocks[source] = [list(v) for v in np.array_split(values, 3)]
    splits = []
    for fold in range(3):
        test, train, validation = [], [], []
        for pieces in blocks.values():
            test.extend(pieces[fold])
            remaining = [g for i, p in enumerate(pieces) if i != fold for g in p]
            rng.shuffle(remaining)
            count = max(1, round(len(remaining) * 0.2))
            validation.extend(remaining[:count])
            train.extend(remaining[count:])
        splits.append(
            {"train": sorted(train), "validation": sorted(validation), "assessment": sorted(test)}
        )
    return splits


def metrics(targets, predictions, groups, keys):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    y, p = np.asarray(targets), np.asarray(predictions)
    if y.shape != p.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability predictions")
    p_clip = p.clip(1e-7, 1 - 1e-7)
    loss = -(y * np.log(p_clip) + (1 - y) * np.log1p(-p_clip))
    per_task, pair_correct, pair_count, selection, random_quality, oracle = {}, 0.0, 0, [], [], []
    for group in sorted(set(groups)):
        ids = np.flatnonzero(np.asarray(groups) == group)
        a, b = y[ids], p[ids]
        per_task[group] = {
            "brier": float(np.mean((a - b) ** 2)),
            "log_loss": float(loss[ids].mean()),
        }
        # Duplicate exact inputs are one candidate, scored by their empirical mean.
        candidates = defaultdict(list)
        for i in ids:
            candidates[keys[i]].append(i)
        quality = np.array([y[v].mean() for v in candidates.values()])
        score = np.array([p[v].mean() for v in candidates.values()])
        selection.append(float(quality[np.isclose(score, score.max(), rtol=0, atol=1e-12)].mean()))
        random_quality.append(float(quality.mean()))
        oracle.append(float(quality.max()))
        for i in range(len(quality)):
            for j in range(i):
                if quality[i] == quality[j]:
                    continue
                product = (quality[i] - quality[j]) * (score[i] - score[j])
                pair_correct += 0.5 if product == 0 else float(product > 0)
                pair_count += 1
    calibration = []
    for i in range(10):
        mask = (p >= i / 10) & ((p <= 1) if i == 9 else (p < (i + 1) / 10))
        if mask.any():
            calibration.append(
                {
                    "bin": i,
                    "count": int(mask.sum()),
                    "predicted": float(p[mask].mean()),
                    "observed": float(y[mask].mean()),
                }
            )
    variance = float(np.mean((y - y.mean()) ** 2))
    brier = float(np.mean((y - p) ** 2))
    return {
        "brier": brier,
        "log_loss": float(loss.mean()),
        "mae": float(np.abs(y - p).mean()),
        "r2": 1 - brier / variance if variance else 0,
        "auroc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        "task_macro_brier": float(np.mean([v["brier"] for v in per_task.values()])),
        "task_macro_log_loss": float(np.mean([v["log_loss"] for v in per_task.values()])),
        "within_task_concordance": pair_correct / pair_count if pair_count else None,
        "within_task_pairs": pair_count,
        "recorded_pool_top1_quality": float(np.mean(selection)),
        "recorded_pool_random_quality": float(np.mean(random_quality)),
        "recorded_pool_oracle_quality": float(np.mean(oracle)),
        "calibration": calibration,
        "per_task": per_task,
    }


def predict(model, data):
    import numpy as np
    import torch
    from torch_geometric.loader import DataLoader

    model.eval()
    with torch.no_grad():
        return np.concatenate([model(b)[0].numpy() for b in DataLoader(data, batch_size=256)])


def fit(config, data, train_ids, val_ids, groups, epochs, seed):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from torch_geometric.loader import DataLoader

    from topoflow.predictor.probabilistic import ProbabilityPredictor
    from topoflow.predictor.splits import seed_everything

    seed_everything(seed)
    config = dict(config)
    wd = config.pop("weight_decay")
    model = ProbabilityPredictor(**config).fit_scaling([data[i] for i in train_ids])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=wd)
    counts = Counter(groups[i] for i in train_ids)
    training = []
    for i in train_ids:
        d = data[i].clone()
        d.weight = torch.tensor([len(train_ids) / (len(counts) * counts[groups[i]])])
        training.append(d)
    val_groups = [groups[i] for i in val_ids]
    val_counts = Counter(val_groups)
    val_weights = np.array([1 / (len(val_counts) * val_counts[g]) for g in val_groups])
    target = np.array([float(data[i].y) for i in val_ids])
    best, best_epoch, best_state, trace = float("inf"), -1, None, []
    for epoch in range(epochs):
        model.train()
        for batch in DataLoader(training, batch_size=128, shuffle=True):
            optimizer.zero_grad()
            loss = (
                F.binary_cross_entropy_with_logits(model.logits(batch), batch.y, reduction="none")
                * batch.weight
            ).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        p = predict(model, [data[i] for i in val_ids]).clip(1e-7, 1 - 1e-7)
        score = float(np.dot(-(target * np.log(p) + (1 - target) * np.log1p(-p)), val_weights))
        trace.append(score)
        if score < best - 1e-5:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 10:
            break
    model.load_state_dict(best_state)
    return model, {
        "validation_task_macro_log_loss": best,
        "best_epoch": best_epoch + 1,
        "epochs_run": len(trace),
        "validation_trace": trace,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/probability_development_v1"
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.output.exists() and not args.resume:
        parser.error("Output exists; use a new directory or --resume with identical sources")

    import numpy as np
    import requests
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from topoflow.graph.build import row_to_graph
    from topoflow.predictor.probabilistic import ProbabilityPredictor, probability_data
    from topoflow.utils.config import load_config

    torch.set_num_threads(1)
    dataset = ROOT / "data/raw/Coding-AF-train.jsonl"
    if digest(dataset) != DATA_SHA:
        raise ValueError("Pinned source dataset changed")
    rows = [json.loads(s) for s in dataset.read_text().splitlines() if s.strip()]
    groups = [f"{r['source']}:{r['task_id']}" for r in rows]
    keys = [input_key(r) for r in rows]
    splits = make_splits(groups)
    recipes = {}
    for family in ["gat", "pooled", "task_only"]:
        for task in [True] if family == "task_only" else [True, False]:
            for edges in [True, False] if family == "gat" else [False]:
                recipes[f"{family}_task{int(task)}_edges{int(edges)}"] = {
                    "family": family,
                    "use_task": task,
                    "use_edges": edges,
                }
    sources = sorted((ROOT / "src/topoflow").rglob("*.py")) + [Path(__file__)]
    protocol = {
        "protocol": "full-source-probability-development-v1",
        "dataset_sha256": DATA_SHA,
        "epochs": args.epochs,
        "patience": 10,
        "seed": 20261204,
        "folds": splits,
        "recipes": recipes,
        "weight_decay": [0.0001, 0.01],
        "embedding_dim": 1024,
        "hidden_dim": 32,
        "dropout": 0.2,
        "batch_size": 128,
        "lr": 0.001,
        "logistic_C": [0.01, 1.0, 100.0],
        "objective": "Task-balanced binary log loss; no auxiliary classification loss",
        "selection": "Inner task-macro log loss chooses epoch, regularization, task ablation. "
        "No outer assessment outcomes enter fitting or selection; no refitting.",
        "scope": "DEVELOPMENT ONLY: all 233 source task groups historically exposed. "
        "Each outer model excludes its assessment tasks. Folds are correlated. "
        "Source labels describe gpt-4o-mini outcomes, not Qwen deployment accuracy. "
        "Recorded-pool selection deduplicates exact inputs and averages trial labels; "
        "it is observational, not a fixed-node edge intervention or realized savings.",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "versions": {
            p: importlib.metadata.version(p)
            for p in ["torch", "torch-geometric", "numpy", "scikit-learn"]
        },
    }
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Resume source/protocol mismatch; choose a new study directory")
    else:
        write(protocol_path, protocol)
        with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for path in sources:
                z.write(path, str(path.relative_to(ROOT)))

    texts = sorted({r["task"] for r in rows} | {p or "" for r in rows for p in r["nodes"].values()})
    cache_path = args.output / "embeddings.json"
    vectors = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    config = load_config(ROOT / "config/default.yaml").embeddings
    for index, text in enumerate(texts):
        if text in vectors:
            continue
        # Do not print request exceptions, URLs, headers, or local connection settings.
        try:
            response = requests.post(
                config.api_base.rstrip("/") + "/embeddings",
                json={"model": config.model, "input": text},
                timeout=60,
            )
            response.raise_for_status()
            value = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
        except Exception:
            raise RuntimeError("Embedding request failed; no fallback permitted") from None
        if value.shape != (1024,) or not np.isfinite(value).all() or np.linalg.norm(value) <= 0:
            raise ValueError("Expected a finite full 1024-dimensional semantic vector")
        vectors[text] = (value / np.linalg.norm(value)).tolist()
        write(cache_path, vectors)
        if index % 25 == 0:
            print(f"Embedding public text {index + 1}/{len(texts)}", flush=True)
    cache_manifest = {
        "sha256": digest(cache_path),
        "model": config.model,
        "dimensions": 1024,
        "texts": len(texts),
        "fallback": False,
    }
    if (args.output / "embedding_manifest.json").exists():
        if json.loads((args.output / "embedding_manifest.json").read_text()) != cache_manifest:
            raise ValueError("Frozen embedding cache mismatch")
    else:
        write(args.output / "embedding_manifest.json", cache_manifest)
    duplicate_labels = defaultdict(list)
    for key, row in zip(keys, rows, strict=True):
        duplicate_labels[key].append(row["label"])
    write(
        args.output / "data_audit.json",
        {
            "rows": len(rows),
            "tasks": len(set(groups)),
            "unique_inputs": len(duplicate_labels),
            "repeated_inputs": sum(len(v) > 1 for v in duplicate_labels.values()),
            "conflicting_inputs": sum(len(set(v)) > 1 for v in duplicate_labels.values()),
            "label_counts": dict(Counter(r["label"] for r in rows)),
            "models": dict(Counter(r["model"] for r in rows)),
            "historical_exposure": "All task groups already exposed; development only",
        },
    )
    data = [probability_data(row_to_graph(r), vectors) for r in rows]
    y = np.array([r["label"] for r in rows])
    # Pre-execution size/cost/topology baseline, with scaler fitted on training only.
    cost_x = np.array(
        [
            [
                np.log1p(len(r["nodes"])),
                np.log1p(len(r["edge_index"])),
                np.log1p(sum(len(v or "") for v in r["nodes"].values())),
                len(r["edge_index"]) / max(1, len(r["nodes"]) ** 2),
            ]
            for r in rows
        ]
    )
    all_predictions = defaultdict(list)
    selections = []
    for fold, split in enumerate(splits):
        indices = {p: [i for i, g in enumerate(groups) if g in set(gs)] for p, gs in split.items()}
        train_ids, val_ids, test_ids = (indices[p] for p in ["train", "validation", "assessment"])
        selected = {}
        for name, recipe in recipes.items():
            trials = []
            for wd in protocol["weight_decay"]:
                label = f"fold{fold}/{name}_wd{wd}"
                result_path = args.output / (label + ".json")
                checkpoint = args.output / (label + ".pt")
                model_config = {**recipe, "weight_decay": wd}
                if result_path.exists():
                    result = json.loads(result_path.read_text())
                    if result["checkpoint_sha256"] != digest(checkpoint):
                        raise ValueError("Checkpoint changed")
                else:
                    model, result = fit(
                        model_config, data, train_ids, val_ids, groups, args.epochs, 20261204 + fold
                    )
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "state_dict": model.state_dict(),
                            "config": recipe,
                            "protocol_sha256": digest(protocol_path),
                            "embedding_sha256": digest(cache_path),
                        },
                        checkpoint,
                    )
                    result.update({"config": model_config, "checkpoint_sha256": digest(checkpoint)})
                    write(result_path, result)
                trials.append((result["validation_task_macro_log_loss"], str(checkpoint), result))
                print(
                    f"{label}: inner loss={trials[-1][0]:.4f}, epoch={result['best_epoch']}",
                    flush=True,
                )
            selected[name] = min(trials, key=lambda t: (t[0], t[1]))
        for family, prefix in [("selected_gat", "gat_"), ("selected_pooled", "pooled_")]:
            selected[family] = min(
                [
                    v
                    for k, v in selected.items()
                    if k.startswith(prefix) and ("edges1" in k or family.endswith("pooled"))
                ],
                key=lambda t: (t[0], t[1]),
            )
        selected["selected_no_edges"] = min(
            [v for k, v in selected.items() if k.startswith("gat_") and "edges0" in k],
            key=lambda t: (t[0], t[1]),
        )
        # Freeze selections BEFORE any outer predictions/metrics are produced.
        selection = {
            k: {
                "validation_loss": v[0],
                "checkpoint": str(Path(v[1]).relative_to(args.output)),
                "sha256": v[2]["checkpoint_sha256"],
            }
            for k, v in selected.items()
        }
        write(args.output / f"fold{fold}/selection.json", selection)
        selections.append(selection)
        predictions = {}
        for name, (_, checkpoint, result) in selected.items():
            model = ProbabilityPredictor(
                **{k: v for k, v in result["config"].items() if k != "weight_decay"}
            )
            model.load_state_dict(torch.load(checkpoint, weights_only=True)["state_dict"])
            predictions[name] = predict(model, [data[i] for i in test_ids])
        # Logistic hyperparameter selection also uses only the inner validation tasks.
        costs = []
        for c in protocol["logistic_C"]:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
            counts = Counter(groups[i] for i in train_ids)
            weights = np.array(
                [len(train_ids) / (len(counts) * counts[groups[i]]) for i in train_ids]
            )
            model.fit(cost_x[train_ids], y[train_ids], logisticregression__sample_weight=weights)
            p = model.predict_proba(cost_x[val_ids])[:, 1]
            score = metrics(
                y[val_ids], p, [groups[i] for i in val_ids], [keys[i] for i in val_ids]
            )["task_macro_log_loss"]
            costs.append((score, c, model))
        cost_loss, cost_c, cost_model = min(costs, key=lambda t: t[:2])
        write(
            args.output / f"fold{fold}/cost_selection.json", {"C": cost_c, "inner_loss": cost_loss}
        )
        predictions["cost_logistic"] = cost_model.predict_proba(cost_x[test_ids])[:, 1]
        task_means = [
            y[[i for i in train_ids if groups[i] == g]].mean() for g in set(split["train"])
        ]
        predictions["training_prevalence"] = np.full(len(test_ids), np.mean(task_means))
        fold_metrics = {}
        for name, values in predictions.items():
            records = [
                {
                    "row": i,
                    "task": groups[i],
                    "input_sha256": keys[i],
                    "target": int(y[i]),
                    "probability": float(p),
                    "fold": fold,
                }
                for i, p in zip(test_ids, values, strict=True)
            ]
            write(args.output / f"fold{fold}/{name}_assessment.json", records)
            all_predictions[name].extend(records)
            fold_metrics[name] = metrics(
                y[test_ids], values, [groups[i] for i in test_ids], [keys[i] for i in test_ids]
            )
        write(args.output / f"fold{fold}/assessment_metrics.json", fold_metrics)
        print(f"Fold {fold} complete", flush=True)
    summary = {}
    for name, records in all_predictions.items():
        if sorted(r["row"] for r in records) != list(range(len(rows))):
            raise ValueError("Outer assessment coverage is not exactly once per source row")
        summary[name] = metrics(
            [r["target"] for r in records],
            [r["probability"] for r in records],
            [r["task"] for r in records],
            [r["input_sha256"] for r in records],
        )
    comparisons = {}
    for baseline in [
        "selected_no_edges",
        "selected_pooled",
        "cost_logistic",
        "training_prevalence",
    ]:
        tasks = sorted(summary["selected_gat"]["per_task"])
        delta = np.array(
            [
                summary[baseline]["per_task"][g]["brier"]
                - summary["selected_gat"]["per_task"][g]["brier"]
                for g in tasks
            ]
        )
        rng = np.random.default_rng(20261204)
        bootstrap = rng.choice(delta, size=(2000, len(delta))).mean(1)
        comparisons[baseline] = {
            "task_macro_brier_gain_for_gat": float(delta.mean()),
            "task_bootstrap_95_percent_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "scope": "Exploratory development uncertainty; correlated CV fits",
        }
    write(
        args.output / "summary.json",
        {
            "scope": protocol["scope"],
            "models": summary,
            "paired_comparisons": comparisons,
            "selections": selections,
        },
    )
    print(
        json.dumps(
            {
                k: {
                    m: v[m]
                    for m in ["brier", "r2", "task_macro_log_loss", "within_task_concordance"]
                }
                for k, v in summary.items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
