#!/usr/bin/env python3
"""Post-hoc frozen-representation transfer heads with nested family-held-out selection."""

import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
RECIPES = {
    "task_only": ["task"],
    "runner_only": ["runner"],
    "semantic_runner": ["task", "runner"],
    "gat_semantic_runner": ["gat", "task", "runner"],
    "no_edge_semantic_runner": ["no_edge", "task", "runner"],
    "pooled_semantic_runner": ["pooled", "task", "runner"],
}


def protocol(root=ROOT):
    from scripts.verify_qwen_development import digest

    return dict(
        protocol="posthoc-frozen-representation-kernels-v1",
        recipes=RECIPES,
        primary="gat_semantic_runner",
        alphas=[0.01, 0.1, 1.0, 10.0],
        gammas=[0.1, 1.0, 10.0],
        tie_seed=42,
        parent_assessment_sha256=digest(root / "artifacts/followup_calibration_v1/assessment.json"),
        selection="Outer leave-one-family-out. For each recipe select alpha/gamma by mean "
        "inner leave-one-training-family-out binary log loss; ties prefer larger alpha, "
        "then smaller gamma.",
        normalization="Weighted feature centering/scaling fits training rows only, independently "
        "per input block. Divide each block by sqrt(width * number_of_blocks).",
        scope="POST-HOC development after frozen-score calibration failed on the same nine "
        "curated families. Not a fresh test or a preregistered success claim. Source encoders "
        "remain frozen; only a kernel ridge target head is fitted. Compare all controls and "
        "require independent new-family confirmation before claiming improvement.",
    )


def extract(data, vectors, root=ROOT):
    import numpy as np
    import torch

    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.predictor.target_calibration import runner_features

    torch.set_num_threads(1)
    graphs = [_dict_to_graph(r["graph"]) for r in data["records"]]
    blocks = {
        "task": np.stack([vectors[g.metadata["task"]] for g in graphs]),
        "runner": np.stack([runner_features(g, 99, 2048, 2048) for g in graphs]),
    }
    source = root / "artifacts/probability_development_v1"
    for name, policy in [
        ("gat", "gat_task1_edges1"),
        ("no_edge", "gat_task1_edges0"),
        ("pooled", "pooled_task1_edges0"),
    ]:
        ensemble = load_probability_surrogate(source, policy)
        ensemble.vectors = vectors
        members = []
        for member in ensemble.models:
            captured = []

            def capture(module, args, sink=captured):
                sink.append(args[0].detach().cpu().numpy().reshape(-1).copy())

            hook = member.head[-1].register_forward_pre_hook(capture)
            with torch.no_grad():
                for graph in graphs:
                    member(ensemble.prepare_graph(graph))
            hook.remove()
            members.append(np.stack(captured))
        # Neuron coordinates differ across folds; concatenate rather than averaging them.
        blocks[name] = np.concatenate(members, axis=1)
    return blocks


def transform(blocks, names, train, test, weights):
    import numpy as np

    train_parts = []
    test_parts = []
    normalization = {}
    for name in names:
        x = blocks[name]
        mean = np.average(x[train], axis=0, weights=weights[train])
        scale = np.sqrt(np.average((x[train] - mean) ** 2, axis=0, weights=weights[train]))
        scale = np.where(scale < 1e-6, 1.0, scale)
        factor = np.sqrt(x.shape[1] * len(names))
        train_parts.append((x[train] - mean) / scale / factor)
        test_parts.append((x[test] - mean) / scale / factor)
        normalization[name] = dict(mean=mean.tolist(), scale=scale.tolist(), factor=float(factor))
    return np.column_stack(train_parts), np.column_stack(test_parts), normalization


def fit_predict(blocks, names, y, w, train, test, alpha, gamma):
    import numpy as np
    from scipy.spatial.distance import cdist

    a, b, normalization = transform(blocks, names, train, test, w)
    kernel = np.exp(-gamma * cdist(a, a, "sqeuclidean"))
    cross = np.exp(-gamma * cdist(b, a, "sqeuclidean"))
    weight = np.sqrt(w[train])
    prior = float((np.dot(w[train], y[train]) + 1) / (w[train].sum() + 2))
    dual = np.linalg.solve(
        weight[:, None] * kernel * weight[None, :] + alpha * np.eye(len(train)),
        weight * (y[train] - prior),
    )
    p = np.clip(prior + cross @ (weight * dual), 1e-6, 1 - 1e-6)
    return p, dict(
        alpha=alpha,
        gamma=gamma,
        prior=prior,
        dual=(weight * dual).tolist(),
        training_rows=train.tolist(),
        normalization=normalization,
    )


def evaluate(data, predictions):
    import numpy as np

    from scripts.benchmark_qwen_calibration import losses

    rows = data["records"]
    y = np.array([r["target"] for r in rows])
    w = np.array([r["weight"] for r in rows])
    metrics = {name: losses(y, p, w) for name, p in predictions.items()}
    per_family = {}
    for group in data["groups"]:
        ids = [i for i, r in enumerate(rows) if r["group"] == group]
        designs = sorted({rows[i]["design"] for i in ids})
        order = designs[:]
        random.Random(42 + rows[ids[0]]["task_id"]).shuffle(order)
        by_design = {d: [i for i in ids if rows[i]["design"] == d] for d in designs}
        quality = {d: float(y[indices].mean()) for d, indices in by_design.items()}
        per_family[group] = {}
        for name, p in predictions.items():
            value = {d: float(np.mean(p[indices])) for d, indices in by_design.items()}
            chosen = next(d for d in order if max(value.values()) - value[d] <= 1e-6)
            per_family[group][name] = dict(
                selected_design=chosen,
                binary_quality=quality[chosen],
                partial_quality=float(
                    np.mean([rows[i]["partial_score"] for i in by_design[chosen]])
                ),
                estimated_tokens=float(
                    np.mean([rows[i]["measured_tokens"] for i in by_design[chosen]])
                ),
                **losses(y[ids], p[ids], w[ids]),
            )
        per_family[group]["always_direct"] = dict(
            binary_quality=quality["direct"],
            partial_quality=float(np.mean([rows[i]["partial_score"] for i in by_design["direct"]])),
            estimated_tokens=float(
                np.mean([rows[i]["measured_tokens"] for i in by_design["direct"]])
            ),
        )
    for name in [*predictions, "always_direct"]:
        metric = metrics.setdefault(name, {})
        for key in ["binary_quality", "partial_quality", "estimated_tokens"]:
            metric["mean_selected_" + key] = float(
                np.mean([r[name][key] for r in per_family.values()])
            )
    return metrics, per_family


def assess(data, blocks, rules):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from scripts.benchmark_qwen_calibration import losses

    rows = data["records"]
    groups = np.array([r["group"] for r in rows])
    y = np.array([r["target"] for r in rows])
    w = np.array([r["weight"] for r in rows])
    predictions = {name: np.full(len(rows), np.nan) for name in rules["recipes"]}
    folds = []
    with threadpool_limits(limits=1):
        for held in data["groups"]:
            train = np.flatnonzero(groups != held)
            test = np.flatnonzero(groups == held)
            models = {}
            trials_by_recipe = {}
            for name, names in rules["recipes"].items():
                trials = []
                for alpha in rules["alphas"]:
                    for gamma in rules["gammas"]:
                        inner = []
                        for validation in sorted(set(groups[train])):
                            fit = train[groups[train] != validation]
                            val = train[groups[train] == validation]
                            p, _ = fit_predict(blocks, names, y, w, fit, val, alpha, gamma)
                            inner.append(
                                dict(
                                    held_out_family=validation,
                                    training_families=sorted(set(groups[fit])),
                                    log_loss=losses(y[val], p, w[val])["log_loss"],
                                )
                            )
                        trials.append(
                            dict(
                                alpha=alpha,
                                gamma=gamma,
                                mean_inner_log_loss=float(np.mean([r["log_loss"] for r in inner])),
                                inner=inner,
                            )
                        )
                selected = min(
                    trials, key=lambda t: (t["mean_inner_log_loss"], -t["alpha"], t["gamma"])
                )
                p, model = fit_predict(
                    blocks, names, y, w, train, test, selected["alpha"], selected["gamma"]
                )
                predictions[name][test] = p
                models[name] = model
                trials_by_recipe[name] = trials
            folds.append(
                dict(
                    assessment_family=held,
                    training_families=sorted(set(groups[train])),
                    models=models,
                    trials=trials_by_recipe,
                )
            )
    metrics, per_family = evaluate(data, predictions)
    primary = rules["primary"]
    success = (
        all(
            metrics[primary][key] < metrics[base][key]
            for key in ["brier", "log_loss"]
            for base in ["semantic_runner", "runner_only"]
        )
        and metrics[primary]["mean_selected_binary_quality"]
        > metrics["always_direct"]["mean_selected_binary_quality"]
    )
    return dict(
        protocol=rules["protocol"],
        scope=rules["scope"],
        metrics=metrics,
        per_family=per_family,
        folds=folds,
        predictions={k: v.tolist() for k, v in predictions.items()},
        exploratory_screen_passed=success,
        independent_confirmation_required=True,
        source_weights_frozen=True,
        new_decoder_calls=0,
        task_families=len(data["groups"]),
    )


def verify(directory, root=ROOT):
    import numpy as np

    from scripts.assess_followup_calibration import prepare
    from scripts.verify_qwen_development import archived_sources, close, digest, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Kernel study changed")
    data = read(directory / "data.json")
    rules = read(directory / "protocol.json")
    require(
        data == prepare(root) and rules == protocol(root), "Kernel study input or scope changed"
    )
    blocks = {k: np.array(v) for k, v in read(directory / "features.json").items()}
    vectors = read(root / "artifacts/followup_calibration_v1/embeddings.json")
    actual = extract(data, vectors, root)
    require(
        all(np.allclose(actual[k], v, atol=1e-7) for k, v in blocks.items()),
        "Frozen hidden representations differ",
    )
    require(
        close(assess(data, blocks, rules), read(directory / "assessment.json")),
        "Nested kernel assessment differs",
    )
    return dict(
        task_families=9,
        nested_family_selection_replayed=True,
        independent_confirmation_required=True,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    from scripts.assess_followup_calibration import prepare
    from scripts.assess_followup_calibration import verify as verify_parent
    from scripts.qwen_transfer import write_once
    from scripts.verify_qwen_development import read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/followup_kernel_heads_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve completed studies; choose a new directory")
    parent = ROOT / "artifacts/followup_calibration_v1"
    verify_parent(parent)
    data = prepare()
    rules = protocol()
    args.output.mkdir(parents=True)
    write_once(args.output / "protocol.json", rules)
    blocks = extract(data, read(parent / "embeddings.json"))
    assessment = assess(data, blocks, rules)
    for name, value in [
        ("data.json", data),
        ("features.json", {k: v.tolist() for k, v in blocks.items()}),
        ("assessment.json", assessment),
    ]:
        write_once(args.output / name, value)
    paths = [Path(__file__), ROOT / "scripts/assess_followup_calibration.py"]
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    write_once(
        args.output / "manifest.json",
        dict(
            source_sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            },
            files={
                str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in args.output.rglob("*")
                if p.is_file()
            },
        ),
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in assessment.items()
                if k not in ["folds", "predictions", "per_family"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
