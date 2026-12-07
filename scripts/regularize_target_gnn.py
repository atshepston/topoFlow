#!/usr/bin/env python3
"""Nested family validation for early stopping and prior shrinkage.

Post-hoc response to the preserved fixed-epoch target-training failure. No new
architecture choices, outer-label selection, inference or reserved-task exposure.
"""

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.train_target_gnn import write  # noqa: E402


def protocol(parent):
    return dict(
        protocol="nested-regularized-target-gnn-development-v1",
        scope="POST-HOC after the fixed-120-epoch target networks overfit these same nine "
        "development families. No independent test claim. Architecture, losses, optimizer "
        "and three seeds are inherited unchanged; only training duration and probability "
        "shrinkage are selected in inner training-family holdouts. Preserve both studies.",
        primary="nested_gat_rank",
        seeds=parent["seeds"],
        model=parent["model"],
        training=parent["training"],
        recipes=parent["recipes"],
        epoch_candidates=[5, 20, 60],
        neural_weights=[0.25, 0.5, 1.0],
        fallback="One candidate uses only Beta(1,1)-smoothed training prevalence, "
        "with zero neural weight and zero outer training epochs.",
        selection="Outer leave-one-family-out; inner leave-one-training-family-out. "
        "Choose duration/shrinkage by family-macro inner log loss of the three-seed ensemble. "
        "Ties prefer less neural weight then fewer epochs. All scaling fits inner training "
        "rows only. Refit selected duration on outer training families, average all seeds, "
        "and apply selected shrinkage using only outer training prevalence.",
        prediction="alpha * mean(seed_probabilities) + (1-alpha) * training_prevalence",
        gate="Primary must improve top-one over direct and five-turn search over exact random. "
        "Separately require Brier/log loss below prevalence and both matched neural controls.",
        independent_confirmation_required=True,
        maximum_inner_fits=864,
        maximum_outer_fits=108,
        new_provider_calls=0,
    )


def prevalence(records, ids):
    import numpy as np

    w = np.array([records[i]["weight"] for i in ids])
    y = np.array([records[i]["target"] for i in ids])
    return float((w @ y + 1) / (w.sum() + 2))


def training_arguments(records, features, ids):
    return (
        [features[i] for i in ids],
        [records[i]["target"] for i in ids],
        [records[i]["weight"] for i in ids],
        [records[i]["group"] for i in ids],
        [records[i]["input_sha256"] for i in ids],
    )


def fit_path(data, targets, weights, groups, keys, config, training, seed, assessment, epochs):
    """One training trajectory; record validation predictions at fixed durations."""
    import torch
    from torch.nn import functional as F
    from torch_geometric.data import Batch

    from topoflow.predictor.task_conditioned import (
        TaskConditionedPredictor,
        ranking_loss,
        ranking_pairs,
    )

    torch.manual_seed(seed)
    model = TaskConditionedPredictor(**config).fit_scaling(data, weights)
    batch = Batch.from_data_list(data)
    validation = Batch.from_data_list(assessment)
    y, w = torch.tensor(targets, dtype=torch.float32), torch.tensor(weights, dtype=torch.float32)
    pairs = ranking_pairs(groups, keys, targets, weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    predictions = {}
    for epoch in range(1, max(epochs) + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(batch)
        loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).sum() / w.sum()
        loss = loss + training["ranking_weight"] * ranking_loss(logits, pairs, w)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite nested-training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                predictions[str(epoch)] = model(validation).sigmoid().tolist()
    return predictions


def select_inner(records, inner, rules):
    import numpy as np

    from scripts.benchmark_qwen_calibration import losses
    from scripts.verify_qwen_development import require

    trials = []
    candidates = [(0, 0.0)] + [
        (e, a) for e in rules["epoch_candidates"] for a in rules["neural_weights"]
    ]
    for epoch, alpha in candidates:
        scores = []
        for fold in inner:
            train, test = fold["training_rows"], fold["validation_rows"]
            require(not set(train) & set(test), "Inner row overlap")
            prior = prevalence(records, train)
            p = np.full(len(test), prior)
            if alpha:
                neural = np.mean(
                    [fold["seed_predictions"][str(seed)][str(epoch)] for seed in rules["seeds"]],
                    axis=0,
                )
                p = alpha * neural + (1 - alpha) * prior
            scores.append(
                losses(
                    np.array([records[i]["target"] for i in test]),
                    p,
                    np.array([records[i]["weight"] for i in test]),
                )["log_loss"]
            )
        trials.append(
            dict(epochs=epoch, neural_weight=alpha, inner_log_loss=float(np.mean(scores)))
        )
    chosen = min(trials, key=lambda t: (t["inner_log_loss"], t["neural_weight"], t["epochs"]))
    return chosen, trials


def prepare(directory, root=ROOT):
    from scripts.train_target_gnn import verify as verify_parent
    from scripts.verify_qwen_development import digest, read

    if directory.exists():
        raise ValueError("Preserve prior studies; choose a new output")
    parent = root / "artifacts/target_trained_gnn_v1"
    verify_parent(parent, root)
    rules = protocol(read(parent / "protocol.json"))
    directory.mkdir(parents=True)
    write(directory / "protocol.json", rules)
    paths = [
        Path(__file__),
        root / "src/topoflow/predictor/task_conditioned.py",
        root / "scripts/train_target_gnn.py",
        root / "scripts/benchmark_followup_search.py",
    ]
    with zipfile.ZipFile(directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, str(path.relative_to(root)))
    write(
        directory / "prepared.json",
        dict(
            parent_manifest_sha256=digest(parent / "manifest.json"),
            files={
                name: digest(directory / name) for name in ["protocol.json", "executed_source.zip"]
            },
            source_sha256={str(p.relative_to(root)): digest(p) for p in paths},
        ),
    )
    return dict(prepared=True, maximum_inner_fits=864, maximum_outer_fits=108)


def load(directory, root=ROOT, current=False):
    from scripts.train_target_gnn import load_inputs
    from scripts.verify_qwen_development import archived_sources, digest, read, require

    frozen = read(directory / "prepared.json")
    archived_sources(directory, frozen)
    for name, sha in frozen["files"].items():
        require(digest(directory / name) == sha, "Nested protocol changed")
    require(
        digest(root / "artifacts/target_trained_gnn_v1/manifest.json")
        == frozen["parent_manifest_sha256"],
        "Parent target study changed",
    )
    if current:
        for name, sha in frozen["source_sha256"].items():
            require(digest(root / name) == sha, "Do not resume after source mutation")
    data, _, features = load_inputs(root / "artifacts/target_trained_gnn_v1", root)
    return data, read(directory / "protocol.json"), features


def configuration(rules, specification):
    config = {**rules["model"], **{k: specification[k] for k in ["family", "use_edges"]}}
    training = {**rules["training"], "ranking_weight": specification["ranking_weight"]}
    return config, training


def reconstruct(
    directory, data, rules, features, root=ROOT, *, previous_comparison=True, search_benchmark=None
):
    import numpy as np
    import torch
    from torch_geometric.data import Batch

    from scripts.assess_followup_kernels import evaluate
    from scripts.benchmark_followup_search import benchmark, csv_data
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.predictor.task_conditioned import TaskConditionedPredictor

    records = data["records"]
    predictions = {}
    folds = []
    for recipe, specification in rules["recipes"].items():
        policy = "nested_" + recipe
        p = np.full(len(records), np.nan)
        config, _ = configuration(rules, specification)
        for outer, group in enumerate(data["groups"]):
            train = [i for i, r in enumerate(records) if r["group"] != group]
            test = [i for i, r in enumerate(records) if r["group"] == group]
            inner = []
            for j, validation in enumerate(g for g in data["groups"] if g != group):
                saved = read(directory / "inner" / f"{recipe}_f{outer}_i{j}.json")
                expected_fit = [i for i in train if records[i]["group"] != validation]
                expected_val = [i for i in train if records[i]["group"] == validation]
                require(
                    saved["training_rows"] == expected_fit
                    and saved["validation_rows"] == expected_val,
                    "Inner family exclusion changed",
                )
                require(
                    saved["protocol_sha256"] == digest(directory / "protocol.json"),
                    "Inner cache protocol differs",
                )
                inner.append(saved)
            selected, trials = select_inner(records, inner, rules)
            prior = prevalence(records, train)
            p[test] = prior
            models = []
            if selected["neural_weight"]:
                per_seed = []
                for seed in rules["seeds"]:
                    path = directory / "checkpoints" / f"{recipe}_f{outer}_s{seed}.pt"
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    require(
                        saved["config"] == config
                        and saved["selected"] == selected
                        and saved["training_rows"] == train
                        and saved["protocol_sha256"] == digest(directory / "protocol.json"),
                        "Outer selected checkpoint differs",
                    )
                    model = TaskConditionedPredictor(**config).eval()
                    model.load_state_dict(saved["state_dict"])
                    with torch.no_grad():
                        per_seed.append(
                            model(Batch.from_data_list([features[i] for i in test]))
                            .sigmoid()
                            .numpy()
                        )
                    models.append(
                        dict(
                            seed=seed,
                            checkpoint=str(path.relative_to(directory)),
                            sha256=digest(path),
                        )
                    )
                alpha = selected["neural_weight"]
                p[test] = alpha * np.mean(per_seed, axis=0) + (1 - alpha) * prior
            folds.append(
                dict(
                    recipe=policy,
                    assessment_family=group,
                    training_rows=train,
                    assessment_rows=test,
                    selected=selected,
                    trials=trials,
                    training_prevalence=prior,
                    checkpoints=models,
                )
            )
        predictions[policy] = p
    if previous_comparison:
        parent = read(root / "artifacts/target_trained_gnn_v1/assessment.json")
        for name in rules["recipes"]:
            predictions["fixed_epoch_" + name] = np.array(parent["predictions"][name])
        predictions["training_prevalence"] = np.array(
            parent["predictions"]["previous_training_prevalence"]
        )
    else:
        prior = np.full(len(records), np.nan)
        for group in data["groups"]:
            train = [i for i, r in enumerate(records) if r["group"] != group]
            test = [i for i, r in enumerate(records) if r["group"] == group]
            prior[test] = prevalence(records, train)
        predictions["training_prevalence"] = prior
    metrics, per_family = evaluate(data, predictions)
    search, evidence = (search_benchmark or benchmark)(
        root,
        extra_predictions={
            name: p for name, p in predictions.items() if name.startswith("nested_")
        },
    )
    primary = rules["primary"]
    quality = metrics[primary]["mean_selected_binary_quality"]
    direct = metrics["always_direct"]["mean_selected_binary_quality"]
    budget = {r["policy"]: r for r in search["policy_summary.csv"] if r["budget_agent_turns"] == 5}
    selection = (
        quality > direct
        and budget[primary]["mean_success"]
        > budget["uniform_random_alternatives"]["mean_success"] + 1e-9
    )
    probability = all(
        metrics[primary][k] < metrics[b][k]
        for k in ["brier", "log_loss"]
        for b in ["training_prevalence", "nested_no_edge_rank", "nested_pooled_rank"]
    )
    assessment = dict(
        scope=rules["scope"],
        metrics=metrics,
        per_family=per_family,
        folds=folds,
        predictions={k: v.tolist() for k, v in predictions.items()},
        selection_screen_passed=bool(selection),
        graph_probability_screen_passed=bool(probability),
        overall_screen_passed=bool(selection and probability),
        independent_confirmation_required=True,
        new_provider_calls=0,
    )
    outputs = {name: csv_data(rows) for name, rows in search.items()}
    keys = sorted(set().union(*(m.keys() for m in metrics.values())))
    outputs["predictor_comparison.csv"] = csv_data(
        [dict(recipe=name, **{k: m.get(k, "") for k in keys}) for name, m in metrics.items()]
    )
    return assessment, outputs, evidence


def run(
    directory, root=ROOT, *, input_loader=None, previous_comparison=True, search_benchmark=None
):
    import torch

    from scripts.verify_qwen_development import digest, read
    from topoflow.predictor.task_conditioned import fit_target

    if (directory / "manifest.json").exists():
        raise ValueError("Completed nested study must stay unchanged")
    torch.set_num_threads(1)
    data, rules, features = (input_loader or load)(directory, root, current=True)
    records = data["records"]
    for subdirectory in ["inner", "checkpoints"]:
        (directory / subdirectory).mkdir(exist_ok=True)
    started = time.monotonic()
    for recipe, specification in rules["recipes"].items():
        config, training = configuration(rules, specification)
        for outer, group in enumerate(data["groups"]):
            train = [i for i, r in enumerate(records) if r["group"] != group]
            inner = []
            for j, validation in enumerate(g for g in data["groups"] if g != group):
                path = directory / "inner" / f"{recipe}_f{outer}_i{j}.json"
                if not path.exists():
                    fit = [i for i in train if records[i]["group"] != validation]
                    val = [i for i in train if records[i]["group"] == validation]
                    seed_predictions = {
                        str(seed): fit_path(
                            *training_arguments(records, features, fit),
                            config,
                            training,
                            seed,
                            [features[i] for i in val],
                            rules["epoch_candidates"],
                        )
                        for seed in rules["seeds"]
                    }
                    write(
                        path,
                        dict(
                            training_rows=fit,
                            validation_rows=val,
                            protocol_sha256=digest(directory / "protocol.json"),
                            seed_predictions=seed_predictions,
                        ),
                    )
                inner.append(read(path))
            selected, _ = select_inner(records, inner, rules)
            if selected["neural_weight"]:
                selected_training = {**training, "epochs": selected["epochs"]}
                for seed in rules["seeds"]:
                    path = directory / "checkpoints" / f"{recipe}_f{outer}_s{seed}.pt"
                    if not path.exists():
                        model, _ = fit_target(
                            *training_arguments(records, features, train),
                            config,
                            selected_training,
                            seed,
                        )
                        temporary = path.with_suffix(".tmp")
                        torch.save(
                            dict(
                                config=config,
                                state_dict=model.state_dict(),
                                selected=selected,
                                training_rows=train,
                                protocol_sha256=digest(directory / "protocol.json"),
                            ),
                            temporary,
                        )
                        temporary.replace(path)
            print(
                json.dumps(
                    dict(
                        recipe=recipe,
                        excluded_family=group,
                        inner_selected=selected,
                        elapsed_seconds=round(time.monotonic() - started, 1),
                    )
                ),
                flush=True,
            )
    assessment, outputs, evidence = reconstruct(
        directory,
        data,
        rules,
        features,
        root,
        previous_comparison=previous_comparison,
        search_benchmark=search_benchmark,
    )
    write(directory / "assessment.json", assessment)
    for name, content in outputs.items():
        (directory / name).write_bytes(content)
    write(
        directory / "manifest.json",
        dict(
            evidence_sha256=evidence,
            files={
                str(p.relative_to(directory)): digest(p)
                for p in sorted(directory.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
        ),
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in assessment.items()
                if k not in {"folds", "per_family", "predictions"}
            },
            indent=2,
        )
    )


def verify(
    directory, root=ROOT, *, input_loader=None, previous_comparison=True, search_benchmark=None
):
    import torch

    from scripts.verify_qwen_development import close, digest, read, require

    torch.set_num_threads(1)
    manifest = read(directory / "manifest.json")
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Nested target study changed")
    data, rules, features = (input_loader or load)(directory, root)
    assessment, outputs, evidence = reconstruct(
        directory,
        data,
        rules,
        features,
        root,
        previous_comparison=previous_comparison,
        search_benchmark=search_benchmark,
    )
    require(close(assessment, read(directory / "assessment.json")), "Nested selection differs")
    require(manifest["evidence_sha256"] == evidence, "Nested search evidence differs")
    for name, content in outputs.items():
        require((directory / name).read_bytes() == content, "Nested target analysis differs")
    return dict(
        families=len(data["groups"]),
        outer_assessments=len(assessment["folds"]),
        overall_screen_passed=assessment["overall_screen_passed"],
        new_provider_calls=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/target_regularized_gnn_v1")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.output), indent=2))
    elif args.run:
        run(args.output)
    else:
        print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
