#!/usr/bin/env python3
"""Bounded, post-hoc target-trained GNN comparison on nine development families.

Freeze the protocol with --prepare before running any fit with --run. No LLM
calls, embedding downloads, reserved tasks, report edits, or historical relabeling.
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


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def protocol():
    return dict(
        protocol="target-trained-task-conditioned-gnn-development-v1",
        scope="POST-HOC nine-family development after frozen transfer heads failed. "
        "Architecture and training choices fixed before these fits, with no outcome-based "
        "sweep, seed selection, or new independent test claim. This is a small adaptation "
        "inspired by prior work, not a reproduction of FLORA, GLOW, or G-Designer.",
        references={
            "FLORA": "https://arxiv.org/html/2503.11301v1",
            "GLOW": "https://arxiv.org/html/2512.15751v2",
            "G-Designer": "https://arxiv.org/html/2410.11782v1",
        },
        primary="gat_rank",
        seeds=[7, 21, 42],
        model=dict(embedding_dim=1024, hidden_dim=16, layers=3, dropout=0.1),
        training=dict(epochs=120, learning_rate=0.003, weight_decay=0.01),
        recipes={
            "gat_bce": dict(family="gat", use_edges=True, ranking_weight=0.0),
            "gat_rank": dict(family="gat", use_edges=True, ranking_weight=0.5),
            "no_edge_rank": dict(family="gat", use_edges=False, ranking_weight=0.5),
            "pooled_rank": dict(family="pooled", use_edges=False, ranking_weight=0.5),
        },
        initialization="Fresh random target model for each seed/fold; no frozen source encoder. "
        "Semantic vectors stay frozen. Same seed gives identical GAT/no-edge initialization.",
        normalization="Training rows only. Repeat weights split one unique input vote. "
        "Node scaling gives each graph total weight equal to its trial weight.",
        inputs="Full cached public task/node vectors, declared final-node mask, node turn/prompt "
        "size scalars and ten public runner summaries. Every recipe gets identical summaries, "
        "including topology summaries. No outputs, usage, outcomes or provenance as features.",
        loss="Weighted binary cross-entropy plus fixed weight times family-macro pairwise "
        "softplus(worse_logit-better_logit). Repeats collapse by weighted mean per input. "
        "Use binary success targets only; no partial-score supervision. Tied pairs omitted.",
        selection="Leave one whole family out, including every design/repeat. Fixed final epoch; "
        "no outer-label model selection, validation stopping or best seed. Average all three "
        "seed probabilities; also report every seed separately.",
        search="Reuse direct-first measured-pool policy at 1/5/9/13 planned agent turns. "
        "Enumerate random alternative orders exactly. Counterfactual costs, not realized savings.",
        gate="Primary ensemble must exceed direct top-one quality, and five-turn search must "
        "beat exact random success. Separately require Brier/log loss below training prevalence "
        "and both matched no-edge/pooled controls before claiming a graph-predictor benefit.",
        independent_confirmation_required=True,
        maximum_fits=108,
        new_provider_calls=0,
    )


def prepare(directory, root=ROOT):
    from scripts.assess_followup_calibration import prepare as prepare_data
    from scripts.assess_followup_calibration import verify as verify_parent
    from scripts.verify_qwen_development import digest, read

    if directory.exists():
        raise ValueError("Preserve existing studies; choose a new output")
    parent = root / "artifacts/followup_calibration_v1"
    verify_parent(parent, root)
    data = prepare_data(root)
    vectors = read(parent / "embeddings.json")
    texts = {r["graph"]["metadata"]["task"] for r in data["records"]}
    texts |= {n["content"] for r in data["records"] for n in r["graph"]["nodes"]}
    public_vectors = {text: vectors[text] for text in sorted(texts)}
    paths = [
        Path(__file__),
        root / "src/topoflow/predictor/task_conditioned.py",
        root / "scripts/benchmark_followup_search.py",
        root / "scripts/assess_followup_kernels.py",
    ]
    directory.mkdir(parents=True)
    write(directory / "protocol.json", protocol())
    write(directory / "data.json", data)
    write(directory / "embeddings.json", public_vectors)
    with zipfile.ZipFile(directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(root)))
    write(
        directory / "prepared.json",
        dict(
            files={
                name: digest(directory / name)
                for name in ["protocol.json", "data.json", "embeddings.json", "executed_source.zip"]
            },
            source_sha256={str(p.relative_to(root)): digest(p) for p in paths},
            parent_manifest_sha256=digest(parent / "manifest.json"),
        ),
    )
    return dict(prepared=True, families=len(data["groups"]), maximum_fits=108, new_provider_calls=0)


def load_inputs(directory, root=ROOT, require_current_source=False):
    from scripts.assess_followup_calibration import prepare as prepare_data
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.predictor.task_conditioned import target_data

    frozen = read(directory / "prepared.json")
    archived_sources(directory, frozen)
    for name, sha in frozen["files"].items():
        require(digest(directory / name) == sha, "Frozen target-training input changed")
    require(
        digest(root / "artifacts/followup_calibration_v1/manifest.json")
        == frozen["parent_manifest_sha256"],
        "Parent assessment changed",
    )
    if require_current_source:
        for name, sha in frozen["source_sha256"].items():
            require(digest(root / name) == sha, "Do not resume training after changing its source")
    data, rules, vectors = (
        read(directory / name) for name in ["data.json", "protocol.json", "embeddings.json"]
    )
    require(data == prepare_data(root), "Target measurements changed")
    features = [target_data(_dict_to_graph(r["graph"]), vectors) for r in data["records"]]
    return data, rules, features


def evaluate_predictions(data, predictions):
    from scripts.assess_followup_kernels import evaluate

    return evaluate(data, predictions)


def summarize(directory, data, rules, features, root=ROOT):
    import numpy as np
    import torch
    from torch_geometric.data import Batch

    from scripts.benchmark_followup_search import benchmark, csv_data
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.predictor.task_conditioned import TaskConditionedPredictor

    records = data["records"]
    predictions = {}
    folds = []
    for recipe, specification in rules["recipes"].items():
        per_seed = []
        config = {**rules["model"], **{k: specification[k] for k in ["family", "use_edges"]}}
        for seed in rules["seeds"]:
            p = np.full(len(records), np.nan)
            for fold, group in enumerate(data["groups"]):
                train = [i for i, r in enumerate(records) if r["group"] != group]
                test = [i for i, r in enumerate(records) if r["group"] == group]
                path = directory / "checkpoints" / f"{recipe}_s{seed}_f{fold}.pt"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                require(
                    saved["config"] == config
                    and saved["training_rows"] == train
                    and saved["assessment_rows"] == test
                    and saved["protocol_sha256"] == digest(directory / "protocol.json")
                    and saved["data_sha256"] == digest(directory / "data.json"),
                    "Target checkpoint input binding differs",
                )
                model = TaskConditionedPredictor(**config).eval()
                model.load_state_dict(saved["state_dict"])
                with torch.no_grad():
                    p[test] = (
                        model(Batch.from_data_list([features[i] for i in test])).sigmoid().numpy()
                    )
                folds.append(
                    dict(
                        recipe=recipe,
                        seed=seed,
                        assessment_family=group,
                        training_families=sorted({records[i]["group"] for i in train}),
                        training_rows=train,
                        assessment_rows=test,
                        checkpoint=str(path.relative_to(directory)),
                        checkpoint_sha256=digest(path),
                        history=saved["history"],
                        parameters=sum(v.numel() for v in model.parameters()),
                    )
                )
            predictions[f"{recipe}_seed{seed}"] = p
            per_seed.append(p)
        predictions[recipe] = np.mean(per_seed, axis=0)
    parent = read(root / "artifacts/followup_calibration_v1/assessment.json")
    for name in [
        "training_prevalence",
        "smoothed_workflow_prior",
        "runner_only",
        "gat_runner",
        "frozen_task_gat",
    ]:
        predictions[f"previous_{name}"] = np.array(parent["probabilities"][name])
    metrics, families = evaluate_predictions(data, predictions)
    search, evidence = benchmark(
        root, extra_predictions={name: predictions[name] for name in rules["recipes"]}
    )
    primary = rules["primary"]
    row = next(
        r
        for r in search["policy_summary.csv"]
        if r["policy"] == primary and r["budget_agent_turns"] == 5
    )
    random = next(
        r
        for r in search["policy_summary.csv"]
        if r["policy"] == "uniform_random_alternatives" and r["budget_agent_turns"] == 5
    )
    selection_passed = (
        metrics[primary]["mean_selected_binary_quality"]
        > metrics["always_direct"]["mean_selected_binary_quality"]
        and row["mean_success"] > random["mean_success"] + 1e-9
    )
    probability_passed = all(
        metrics[primary][key] < metrics[base][key]
        for key in ["brier", "log_loss"]
        for base in ["previous_training_prevalence", "no_edge_rank", "pooled_rank"]
    )
    assessment = dict(
        scope=rules["scope"],
        metrics=metrics,
        per_family=families,
        folds=folds,
        predictions={k: v.tolist() for k, v in predictions.items()},
        selection_screen_passed=bool(selection_passed),
        graph_probability_screen_passed=bool(probability_passed),
        overall_screen_passed=bool(selection_passed and probability_passed),
        task_families=len(data["groups"]),
        unique_inputs=36,
        trials=len(records),
        independent_confirmation_required=True,
        new_provider_calls=0,
    )
    outputs = {name: csv_data(rows) for name, rows in search.items()}
    output_rows = [dict(recipe=name, **values) for name, values in metrics.items()]
    keys = sorted(set().union(*(r.keys() for r in output_rows)))
    outputs["predictor_comparison.csv"] = csv_data(
        [{key: row.get(key, "") for key in keys} for row in output_rows]
    )
    return assessment, outputs, evidence


def run(directory, root=ROOT):
    import torch

    from scripts.verify_qwen_development import digest
    from topoflow.predictor.task_conditioned import fit_target

    if (directory / "manifest.json").exists():
        raise ValueError("Study complete; preserve results")
    torch.set_num_threads(1)
    data, rules, features = load_inputs(directory, root, require_current_source=True)
    records = data["records"]
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    started = time.monotonic()
    completed = 0
    for recipe, specification in rules["recipes"].items():
        config = {**rules["model"], **{k: specification[k] for k in ["family", "use_edges"]}}
        training = {**rules["training"], "ranking_weight": specification["ranking_weight"]}
        for seed in rules["seeds"]:
            for fold, group in enumerate(data["groups"]):
                path = checkpoints / f"{recipe}_s{seed}_f{fold}.pt"
                if path.exists():
                    continue
                train = [i for i, r in enumerate(records) if r["group"] != group]
                test = [i for i, r in enumerate(records) if r["group"] == group]
                model, history = fit_target(
                    [features[i] for i in train],
                    [records[i]["target"] for i in train],
                    [records[i]["weight"] for i in train],
                    [records[i]["group"] for i in train],
                    [records[i]["input_sha256"] for i in train],
                    config,
                    training,
                    seed,
                )
                temporary = path.with_suffix(".tmp")
                torch.save(
                    dict(
                        config=config,
                        state_dict=model.state_dict(),
                        history=history,
                        training_rows=train,
                        assessment_rows=test,
                        protocol_sha256=digest(directory / "protocol.json"),
                        data_sha256=digest(directory / "data.json"),
                    ),
                    temporary,
                )
                temporary.replace(path)
                completed += 1
                print(
                    json.dumps(
                        dict(
                            recipe=recipe,
                            seed=seed,
                            excluded_family=group,
                            completed_new_fits=completed,
                            elapsed_seconds=round(time.monotonic() - started, 1),
                        )
                    ),
                    flush=True,
                )
    assessment, outputs, evidence = summarize(directory, data, rules, features, root)
    write(directory / "assessment.json", assessment)
    for name, content in outputs.items():
        (directory / name).write_bytes(content)
    write(
        directory / "manifest.json",
        dict(
            files={
                str(p.relative_to(directory)): digest(p)
                for p in sorted(directory.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
            evidence_sha256=evidence,
        ),
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in assessment.items()
                if k not in {"per_family", "folds", "predictions"}
            },
            indent=2,
        )
    )


def verify(directory, root=ROOT):
    import torch

    from scripts.verify_qwen_development import close, digest, read, require

    torch.set_num_threads(1)
    manifest = read(directory / "manifest.json")
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Target-trained study changed")
    data, rules, features = load_inputs(directory, root)
    assessment, outputs, evidence = summarize(directory, data, rules, features, root)
    require(close(assessment, read(directory / "assessment.json")), "Checkpoint predictions differ")
    require(evidence == manifest["evidence_sha256"], "Search evidence changed")
    for name, content in outputs.items():
        require((directory / name).read_bytes() == content, "Target-trained analysis differs")
    return dict(
        families=9,
        checkpoints=len(assessment["folds"]),
        overall_screen_passed=assessment["overall_screen_passed"],
        new_provider_calls=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/target_trained_gnn_v1")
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
