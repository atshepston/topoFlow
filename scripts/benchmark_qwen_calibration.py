#!/usr/bin/env python3
"""Nested task-grouped DEVELOPMENT calibration on the inspected Qwen cohort."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def recipes(include_budget=False):
    result = {
        name: {"kind": name, "family": "gnn", "parameters": [1.0]}
        for name in ["target_prevalence", "size_prior", "topology_prior"]
    }
    result["runner_only"] = {
        "kind": "runner",
        "family": "gnn",
        "parameters": [0.01, 0.1, 1.0, 10.0],
    }
    for family in ["gnn", "no_edge_gnn", "pooled"]:
        result[f"{family}_offset"] = {
            "kind": "offset",
            "family": family,
            "parameters": [0.001, 0.01, 0.1],
        }
        result[f"{family}_runner"] = {
            "kind": "source_runner",
            "family": family,
            "parameters": [0.01, 0.1, 1.0, 10.0],
        }
    if include_budget:
        for name in ["size_budget_prior", "topology_budget_prior"]:
            result[name] = {"kind": name, "family": "gnn", "parameters": [1.0]}
    return result


def fit_recipe(recipe, parameter, ids, data):
    import numpy as np

    from topoflow.predictor.target_calibration import fit_calibrator

    y, weights = data["y"][ids], data["weights"][ids]
    kind = recipe["kind"]
    prior_keys = {
        "size_prior": "size",
        "topology_prior": "topology",
        "size_budget_prior": "budget_size",
        "topology_budget_prior": "budget_topology",
    }
    if kind == "target_prevalence" or kind in prior_keys:
        prior = float((np.dot(y, weights) + 1) / (weights.sum() + 2))
        keys = [data[prior_keys.get(kind, "topology")][i] for i in ids]
        values = {}
        if kind != "target_prevalence":
            for key in set(keys):
                mask = np.array([k == key for k in keys])
                values[key] = float(
                    (np.dot(y[mask], weights[mask]) + 1) / (weights[mask].sum() + 2)
                )
        return {"kind": kind, "fallback": prior, "values": values}
    return fit_calibrator(
        kind, data["p"][recipe["family"]][ids], data["features"][ids], y, weights, parameter
    )


def predict_recipe(recipe, model, ids, data):
    import numpy as np

    from topoflow.predictor.target_calibration import predict_calibrator

    kind = recipe["kind"]
    if kind == "target_prevalence":
        return np.full(len(ids), model["fallback"])
    prior_keys = {
        "size_prior": "size",
        "topology_prior": "topology",
        "size_budget_prior": "budget_size",
        "topology_budget_prior": "budget_topology",
    }
    if kind in prior_keys:
        key = prior_keys[kind]
        return np.array([model["values"].get(data[key][i], model["fallback"]) for i in ids])
    return predict_calibrator(model, data["p"][recipe["family"]][ids], data["features"][ids])


def losses(y, p, weights):
    import numpy as np

    p = np.asarray(p)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid target probability")
    clip = p.clip(1e-7, 1 - 1e-7)
    return {
        "brier": float(np.average((y - p) ** 2, weights=weights)),
        "log_loss": float(
            np.average(-(y * np.log(clip) + (1 - y) * np.log1p(-clip)), weights=weights)
        ),
    }


def assess(predictions, data, plan):
    import numpy as np

    from topoflow.experiments.transfer import ranked_ids

    result = losses(data["y"], predictions, data["weights"])
    per_task = {}
    correct, pairs = 0.0, 0
    for task in plan["partitions"]["test"]:
        group = f"mbpp_aflow:{task['task_id']}"
        ids = [i for i, g in enumerate(data["groups"]) if g == group]
        caps = sorted({data["caps"][i] for i in ids}) if "caps" in data else [None]
        rankings, qualities_by_cap = {}, {}
        for cap in caps:
            subset = [i for i in ids if cap is None or data["caps"][i] == cap]
            values = {data["topology"][i]: float(predictions[i]) for i in subset}
            ranked = ranked_ids(task, values, plan["seed"])
            qualities = {data["topology"][i]: float(data["y"][i]) for i in subset}
            rankings[str(cap)] = ranked
            qualities_by_cap[str(cap)] = qualities[ranked[0]]
        per_task[group] = {
            **losses(data["y"][ids], predictions[ids], data["weights"][ids]),
            "top1": float(np.mean(list(qualities_by_cap.values()))),
            "ranking": rankings[str(caps[0])] if len(caps) == 1 else rankings,
        }
        for index, i in enumerate(ids):
            for j in ids[:index]:
                if "caps" in data and data["caps"][i] != data["caps"][j]:
                    continue
                if data["y"][i] == data["y"][j]:
                    continue
                pairs += 1
                delta = predictions[i] - predictions[j]
                correct += (
                    0.5 if abs(delta) <= 1e-6 else float(delta * (data["y"][i] - data["y"][j]) > 0)
                )
    result["per_task"] = per_task
    result["mean_top1"] = float(np.mean([v["top1"] for v in per_task.values()]))
    result["within_task_concordance"] = correct / pairs if pairs else None
    if "caps" in data:
        result["by_final_cap"] = {
            str(cap): losses(
                data["y"][np.array(data["caps"]) == cap],
                predictions[np.array(data["caps"]) == cap],
                data["weights"][np.array(data["caps"]) == cap],
            )
            for cap in sorted(set(data["caps"]))
        }
    return result


def select(recipe, training_groups, data):
    import numpy as np

    trials = []
    for parameter in recipe["parameters"]:
        validations = []
        for validation_group in sorted(training_groups):
            training = [
                i
                for i, g in enumerate(data["groups"])
                if g in training_groups and g != validation_group
            ]
            validation = [i for i, g in enumerate(data["groups"]) if g == validation_group]
            model = fit_recipe(recipe, parameter, training, data)
            p = predict_recipe(recipe, model, validation, data)
            validations.append(
                {
                    "validation_group": validation_group,
                    "training_groups": sorted(training_groups - {validation_group}),
                    "log_loss": losses(data["y"][validation], p, data["weights"][validation])[
                        "log_loss"
                    ],
                }
            )
        trials.append(
            {
                "parameter": parameter,
                "inner_task_macro_log_loss": float(np.mean([v["log_loss"] for v in validations])),
                "folds": validations,
            }
        )
    chosen = min(trials, key=lambda r: (r["inner_task_macro_log_loss"], r["parameter"]))
    return chosen["parameter"], trials


def load_inputs(root=ROOT, paired_budget=False):
    import numpy as np

    from scripts.prepare_qwen_development import prepare
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.target_calibration import runner_features

    directory = root / "results/qwen_probability_transfer_v1"
    prepared = json.loads((root / "artifacts/qwen_transfer_development_v1.json").read_text())
    if prepare(directory) != prepared:
        raise ValueError("Prepared target data differs from the frozen evaluation")
    plan = json.loads((directory / "cohort_plan.json").read_text())
    frozen = json.loads((directory / "predictions_before_validation.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    graphs = [_dict_to_graph(g) for g in prepared["empirical_mean_graphs"]]
    y = np.array([g.performance for g in graphs])
    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            "This fixed protocol expects repeat agreement; extend it explicitly otherwise"
        )
    features = np.stack(
        [
            runner_features(
                g, 99, plan["completion_cap_per_agent"], plan["completion_cap_per_agent"]
            )
            for g in graphs
        ]
    )
    groups = [f"{g.metadata['source']}:{g.metadata['task_id']}" for g in graphs]
    topology = [topology_key(g) for g in graphs]
    probabilities = {
        policy["family"]: np.array(
            [
                policy["predictions"][str(g.metadata["task_id"])][key]
                for g, key in zip(graphs, topology, strict=True)
            ]
        )
        for policy in frozen["predictors"]
    }
    data = {
        "groups": groups,
        "topology": topology,
        "size": [str(g.num_nodes) for g in graphs],
        "features": features,
        "y": y,
        "weights": np.array([g.metadata["trials"] for g in graphs]),
        "p": probabilities,
        "input_sha256": [g.metadata["input_sha256"] for g in graphs],
    }
    support = {
        "model": manifest["llm"]["model"],
        "intermediate_cap": plan["completion_cap_per_agent"],
        "final_cap": plan["completion_cap_per_agent"],
        "reasoning_effort": plan["reasoning_effort"],
        "runner_sha256": manifest["source_sha256"]["src/topoflow/search/runner.py"],
        "temperature": plan["temperature"],
    }
    if paired_budget:
        pairs = root / "results/qwen_final_budget_development_v1"
        paired_plan = json.loads((pairs / "plan.json").read_text())
        evaluation = json.loads((pairs / "evaluation.json").read_text())
        alternative = {}
        for case in paired_plan["cases"]:
            name = f"{case['task_id']}_{case['workflow']}_r0_final2048.json"
            path = pairs / "attempts" / name
            if evaluation["attempt_sha256"][name] != digest(path):
                raise ValueError("Paired budget evidence changed")
            record = json.loads(path.read_text())
            if record["status"] != "ok":
                raise ValueError("Paired budget study is incomplete")
            alternative[case["task_id"], case["topology_id"]] = record
        if len(alternative) != len(graphs):
            raise ValueError("Paired budget coverage differs")
        extra_y = []
        for graph, key, target in zip(graphs, topology, y, strict=True):
            record = alternative[graph.metadata["task_id"], key]
            if record["baseline_binary_success"] != target:
                raise ValueError("Uniform repeat-zero baseline differs from agreed-repeat target")
            extra_y.append(record["binary_success"])
        data["features"] = np.concatenate(
            [features, np.stack([runner_features(g, 99, 1024, 2048) for g in graphs])]
        )
        data["y"] = np.concatenate([y, np.array(extra_y, dtype=float)])
        data["weights"] = np.ones(2 * len(graphs))
        data["groups"] = groups * 2
        data["topology"] = topology * 2
        data["size"] *= 2
        data["p"] = {family: np.tile(p, 2) for family, p in probabilities.items()}
        base_keys = data["input_sha256"]
        data["caps"] = [1024] * len(graphs) + [2048] * len(graphs)
        data["input_sha256"] = [
            hashlib.sha256(f"{key}:final_cap={cap}".encode()).hexdigest()
            for cap in [1024, 2048]
            for key in base_keys
        ]
        data["budget_topology"] = [
            f"{key}:cap={cap}" for key, cap in zip(data["topology"], data["caps"], strict=True)
        ]
        data["budget_size"] = [
            f"{key}:cap={cap}" for key, cap in zip(data["size"], data["caps"], strict=True)
        ]
        support.pop("final_cap")
        support["final_caps"] = [1024, 2048]
    return data, plan, support


def main():
    import numpy as np
    from threadpoolctl import threadpool_limits

    from topoflow.predictor.target_calibration import FEATURE_NAMES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/qwen_calibration_development_v1"
    )
    parser.add_argument(
        "--paired-budget",
        action="store_true",
        help="Use repeat-zero paired 1024/2048 final caps; choose a new output",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous studies; choose a new output directory")
    data, plan, support = load_inputs(paired_budget=args.paired_budget)
    groups = sorted(set(data["groups"]))
    source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        ROOT / "scripts/prepare_qwen_development.py",
    ]
    protocol = {
        "protocol": "qwen-budget-calibration-development-v2"
        if args.paired_budget
        else "qwen-target-calibration-development-v1",
        "recipes": recipes(args.paired_budget),
        "feature_names": FEATURE_NAMES,
        "supported_configuration": support,
        "outer_folds": [
            {"assessment_group": g, "training_groups": sorted(set(groups) - {g})} for g in groups
        ],
        "selection": "Inner leave-one-task-out task-macro log loss; smallest parameter on ties",
        "scope": "DEVELOPMENT ONLY on six already inspected tasks. Feature hypotheses follow "
        "known failure traces. Nested task exclusion prevents fit/selection leakage, "
        "not historical researcher exposure. Repeats are weighted trials, not tasks. "
        "Only one completion cap/model/runner is observed; cap/model effects cannot "
        "be identified. No new generation or fresh generalization claim.",
        "input_sha256": {
            name: digest(ROOT / name)
            for name in [
                "artifacts/qwen_transfer_development_v1.json",
                "results/qwen_probability_transfer_v1/evaluation.json",
                "results/qwen_probability_transfer_v1/predictions_before_validation.json",
            ]
        },
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        "versions": {p: importlib.metadata.version(p) for p in ["numpy", "scipy", "scikit-learn"]},
    }
    if args.paired_budget:
        protocol["scope"] = (
            "DEVELOPMENT ONLY on six already inspected tasks and cached prefixes. "
            "Nested task exclusion; both caps for an assessment task are excluded from fitting "
            "and inner selection. Uses one matched repeat-zero baseline and one 2048-cap final "
            "per input, weighted equally; original second repeats are excluded. Paired inputs "
            "share upstream responses and are not independent full executions. Model, runner, "
            "and intermediate cap are fixed; only two final caps observed. No fresh-task claim."
        )
        for name in ["plan.json", "evaluation.json"]:
            relative = "results/qwen_final_budget_development_v1/" + name
            protocol["input_sha256"][relative] = digest(ROOT / relative)
        protocol["assessment_weighting"] = (
            "Equal paired input/cap conditions; selection within each cap"
        )
    write(args.output / "protocol.json", protocol)
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source_paths:
            archive.write(path, str(path.relative_to(ROOT)))
    predictions = {name: np.full(len(data["y"]), np.nan) for name in protocol["recipes"]}
    with threadpool_limits(limits=1):
        for outer, assessment_group in enumerate(groups):
            training_groups = set(groups) - {assessment_group}
            train = [i for i, g in enumerate(data["groups"]) if g in training_groups]
            test = [i for i, g in enumerate(data["groups"]) if g == assessment_group]
            for name, recipe in protocol["recipes"].items():
                parameter, trials = select(recipe, training_groups, data)
                model = fit_recipe(recipe, parameter, train, data)
                values = predict_recipe(recipe, model, test, data)
                predictions[name][test] = values
                write(
                    args.output / f"fold{outer}/{name}.json",
                    {
                        "assessment_group": assessment_group,
                        "training_groups": sorted(training_groups),
                        "selected_parameter": parameter,
                        "inner_trials": trials,
                        "model": model,
                        "predictions": [
                            {"input_sha256": data["input_sha256"][i], "probability": float(p)}
                            for i, p in zip(test, values, strict=True)
                        ],
                    },
                )
            print(f"Completed excluded-task fold {outer + 1}/{len(groups)}", flush=True)
        summary = {name: assess(p, data, plan) for name, p in predictions.items()}
        for family, p in data["p"].items():
            summary[f"frozen_{family}"] = assess(p, data, plan)
        comparisons = {}
        baselines = [
            "runner_only",
            "topology_prior",
            "size_prior",
            "target_prevalence",
            "no_edge_gnn_runner",
            "pooled_runner",
            "frozen_gnn",
        ]
        if args.paired_budget:
            baselines += ["size_budget_prior", "topology_budget_prior"]
        for baseline in baselines:
            delta = np.array(
                [
                    summary[baseline]["per_task"][g]["brier"]
                    - summary["gnn_runner"]["per_task"][g]["brier"]
                    for g in groups
                ]
            )
            rng = np.random.default_rng(20261206)
            comparisons[baseline] = {
                "brier_gain_for_gnn_runner": float(delta.mean()),
                "exploratory_task_bootstrap_interval": np.quantile(
                    rng.choice(delta, size=(2000, len(groups))).mean(1), [0.025, 0.975]
                ).tolist(),
            }
        for name, recipe in protocol["recipes"].items():
            parameter, trials = select(recipe, set(groups), data)
            model = fit_recipe(recipe, parameter, list(range(len(data["y"]))), data)
            write(
                args.output / f"full_development_fits/{name}.json",
                {
                    "model": model,
                    "supported_configuration": support,
                    "recipe": recipe,
                    "selected_parameter": parameter,
                    "selection_trials": trials,
                    "training_groups": groups,
                    "feature_names": FEATURE_NAMES,
                    "protocol_sha256": digest(args.output / "protocol.json"),
                    "scope": "Fitted on all development tasks; never use for excluded-task CV.",
                },
            )
    records = [
        {
            "input_sha256": key,
            "group": group,
            "target": float(y),
            "trials": int(w),
            "predictions": {name: float(values[i]) for name, values in predictions.items()},
        }
        for i, (key, group, y, w) in enumerate(
            zip(data["input_sha256"], data["groups"], data["y"], data["weights"], strict=True)
        )
    ]
    write(args.output / "assessment_predictions.json", records)
    write(
        args.output / "summary.json",
        {
            "scope": protocol["scope"],
            "models": summary,
            "paired_brier_comparisons": comparisons,
            "constant_runner_features": [
                FEATURE_NAMES[i]
                for i in range(len(FEATURE_NAMES))
                if np.ptp(data["features"][:, i]) < 1e-12
            ],
        },
    )
    print(
        json.dumps(
            {
                name: {k: value[k] for k in ["brier", "log_loss", "mean_top1"]}
                for name, value in summary.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
