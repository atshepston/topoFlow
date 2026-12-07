#!/usr/bin/env python3
"""Conditional task-family-held-out calibration of frozen source predictors."""

import argparse
import copy
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def prepare(root=ROOT, require_signal=True):
    from scripts.collect_expanded_pilot import verify as verify_expanded
    from scripts.replicate_fixed_cap import verify as verify_replication
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.collector import identity
    from topoflow.experiments.transfer import checksum

    rules = read(root / "artifacts/followup_calibration_protocol_v1.json")
    rep = root / "results/fixed_cap_qwen4b_replication_v1"
    expanded = root / "results/expanded_fixed_cap_4b_v1"
    require(
        verify_replication(rep, root)["stability_gate_passed"],
        "Replication stability screen failed",
    )
    checked = verify_expanded(expanded, root)
    if require_signal:
        require(
            checked["continuation_gate_passed"],
            "Follow-up lacks the predeclared selection signal; do not fit calibrators",
        )
    require(
        digest(expanded / "cohort_plan.json") == rules["collection_plan_sha256"],
        "Follow-up calibration plan binding differs",
    )
    records = []
    bindings = {}
    for directory in [root / "results/fixed_cap_qwen4b_pilot_v1", rep, expanded]:
        plan = read(directory / "cohort_plan.json")
        tasks = {t["task_id"]: t for t in plan["partitions"]["train"]}
        for item in plan["schedule"]:
            path = directory / "attempts" / f"{identity(item)}.json"
            row = read(path)
            candidate = next(
                c
                for c in tasks[item["task_id"]]["candidates"]
                if c["topology_id"] == item["topology_id"]
            )
            graph = copy.deepcopy(candidate["graph"])
            graph.update(performance=0.0, label=0)
            records.append(
                dict(
                    group=f"project_authored_algorithm:{item['task_id']}",
                    task_id=item["task_id"],
                    design=item["topology"],
                    input_sha256=checksum(candidate["graph"]),
                    graph=graph,
                    target=int(row["score"] == 1),
                    partial_score=row["score"],
                    measured_tokens=row["execution"]["total_tokens"],
                    measurement_sha256=digest(path),
                )
            )
            bindings[str(path.relative_to(root))] = digest(path)
    groups = sorted({r["group"] for r in records})
    require(
        len(groups) >= rules["minimum_task_families"] and len(groups) == 9,
        "Unexpected family coverage",
    )
    counts = {
        key: sum(r["input_sha256"] == key for r in records)
        for key in {r["input_sha256"] for r in records}
    }
    for r in records:
        r["weight"] = 1 / counts[r["input_sha256"]]
    return dict(
        records=records,
        groups=groups,
        evidence_sha256=bindings,
        protocol_sha256=digest(root / "artifacts/followup_calibration_protocol_v1.json"),
    )


def held_out_ids(groups, held_out):
    import numpy as np

    values = np.asarray(groups)
    return np.flatnonzero(values != held_out), np.flatnonzero(values == held_out)


def scores(y, p, weights):
    from scripts.benchmark_qwen_calibration import losses

    return losses(y, p, weights)


def assess(data, features, probabilities, rules):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from topoflow.predictor.target_calibration import fit_calibrator, predict_calibrator

    rows = data["records"]
    groups = [r["group"] for r in rows]
    y = np.array([r["target"] for r in rows])
    w = np.array([r["weight"] for r in rows])
    families = {
        "task_only_runner": "task_only",
        "gat_runner": "gat",
        "no_edge_runner": "no_edge",
        "pooled_runner": "pooled",
        "selected_gat_runner": "original_selection",
    }
    p = {name: np.full(len(rows), np.nan) for name in rules["recipes"]}
    folds = []
    with threadpool_limits(limits=1):
        for held_out in data["groups"]:
            train, test = held_out_ids(groups, held_out)
            fallback = float((np.dot(y[train], w[train]) + 1) / (w[train].sum() + 2))
            priors = {}
            for design in ["direct", "chain", "bypass", "fan_in"]:
                ids = [i for i in train if rows[i]["design"] == design]
                priors[design] = float((np.dot(y[ids], w[ids]) + 1) / (w[ids].sum() + 2))
            p["training_prevalence"][test] = fallback
            p["smoothed_workflow_prior"][test] = [priors[rows[i]["design"]] for i in test]
            p["frozen_task_gat"][test] = probabilities["gat"][test]
            fits = {}
            for recipe in ["runner_only", *families]:
                family = families.get(recipe, "gat")
                kind = "runner" if recipe == "runner_only" else "source_runner"
                model = fit_calibrator(
                    kind,
                    probabilities[family][train],
                    features[train],
                    y[train],
                    w[train],
                    rules["calibration_C"],
                )
                p[recipe][test] = predict_calibrator(
                    model, probabilities[family][test], features[test]
                )
                fits[recipe] = model
            folds.append(
                dict(
                    held_out_family=held_out,
                    training_families=sorted(set(groups[i] for i in train)),
                    training_rows=train.tolist(),
                    assessment_rows=test.tolist(),
                    models=fits,
                    prevalence=fallback,
                    workflow_priors=priors,
                )
            )
    metrics = {name: scores(y, value, w) for name, value in p.items()}
    per_family = {}
    selection = {name: [] for name in [*p, "always_direct"]}
    for group in data["groups"]:
        ids = [i for i, r in enumerate(rows) if r["group"] == group]
        designs = sorted({rows[i]["design"] for i in ids})
        info = {name: [i for i in ids if rows[i]["design"] == name] for name in designs}
        means = {name: float(y[these].mean()) for name, these in info.items()}
        partial = {
            name: float(np.mean([rows[i]["partial_score"] for i in these]))
            for name, these in info.items()
        }
        tokens = {
            name: float(np.mean([rows[i]["measured_tokens"] for i in these]))
            for name, these in info.items()
        }
        order = designs[:]
        random.Random(42 + rows[ids[0]]["task_id"]).shuffle(order)
        per_family[group] = {}
        for name, predicted in p.items():
            values = {d: float(np.mean(predicted[info[d]])) for d in designs}
            maximum = max(values.values())
            chosen = next(d for d in order if maximum - values[d] <= 1e-6)
            pairs = [
                (a, b)
                for i, a in enumerate(designs)
                for b in designs[i + 1 :]
                if means[a] != means[b]
            ]
            agreement = []
            for a, b in pairs:
                gap = values[a] - values[b]
                agreement.append(
                    0.5 if abs(gap) <= 1e-6 else float(gap * (means[a] - means[b]) > 0)
                )
            per_family[group][name] = dict(
                **scores(y[ids], predicted[ids], w[ids]),
                selected_design=chosen,
                top1_binary_quality=means[chosen],
                top1_partial_quality=partial[chosen],
                estimated_selected_tokens=tokens[chosen],
                ranking_pairs=len(pairs),
                concordance=float(np.mean(agreement)) if agreement else None,
            )
            selection[name].append(per_family[group][name])
        selection["always_direct"].append(
            dict(
                top1_binary_quality=means["direct"],
                top1_partial_quality=partial["direct"],
                estimated_selected_tokens=tokens["direct"],
            )
        )
    for name, values in selection.items():
        target = metrics.setdefault(name, {})
        for key in ["top1_binary_quality", "top1_partial_quality", "estimated_selected_tokens"]:
            target["mean_" + key] = float(np.mean([r[key] for r in values]))
        if name in p:
            signals = [r["concordance"] for r in values if r["concordance"] is not None]
            target["task_macro_concordance"] = float(np.mean(signals)) if signals else None
            target["families_with_ranking_signal"] = len(signals)
    primary = rules["primary_recipe"]
    gate = (
        all(
            metrics[primary][k] < metrics[base][k]
            for k in ["brier", "log_loss"]
            for base in ["training_prevalence", "smoothed_workflow_prior", "runner_only"]
        )
        and metrics[primary]["mean_top1_binary_quality"]
        > metrics["always_direct"]["mean_top1_binary_quality"]
    )
    return dict(
        metrics=metrics,
        per_family=per_family,
        folds=folds,
        probabilities={name: values.tolist() for name, values in p.items()},
        success_screen_passed=gate,
        task_families=len(data["groups"]),
        trials=len(rows),
        unique_inputs=len({r["input_sha256"] for r in rows}),
        source_weights_frozen=True,
        new_decoder_calls=0,
        reserved_test_measurements=0,
        tie_seed=42,
        scope=rules["scope"],
    )


def cached_features(data, rules, vectors, root=ROOT):
    import numpy as np
    import torch

    from scripts.verify_qwen_development import digest, require
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.predictor.target_calibration import runner_features

    source = root / "artifacts/probability_development_v1"
    require(
        digest(source / "protocol.json") == rules["source_protocol_sha256"]
        and digest(source / "embedding_manifest.json") == rules["source_embedding_manifest_sha256"],
        "Frozen source feature definition changed",
    )
    graphs = [_dict_to_graph(r["graph"]) for r in data["records"]]
    torch.set_num_threads(1)
    probabilities = {}
    for family, policy in rules["source_policies"].items():
        model = load_probability_surrogate(source, policy)
        model.vectors = vectors
        with torch.no_grad():
            probabilities[family] = np.array(
                [float(model(model.prepare_graph(g))[0].item()) for g in graphs]
            )
    features = np.stack([runner_features(g, 99, 2048, 2048) for g in graphs])
    return features, probabilities


def frozen_features(data, rules, root=ROOT):
    import numpy as np
    import requests

    from scripts.verify_qwen_development import read, require
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.utils.config import load_config

    source = root / "artifacts/probability_development_v1"
    source_manifest = read(source / "embedding_manifest.json")
    vectors = read(source / "embeddings.json")
    graphs = [_dict_to_graph(r["graph"]) for r in data["records"]]
    texts = {g.metadata["task"] for g in graphs} | {n.content for g in graphs for n in g.nodes}
    cfg = load_config(str(root / "config/default.yaml"))
    require(
        cfg.embeddings.model == source_manifest["model"]
        and cfg.embeddings.api_base
        and cfg.llm.api_key,
        "Configure the matching source embedding service; no hash fallback",
    )
    missing = sorted(texts - set(vectors))
    usage = []
    for text in missing:
        try:
            response = requests.post(
                cfg.embeddings.api_base.rstrip("/") + "/embeddings",
                headers={"Authorization": "Bearer " + cfg.llm.api_key},
                json={"model": cfg.embeddings.model, "input": text},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            value = np.asarray(payload["data"][0]["embedding"], dtype=np.float32)
            if value.shape != (1024,) or not np.isfinite(value).all() or np.linalg.norm(value) <= 0:
                raise ValueError("Invalid semantic vector")
            value = value / np.linalg.norm(value)
            vectors[text] = value.tolist()
            usage.append(payload.get("usage"))
        except Exception:
            raise RuntimeError(
                "Authenticated semantic embedding failed; private details suppressed"
            ) from None
    features, probabilities = cached_features(data, rules, vectors, root)
    return (
        features,
        probabilities,
        vectors,
        dict(
            model=cfg.embeddings.model,
            dimension=1024,
            new_public_texts=len(missing),
            authenticated=True,
            usage=usage,
            hash_fallback=False,
        ),
    )


def verify(directory, root=ROOT):
    import numpy as np

    from scripts.verify_qwen_development import archived_sources, digest, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Calibration file changed")
    data = read(directory / "data.json")
    rules = read(directory / "protocol.json")
    require(data == prepare(root), "Calibration data changed")
    require(
        digest(root / "artifacts/followup_calibration_protocol_v1.json") == data["protocol_sha256"],
        "Calibration analysis plan changed",
    )
    saved = read(directory / "features.json")
    p = {name: np.asarray(value) for name, value in saved["source_probabilities"].items()}
    source = root / "artifacts/probability_development_v1"
    require(
        all(
            digest(source / f"{fold}/selection.json") == sha
            for fold, sha in manifest["source_selections_sha256"].items()
        ),
        "Source checkpoint selections changed",
    )
    x, replayed_p = cached_features(data, rules, read(directory / "embeddings.json"), root)
    require(
        np.allclose(x, saved["runner_features"], atol=1e-12)
        and set(p) == set(replayed_p)
        and all(np.allclose(p[name], value, atol=1e-8) for name, value in replayed_p.items()),
        "Frozen source probabilities or public runner features differ",
    )
    recalculated = assess(data, np.asarray(saved["runner_features"]), p, rules)
    expected = read(directory / "assessment.json")
    from scripts.verify_qwen_development import close

    require(close(recalculated, expected), "Task-held-out calibrations do not replay")
    return dict(
        task_families=9,
        trials=48,
        source_weights_frozen=True,
        success_screen_passed=expected["success_screen_passed"],
        provider_calls_made=0,
        files_written=0,
    )


def main():
    from scripts.verify_qwen_development import read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/followup_calibration_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve fitted studies; choose a new output")
    data = prepare()
    rules = read(ROOT / "artifacts/followup_calibration_protocol_v1.json")
    features, probabilities, vectors, embedding = frozen_features(data, rules)
    assessment = assess(data, features, probabilities, rules)
    args.output.mkdir(parents=True)
    objects = {
        "data.json": data,
        "protocol.json": rules,
        "assessment.json": assessment,
        "embeddings.json": vectors,
        "embedding_manifest.json": embedding,
        "features.json": dict(
            runner_features=features.tolist(),
            source_probabilities={k: v.tolist() for k, v in probabilities.items()},
        ),
    }
    for name, value in objects.items():
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        ROOT / "scripts/benchmark_qwen_calibration.py",
    ]
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    manifest = dict(
        source_selections_sha256={
            f"fold{i}": hashlib.sha256(
                (
                    ROOT / "artifacts/probability_development_v1" / f"fold{i}/selection.json"
                ).read_bytes()
            ).hexdigest()
            for i in range(3)
        },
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
    print(
        json.dumps(
            {
                k: v
                for k, v in assessment.items()
                if k not in ["folds", "probabilities", "per_family"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
