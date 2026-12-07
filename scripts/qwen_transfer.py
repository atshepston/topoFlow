#!/usr/bin/env python3
"""Audit/freeze a fresh transfer cohort, then optionally collect bounded real outcomes."""

import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def write_once(path, value):
    from topoflow.experiments.pilot import write_json

    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value, allow_nan=False)):
            raise ValueError(f"Frozen input differs: {path.name}; use a new study directory")
    else:
        write_json(path, value)


def cost_features(rows):
    import numpy as np

    return np.array(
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


def cost_parameters(rows, source):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    protocol = json.loads((source / "protocol.json").read_text())
    x = cost_features(rows)
    y = np.array([r["label"] for r in rows])
    groups = [f"{r['source']}:{r['task_id']}" for r in rows]
    parameters = []
    for fold, split in enumerate(protocol["folds"]):
        ids = [i for i, g in enumerate(groups) if g in set(split["train"])]
        counts = {g: sum(groups[i] == g for i in ids) for g in split["train"]}
        weights = np.array([len(ids) / (len(counts) * counts[groups[i]]) for i in ids])
        selection = json.loads((source / f"fold{fold}/cost_selection.json").read_text())
        model = make_pipeline(StandardScaler(), LogisticRegression(C=selection["C"], max_iter=1000))
        model.fit(x[ids], y[ids], logisticregression__sample_weight=weights)
        scaler, linear = model.steps[0][1], model.steps[1][1]
        parameters.append(
            {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "coef": linear.coef_[0].tolist(),
                "intercept": float(linear.intercept_[0]),
                "source_C": selection["C"],
                "source_train_tasks": split["train"],
            }
        )
    return parameters


def cost_predict(parameters, graphs):
    import numpy as np

    rows = [
        {
            "nodes": {str(n.node_id): n.content for n in g.nodes},
            "edge_index": [[e.src, e.dst] for e in g.edges],
        }
        for g in graphs
    ]
    x = cost_features(rows)
    result = []
    for model in parameters:
        logits = ((x - model["mean"]) / model["scale"]) @ np.array(model["coef"]) + model[
            "intercept"
        ]
        result.append(1 / (1 + np.exp(-logits)))
    return np.mean(result, axis=0)


def freeze_models(directory, plan, rows, source):
    import numpy as np
    import torch

    from topoflow.experiments.collector import digest, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.embedder import EmbeddingConfig, SemanticEmbedder
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.utils.config import load_config

    path = directory / "predictions_before_validation.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        for name, sha in frozen["files_sha256"].items():
            if digest(directory / name) != sha:
                raise ValueError("Frozen model/feature inputs changed")
        if frozen["plan_sha256"] != checksum(plan):
            raise ValueError("Frozen rankings belong to another plan")
        return frozen
    if list((directory / "calls").glob("*/*.json")) or list(
        (directory / "attempts").glob("*.json")
    ):
        raise ValueError("Cannot freeze/reselect models after prospective execution")
    config = load_config(str(ROOT / "config/default.yaml")).embeddings
    embedder = SemanticEmbedder(
        EmbeddingConfig(
            api_base=config.api_base, model=config.model, dim=1024, timeout=60, strict=True
        )
    )
    models = [
        ("gnn", "selected_gat"),
        ("no_edge_gnn", "selected_no_edges"),
        ("pooled", "selected_pooled"),
        ("task_only", "task_only_task1_edges0"),
    ]
    tasks = plan["partitions"]["test"]
    graphs = [load_graph(copy.deepcopy(c)) for t in tasks for c in t["candidates"]]
    entries, shared_vectors, file_hashes = [], None, {}
    for family, policy in models:
        model = load_probability_surrogate(source, policy, embedder)
        if shared_vectors is not None:
            model.vectors = shared_vectors
        predictions = []
        with torch.no_grad():
            for graph in graphs:
                predictions.append(float(model(model.prepare_graph(graph))[0].item()))
        shared_vectors = model.vectors
        configs, provenance = [], {}
        for fold in range(3):
            selected = json.loads((source / f"fold{fold}/selection.json").read_text())[policy]
            checkpoint = source / selected["checkpoint"]
            saved = torch.load(checkpoint, weights_only=True)
            configs.append(saved["config"])
            provenance[selected["checkpoint"]] = digest(checkpoint)
        checkpoint = directory / "predictors" / f"{family}.pt"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "member_configs": configs,
                "state_dict": model.state_dict(),
                "source_checkpoint_sha256": provenance,
                "source_protocol_sha256": digest(source / "protocol.json"),
            },
            checkpoint,
        )
        entry = {
            "family": family,
            "checkpoint": str(checkpoint.relative_to(directory)),
            "checkpoint_sha256": digest(checkpoint),
            "predictions": {},
        }
        offset = 0
        for task in tasks:
            entry["predictions"][str(task["task_id"])] = {
                c["topology_id"]: predictions[offset + i] for i, c in enumerate(task["candidates"])
            }
            offset += len(task["candidates"])
        entries.append(entry)
        file_hashes[entry["checkpoint"]] = entry["checkpoint_sha256"]
    cache_path = directory / "embeddings.json"
    write_once(cache_path, shared_vectors)
    file_hashes[cache_path.name] = digest(cache_path)
    parameters = cost_parameters(rows, source)
    cost_path = directory / "predictors/cost_logistic.json"
    write_once(cost_path, parameters)
    values = cost_predict(parameters, graphs)
    cost_entry = {
        "family": "cost_logistic",
        "checkpoint": str(cost_path.relative_to(directory)),
        "checkpoint_sha256": digest(cost_path),
        "predictions": {},
    }
    offset = 0
    for task in tasks:
        cost_entry["predictions"][str(task["task_id"])] = {
            c["topology_id"]: float(values[offset + i]) for i, c in enumerate(task["candidates"])
        }
        offset += len(task["candidates"])
    entries.append(cost_entry)
    file_hashes[cost_entry["checkpoint"]] = cost_entry["checkpoint_sha256"]
    source_manifest = {
        "protocol_sha256": digest(source / "protocol.json"),
        "summary_sha256": digest(source / "summary.json"),
        "embedding_manifest": json.loads((source / "embedding_manifest.json").read_text()),
        "policy_selection": [
            json.loads((source / f"fold{f}/selection.json").read_text()) for f in range(3)
        ],
    }
    write_once(directory / "predictors/source_provenance.json", source_manifest)
    file_hashes["predictors/source_provenance.json"] = digest(
        directory / "predictors/source_provenance.json"
    )
    frozen = {
        "protocol": plan["protocol"],
        "plan_sha256": checksum(plan),
        "development_records_sha256": {},
        "predictors": entries,
        "files_sha256": file_hashes,
        "training_prevalence": float(np.mean([r["label"] for r in rows])),
        "selection": "Previously selected source-fold ensembles; no target fitting or calibration",
        "embedding_model": config.model,
        "embedding_dim": 1024,
    }
    write_once(path, frozen)
    return frozen


def main():
    import torch
    from isolated_eval import evaluate_code, extract_python, image_identity

    from topoflow.experiments.collector import collect_phase, digest
    from topoflow.experiments.recovery import reconcile_empty_completions
    from topoflow.experiments.transfer import checksum, make_plan, summarize
    from topoflow.experiments.transfer_contracts import fixtures
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/qwen_probability_transfer_v1"
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--max-workflows", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset = ROOT / "data/raw/Coding-AF-train.jsonl"
        if digest(dataset) != "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866":
            raise ValueError("Pinned source dataset differs")
        rows = [json.loads(s) for s in dataset.read_text().splitlines() if s.strip()]
        excluded = {int(r["task_id"]) for r in rows if r["source"].startswith("mbpp")}
        prior_paths = sorted((ROOT / "results").glob("*/cohort_plan.json"))
        prior_paths += sorted(
            (ROOT / "results").glob("published*/predictions_before_validation.json")
        )
        bindings = {}
        for path in prior_paths:
            if path.parent.resolve() == directory.resolve():
                continue
            previous = json.loads(path.read_text())
            for values in previous.get("partitions", {}).values():
                excluded.update(int(t["task_id"]) for t in values)
            excluded.update(int(t["task_id"]) for t in previous.get("tasks", []))
            bindings[str(path.relative_to(ROOT))] = digest(path)
        data = fixtures()
        plan = make_plan(rows, data, excluded)
        plan["exclusion_source_sha256"] = bindings
        plan["source_data_sha256"] = digest(dataset)
        original = ROOT / "data/raw/sanitized-mbpp.json"
        plan["original_benchmark_sha256"] = digest(original)
        if digest(original) != "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9":
            raise ValueError("Pinned original benchmark differs")
        write_once(directory / "cohort_plan.json", plan)
        write_once(directory / "fixtures.json", data)
        sources = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            ROOT / "scripts/isolated_eval.py",
        ]
        image = image_identity()
        manifest = {
            "protocol": plan["protocol"],
            "plan_sha256": checksum(plan),
            "fixtures_sha256": checksum(data),
            "evaluator_image": image,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
            "versions": {
                n: importlib.metadata.version(n)
                for n in ["torch", "torch-geometric", "scikit-learn", "numpy", "litellm"]
            },
        }
        write_once(directory / "audit_manifest.json", manifest)
        archive = directory / "executed_source.zip"
        if not archive.exists():
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for p in sources:
                    z.write(p, str(p.relative_to(ROOT)))
        with zipfile.ZipFile(archive) as z:
            for name, sha in manifest["source_sha256"].items():
                if hashlib.sha256(z.read(name)).hexdigest() != sha:
                    raise ValueError("Executed source archive changed")
        checks_path = directory / "oracle_checks.json"
        if checks_path.exists():
            checks = json.loads(checks_path.read_text())
            if checks["fixtures_sha256"] != checksum(data) or checks["image"] != image:
                raise ValueError("Oracle checks belong to different contracts/runtime")
        else:
            checks = {"fixtures_sha256": checksum(data), "image": image, "tasks": {}}
            for tid, fixture in data.items():
                result = evaluate_code(fixture["code"], fixture["test_list"], image=image)
                mutants = {
                    n: evaluate_code(c, fixture["test_list"], image=image)
                    for n, c in fixture["mutants"].items()
                }
                if result["score"] != 1 or any(v["score"] == 1 for v in mutants.values()):
                    raise ValueError("Reference/mutant oracle audit failed")
                checks["tasks"][str(tid)] = {"reference": result, "mutants": mutants}
            write_once(checks_path, checks)
        if set(checks["tasks"]) != {str(tid) for tid in data}:
            raise ValueError("Oracle audit does not cover all tasks")
        for tid, fixture in data.items():
            checked = checks["tasks"][str(tid)]
            reference = checked["reference"]
            if (
                reference["score"] != 1
                or reference["passed"] != len(fixture["test_list"])
                or reference["total"] != len(fixture["test_list"])
                or set(checked["mutants"]) != set(fixture["mutants"])
                or any(v["score"] >= 1 for v in checked["mutants"].values())
            ):
                raise ValueError("Cached reference/mutant audit failed")
        source = ROOT / "artifacts/probability_development_v1"
        frozen = freeze_models(directory, plan, rows, source)
        print(
            f"Audited and froze {len(data)} tasks, {plan['workflow_runs']} workflows, "
            f"{plan['agent_calls_upper_bound']} agent calls maximum",
            flush=True,
        )
        if not args.run:
            return
        config = load_config(str(ROOT / "config/default.yaml"))
        llm = LLMConfig(
            **{
                k: v
                for k, v in config.llm.model_dump().items()
                if k in LLMConfig.__dataclass_fields__
            }
        )
        llm.max_tokens = plan["completion_cap_per_agent"]
        llm.reasoning_effort, llm.temperature = plan["reasoning_effort"], plan["temperature"]
        import requests

        try:
            response = requests.get(
                llm.api_base.rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + llm.api_key},
                timeout=15,
            )
            response.raise_for_status()
            matches = [
                v for v in response.json()["data"] if v["id"] == llm.model.removeprefix("openai/")
            ]
        except Exception:
            raise RuntimeError("Authenticated model preflight failed") from None
        if len(matches) != 1:
            raise ValueError("Configured model must be uniquely advertised")
        manifest["llm"] = {k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}}
        manifest["llm"]["endpoint_sha256"] = hashlib.sha256(llm.api_base.encode()).hexdigest()
        manifest["served_model"] = matches[0]
        manifest["frozen_rankings_sha256"] = digest(
            directory / "predictions_before_validation.json"
        )
        manifest["oracle_checks_sha256"] = digest(checks_path)
        write_once(directory / "manifest.json", manifest)

        def evaluator(output, fixture, image, timeout):
            artifact = extract_python(output)
            return evaluate_code(
                artifact, fixture["test_list"], image=image, test_timeout=timeout
            ), artifact

        reconcile_empty_completions(directory, data)
        while True:
            progress = collect_phase(
                directory=directory,
                plan=plan,
                phase="test",
                config=llm,
                fixtures=data,
                evaluator=evaluator,
                image=image,
                token_limit=plan["campaign_token_limit"],
                max_workflows=args.max_workflows,
                freeze=directory / "predictions_before_validation.json",
            )
            if progress["pause_reason"] is None:
                value = summarize(directory, plan, frozen)
                write_once(directory / "evaluation.json", value)
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in value.items()
                            if k not in {"policies", "per_task", "evidence_sha256"}
                        },
                        indent=2,
                    )
                )
                return
            if progress["pause_reason"] != "batch_limit" and reconcile_empty_completions(
                directory, data
            ):
                continue
            print(json.dumps(progress, indent=2))
            raise SystemExit(2)


if __name__ == "__main__":
    main()
