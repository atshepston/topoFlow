#!/usr/bin/env python3
"""Audit, freeze prior-model predictions, and collect six new 4B families twice."""

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
AUDIT = "results/diverse_fixed_cap_audit_v1"
COLLECTION = "results/diverse_fixed_cap_4b_v1"


def make_plan(fixtures):
    from scripts.prepare_fixed_cap_pilot import make_plan as base_plan

    if len(fixtures) != 6 or set(map(int, fixtures)) != set(range(930001, 930007)):
        raise ValueError("Include all six diverse families")
    plan = base_plan(fixtures)
    plan["schedule"] = [dict(row, repeat=r) for row in plan["schedule"] for r in range(2)]
    random.Random(20261213).shuffle(plan["schedule"])
    plan.update(
        protocol="diverse-fixed-cap-4b-two-repeat-development-v1",
        repeats=2,
        workflow_runs=48,
        agent_calls_upper_bound=156,
        campaign_token_limit=600000,
        continuation_gate=dict(
            minimum_variable_families=0,
            minimum_fixed_node_variable_families=0,
            minimum_direct_rescued_families=0,
            minimum_format_valid=44,
            maximum_final_length_limits=4,
        ),
        scope="Six additional project-authored DEVELOPMENT families, all retained regardless "
        "of outcomes, four unchanged layouts, two fresh full executions/layout. Audited "
        "enumeration oracles and independently implemented references. Same 4B model, cap2048, "
        "temperature0 and delivery contract as earlier studies. Freeze existing source and "
        "target-trained rankings before any new workflow generation. No new training or "
        "selection on these outcomes during collection. Frozen prospective rankings are "
        "assessed using the exhaustively measured candidate pool, not actual policy savings. "
        "Designed after older development results; not an untouched public benchmark. "
        "All four reserved MBPP tasks remain unopened.",
    )
    return plan


def public_vectors(plan, root=ROOT):
    import numpy as np
    import requests

    from scripts.verify_qwen_development import read
    from topoflow.utils.config import load_config

    cached = read(root / "artifacts/followup_calibration_v1/embeddings.json")
    texts = {t["candidates"][0]["graph"]["metadata"]["task"] for t in plan["partitions"]["train"]}
    texts |= {
        n["content"]
        for t in plan["partitions"]["train"]
        for c in t["candidates"]
        for n in c["graph"]["nodes"]
    }
    cfg = load_config(str(root / "config/default.yaml"))
    manifest = read(root / "artifacts/probability_development_v1/embedding_manifest.json")
    if cfg.embeddings.model != manifest["model"] or not cfg.llm.api_key:
        raise ValueError("Require original authenticated semantic model")
    fetched = 0
    for text in sorted(texts - cached.keys()):
        try:
            response = requests.post(
                cfg.embeddings.api_base.rstrip("/") + "/embeddings",
                headers={"Authorization": "Bearer " + cfg.llm.api_key},
                json={"model": cfg.embeddings.model, "input": text},
                timeout=60,
            )
            response.raise_for_status()
            vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
            if (
                vector.shape != (1024,)
                or not np.isfinite(vector).all()
                or np.linalg.norm(vector) <= 0
            ):
                raise ValueError("Invalid semantic vector")
            cached[text] = (vector / np.linalg.norm(vector)).tolist()
            fetched += 1
        except Exception:
            raise RuntimeError(
                "Authenticated embedding failed; connection details suppressed"
            ) from None
    return {text: cached[text] for text in sorted(texts)}, dict(
        model=manifest["model"],
        dimension=1024,
        new_public_texts=fetched,
        authenticated=True,
        hash_fallback=False,
    )


def frozen_predictions(plan, vectors, root=ROOT):
    import numpy as np
    import torch
    from torch_geometric.data import Batch

    from scripts.verify_qwen_development import digest, read
    from topoflow.experiments.collector import load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.predictor.task_conditioned import TaskConditionedPredictor, target_data

    torch.set_num_threads(1)
    candidates = [
        (task["task_id"], c) for task in plan["partitions"]["train"] for c in task["candidates"]
    ]
    graphs = [load_graph(c) for _, c in candidates]
    batch = Batch.from_data_list([target_data(g, vectors) for g in graphs])
    source = load_probability_surrogate(
        root / "artifacts/probability_development_v1", "gat_task1_edges1"
    )
    source.vectors = vectors
    with torch.no_grad():
        scores = {"source_gat": [float(source(source.prepare_graph(g))[0].item()) for g in graphs]}
    bindings = {}
    fixed = root / "artifacts/target_trained_gnn_v1"
    assessment = read(fixed / "assessment.json")
    for recipe in ["gat_bce", "gat_rank", "no_edge_rank", "pooled_rank"]:
        values = []
        for fold in assessment["folds"]:
            if fold["recipe"] != recipe:
                continue
            path = fixed / fold["checkpoint"]
            if digest(path) != fold["checkpoint_sha256"]:
                raise ValueError("Frozen target checkpoint changed")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model = TaskConditionedPredictor(**saved["config"]).eval()
            model.load_state_dict(saved["state_dict"])
            with torch.no_grad():
                values.append(model(batch).sigmoid().numpy())
            bindings[str(path.relative_to(root))] = digest(path)
        scores["fixed_" + recipe] = np.mean(values, axis=0).tolist()
    nested = root / "artifacts/target_regularized_gnn_v1"
    assessment = read(nested / "assessment.json")
    for recipe in [
        "nested_gat_bce",
        "nested_gat_rank",
        "nested_no_edge_rank",
        "nested_pooled_rank",
    ]:
        values = []
        for fold in assessment["folds"]:
            if fold["recipe"] != recipe:
                continue
            prediction = np.full(len(graphs), fold["training_prevalence"])
            alpha = fold["selected"]["neural_weight"]
            if alpha:
                per_seed = []
                for entry in fold["checkpoints"]:
                    path = nested / entry["checkpoint"]
                    if digest(path) != entry["sha256"]:
                        raise ValueError("Frozen regularized checkpoint changed")
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    model = TaskConditionedPredictor(**saved["config"]).eval()
                    model.load_state_dict(saved["state_dict"])
                    with torch.no_grad():
                        per_seed.append(model(batch).sigmoid().numpy())
                    bindings[str(path.relative_to(root))] = digest(path)
                prediction = (1 - alpha) * prediction + alpha * np.mean(per_seed, axis=0)
            values.append(prediction)
        scores[recipe] = np.mean(values, axis=0).tolist()
    for relative in [
        "artifacts/target_trained_gnn_v1/manifest.json",
        "artifacts/target_regularized_gnn_v1/manifest.json",
        "artifacts/probability_development_v1/protocol.json",
    ]:
        bindings[relative] = digest(root / relative)
    rows = [
        dict(
            task_id=tid,
            design=c["name"],
            input_sha256=checksum(c["graph"]),
            probabilities={name: p[i] for name, p in scores.items()},
        )
        for i, (tid, c) in enumerate(candidates)
    ]
    return dict(
        primary="nested_gat_rank",
        records=rows,
        model_bindings=bindings,
        scope="Frozen before new generations. Target predictions average previously fitted "
        "whole-family fold models, all trained only on the older nine families. These are "
        "deployment ensembles of existing models, not newly tuned on these six outcomes. "
        "Nested predictions average each fold's previously selected shrinkage/prior mix. "
        "Report all recipes and random/fixed-order controls. No best-policy selection.",
    )


def prepare(directory, root=ROOT):
    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest
    from topoflow.experiments.diverse_contracts import contracts
    from topoflow.experiments.transfer import checksum

    if directory.exists():
        raise ValueError("Preserve earlier audits; choose a new directory")
    fixtures = contracts()
    plan = make_plan(fixtures)
    image = image_identity()
    checks = {}
    for tid, fixture in fixtures.items():
        ref = evaluate_code(fixture["code"], fixture["test_list"], image=image)
        mutants = {
            name: evaluate_code(code, fixture["test_list"], image=image)
            for name, code in fixture["mutants"].items()
        }
        if ref["score"] != 1 or any(r["score"] == 1 for r in mutants.values()):
            raise ValueError(f"Independent oracle audit failed for {tid}")
        checks[str(tid)] = dict(reference=ref, mutants=mutants)
        print(json.dumps(dict(audited_family=tid, assertions=ref["total"])), flush=True)
    vectors, embedding = public_vectors(plan, root)
    predictions = frozen_predictions(plan, vectors, root)
    paths = sorted((root / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        root / "scripts/prepare_fixed_cap_pilot.py",
        root / "scripts/collect_expanded_pilot.py",
        root / "scripts/isolated_eval.py",
    ]
    directory.mkdir(parents=True)
    for name, value in [
        ("cohort_plan.json", plan),
        ("fixtures.json", fixtures),
        ("oracle_checks.json", checks),
        ("embeddings.json", vectors),
        ("embedding_manifest.json", embedding),
        ("frozen_predictions.json", predictions),
    ]:
        write(directory / name, value)
    write(
        directory / "manifest.json",
        dict(
            plan_sha256=checksum(plan),
            fixtures_sha256=checksum(fixtures),
            evaluator_image=image,
            source_sha256={str(p.relative_to(root)): digest(p) for p in paths},
            frozen_predictions_sha256=digest(directory / "frozen_predictions.json"),
            embeddings_sha256=digest(directory / "embeddings.json"),
            provider_generation_calls_made=0,
        ),
    )
    with zipfile.ZipFile(directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path, str(path.relative_to(root)))
    return dict(
        families=6,
        assertions=sum(len(f["test_list"]) for f in fixtures.values()),
        rejected_mutants=12,
        workflow_runs=48,
        agent_calls_upper_bound=156,
        predictions_frozen_before_generation=True,
    )


def summarize(directory):
    import numpy as np

    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.collector import accounted_tokens, identity

    plan = read(directory / "cohort_plan.json")
    trials = []
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        row = read(path)
        require(row["status"] == "ok", "Diverse collection incomplete")
        agents = row["execution"]["agent_results"]
        final = next(a for a in agents if a["node_id"] == 99)
        trials.append(
            dict(
                task_id=item["task_id"],
                design=item["topology"],
                repeat=item["repeat"],
                binary_success=int(row["score"] == 1),
                score=row["score"],
                valid_final=row["artifact"] is not None,
                final_length_limit=final["finish_reason"] == "length",
                context_truncations=sum(a["truncated"] for a in agents),
                intermediate_limits=sum(
                    a["finish_reason"] == "length" for a in agents if a["node_id"] != 99
                ),
                tokens=row["execution"]["total_tokens"],
                path=str(path.relative_to(directory)),
                sha256=digest(path),
            )
        )
    tasks = {}
    for tid in sorted({r["task_id"] for r in trials}):
        tasks[str(tid)] = {}
        for design in ["direct", "chain", "bypass", "fan_in"]:
            rows = [r for r in trials if r["task_id"] == tid and r["design"] == design]
            require(len(rows) == 2, "Require both executions per layout")
            tasks[str(tid)][design] = dict(
                mean_binary_success=float(np.mean([r["binary_success"] for r in rows])),
                mean_score=float(np.mean([r["score"] for r in rows])),
                binary_agreement=rows[0]["binary_success"] == rows[1]["binary_success"],
                tokens=sum(r["tokens"] for r in rows),
            )
    spent, unknown = accounted_tokens(directory)
    require(unknown == 0 and spent <= plan["campaign_token_limit"], "Uncertain or exceeded budget")
    return dict(
        protocol=plan["protocol"],
        scope=plan["scope"],
        tasks=tasks,
        trials=trials,
        workflow_runs=len(trials),
        actual_tokens=spent,
        uncertain_calls=unknown,
        valid_finals=sum(r["valid_final"] for r in trials),
        final_length_limits=sum(r["final_length_limit"] for r in trials),
        context_truncations=sum(r["context_truncations"] for r in trials),
        intermediate_length_limits=sum(r["intermediate_limits"] for r in trials),
        continuation_gate_passed=(
            sum(r["valid_final"] for r in trials) >= 44
            and sum(r["final_length_limit"] for r in trials) <= 4
            and sum(r["context_truncations"] for r in trials) == 0
        ),
        reserved_test_measurements=0,
        note="No outcome-dependent inclusion gate; all six families retained",
    )


def verify(directory, root=ROOT, replay=False):
    import numpy as np

    from scripts.collect_expanded_pilot import verify as base_verify
    from scripts.verify_qwen_development import digest, read, require

    result = base_verify(directory, root, replay, plan_builder=make_plan, summary_builder=summarize)
    audit = directory / "audit"
    manifest = read(audit / "manifest.json")
    require(
        digest(audit / "frozen_predictions.json") == manifest["frozen_predictions_sha256"]
        and digest(audit / "embeddings.json") == manifest["embeddings_sha256"],
        "Pre-execution prediction snapshot changed",
    )
    actual = frozen_predictions(
        read(directory / "cohort_plan.json"), read(audit / "embeddings.json"), root
    )
    expected = read(audit / "frozen_predictions.json")
    require(actual["model_bindings"] == expected["model_bindings"], "Predictor checkpoints changed")
    for a, b in zip(actual["records"], expected["records"], strict=True):
        require(
            a["input_sha256"] == b["input_sha256"]
            and all(
                np.isclose(p, b["probabilities"][name], rtol=1e-7, atol=1e-9)
                for name, p in a["probabilities"].items()
            ),
            "Frozen diverse predictions differ",
        )
    return dict(result, predictions_replayed=True)


def main():
    from scripts.collect_expanded_pilot import collect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / COLLECTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(ROOT / AUDIT)
    elif args.run:
        collect(
            args.directory,
            audit_directory=ROOT / AUDIT,
            plan_builder=make_plan,
            summary_builder=summarize,
            extra_source=[Path(__file__)],
        )
        return
    else:
        result = verify(args.directory, replay=args.replay)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
