#!/usr/bin/env python3
"""Audit and execute independent authored confirmation tasks with frozen selectors.

Legacy collector storage uses partition=train; this campaign never fits any model.
"""

import argparse
import csv
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
AUDIT = "results/confirmation_4b_audit_v1"
COLLECTION = "results/confirmation_4b_v1"
ANALYSIS = "artifacts/confirmation_4b_analysis_v1"


def choose_fixed(rows):
    candidates = [
        r for r in rows if int(r["budget_agent_turns"]) == 5 and r["policy"].startswith("fixed_")
    ]
    return min(
        candidates,
        key=lambda r: (-float(r["mean_success"]), float(r["mean_estimated_tokens"]), r["policy"]),
    )["policy"]


def make_plan(fixtures):
    from scripts.prepare_fixed_cap_pilot import make_plan as base_plan

    if set(map(int, fixtures)) != set(range(940001, 940007)):
        raise ValueError("Retain all six confirmation families")
    plan = base_plan(fixtures)
    plan["schedule"] = [dict(r, repeat=j) for r in plan["schedule"] for j in range(2)]
    random.Random(20261217).shuffle(plan["schedule"])
    plan.update(
        protocol="six-family-independent-selector-confirmation-v1",
        repeats=2,
        workflow_runs=48,
        agent_calls_upper_bound=156,
        campaign_token_limit=600000,
        evaluation_only=True,
        continuation_gate=dict(
            minimum_variable_families=0,
            minimum_fixed_node_variable_families=0,
            minimum_direct_rescued_families=0,
            minimum_format_valid=44,
            maximum_final_length_limits=4,
        ),
        scope="Independent new authored confirmation executions for frozen selectors "
        "trained/selected only on older fifteen families. No confirmation outcome "
        "enters training, model selection, family inclusion or fixed-baseline selection. "
        "Four unchanged layouts, two full repetitions, same model/caps/contract. "
        "Primary budget is five planned agent turns, direct first; other budgets "
        "are descriptive. All families retained. Legacy train partition is a storage "
        "label only; no fitting occurs. Exhaustively measured pool supports "
        "counterfactual policy costs, not actual savings. Six authored families "
        "are not a representative public benchmark. Reserved MBPP tasks stay unused.",
    )
    return plan


def predictions(plan, vectors, root=ROOT):
    import numpy as np
    import torch
    from torch_geometric.data import Batch

    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.collector import load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.predictor.task_conditioned import TaskConditionedPredictor, target_data

    torch.set_num_threads(1)
    parent = root / "artifacts/expanded_target_gnn_v1"
    old = read(parent / "data.json")
    candidates = [(t["task_id"], c) for t in plan["partitions"]["train"] for c in t["candidates"]]
    graphs = [load_graph(c) for _, c in candidates]
    require(
        not {r["graph"]["metadata"]["task"] for r in old["records"]}
        & {g.metadata["task"] for g in graphs},
        "New task duplicates training task text",
    )
    batch = Batch.from_data_list([target_data(g, vectors) for g in graphs])
    assessment = read(parent / "assessment.json")
    names = ["nested_gat_rank", "nested_no_edge_rank", "nested_pooled_rank", "nested_gat_bce"]
    scores = {}
    bindings = {}
    for name in names:
        values = []
        for fold in assessment["folds"]:
            if fold["recipe"] != name:
                continue
            p = np.full(len(graphs), fold["training_prevalence"])
            alpha = fold["selected"]["neural_weight"]
            if alpha:
                per_seed = []
                for entry in fold["checkpoints"]:
                    path = parent / entry["checkpoint"]
                    require(digest(path) == entry["sha256"], "Frozen selector checkpoint changed")
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    model = TaskConditionedPredictor(**saved["config"]).eval()
                    model.load_state_dict(saved["state_dict"])
                    with torch.no_grad():
                        per_seed.append(model(batch).sigmoid().numpy())
                    bindings[str(path.relative_to(root))] = digest(path)
                p = (1 - alpha) * p + alpha * np.mean(per_seed, axis=0)
            values.append(p)
        require(len(values) == 15, "Deploy all fifteen previously fitted fold models")
        scores[name] = np.mean(values, axis=0).tolist()
    priors = {}
    for design in ["direct", "chain", "bypass", "fan_in"]:
        rows = [r for r in old["records"] if r["design"] == design]
        priors[design] = (sum(r["weight"] * r["target"] for r in rows) + 1) / (
            sum(r["weight"] for r in rows) + 2
        )
    scores["workflow_prior"] = [priors[c["name"]] for _, c in candidates]
    for name in [
        "manifest.json",
        "data.json",
        "protocol.json",
        "assessment.json",
        "policy_summary.csv",
    ]:
        bindings[str((parent / name).relative_to(root))] = digest(parent / name)
    with (parent / "policy_summary.csv").open() as stream:
        fixed = choose_fixed(list(csv.DictReader(stream)))
    return dict(
        primary="nested_gat_rank",
        fixed_policy=fixed,
        primary_budget_agent_turns=5,
        bootstrap_replicates=20000,
        bootstrap_seed=20261218,
        uncertainty="Paired percentile bootstrap over six complete families, after "
        "averaging two executions per layout. 95% intervals are descriptive with "
        "only six authored families; no independent-trial or population guarantee.",
        deployment="Equal-weight average of all previously fitted fifteen outer-fold "
        "prior/neural mixtures, retaining all three seeds within each neural mixture. "
        "No refit on confirmation outcomes; this deployment ensemble differs from "
        "per-family out-of-fold development predictions. Report all fixed recipes.",
        success_rule="Primary must improve five-turn success over both exact random "
        "and the development-selected fixed policy. Report paired differences and "
        "95% family intervals for all comparisons. A GNN-specific claim additionally "
        "requires improvement over the matched no-edge control. Token costs are "
        "counterfactual and are not equalized by the common agent-turn ceiling.",
        model_bindings=bindings,
        records=[
            dict(
                task_id=tid,
                design=c["name"],
                input_sha256=checksum(c["graph"]),
                probabilities={name: p[i] for name, p in scores.items()},
            )
            for i, (tid, c) in enumerate(candidates)
        ],
    )


def prepare(directory, root=ROOT):
    from scripts.collect_diverse_4b import public_vectors
    from scripts.expanded_target_gnn import verify as verify_parent
    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest
    from topoflow.experiments.confirmation_contracts import contracts
    from topoflow.experiments.transfer import checksum

    if directory.exists() or any((root / COLLECTION / "calls").rglob("*.json")):
        raise ValueError("Freeze before any confirmation generation; preserve earlier audits")
    verify_parent(root / "artifacts/expanded_target_gnn_v1", root)
    fixtures = contracts()
    plan = make_plan(fixtures)
    image = image_identity()
    checks = {}
    for tid, f in fixtures.items():
        reference = evaluate_code(f["code"], f["test_list"], image=image)
        mutants = {
            name: evaluate_code(code, f["test_list"], image=image)
            for name, code in f["mutants"].items()
        }
        if reference["score"] != 1 or any(r["score"] == 1 for r in mutants.values()):
            raise ValueError(f"Confirmation oracle audit failed for {tid}")
        checks[str(tid)] = dict(reference=reference, mutants=mutants)
        print(json.dumps(dict(audited_family=tid, assertions=reference["total"])), flush=True)
    vectors, embedding = public_vectors(plan, root)
    frozen = predictions(plan, vectors, root)
    paths = sorted((root / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        root / "scripts/prepare_fixed_cap_pilot.py",
        root / "scripts/collect_expanded_pilot.py",
        root / "scripts/collect_diverse_4b.py",
        root / "scripts/isolated_eval.py",
    ]
    directory.mkdir(parents=True)
    for name, value in [
        ("cohort_plan.json", plan),
        ("fixtures.json", fixtures),
        ("oracle_checks.json", checks),
        ("embeddings.json", vectors),
        ("embedding_manifest.json", embedding),
        ("frozen_predictions.json", frozen),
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
    with zipfile.ZipFile(directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, str(path.relative_to(root)))
    return dict(
        families=6,
        assertions=sum(len(f["test_list"]) for f in fixtures.values()),
        rejected_mutants=12,
        planned_workflows=48,
        frozen_fixed_policy=frozen["fixed_policy"],
        confirmation_generation_calls_made=0,
    )


def verify(directory, root=ROOT, replay=False):
    from scripts.collect_diverse_4b import summarize
    from scripts.collect_expanded_pilot import verify as base_verify
    from scripts.verify_qwen_development import close, digest, read, require

    result = base_verify(directory, root, replay, plan_builder=make_plan, summary_builder=summarize)
    audit = directory / "audit"
    manifest = read(audit / "manifest.json")
    require(
        digest(audit / "frozen_predictions.json") == manifest["frozen_predictions_sha256"]
        and digest(audit / "embeddings.json") == manifest["embeddings_sha256"],
        "Confirmation prediction snapshot changed",
    )
    actual = predictions(
        read(directory / "cohort_plan.json"), read(audit / "embeddings.json"), root
    )
    require(
        close(actual, read(audit / "frozen_predictions.json")), "Frozen confirmation scores differ"
    )
    return dict(result, predictions_replayed=True, confirmation_used_for_training=False)


def main():
    from scripts.collect_diverse_4b import summarize
    from scripts.collect_expanded_pilot import collect

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ["prepare", "run", "verify", "replay"]:
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(ROOT / AUDIT)
    elif args.run:
        collect(
            ROOT / COLLECTION,
            audit_directory=ROOT / AUDIT,
            plan_builder=make_plan,
            summary_builder=summarize,
            extra_source=[Path(__file__)],
        )
        return
    else:
        result = verify(ROOT / COLLECTION, replay=args.replay)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
