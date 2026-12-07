#!/usr/bin/env python3
"""Paired, family-level confirmation analysis; never trains or selects a policy."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def freeze(root=ROOT):
    from scripts.confirmation_4b import AUDIT, COLLECTION
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest, read

    if any((root / COLLECTION / "calls").rglob("*.json")):
        raise ValueError("Freeze analysis before any confirmation model calls")
    path = root / AUDIT / "analysis_plan.json"
    if path.exists():
        raise ValueError("Preserve frozen analysis plans")
    frozen = read(root / AUDIT / "frozen_predictions.json")
    rules = dict(
        primary=frozen["primary"],
        fixed_policy=frozen["fixed_policy"],
        primary_budget=5,
        bootstrap_replicates=frozen["bootstrap_replicates"],
        bootstrap_seed=frozen["bootstrap_seed"],
        primary_comparisons=["uniform_random_alternatives", frozen["fixed_policy"]],
        graph_comparison="nested_no_edge_rank",
        confidence_level=0.95,
        claim_rule="Point improvement over both primary comparators; stronger evidence "
        "requires positive lower family-bootstrap bounds for both. Always report "
        "controls, uncertainty, token costs and all families, regardless of result.",
        predictions_sha256=digest(root / AUDIT / "frozen_predictions.json"),
    )
    write(path, rules)
    return rules


def paired_interval(differences, replicates=20000, seed=20261218):
    import numpy as np

    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError("Require finite paired family differences")
    samples = np.random.default_rng(seed).integers(0, len(d), size=(replicates, len(d)))
    means = d[samples].mean(1)
    return dict(
        mean_difference=float(d.mean()),
        lower_95=float(np.quantile(means, 0.025)),
        upper_95=float(np.quantile(means, 0.975)),
        families=len(d),
    )


def inputs(root=ROOT):
    from scripts.confirmation_4b import COLLECTION, verify
    from scripts.verify_qwen_development import digest, read
    from topoflow.experiments.collector import identity
    from topoflow.experiments.transfer import checksum

    directory = root / COLLECTION
    verify(directory, root)
    plan = read(directory / "cohort_plan.json")
    tasks = {t["task_id"]: t for t in plan["partitions"]["train"]}
    rows = []
    evidence = {}
    for item in plan["schedule"]:
        candidate = next(
            c
            for c in tasks[item["task_id"]]["candidates"]
            if c["topology_id"] == item["topology_id"]
        )
        path = directory / "attempts" / f"{identity(item)}.json"
        record = read(path)
        evidence[str(path.relative_to(root))] = digest(path)
        rows.append(
            dict(
                task_id=item["task_id"],
                group=f"confirmation:{item['task_id']}",
                trial=f"confirmation:r{item['repeat']}",
                design=item["topology"],
                graph=dict(candidate["graph"], performance=0, label=0),
                input_sha256=checksum(candidate["graph"]),
                target=int(record["score"] == 1),
                partial_score=record["score"],
                measured_tokens=record["execution"]["total_tokens"],
                weight=0.5,
            )
        )
    return dict(records=rows, groups=sorted({r["group"] for r in rows})), evidence


def analyze(root=ROOT):
    import numpy as np

    from scripts.assess_followup_kernels import evaluate
    from scripts.benchmark_followup_search import csv_data
    from scripts.confirmation_4b import COLLECTION
    from scripts.diverse_4b_analysis import benchmark_pool
    from scripts.verify_qwen_development import digest, read, require

    directory = root / COLLECTION
    rules = read(directory / "audit/analysis_plan.json")
    require(
        digest(directory / "audit/frozen_predictions.json") == rules["predictions_sha256"],
        "Confirmation analysis prediction binding changed",
    )
    frozen = read(directory / "audit/frozen_predictions.json")
    data, evidence = inputs(root)
    by_input = {r["input_sha256"]: r["probabilities"] for r in frozen["records"]}
    policies = sorted(next(iter(by_input.values())))
    p = {
        name: np.array([by_input[r["input_sha256"]][name] for r in data["records"]])
        for name in policies
    }
    metrics, per_family = evaluate(data, p)
    tables = benchmark_pool(data, p)
    primary = rules["primary"]
    budget = rules["primary_budget"]
    selected = [r for r in tables["policy_by_family.csv"] if r["budget_agent_turns"] == budget]
    by_policy = {
        name: {r["task_id"]: r for r in selected if r["policy"] == name}
        for name in {r["policy"] for r in selected}
    }
    pairs = []
    for comparator in [
        *rules["primary_comparisons"],
        rules["graph_comparison"],
        "nested_pooled_rank",
    ]:
        for measure in ["success", "estimated_tokens"]:
            differences = [
                by_policy[primary][tid][measure] - by_policy[comparator][tid][measure]
                for tid in sorted(by_policy[primary])
            ]
            pairs.append(
                dict(
                    primary=primary,
                    comparator=comparator,
                    measure=measure,
                    **paired_interval(
                        differences, rules["bootstrap_replicates"], rules["bootstrap_seed"]
                    ),
                )
            )
    primary_diffs = [
        r
        for r in pairs
        if r["measure"] == "success" and r["comparator"] in rules["primary_comparisons"]
    ]
    graph = next(
        r
        for r in pairs
        if r["measure"] == "success" and r["comparator"] == rules["graph_comparison"]
    )
    summary = dict(
        primary=primary,
        primary_budget_agent_turns=budget,
        fixed_policy=rules["fixed_policy"],
        metrics=metrics,
        per_family=per_family,
        paired_comparisons=pairs,
        point_estimate_screen_passed=all(r["mean_difference"] > 1e-12 for r in primary_diffs),
        uncertainty_supported=all(r["lower_95"] > 0 for r in primary_diffs),
        graph_specific_uncertainty_supported=graph["lower_95"] > 0,
        scope="Six new authored confirmation families, two full runs/layout. No outcomes "
        "used for training or policy selection. Frozen deployment ensembles, not per-family "
        "development predictions. Family bootstrap has limited resolution with six families. "
        "Search uses a measured pool; costs are counterfactual rather than realized savings.",
        families=6,
        workflows=48,
        new_fits=0,
        evidence_sha256=evidence,
    )
    tables["paired_comparisons.csv"] = pairs
    keys = sorted(set().union(*(m.keys() for m in metrics.values())))
    tables["prediction_metrics.csv"] = [
        dict(policy=name, **{k: m.get(k, "") for k in keys}) for name, m in metrics.items()
    ]
    return summary, {name: csv_data(rows) for name, rows in tables.items()}


def verify(directory, root=ROOT):
    from scripts.verify_qwen_development import close, digest, read, require

    manifest = read(directory / "manifest.json")
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Confirmation analysis changed")
    summary, outputs = analyze(root)
    require(close(summary, read(directory / "summary.json")), "Confirmation summary differs")
    for name, content in outputs.items():
        require((directory / name).read_bytes() == content, "Confirmation table differs")
    return dict(families=6, workflows=48, new_fits=0, provider_calls_made=0, files_written=0)


def finish(root=ROOT):
    from scripts.confirmation_4b import ANALYSIS, COLLECTION
    from scripts.confirmation_4b import verify as verify_collection
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest, read

    directory = root / COLLECTION
    status = root / "artifacts/confirmation_completion_v1.json"
    started = time.monotonic()
    write(status, dict(stage="waiting_for_collection"))
    while not (directory / "evaluation.json").exists():
        progress = directory / "progress_train.json"
        if progress.exists() and read(progress).get("pause_reason"):
            write(status, dict(stage="collection_paused", reason=read(progress)["pause_reason"]))
            return
        if time.monotonic() - started > 8 * 3600:
            write(status, dict(stage="waiting_deadline", note="No automatic generation retry"))
            return
        time.sleep(15)
    write(status, dict(stage="replaying_programs"))
    replay = verify_collection(directory, root, replay=True)
    output = root / ANALYSIS
    if not output.exists():
        summary, outputs = analyze(root)
        output.mkdir(parents=True)
        write(output / "summary.json", summary)
        for name, content in outputs.items():
            (output / name).write_bytes(content)
        (output / "generator.py").write_bytes(Path(__file__).read_bytes())
        write(
            output / "manifest.json",
            dict(files={p.name: digest(p) for p in output.iterdir() if p.is_file()}),
        )
    checked = verify(output, root)
    write(
        status,
        dict(
            stage="complete",
            replay=replay,
            analysis=checked,
            elapsed_seconds=round(time.monotonic() - started, 1),
        ),
    )


def main():
    from scripts.confirmation_4b import ANALYSIS, COLLECTION
    from scripts.verify_qwen_development import read
    from topoflow.experiments.collector import accounted_tokens

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ["freeze", "finish", "verify", "status"]:
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        result = freeze()
    elif args.finish:
        finish()
        return
    elif args.verify:
        result = verify(ROOT / ANALYSIS)
    else:
        directory = ROOT / COLLECTION
        calls = [read(p) for p in (directory / "calls").rglob("*.json")]
        attempts = [read(p) for p in (directory / "attempts").glob("*.json")]
        spent, uncertain = accounted_tokens(directory)
        status = ROOT / "artifacts/confirmation_completion_v1.json"
        result = dict(
            stage=read(status) if status.exists() else {"stage": "prepared"},
            completed_workflows=sum(r["status"] == "ok" for r in attempts),
            planned_workflows=48,
            completed_calls=sum(r["status"] == "completed" for r in calls),
            in_flight_calls=sum(r["status"] == "in_flight" for r in calls),
            uncertain_or_in_flight_calls=uncertain,
            accounted_tokens=spent,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
