#!/usr/bin/env python3
"""Compare frozen rankings on all six new families and both complete trials."""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def measurements(root=ROOT):
    from scripts.collect_diverse_4b import COLLECTION, verify
    from scripts.verify_qwen_development import read
    from topoflow.experiments.collector import identity
    from topoflow.experiments.transfer import checksum

    directory = root / COLLECTION
    verify(directory, root)
    plan = read(directory / "cohort_plan.json")
    fixtures = {task["task_id"]: task for task in plan["partitions"]["train"]}
    rows = []
    for item in plan["schedule"]:
        task = fixtures[item["task_id"]]
        candidate = next(c for c in task["candidates"] if c["topology_id"] == item["topology_id"])
        path = directory / "attempts" / f"{identity(item)}.json"
        row = read(path)
        rows.append(
            dict(
                task_id=item["task_id"],
                group=f"project_authored_algorithm:{item['task_id']}",
                trial=f"{COLLECTION}:r{item['repeat']}",
                design=item["topology"],
                graph=dict(candidate["graph"], performance=0, label=0),
                input_sha256=checksum(candidate["graph"]),
                target=int(row["score"] == 1),
                partial_score=row["score"],
                measured_tokens=row["execution"]["total_tokens"],
                weight=0.5,
            )
        )
    return dict(records=rows, groups=sorted({r["group"] for r in rows}))


def benchmark_pool(data, predictions):
    """Use the reusable budget controller with paired saved outcomes per trial."""
    import numpy as np

    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.search.budgeted import validate_baseline_first

    rows = data["records"]
    policy_values = {}
    for name, values in predictions.items():
        p = np.asarray(values)
        if len(p) != len(rows) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("Policy probabilities must align with measured rows")
        by_input = {}
        for row, value in zip(rows, p, strict=True):
            by_input.setdefault(row["input_sha256"], []).append(float(value))
        policy_values[name] = {key: float(np.mean(v)) for key, v in by_input.items()}
    trial_results = []
    for tid, trial in sorted({(r["task_id"], r["trial"]) for r in rows}):
        measured = {r["design"]: r for r in rows if r["task_id"] == tid and r["trial"] == trial}
        if set(measured) != {"direct", "chain", "bypass", "fan_in"}:
            raise ValueError("Each measured trial needs all four layouts")
        graphs = {name: _dict_to_graph(r["graph"]) for name, r in measured.items()}
        alternatives = sorted(set(measured) - {"direct"})
        tie = alternatives[:]
        random.Random(42 + tid).shuffle(tie)
        orders = {}
        for name, lookup in policy_values.items():
            remaining = tie[:]
            order = []
            while remaining:
                maximum = max(lookup[measured[d]["input_sha256"]] for d in remaining)
                tied = [
                    d for d in remaining if maximum - lookup[measured[d]["input_sha256"]] <= 1e-6
                ]
                order.extend(tied)
                remaining = [d for d in remaining if d not in tied]
            orders[name] = [order]
        permutations = list(itertools.permutations(alternatives))
        orders["uniform_random_alternatives"] = permutations
        orders.update({"fixed_" + "_".join(p): [p] for p in permutations})
        for budget in [1, 5, 9, 13]:
            for policy, possible in orders.items():
                outcomes = []
                for order in possible:
                    consumed = []

                    def validate(graph, candidates=graphs, evidence=measured, sink=consumed):
                        name = next(d for d, g in candidates.items() if g is graph)
                        sink.append(evidence[name]["measured_tokens"])
                        return evidence[name]["partial_score"]

                    result = validate_baseline_first(
                        graphs["direct"],
                        [graphs[d] for d in order],
                        validate,
                        max_agent_turns=budget,
                    )
                    outcomes.append(
                        [
                            int(result.stopped_on_success),
                            result.best_score,
                            result.reserved_agent_turns,
                            sum(consumed),
                            result.validated_workflows,
                        ]
                    )
                avg = np.mean(outcomes, axis=0)
                trial_results.append(
                    dict(
                        task_id=tid,
                        trial=trial,
                        budget_agent_turns=budget,
                        policy=policy,
                        success=float(avg[0]),
                        best_partial=float(avg[1]),
                        reserved_agent_turns=float(avg[2]),
                        estimated_tokens=float(avg[3]),
                        workflows_validated=float(avg[4]),
                    )
                )
    families = []
    numeric = [
        "success",
        "best_partial",
        "reserved_agent_turns",
        "estimated_tokens",
        "workflows_validated",
    ]
    for tid, budget, policy in sorted(
        {(r["task_id"], r["budget_agent_turns"], r["policy"]) for r in trial_results}
    ):
        selected = [
            r
            for r in trial_results
            if r["task_id"] == tid and r["budget_agent_turns"] == budget and r["policy"] == policy
        ]
        families.append(
            dict(
                task_id=tid,
                budget_agent_turns=budget,
                policy=policy,
                **{key: float(np.mean([r[key] for r in selected])) for key in numeric},
            )
        )
    summary = []
    for budget, policy in sorted({(r["budget_agent_turns"], r["policy"]) for r in families}):
        selected = [
            r for r in families if r["budget_agent_turns"] == budget and r["policy"] == policy
        ]
        summary.append(
            dict(
                budget_agent_turns=budget,
                policy=policy,
                task_families=len(selected),
                **{"mean_" + key: float(np.mean([r[key] for r in selected])) for key in numeric},
            )
        )
    return {
        "policy_summary.csv": summary,
        "policy_by_family.csv": families,
        "policy_by_trial.csv": trial_results,
    }


def analyze(root=ROOT):
    import numpy as np

    from scripts.assess_followup_kernels import evaluate
    from scripts.benchmark_followup_search import csv_data
    from scripts.collect_diverse_4b import COLLECTION
    from scripts.verify_qwen_development import read

    data = measurements(root)
    frozen = read(root / COLLECTION / "audit/frozen_predictions.json")
    lookup = {r["input_sha256"]: r["probabilities"] for r in frozen["records"]}
    names = sorted(next(iter(lookup.values())))
    p = {
        name: np.array([lookup[r["input_sha256"]][name] for r in data["records"]]) for name in names
    }
    metrics, families = evaluate(data, p)
    budget = benchmark_pool(data, p)
    summary = dict(
        scope=frozen["scope"],
        metrics=metrics,
        per_family=families,
        families=6,
        full_workflows=48,
        primary=frozen["primary"],
        prospective_frozen_rankings=True,
        policy_costs_are_counterfactual=True,
        new_fit_count=0,
        all_families_retained=True,
    )
    outputs = {name: csv_data(rows) for name, rows in budget.items()}
    keys = sorted(set().union(*(m.keys() for m in metrics.values())))
    outputs["prediction_metrics.csv"] = csv_data(
        [dict(policy=name, **{key: m.get(key, "") for key in keys}) for name, m in metrics.items()]
    )
    return summary, outputs


def verify(directory, root=ROOT):
    from scripts.verify_qwen_development import close, digest, read, require

    manifest = read(directory / "manifest.json")
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Diverse analysis changed")
    summary, outputs = analyze(root)
    require(close(summary, read(directory / "summary.json")), "Diverse summary differs")
    for name, content in outputs.items():
        require((directory / name).read_bytes() == content, "Diverse policy arithmetic differs")
    return dict(families=6, measurements=48, files_written=0, provider_calls_made=0)


def main():
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/diverse_4b_analysis_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(args.output)
    else:
        if args.output.exists():
            parser.error("Preserve existing analysis")
        summary, outputs = analyze()
        args.output.mkdir(parents=True)
        write(args.output / "summary.json", summary)
        for name, content in outputs.items():
            (args.output / name).write_bytes(content)
        (args.output / "generator.py").write_bytes(Path(__file__).read_bytes())
        write(
            args.output / "manifest.json",
            dict(files={p.name: digest(p) for p in args.output.iterdir() if p.is_file()}),
        )
        result = summary
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
