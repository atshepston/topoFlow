#!/usr/bin/env python3
"""Post-hoc bounded-search simulation using excluded-family scores and measured trials."""

import argparse
import csv
import hashlib
import io
import itertools
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def benchmark(root=ROOT, *, extra_predictions=None):
    import numpy as np

    from scripts.assess_followup_calibration import verify as verify_calibration
    from scripts.verify_qwen_development import digest, read
    from topoflow.experiments.collector import identity
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.protocol import Edge, Node, WorkflowGraph
    from topoflow.search.budgeted import validate_baseline_first

    parent = root / "artifacts/followup_calibration_v1"
    verify_calibration(parent, root)
    data = read(parent / "data.json")
    assessment = read(parent / "assessment.json")
    predictors = {
        "gat_runner": assessment["probabilities"]["gat_runner"],
        "frozen_task_gat": assessment["probabilities"]["frozen_task_gat"],
        "runner_only": assessment["probabilities"]["runner_only"],
        "workflow_prior": assessment["probabilities"]["smoothed_workflow_prior"],
    }
    if extra_predictions:
        if set(extra_predictions) & set(predictors):
            raise ValueError("Additional policy names must not overwrite historical policies")
        for name, values in extra_predictions.items():
            if len(values) != len(data["records"]) or not np.isfinite(values).all():
                raise ValueError(
                    "Additional policy probabilities must align with frozen trial rows"
                )
            if np.any(np.asarray(values) < 0) or np.any(np.asarray(values) > 1):
                raise ValueError("Additional probabilities outside [0,1]")
            predictors[name] = values
    averaged = {}
    for name, p in predictors.items():
        by_input = {}
        for row, value in zip(data["records"], p, strict=True):
            by_input.setdefault(row["input_sha256"], []).append(value)
        averaged[name] = {key: float(np.mean(values)) for key, values in by_input.items()}
    trial_rows = []
    evidence = {}
    for relative in [
        "results/fixed_cap_qwen4b_pilot_v1",
        "results/fixed_cap_qwen4b_replication_v1",
        "results/expanded_fixed_cap_4b_v1",
    ]:
        directory = root / relative
        plan = read(directory / "cohort_plan.json")
        for task in plan["partitions"]["train"]:
            measured = {}
            inputs = {}
            graphs = {}
            for candidate in task["candidates"]:
                item = next(
                    r
                    for r in plan["schedule"]
                    if r["task_id"] == task["task_id"]
                    and r["topology_id"] == candidate["topology_id"]
                )
                path = directory / "attempts" / f"{identity(item)}.json"
                record = read(path)
                measured[candidate["name"]] = dict(
                    success=int(record["score"] == 1),
                    partial=record["score"],
                    tokens=record["execution"]["total_tokens"],
                    calls=len(candidate["graph"]["nodes"]),
                )
                inputs[candidate["name"]] = checksum(candidate["graph"])
                raw = candidate["graph"]
                graphs[candidate["name"]] = WorkflowGraph(
                    nodes=[Node(**n) for n in raw["nodes"]],
                    edges=[Edge(**e) for e in raw["edges"]],
                    task_id=str(task["task_id"]),
                    metadata=raw["metadata"],
                )
                evidence[str(path.relative_to(root))] = digest(path)
            alternatives = sorted(set(measured) - {"direct"})
            orders = {}
            tie = alternatives[:]
            random.Random(42 + task["task_id"]).shuffle(tie)
            for name, lookup in averaged.items():
                remaining = tie[:]
                order = []
                while remaining:
                    maximum = max(lookup[inputs[d]] for d in remaining)
                    ties = [d for d in remaining if maximum - lookup[inputs[d]] <= 1e-6]
                    order.extend(ties)
                    remaining = [d for d in remaining if d not in ties]
                orders[name] = [order]
            all_orders = list(itertools.permutations(alternatives))
            orders["uniform_random_alternatives"] = all_orders
            for order in all_orders:
                orders["fixed_" + "_".join(order)] = [order]
            for budget in [1, 5, 9, 13]:
                for policy, policy_orders in orders.items():
                    outcomes = []
                    for order in policy_orders:
                        observed = []

                        def validator(
                            graph, candidates=graphs, measurements=measured, sink=observed
                        ):
                            design = next(name for name, g in candidates.items() if g is graph)
                            r = measurements[design]
                            sink.append(r)
                            return r["partial"]

                        result = validate_baseline_first(
                            graphs["direct"],
                            [graphs[d] for d in order],
                            validator,
                            max_agent_turns=budget,
                        )
                        outcomes.append(
                            (
                                int(result.stopped_on_success),
                                result.best_score,
                                result.reserved_agent_turns,
                                sum(r["tokens"] for r in observed),
                                result.validated_workflows,
                            )
                        )
                    means = np.mean(outcomes, axis=0)
                    trial_rows.append(
                        dict(
                            task_id=task["task_id"],
                            trial=relative,
                            budget_agent_turns=budget,
                            policy=policy,
                            success=float(means[0]),
                            best_partial=float(means[1]),
                            reserved_agent_turns=float(means[2]),
                            estimated_tokens=float(means[3]),
                            workflows_validated=float(means[4]),
                            oracle_success=max(r["success"] for r in measured.values()),
                        )
                    )
    families = []
    for tid in sorted({r["task_id"] for r in trial_rows}):
        for budget in [1, 5, 9, 13]:
            for policy in sorted({r["policy"] for r in trial_rows}):
                rows = [
                    r
                    for r in trial_rows
                    if r["task_id"] == tid
                    and r["budget_agent_turns"] == budget
                    and r["policy"] == policy
                ]
                families.append(
                    dict(
                        task_id=tid,
                        budget_agent_turns=budget,
                        policy=policy,
                        trials=len(rows),
                        **{
                            key: float(np.mean([r[key] for r in rows]))
                            for key in [
                                "success",
                                "best_partial",
                                "reserved_agent_turns",
                                "estimated_tokens",
                                "workflows_validated",
                                "oracle_success",
                            ]
                        },
                    )
                )
    summary = []
    for budget in [1, 5, 9, 13]:
        for policy in sorted({r["policy"] for r in families}):
            rows = [
                r for r in families if r["budget_agent_turns"] == budget and r["policy"] == policy
            ]
            summary.append(
                dict(
                    budget_agent_turns=budget,
                    policy=policy,
                    task_families=len(rows),
                    **{
                        f"mean_{key}": float(np.mean([r[key] for r in rows]))
                        for key in [
                            "success",
                            "best_partial",
                            "reserved_agent_turns",
                            "estimated_tokens",
                            "workflows_validated",
                            "oracle_success",
                        ]
                    },
                    scope="Retrospective measured-pool simulation with test feedback; "
                    "not actual savings or fresh policy execution",
                )
            )
    return {
        "policy_summary.csv": summary,
        "policy_by_family.csv": families,
        "policy_by_trial.csv": trial_rows,
    }, evidence


def csv_data(rows):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def verify(directory, root=ROOT):
    from scripts.verify_qwen_development import archived_sources, digest, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Search benchmark changed")
    data, evidence = benchmark(root)
    require(evidence == manifest["evidence_sha256"], "Search measurement bindings differ")
    for name, rows in data.items():
        require(
            (directory / name).read_bytes() == csv_data(rows), "Search policy arithmetic differs"
        )
    return dict(task_families=9, budget_limits=[1, 5, 9, 13], new_decoder_calls=0, files_written=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/followup_search_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior analyses; choose a new output")
    data, evidence = benchmark()
    args.output.mkdir(parents=True)
    for name, rows in data.items():
        (args.output / name).write_bytes(csv_data(rows))
    (args.output / "README.txt").write_text(
        "POST-HOC measured-pool budget analysis after predictor comparisons failed.\n"
        "Every policy validates direct first, then its ranked alternatives, "
        "stopping at all-tests success.\n"
        "All four budgets and all six fixed alternative orders are reported. "
        "No best order is selected.\n"
        "Random expectations enumerate all six alternative permutations exactly.\n"
        "Predictions exclude the entire assessment family, including every repeat.\n"
        "Old families have two measured trials; new families have one. "
        "Average trials within family first.\n"
        "Quality uses each measured trial, not independence assumptions between candidates.\n"
        "This simulation assumes saved potential outcomes apply under the simulated order.\n"
        "It is not prospective execution, realized savings, "
        "or independent confirmation of GNN benefit.\n"
        "Validation needs an executable quality checker; "
        "this is not an unjudged production policy.\n"
    )
    paths = [Path(__file__), ROOT / "src/topoflow/search/budgeted.py"]
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    manifest = dict(
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        evidence_sha256=evidence,
        files={
            str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.output.rglob("*")
            if p.is_file()
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for row in data["policy_summary.csv"]:
        if row["policy"] in ["gat_runner", "frozen_task_gat", "uniform_random_alternatives"]:
            print(json.dumps(row))


if __name__ == "__main__":
    main()
