#!/usr/bin/env python3
"""Preserve inspected Qwen trials as development data, without fitting any model."""

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def prepare(directory):
    from topoflow.experiments.collector import digest, identity
    from topoflow.experiments.transfer import checksum

    plan = json.loads((directory / "cohort_plan.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    evaluation = json.loads((directory / "evaluation.json").read_text())
    groups, failures, trials, hashes = defaultdict(list), [], [], {}
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        row = json.loads(path.read_text())
        if row["status"] != "ok" or evaluation["evidence_sha256"][
            str(path.relative_to(directory))
        ] != digest(path):
            raise ValueError("Complete, unchanged transfer evidence is required")
        graph = copy.deepcopy(row["graph"])
        y = int(row["evaluation"]["passed"] == row["evaluation"]["total"])
        graph.update(performance=float(y), label=y)
        graph["metadata"].update(
            model=manifest["llm"]["model"],
            data_use="development_after_frozen_transfer_assessment",
            label_definition="all_assertions_pass_binary",
            repeat=row["repeat"],
            input_sha256=checksum(row["graph"]),
        )
        trials.append(graph)
        groups[graph["metadata"]["input_sha256"]].append(graph)
        hashes[str(path.relative_to(directory))] = digest(path)
        if not y:
            final = next(a for a in row["execution"]["agent_results"] if a["node_id"] == 99)
            failures.append(
                {
                    "task_id": row["task_id"],
                    "workflow": row["topology"],
                    "repeat": row["repeat"],
                    "evaluation_status": row["evaluation"]["status"],
                    "final_finish_reason": final["finish_reason"],
                    "parseable_artifact": row["artifact"] is not None,
                    "output_characters": len(final["output"]),
                    "attempt_sha256": digest(path),
                }
            )
    averaged = []
    for members in groups.values():
        if len(members) != plan["repeats"]:
            raise ValueError("Repeated-input coverage differs")
        graph = copy.deepcopy(members[0])
        mean = sum(g["performance"] for g in members) / len(members)
        graph.update(performance=mean, label=int(mean > 0.5))
        graph["metadata"].pop("repeat")
        graph["metadata"].update(
            trials=len(members), label_definition="empirical_mean_of_binary_trial_success"
        )
        averaged.append(graph)
    return {
        "protocol": "inspected-qwen-development-data-v1",
        "trial_graphs": trials,
        "empirical_mean_graphs": averaged,
        "failure_audit": failures,
        "task_group_key": "metadata.source + ':' + metadata.task_id",
        "future_holdout_exclusions": sorted(t["task_id"] for t in plan["partitions"]["test"]),
        "original_evaluation_sha256": digest(directory / "evaluation.json"),
        "original_manifest_sha256": digest(directory / "manifest.json"),
        "attempt_sha256": hashes,
        "scope": "Development preparation only; no fitting, new generation, or new evaluation. "
        "These six inspected tasks cannot be a fresh holdout for future adaptation. "
        "Split by task, never by repeat or workflow. Binary success is distinct from "
        "partial assertion agreement. Aggregated performance is an empirical trial "
        "mean, not a known true success probability; auxiliary label is a threshold "
        "and should not replace the probability-training target. Failure diagnostics "
        "are outcomes and must never become pre-execution model inputs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/qwen_probability_transfer_v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/qwen_transfer_development_v1.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; use a new destination")
    result = prepare(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "trial_graphs": len(result["trial_graphs"]),
                "empirical_mean_graphs": len(result["empirical_mean_graphs"]),
                "failure_audit": result["failure_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
