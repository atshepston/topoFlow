#!/usr/bin/env python3
"""Freeze fresh task splits and fixed-prompt topologies before collecting outcomes."""

import argparse
import ast
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOPOLOGIES = {
    "chain": [(0, 1), (1, 2), (2, 3)],
    "fanout": [(0, 1), (0, 2), (1, 3), (2, 3)],
    "dense": [(i, j) for i in range(4) for j in range(i + 1, 4)],
}
PROMPTS = [
    ("planner", "Analyze the problem and propose a precise implementation plan."),
    ("coder", "Develop a correct Python implementation using any available upstream work."),
    ("reviewer", "Check the approach and implementation for errors and overlooked edge cases."),
    (
        "coder",
        "Submit the complete working implementation in one ```python code block. "
        "Include necessary imports. Do not return tests, examples, or prose.",
    ),
]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_cohort(fixtures, excluded_ids, counts=(12, 4, 8), seed=20261203, repeats=2):
    from topoflow.graph.combined_dataset import _graph_to_dict
    from topoflow.graph.protocol import Edge, Node, WorkflowGraph
    from topoflow.graph.topology import topological_order, topology_key

    if len(counts) != 3 or any(n < 1 for n in counts) or repeats < 2:
        raise ValueError("Need positive train/validation/test counts and at least two repeats")
    by_id = {int(f["task_id"]): f for f in fixtures}
    if len(by_id) != len(fixtures):
        raise ValueError("Duplicate task IDs")
    eligible = sorted(tid for tid in by_id if 11 <= tid <= 510 and tid not in excluded_ids)
    if len(eligible) < sum(counts):
        raise ValueError("Not enough fresh tasks after exclusions")
    random.Random(seed).shuffle(eligible)
    partitions, schedule = {}, []
    offset = 0
    for part, count in zip(["train", "validation", "test"], counts, strict=True):
        partitions[part] = []
        for tid in eligible[offset : offset + count]:
            fixture = by_id[tid]
            interfaces = [
                f"{node.name}({ast.unparse(node.args)})"
                for node in ast.parse(fixture["code"]).body
                if isinstance(node, ast.FunctionDef)
            ]
            if not interfaces:
                raise ValueError("Reference has no function interface")
            public_task = fixture["prompt"] + "\nRequired interface: " + "; ".join(interfaces)
            candidates = []
            for topology, edges in TOPOLOGIES.items():
                graph = WorkflowGraph(
                    nodes=[
                        Node(i, role, i, prompt, len(prompt) / 4)
                        for i, (role, prompt) in enumerate(PROMPTS)
                    ],
                    edges=[Edge(a, b, "dependency") for a, b in edges],
                    task_id=f"controlled_mbpp_{tid}",
                    task_domain="coding",
                    metadata={
                        "source": "mbpp_aflow",
                        "task_id": tid,
                        "task": public_task,
                        "topology_name": topology,
                        "measurement_status": "pending",
                    },
                )
                topological_order(graph)
                serialized = _graph_to_dict(graph)
                # A collection plan contains no outcome labels or expected solutions.
                serialized.pop("performance", None)
                serialized.pop("label", None)
                candidates.append({"topology_id": topology_key(graph), "graph": serialized})
                for repeat in range(repeats):
                    schedule.append(
                        {
                            "partition": part,
                            "task_id": tid,
                            "topology": topology,
                            "topology_id": topology_key(graph),
                            "repeat": repeat,
                        }
                    )
            partitions[part].append(
                {
                    "task_id": tid,
                    "fixture_sha256": hashlib.sha256(
                        json.dumps(fixture, sort_keys=True).encode()
                    ).hexdigest(),
                    "output_node_id": 3,
                    "candidates": candidates,
                }
            )
        offset += count
    # Randomize within each phase; reserve test execution until models/rankings freeze.
    random.Random(seed).shuffle(schedule)
    schedule.sort(key=lambda row: ["train", "validation", "test"].index(row["partition"]))
    return {
        "protocol": "fresh-fixed-node-topology-cohort-v1",
        "seed": seed,
        "repeats": repeats,
        "excluded_task_ids": sorted(excluded_ids),
        "eligible_tasks": len(eligible),
        "partitions": partitions,
        "schedule": schedule,
        "workflow_runs": len(schedule),
        "agent_calls": 4 * len(schedule),
        "completion_cap_per_agent": 2000,
        "temperature": 0.0,
        "test_timeout_seconds": 10,
        "completion_token_upper_bound": 2000 * 4 * len(schedule),
        "estimated_context_tokens": None,
        "phase_order": [
            "Check references in the pinned isolated evaluator before generation.",
            "Collect training and validation outcomes, keeping hidden tests out of prompts.",
            "Fit training data only; select on validation; freeze checkpoints and test rankings.",
            "Execute reserved test workflows; compare equal validation budgets and actual cost.",
        ],
        "controls": [
            "task_only",
            "pooled_nodes",
            "gnn",
            "matched_no_edge_gnn",
            "random",
            "base_chain",
            "edge_count",
            "estimated_context_cost",
        ],
        "scope": "Unmeasured plan; no model calls or reference execution have occurred. "
        "Use whole-task splits and disclose source-model/target-model domain shift.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/controlled_cohort_plan.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Plan already exists; choose a new output path to preserve the frozen cohort")
    data = ROOT / "data/raw/Coding-AF-train.jsonl"
    fixtures_path = ROOT / "data/raw/sanitized-mbpp.json"
    if checksum(data) != "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866":
        raise ValueError("Pinned FLORA checksum mismatch")
    if (
        checksum(fixtures_path)
        != "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
    ):
        raise ValueError("Pinned MBPP checksum mismatch")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    excluded, sources = set(), {}
    paths = [
        ROOT / "artifacts" / name
        for name in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]
    ]
    paths += sorted((ROOT / "results").glob("published*/predictions_before_validation.json"))
    for path in paths:
        source = json.loads(path.read_text())
        sources[str(path.relative_to(ROOT))] = checksum(path)
        indices = source.get("sampled_row_indices", source.get("training_row_indices", []))
        excluded.update(
            int(rows[i]["task_id"]) for i in indices if rows[i]["source"].startswith("mbpp")
        )
        excluded.update(int(task["task_id"]) for task in source.get("tasks", []))
    plan = prepare_cohort(json.loads(fixtures_path.read_text()), excluded)
    plan["exclusion_source_sha256"] = sources
    plan["data_sha256"] = {"flora": checksum(data), "mbpp": checksum(fixtures_path)}
    plan["script_sha256"] = checksum(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "tasks": {p: len(t) for p, t in plan["partitions"].items()},
                "workflow_runs": plan["workflow_runs"],
                "agent_calls": plan["agent_calls"],
            }
        )
    )


if __name__ == "__main__":
    main()
