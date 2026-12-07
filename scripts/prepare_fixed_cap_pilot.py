#!/usr/bin/env python3
"""Audit algorithm contracts and freeze an offline workflow-discrimination pilot."""

import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def make_plan(fixtures):
    from topoflow.experiments.code_delivery import BLOCK_SYSTEM
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.combined_dataset import _graph_to_dict
    from topoflow.graph.protocol import Edge, Node, WorkflowGraph
    from topoflow.graph.topology import topology_key

    roles = [
        (
            0,
            "planner",
            "Design an exact algorithm for the public task. Identify state "
            "invariants, edge cases, and complexity. Keep your plan concise.",
        ),
        (
            1,
            "implementer",
            "Develop a complete Python implementation for the public "
            "task. Use any visible upstream proposals, checking their correctness.",
        ),
        (
            2,
            "reviewer",
            "Independently check the public task and any upstream proposals. "
            "Find counterexamples, then describe precise corrections. No test execution "
            "tool or hidden feedback is available.",
        ),
        (99, "final", BLOCK_SYSTEM),
    ]
    designs = {
        "direct": [],
        "chain": [(0, 1), (1, 2), (2, 99)],
        "bypass": [(0, 1), (1, 2), (1, 99)],
        "fan_in": [(0, 99), (1, 99), (2, 99)],
    }
    tasks, schedule = [], []
    for tid, fixture in sorted(fixtures.items()):
        candidates = []
        for name, edges in designs.items():
            nodes = [
                Node(i, role, turn, prompt, len(prompt) / 4)
                for turn, (i, role, prompt) in enumerate(roles)
                if name != "direct" or i == 99
            ]
            graph = WorkflowGraph(
                nodes=nodes,
                edges=[Edge(a, b, "dependency") for a, b in edges],
                task_id=f"fixed_cap_algorithm_{tid}",
                task_domain="coding",
                metadata=dict(
                    source="project_authored_algorithm",
                    task_id=tid,
                    task=fixture["public_task"],
                    topology_name=name,
                    contract_version=fixture["contract_version"],
                    delivery_contract="single-python-block-v2",
                ),
            )
            value = _graph_to_dict(graph)
            value.pop("label")
            value.pop("performance")
            key = topology_key(graph)
            candidates.append(
                dict(name=name, topology_id=key, graph=value, workflow_input_sha256=checksum(value))
            )
            schedule.append(
                dict(partition="train", task_id=tid, topology=name, topology_id=key, repeat=0)
            )
        tasks.append(
            dict(
                task_id=tid,
                fixture_sha256=checksum(fixture),
                output_node_id=99,
                candidates=candidates,
            )
        )
    random.Random(20261208).shuffle(schedule)
    return dict(
        protocol="fixed-cap-workflow-discrimination-development-v1",
        partitions=dict(train=tasks, validation=[], test=[]),
        schedule=schedule,
        completion_cap_per_agent=2048,
        campaign_token_limit=150000,
        repeats=1,
        reasoning_effort="none",
        temperature=0.0,
        test_timeout_seconds=10,
        workflow_runs=12,
        agent_calls_upper_bound=39,
        primary_target="All hidden assertions pass; partial fraction is diagnostic only.",
        continuation_gate=dict(
            minimum_tasks_with_binary_workflow_variation=2,
            minimum_overall_format_valid_fraction=0.9,
            maximum_final_length_limited_fraction=0.1,
        ),
        scope="Three project-authored DEVELOPMENT families, not fresh evaluation or target "
        "training evidence. All agents receive the same complete public task. References, "
        "assertions, and mutants remain private to grading. No privileged routing or hidden "
        "information is injected. Chain/bypass/fan-in have identical nodes, prompts, role order, "
        "and three edges; only connectivity changes. Direct is a separate one-call baseline. "
        "Fixed cap2048 reduces the previous short-output confound but does not guarantee "
        "unconstrained delivery. Count truncations and invalid artifacts separately. "
        "Stop expansion if task-level quality variation is absent or format/truncation gates "
        "fail; do not call these three families independent training/test cohorts. No reserved "
        "MBPP task is used. This script prepares only; it makes no model calls.",
    )


def main():
    from scripts.isolated_eval import evaluate_code, image_identity
    from topoflow.experiments.fixed_cap_contracts import contracts
    from topoflow.experiments.transfer import checksum

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fixed_cap_pilot_plan_v1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve previous audits; choose a new output directory")
    fixtures = contracts()
    plan = make_plan(fixtures)
    image = image_identity()
    checks = {}
    for tid, fixture in fixtures.items():
        reference = evaluate_code(fixture["code"], fixture["test_list"], image=image)
        mutants = {
            name: evaluate_code(code, fixture["test_list"], image=image)
            for name, code in fixture["mutants"].items()
        }
        if reference["score"] != 1 or any(row["score"] == 1 for row in mutants.values()):
            raise ValueError(f"Oracle audit failed for {tid}")
        checks[str(tid)] = dict(reference=reference, mutants=mutants)
    source = [
        Path(__file__),
        ROOT / "src/topoflow/experiments/fixed_cap_contracts.py",
        ROOT / "src/topoflow/experiments/training_contracts.py",
        ROOT / "src/topoflow/experiments/transfer_contracts.py",
        ROOT / "src/topoflow/experiments/code_delivery.py",
        ROOT / "scripts/isolated_eval.py",
    ]
    manifest = dict(
        plan_sha256=checksum(plan),
        fixtures_sha256=checksum(fixtures),
        evaluator_image=image,
        provider_calls_made=0,
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source
        },
    )
    args.output.mkdir(parents=True)
    for name, value in [
        ("cohort_plan.json", plan),
        ("fixtures.json", fixtures),
        ("oracle_checks.json", checks),
        ("manifest.json", manifest),
    ]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in source:
            archive.write(path, str(path.relative_to(ROOT)))
    print(
        json.dumps(
            dict(
                tasks=len(fixtures),
                assertions=sum(len(f["test_list"]) for f in fixtures.values()),
                rejected_mutants=sum(len(f["mutants"]) for f in fixtures.values()),
                planned_workflows=12,
                model_calls_made=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
