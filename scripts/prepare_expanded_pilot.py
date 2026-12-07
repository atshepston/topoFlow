#!/usr/bin/env python3
"""Audit six follow-up development families without sending any model requests."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def make_plan(fixtures):
    from scripts.prepare_fixed_cap_pilot import make_plan as base_plan

    plan = base_plan(fixtures)
    count = len(fixtures)
    if count != 6:
        raise ValueError("This fixed protocol requires all six follow-up families")
    plan.update(
        protocol="expanded-fixed-cap-4b-development-v1",
        workflow_runs=4 * count,
        agent_calls_upper_bound=13 * count,
        campaign_token_limit=300000,
        continuation_gate=dict(
            minimum_variable_families=2,
            minimum_fixed_node_variable_families=1,
            minimum_direct_rescued_families=1,
            minimum_format_valid=22,
            maximum_final_length_limits=2,
        ),
        scope="Six independently audited, project-authored DEVELOPMENT families. Every family "
        "and all four unchanged generic workflow designs are included before outcomes. Same "
        "full public-task broadcast, cap2048, temperature0, and single-block delivery as the "
        "original 4B pilot. No privileged node information, execution feedback, or hidden tests "
        "are supplied to agents. Frozen before new family outcomes. Three original families "
        "remain separate replication evidence; the four reserved MBPP tasks remain unused. "
        "No fresh-task test or trained target GNN claim. The follow-up model collection is "
        "conditional on the separately frozen 4B replication stability gate passing.",
    )
    return plan


def main():
    from scripts.isolated_eval import evaluate_code, image_identity
    from topoflow.experiments.expanded_contracts import contracts
    from topoflow.experiments.transfer import checksum

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/expanded_fixed_cap_audit_v1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve old audits; choose a new directory")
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
        if reference["score"] != 1 or any(row["score"] == 1 for row in mutants.values()):
            raise ValueError(f"Follow-up oracle audit failed for {tid}")
        checks[str(tid)] = dict(reference=reference, mutants=mutants)
    paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
        Path(__file__),
        ROOT / "scripts/prepare_fixed_cap_pilot.py",
        ROOT / "scripts/isolated_eval.py",
    ]
    manifest = dict(
        plan_sha256=checksum(plan),
        fixtures_sha256=checksum(fixtures),
        evaluator_image=image,
        provider_calls_made=0,
        source_sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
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
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, str(p.relative_to(ROOT)))
    print(
        json.dumps(
            dict(
                families=6,
                assertions=sum(len(f["test_list"]) for f in fixtures.values()),
                rejected_mutants=sum(len(f["mutants"]) for f in fixtures.values()),
                planned_workflows=24,
                planned_agent_calls=78,
                provider_calls_made=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
