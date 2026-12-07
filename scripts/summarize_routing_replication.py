#!/usr/bin/env python3
"""Combine separate recorded routing runs without changing either original study."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def summarize(directories):
    from topoflow.experiments.contract_verification import verify_development

    if len({p.resolve() for p in directories}) != len(directories):
        raise ValueError("Cannot count the same recorded run twice")
    bound, measured, tokens = [], defaultdict(lambda: defaultdict(list)), 0
    reference = None
    critical = [
        "src/topoflow/experiments/requirement_relay.py",
        "src/topoflow/experiments/collector.py",
        "src/topoflow/search/runner.py",
        "src/topoflow/search/context.py",
        "src/topoflow/search/validate.py",
        "src/topoflow/graph/protocol.py",
        "scripts/contract_development.py",
        "scripts/isolated_eval.py",
    ]
    for directory in directories:
        verify_development(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        identity = {
            k: manifest[k]
            for k in ["plan_sha256", "fixtures_sha256", "llm", "evaluator_image", "served_model"]
        }
        identity["runtime_sources"] = {k: manifest["source_sha256"][k] for k in critical}
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError("Replication inputs, generation settings, or runtime sources differ")
        attempts = sorted((directory / "attempts").glob("*.json"))
        calls = sorted((directory / "calls").rglob("*.json"))
        if len(attempts) != 9 or len(calls) != 36:
            raise ValueError("Expected nine workflows and 36 recorded calls per smoke run")
        for path in attempts:
            row = json.loads(path.read_text())
            measured[str(row["task_id"])][row["topology"]].append(row["score"])
        tokens += summary["actual_tokens"]
        bound.append(
            {
                "directory": str(directory.relative_to(ROOT)),
                "evidence_sha256": {
                    str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [
                        directory / "manifest.json",
                        directory / "cohort_plan.json",
                        directory / "summary.json",
                        *attempts,
                        *calls,
                    ]
                },
            }
        )
    means = {
        t: {c: sum(v) / len(v) for c, v in conditions.items()} for t, conditions in measured.items()
    }
    drops = {t: v["routed_complete"] - v["routed_contract_edge_removed"] for t, v in means.items()}
    return {
        "protocol": "verified-routing-development-replication-v1",
        "inputs": bound,
        "runs_per_condition": len(directories),
        "workflows": 9 * len(directories),
        "recorded_calls": 36 * len(directories),
        "actual_tokens": tokens,
        "task_condition_scores": dict(measured),
        "task_condition_means": means,
        "contract_edge_removal_drops": drops,
        "replicated_development_control": len(directories) >= 2
        and all(v["broadcast_chain"] >= 0.9 and v["routed_complete"] >= 0.9 for v in means.values())
        and sum(v >= 0.25 for v in drops.values()) >= 2,
        "scope": "Previously seen repaired development tasks; deterministic temperature-zero "
        "provider requests in separate caches, not independent task samples. "
        "Confirms the engineered information-flow control, not GNN superiority, "
        "fresh-task generalization, or variance across stochastic generations. "
        "Original single-run readiness flags remain unchanged.",
        "provider_calls_made_by_analysis": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/routing_replication.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve it and choose another destination")
    value = summarize(
        [
            ROOT / "results/contract_development_v4",
            ROOT / "results/contract_development_v4_replication",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in value.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
