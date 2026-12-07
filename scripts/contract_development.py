#!/usr/bin/env python3
"""Audit repaired development contracts, then optionally collect the bounded routing pilot."""

import argparse
import fcntl
import hashlib
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def summarize(directory, plan):
    from topoflow.experiments.collector import accounted_tokens, identity
    from topoflow.experiments.pilot import write_json

    by_task = {}
    rows = []
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        if not path.exists():
            return None
        row = json.loads(path.read_text())
        if row["status"] != "ok":
            return None
        by_task.setdefault(row["task_id"], {}).setdefault(row["topology"], []).append(row["score"])
        rows.append(row)
    means = {
        str(tid): {condition: sum(values) / len(values) for condition, values in groups.items()}
        for tid, groups in by_task.items()
    }
    broadcast = sum(g["broadcast_chain"] for g in means.values()) / len(means)
    routed = sum(g["routed_complete"] for g in means.values()) / len(means)
    drops = {
        tid: g["routed_complete"] - g["routed_contract_edge_removed"] for tid, g in means.items()
    }
    criterion = plan["success_criterion"]
    informative = sum(value >= criterion["minimum_mean_drop"] for value in drops.values())
    passed = (
        broadcast >= criterion["broadcast_mean_min"]
        and routed >= criterion["routed_complete_mean_min"]
        and informative >= criterion["minimum_tasks_with_drop"]
    )
    tokens, unknown = accounted_tokens(directory)
    result = {
        "protocol": plan["protocol"],
        "workflow_runs": len(rows),
        "task_condition_means": means,
        "broadcast_mean": broadcast,
        "routed_complete_mean": routed,
        "contract_edge_removal_drops": drops,
        "tasks_meeting_drop_threshold": informative,
        "development_gate_passed": passed,
        "ready_for_fresh_evaluation": passed and plan["repeats"] >= 2,
        "actual_tokens": tokens,
        "uncertain_calls": unknown,
        "scope": plan["scope"],
        "interpretation": "This is an information-routing control, not evidence that GNNs "
        "outperform reachability, cost rules, or normal broadcast workflows. "
        "All three tasks are development-only and permanently excluded "
        "from a future fresh holdout.",
    }
    write_json(directory / "summary.json", result)
    return result


def main():
    import requests
    from isolated_eval import evaluate_code, extract_python, image_identity

    from topoflow.experiments.collector import collect_phase, digest
    from topoflow.experiments.contract_development import (
        checksum,
        fixtures,
        make_plan,
        validate_oracle_checks,
    )
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.recovery import reconcile_empty_completions
    from topoflow.experiments.requirement_relay import VerifiedRequirementRunner
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--relay-format", choices=["free_text", "json", "verified_json"], default="free_text"
    )
    parser.add_argument(
        "--run", action="store_true", help="After oracle checks, collect development measurements"
    )
    args = parser.parse_args()
    version = {"free_text": 2, "json": 3, "verified_json": 4}[args.relay_format]
    directory = args.output or ROOT / f"results/contract_development_v{version}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, plan = fixtures(), make_plan(relay_format=args.relay_format)
        original = ROOT / "data/raw/sanitized-mbpp.json"
        expected = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
        if digest(original) != expected:
            raise ValueError("Pinned source benchmark changed")
        plan["original_benchmark_sha256"] = expected
        source_paths = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            ROOT / "scripts/isolated_eval.py",
        ]
        image = image_identity()
        manifest = {
            "protocol": plan["protocol"],
            "plan_sha256": checksum(plan),
            "fixtures_sha256": checksum(data),
            "evaluator_image": image,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        }
        if args.run:
            config = load_config(str(ROOT / "config/default.yaml"))
            llm = LLMConfig(
                **{
                    key: value
                    for key, value in config.llm.model_dump().items()
                    if key in LLMConfig.__dataclass_fields__
                }
            )
            llm.max_tokens = plan["completion_cap_per_agent"]
            llm.reasoning_effort = plan["reasoning_effort"]
            llm.temperature = plan["temperature"]
            service = requests.get(
                config.llm.api_base.rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + config.llm.api_key},
                timeout=15,
            )
            service.raise_for_status()
            matches = [
                m for m in service.json()["data"] if m["id"] == llm.model.removeprefix("openai/")
            ]
            if len(matches) != 1:
                raise ValueError("Configured model is not uniquely advertised")
            manifest["llm"] = {
                key: value
                for key, value in asdict(llm).items()
                if key not in {"api_base", "api_key"}
            }
            manifest["llm"]["endpoint_sha256"] = hashlib.sha256(llm.api_base.encode()).hexdigest()
            manifest["served_model"] = matches[0]
        # Audit and generation have distinct manifests, but share immutable fixtures/source.
        manifest_path = directory / ("manifest.json" if args.run else "audit_manifest.json")
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(
                "Protocol/source changed; preserve this run and use another output directory"
            )
        write_json(manifest_path, manifest)
        write_json(directory / "cohort_plan.json", plan)
        write_json(directory / "fixtures.json", data)
        if (directory / "executed_source.zip").exists():
            with zipfile.ZipFile(directory / "executed_source.zip") as archive:
                for name, expected_source in manifest["source_sha256"].items():
                    if hashlib.sha256(archive.read(name)).hexdigest() != expected_source:
                        raise ValueError(
                            "Saved execution source differs; use a new output directory"
                        )
        else:
            with zipfile.ZipFile(
                directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED
            ) as archive:
                for source in source_paths:
                    archive.write(source, str(source.relative_to(ROOT)))
        checks_path = directory / "oracle_checks.json"
        if checks_path.exists():
            checks = json.loads(checks_path.read_text())
            if checks["fixtures_sha256"] != checksum(data) or checks["evaluator_image"] != image:
                raise ValueError("Oracle audit belongs to another fixture/image version")
        else:
            checks = {"fixtures_sha256": checksum(data), "evaluator_image": image, "tasks": {}}
            for tid, fixture in data.items():
                reference = evaluate_code(fixture["code"], fixture["test_list"], image=image)
                mutants = {
                    name: evaluate_code(code, fixture["test_list"], image=image)
                    for name, code in fixture["mutants"].items()
                }
                checks["tasks"][str(tid)] = {
                    "reference": reference,
                    "mutants": mutants,
                    "assertions": len(fixture["test_list"]),
                }
            write_json(checks_path, checks)
        validate_oracle_checks(checks, data, image)
        if not args.run:
            print(
                json.dumps(
                    {
                        "audited_tasks": len(data),
                        "assertions": sum(len(f["test_list"]) for f in data.values()),
                        "mutants_rejected": sum(len(f["mutants"]) for f in data.values()),
                        "provider_calls": 0,
                    }
                )
            )
            return

        def evaluator(output, fixture, image, timeout):
            artifact = extract_python(output)
            return evaluate_code(
                artifact, fixture["test_list"], image=image, test_timeout=timeout
            ), artifact

        if args.relay_format != "verified_json":
            reconcile_empty_completions(directory, data)
        while True:
            options = (
                {"runner_class": VerifiedRequirementRunner}
                if args.relay_format == "verified_json"
                else {}
            )
            progress = collect_phase(
                directory=directory,
                plan=plan,
                phase="train",
                config=llm,
                fixtures=data,
                evaluator=evaluator,
                image=image,
                token_limit=plan["campaign_token_limit"],
                **options,
            )
            if progress["pause_reason"] is None:
                print(json.dumps(summarize(directory, plan), indent=2))
                return
            if args.relay_format == "verified_json" or not reconcile_empty_completions(
                directory, data
            ):
                print(json.dumps(progress, indent=2))
                raise SystemExit(2)


if __name__ == "__main__":
    main()
