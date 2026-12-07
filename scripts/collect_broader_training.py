#!/usr/bin/env python3
"""Collect pre-partitioned target training/validation data; reserve test labels."""

import argparse
import copy
import fcntl
import hashlib
import json
import random
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def make_plan(rows, fixtures, excluded):
    from topoflow.experiments.code_delivery import BLOCK_CONTRACT, apply_contract
    from topoflow.experiments.collector import load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.experiments.transfer import make_plan as workflow_plan
    from topoflow.graph.combined_dataset import _graph_to_dict

    original = workflow_plan(rows, fixtures, excluded, seed=20261207)
    tasks = original["partitions"]["test"]
    random.Random(20261207).shuffle(tasks)
    partitions = {"train": tasks[:6], "validation": tasks[6:8], "test": tasks[8:]}
    if tuple(map(len, partitions.values())) != (6, 2, 4):
        raise ValueError("This protocol requires twelve tasks")
    for task in tasks:
        for candidate in task["candidates"]:
            graph = apply_contract(load_graph(copy.deepcopy(candidate)), 99, BLOCK_CONTRACT)
            value = _graph_to_dict(graph)
            value.pop("performance")
            value.pop("label")
            candidate["graph"] = value
            candidate["workflow_input_sha256"] = checksum(value)
    by_id = {t["task_id"]: part for part, values in partitions.items() for t in values}
    schedule = [
        {**r, "partition": by_id[r["task_id"]]} for r in original["schedule"] if r["repeat"] == 0
    ]
    schedule.sort(key=lambda r: ["train", "validation", "test"].index(r["partition"]))
    return {
        "protocol": "audited-python-block-target-training-v1",
        "seed": 20261207,
        "partitions": partitions,
        "schedule": schedule,
        "excluded_task_ids": sorted(excluded),
        "delivery_contract": BLOCK_CONTRACT,
        "repeats": 1,
        "completion_cap_per_agent": 1024,
        "alternate_final_cap": 128,
        "reasoning_effort": "none",
        "temperature": 0.0,
        "campaign_token_limit": 400000,
        "test_timeout_seconds": 10,
        "training_validation_full_workflows": 32,
        "paired_final_calls": 32,
        "maximum_new_calls_before_test_freezing": 160,
        "scope": "Curated audited target TRAINING/VALIDATION cohort: six train, two validation, "
        "four reserved task groups. All IDs excluded from prior source/cohort use. "
        "Only train/validation may be collected here. One full execution at final cap "
        "1024 and one final-only replay at cap 128 per input; prefixes are shared. "
        "The restrictive cap studies resource-constrained delivery, not unconstrained "
        "algorithm quality. No graph-specific/fresh-test claim; no reserved test labels. "
        "Public task, model, runner, prompt grammar, and intermediate cap stay fixed "
        "within each paired comparison. Actual new calls are charged in full.",
    }


def paired_plan(directory, plan, config):
    from scripts.qwen_budget_pairs import request_hash
    from topoflow.experiments.collector import digest, identity, load_graph
    from topoflow.search.runner import MultiAgentRunner

    cases = []
    runner = MultiAgentRunner(config, scorer=lambda _: 0)
    for phase in ["train", "validation"]:
        for task in plan["partitions"][phase]:
            for candidate in task["candidates"]:
                item = next(
                    r
                    for r in plan["schedule"]
                    if r["task_id"] == task["task_id"]
                    and r["topology_id"] == candidate["topology_id"]
                )
                path = directory / "attempts" / f"{identity(item)}.json"
                row = json.loads(path.read_text())
                if row["status"] != "ok" or row["execution"].get("error"):
                    raise ValueError("Complete healthy prefix generation before alternate caps")
                graph = load_graph(copy.deepcopy(candidate))
                node = graph.node_by_id(99)
                outputs = {a["node_id"]: a["output"] for a in row["execution"]["agent_results"]}
                final = next(a for a in row["execution"]["agent_results"] if a["node_id"] == 99)
                if final["truncated"]:
                    raise ValueError("Cannot reconstruct truncated baseline context")
                prompt = runner._build_prompt(
                    node,
                    graph.metadata["task"],
                    [outputs[e.src] for e in graph.edges if e.dst == 99],
                )
                call_path = directory / "calls" / identity(item) / "99.json"
                call = json.loads(call_path.read_text())
                if call["request_sha256"] != request_hash(config, node, prompt, 1024):
                    raise ValueError("Baseline request reconstruction differs")
                cases.append(
                    {
                        "partition": phase,
                        "task_id": task["task_id"],
                        "topology_id": candidate["topology_id"],
                        "workflow": candidate["name"],
                        "graph": candidate["graph"],
                        "prompt": prompt,
                        "baseline_attempt": str(path.relative_to(directory)),
                        "baseline_attempt_sha256": digest(path),
                        "baseline_call_sha256": digest(call_path),
                        "baseline_request_sha256": call["request_sha256"],
                        "new_request_sha256": request_hash(config, node, prompt, 128),
                    }
                )
    random.Random(20261208).shuffle(cases)
    return {
        "protocol": plan["protocol"],
        "final_cap": 128,
        "intermediate_cap": 1024,
        "cases": cases,
    }


def main():
    import requests

    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.qwen_transfer import write_once
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import (
        DurableRunner,
        accounted_tokens,
        collect_phase,
        digest,
        load_graph,
    )
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.training_contracts import contracts
    from topoflow.experiments.transfer import checksum
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/broader_qwen_training_v1")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate_path = ROOT / "results/qwen_code_delivery_development_v2/evaluation.json"
        gate = json.loads(gate_path.read_text())
        if not gate["development_gate_passed"]:
            raise ValueError("Delivery reliability gate failed")
        data_path = ROOT / "data/raw/Coding-AF-train.jsonl"
        if digest(data_path) != "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866":
            raise ValueError("Pinned source data changed")
        rows = [json.loads(s) for s in data_path.read_text().splitlines() if s.strip()]
        excluded = {int(r["task_id"]) for r in rows if r["source"].startswith("mbpp")}
        bindings = {}
        for p in sorted((ROOT / "results").glob("*/cohort_plan.json")):
            if p.parent.resolve() == directory.resolve():
                continue
            j = json.loads(p.read_text())
            excluded.update(
                int(t["task_id"]) for ts in j.get("partitions", {}).values() for t in ts
            )
            bindings[str(p.relative_to(ROOT))] = digest(p)
        for p in sorted((ROOT / "results").glob("published*/predictions_before_validation.json")):
            j = json.loads(p.read_text())
            excluded.update(int(t["task_id"]) for t in j.get("tasks", []))
            bindings[str(p.relative_to(ROOT))] = digest(p)
        fixtures = contracts()
        plan = make_plan(rows, fixtures, excluded)
        plan.update(
            exclusion_source_sha256=bindings,
            source_data_sha256=digest(data_path),
            delivery_gate_sha256=digest(gate_path),
        )
        write_once(directory / "cohort_plan.json", plan)
        write_once(directory / "fixtures.json", fixtures)
        audit_path = ROOT / "artifacts/broader_training_oracle_checks_v1.json"
        checks = json.loads(audit_path.read_text())
        image = image_identity()
        if checks["image"] != image or checks["fixtures_sha256"] != checksum(fixtures):
            raise ValueError("Audited fixtures/runtime differ")
        for tid, f in fixtures.items():
            c = checks["checks"][str(tid)]
            if (
                c["reference"]["passed"] != len(f["test_list"])
                or c["reference"]["total"] != len(f["test_list"])
                or any(v["score"] == 1 for v in c["mutants"].values())
            ):
                raise ValueError("Reference/mutant oracle gate failed")
        write_once(directory / "oracle_checks.json", checks)
        source = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            ROOT / "scripts/isolated_eval.py",
            ROOT / "scripts/qwen_transfer.py",
            ROOT / "scripts/qwen_budget_pairs.py",
        ]
        manifest = {
            "protocol": plan["protocol"],
            "plan_sha256": checksum(plan),
            "fixtures_sha256": checksum(fixtures),
            "evaluator_image": image,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source},
            "oracle_checks_sha256": digest(directory / "oracle_checks.json"),
        }
        write_once(directory / "audit_manifest.json", manifest)
        archive_path = directory / "executed_source.zip"
        if not archive_path.exists():
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for p in source:
                    archive.write(p, str(p.relative_to(ROOT)))
        with zipfile.ZipFile(archive_path) as archive:
            for name, sha in manifest["source_sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                    raise ValueError("Execution source changed")
        if not args.run:
            print(
                json.dumps(
                    {
                        "task_partitions": {k: len(v) for k, v in plan["partitions"].items()},
                        "full_workflows_to_collect": 32,
                        "paired_final_calls": 32,
                        "reserved_test_workflows": 16,
                        "token_limit": 400000,
                    }
                )
            )
            return
        config = load_config(str(ROOT / "config/default.yaml"))
        llm = LLMConfig(
            **{
                k: v
                for k, v in config.llm.model_dump().items()
                if k in LLMConfig.__dataclass_fields__
            }
        )
        llm.max_tokens = 1024
        llm.reasoning_effort = "none"
        llm.temperature = 0.0
        try:
            r = requests.get(
                llm.api_base.rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + llm.api_key},
                timeout=15,
            )
            r.raise_for_status()
            served = [v for v in r.json()["data"] if v["id"] == llm.model.removeprefix("openai/")]
            if len(served) != 1:
                raise ValueError("Model identity ambiguous")
        except Exception:
            raise RuntimeError("Authenticated model preflight failed") from None
        manifest["llm"] = {k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}}
        manifest["endpoint_sha256"] = hashlib.sha256(llm.api_base.encode()).hexdigest()
        manifest["served_model"] = served[0]
        write_once(directory / "manifest.json", manifest)

        def evaluator(output, fixture, image, timeout):
            artifact = python_block_source(output)
            return evaluate_code(
                artifact, fixture["test_list"], image=image, test_timeout=timeout
            ), artifact

        for phase in ["train", "validation"]:
            progress = collect_phase(
                directory=directory,
                plan=plan,
                phase=phase,
                config=llm,
                fixtures=fixtures,
                evaluator=evaluator,
                image=image,
                token_limit=400000,
            )
            if progress["pause_reason"] is not None:
                print(json.dumps(progress, indent=2))
                raise SystemExit(2)
        pairs = paired_plan(directory, plan, llm)
        write_once(directory / "paired_plan.json", pairs)
        llm.max_tokens = 128
        for case in pairs["cases"]:
            key = f"{case['partition']}_{case['task_id']}_{case['workflow']}_r0_final128"
            path = directory / "paired_attempts" / f"{key}.json"
            if path.exists() and json.loads(path.read_text())["status"] == "ok":
                continue
            graph = load_graph(copy.deepcopy(case))
            node = graph.node_by_id(99)
            print(f"Low-cap final: {case['task_id']} {case['workflow']}", flush=True)
            runner = DurableRunner(llm, directory=directory, run_id=key, token_limit=400000)
            response = runner._call_llm(node, case["prompt"])
            output = response.choices[0].message.content or ""
            call_path = directory / "calls" / key / "99.json"
            call = json.loads(call_path.read_text())
            if call["request_sha256"] != case["new_request_sha256"]:
                raise ValueError("Low-cap request differs")
            artifact = python_block_source(output)
            evaluation = evaluate_code(
                artifact, fixtures[case["task_id"]]["test_list"], image=image
            )
            write_json(
                path,
                {
                    "status": "ok",
                    "partition": case["partition"],
                    "task_id": case["task_id"],
                    "topology_id": case["topology_id"],
                    "workflow": case["workflow"],
                    "final_cap": 128,
                    "baseline_attempt_sha256": case["baseline_attempt_sha256"],
                    "artifact": artifact,
                    "evaluation": evaluation,
                    "binary_success": int(evaluation["score"] == 1),
                    "output": output,
                    "call_sha256": digest(call_path),
                },
            )
        baseline = [
            json.loads(p.read_text()) for p in sorted((directory / "attempts").glob("*.json"))
        ]
        lower = [
            json.loads(p.read_text())
            for p in sorted((directory / "paired_attempts").glob("*.json"))
        ]
        if (
            len(baseline) != 32
            or len(lower) != 32
            or any(r["partition"] == "test" for r in baseline + lower)
        ):
            raise ValueError("Training/validation coverage differs or reserved tests were executed")
        spent, unknown = accounted_tokens(directory)
        summary = {
            "protocol": plan["protocol"],
            "scope": plan["scope"],
            "base_workflows": len(baseline),
            "low_cap_finals": len(lower),
            "reserved_test_measurements": 0,
            "actual_tokens": spent,
            "uncertain_calls": unknown,
            "successes_by_final_cap": {
                "1024": sum(r["score"] == 1 for r in baseline),
                "128": sum(r["binary_success"] for r in lower),
            },
            "evidence_sha256": {
                str(p.relative_to(directory)): digest(p)
                for folder in ["attempts", "paired_attempts"]
                for p in sorted((directory / folder).glob("*.json"))
            },
        }
        write_once(directory / "collection_summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
