#!/usr/bin/env python3
"""Paired source-only final delivery on all inspected repeat-zero contexts."""

import argparse
import copy
import fcntl
import hashlib
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def prepare(source, config, contract="python-source-only-v1"):
    from scripts.qwen_budget_pairs import prepare as original_contexts
    from scripts.qwen_budget_pairs import request_hash
    from topoflow.experiments.code_delivery import BLOCK_CONTRACT, apply_contract
    from topoflow.experiments.collector import digest, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.combined_dataset import _graph_to_dict

    original = original_contexts(source, config)
    cases = []
    for old in original["cases"]:
        case = copy.deepcopy(old)
        baseline_graph = case["graph"]
        graph = apply_contract(load_graph(copy.deepcopy(case)), case["output_node_id"], contract)
        serialized = _graph_to_dict(graph)
        serialized.pop("performance")
        serialized.pop("label")
        case.update(
            baseline_graph=baseline_graph,
            graph=serialized,
            workflow_input_sha256=checksum(serialized),
            new_request_sha256=request_hash(
                config, graph.node_by_id(case["output_node_id"]), case["prompt"], 1024
            ),
        )
        cases.append(case)
    block = contract == BLOCK_CONTRACT
    plan = {
        "protocol": "paired-python-block-delivery-development-v2"
        if block
        else "paired-python-source-delivery-development-v1",
        "delivery_contract": contract,
        "cases": cases,
        "baseline_repeat": 0,
        "completion_cap": 1024,
        "campaign_token_limit": 80000,
        "original_manifest_sha256": original["original_manifest_sha256"],
        "original_evaluation_sha256": original["original_evaluation_sha256"],
        "original_rankings_sha256": original["original_rankings_sha256"],
        "success_criterion": {
            "minimum_parseable_sources": 23,
            "maximum_regressions": 0,
            "minimum_correct_inputs": 21,
        },
        "scope": "DEVELOPMENT protocol intervention on all 24 inspected inputs, including "
        "all passing baselines. Same saved upstream responses and user messages; "
        "only final system prompt changes at the original 1024-token cap. The named "
        "delivery grammar is required without code repair or retries. This changes "
        "prompt semantics as well as format; it is not a pure transport/topology "
        "effect. No fresh-task or GNN advantage claim. Prefix costs are historical; "
        "actual new final-call charges are reported separately.",
    }
    if block:
        prior = source.parent / "qwen_code_delivery_development_v1/evaluation.json"
        previous = json.loads(prior.read_text())
        plan["prior_raw_delivery_evaluation_sha256"] = digest(prior)
        plan["prior_actual_tokens"] = previous["actual_new_call_tokens"]
        plan["combined_delivery_token_limit"] = 80000
        plan["campaign_token_limit"] = 80000 - previous["actual_new_call_tokens"]
        # Largest prompts first leaves conservative reservation room for late calls.
        cases.sort(
            key=lambda c: (
                len(c["prompt"].encode())
                + len(
                    next(
                        n["content"]
                        for n in c["graph"]["nodes"]
                        if n["node_id"] == c["output_node_id"]
                    ).encode()
                )
            ),
            reverse=True,
        )
    return plan


def main():
    import requests

    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.qwen_transfer import write_once
    from topoflow.experiments.code_delivery import (
        BLOCK_CONTRACT,
        python_block_source,
        python_source,
    )
    from topoflow.experiments.collector import DurableRunner, accounted_tokens, digest, load_graph
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.transfer import checksum
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--contract", choices=["raw", "python_block"], default="raw")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    block = args.contract == "python_block"
    version = 2 if block else 1
    directory = args.output or ROOT / f"results/qwen_code_delivery_development_v{version}"
    source = ROOT / "results/qwen_probability_transfer_v1"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = json.loads((source / "manifest.json").read_text())
        config = load_config(str(ROOT / "config/default.yaml"))
        llm = LLMConfig(
            **{
                k: v
                for k, v in config.llm.model_dump().items()
                if k in LLMConfig.__dataclass_fields__
            }
        )
        if hashlib.sha256(llm.api_base.encode()).hexdigest() != original["llm"]["endpoint_sha256"]:
            raise ValueError("Baseline generation endpoint differs")
        for key, value in original["llm"].items():
            if key != "endpoint_sha256":
                setattr(llm, key, value)
        contract = BLOCK_CONTRACT if block else "python-source-only-v1"
        plan = prepare(source, llm, contract)
        write_once(directory / "plan.json", plan)
        image = image_identity()
        if image != original["evaluator_image"]:
            raise ValueError("Evaluator differs from baseline")
        sources = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            ROOT / "scripts/qwen_budget_pairs.py",
            ROOT / "scripts/qwen_transfer.py",
            ROOT / "scripts/isolated_eval.py",
        ]
        manifest = {
            "protocol": plan["protocol"],
            "plan_sha256": checksum(plan),
            "evaluator_image": image,
            "llm": {k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}},
            "endpoint_sha256": original["llm"]["endpoint_sha256"],
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        }
        write_once(directory / "manifest.json", manifest)
        archive_path = directory / "executed_source.zip"
        if not archive_path.exists():
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for path in sources:
                    archive.write(path, str(path.relative_to(ROOT)))
        with zipfile.ZipFile(archive_path) as archive:
            for name, sha in manifest["source_sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                    raise ValueError("Archived delivery protocol differs")
        if not args.run:
            print(json.dumps({k: v for k, v in plan.items() if k != "cases"}, indent=2))
            return
        try:
            response = requests.get(
                llm.api_base.rstrip("/") + "/models",
                headers={"Authorization": "Bearer " + llm.api_key},
                timeout=15,
            )
            response.raise_for_status()
            matches = [
                v for v in response.json()["data"] if v["id"] == original["served_model"]["id"]
            ]
            if matches != [original["served_model"]]:
                raise ValueError("Served model differs")
        except Exception:
            raise RuntimeError("Authenticated served-model check failed") from None
        fixtures = json.loads((source / "fixtures.json").read_text())
        rows = []
        for case in plan["cases"]:
            suffix = "python_block" if block else "source_only"
            key = f"{case['task_id']}_{case['workflow']}_r0_{suffix}"
            path = directory / "attempts" / f"{key}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if row["status"] == "ok":
                    rows.append(row)
                    continue
            graph = load_graph(copy.deepcopy(case))
            node = graph.node_by_id(case["output_node_id"])
            runner = DurableRunner(
                llm, directory=directory, run_id=key, token_limit=plan["campaign_token_limit"]
            )
            print(f"Source-only delivery: {case['task_id']} {case['workflow']}", flush=True)
            response = runner._call_llm(node, case["prompt"])
            call_path = directory / "calls" / key / f"{node.node_id}.json"
            call = json.loads(call_path.read_text())
            if call["request_sha256"] != case["new_request_sha256"]:
                raise ValueError("Actual delivery request differs from frozen plan")
            output = response.choices[0].message.content or ""
            artifact = python_block_source(output) if block else python_source(output)
            evaluation = evaluate_code(
                artifact, fixtures[str(case["task_id"])]["test_list"], image=image, test_timeout=10
            )
            baseline = json.loads((source / case["baseline_attempt"]).read_text())
            old_final = next(
                a for a in baseline["execution"]["agent_results"] if a["node_id"] == node.node_id
            )
            row = {
                "status": "ok",
                "task_id": case["task_id"],
                "workflow": case["workflow"],
                "topology_id": case["topology_id"],
                "workflow_input_sha256": case["workflow_input_sha256"],
                "baseline_attempt_sha256": case["baseline_attempt_sha256"],
                "baseline_binary_success": int(baseline["score"] == 1),
                "binary_success": int(evaluation["score"] == 1),
                "delivery_valid": artifact is not None,
                "evaluation": evaluation,
                "artifact": artifact,
                "output": output,
                "call_sha256": digest(call_path),
                "new_call_tokens": call["usage"]["total_tokens"],
                "counterfactual_full_workflow_tokens": baseline["execution"]["total_tokens"]
                - old_final["usage"]["total_tokens"]
                + call["usage"]["total_tokens"],
            }
            write_json(path, row)
            rows.append(row)
        spent, unknown = accounted_tokens(directory)
        parseable = sum(r["delivery_valid"] for r in rows)
        correct = sum(r["binary_success"] for r in rows)
        regressions = sum(r["binary_success"] < r["baseline_binary_success"] for r in rows)
        criterion = plan["success_criterion"]
        result = {
            "protocol": plan["protocol"],
            "scope": plan["scope"],
            "paired_inputs": len(rows),
            "parseable_sources": parseable,
            "correct_inputs": correct,
            "baseline_correct_inputs": sum(r["baseline_binary_success"] for r in rows),
            "improved_inputs": sum(
                r["binary_success"] > r["baseline_binary_success"] for r in rows
            ),
            "regressions": regressions,
            "actual_new_call_tokens": spent,
            "uncertain_calls": unknown,
            "development_gate_passed": parseable >= criterion["minimum_parseable_sources"]
            and correct >= criterion["minimum_correct_inputs"]
            and regressions <= criterion["maximum_regressions"],
            "plan_sha256": checksum(plan),
            "attempt_sha256": {
                p.name: digest(p) for p in sorted((directory / "attempts").glob("*.json"))
            },
        }
        write_once(directory / "evaluation.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
