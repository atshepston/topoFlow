#!/usr/bin/env python3
"""Paired final-cap DEVELOPMENT intervention on saved contexts, without rerunning prefixes."""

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


def request_hash(config, node, prompt, cap):
    value = {
        "model": config.model,
        "endpoint_sha256": hashlib.sha256(config.api_base.encode()).hexdigest(),
        "system": node.content,
        "prompt": prompt,
        "max_tokens": cap,
        "temperature": config.temperature,
        "reasoning_effort": config.reasoning_effort,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(source, config):
    from topoflow.experiments.collector import digest, identity, load_graph
    from topoflow.search.context import estimate_prompt_tokens
    from topoflow.search.runner import MultiAgentRunner

    plan = json.loads((source / "cohort_plan.json").read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    runner = MultiAgentRunner(config, scorer=lambda _: 0)
    cases, prompt_total, maximum_reservation = [], 0, 0
    for task in plan["partitions"]["test"]:
        for candidate in task["candidates"]:
            item = next(
                r
                for r in plan["schedule"]
                if r["task_id"] == task["task_id"]
                and r["topology_id"] == candidate["topology_id"]
                and r["repeat"] == 0
            )
            path = source / "attempts" / f"{identity(item)}.json"
            row = json.loads(path.read_text())
            if row["status"] != "ok" or row["execution"].get("error"):
                raise ValueError("Paired study requires completed, unreconciled generation")
            graph = load_graph(copy.deepcopy(candidate))
            final = graph.node_by_id(task["output_node_id"])
            outputs = {a["node_id"]: a["output"] for a in row["execution"]["agent_results"]}
            agent = next(
                a for a in row["execution"]["agent_results"] if a["node_id"] == final.node_id
            )
            if agent["truncated"]:
                raise ValueError(
                    "Cannot reconstruct a context-truncated baseline without its prompt"
                )
            upstream = [outputs[e.src] for e in graph.edges if e.dst == final.node_id]
            prompt = runner._build_prompt(final, graph.metadata["task"], upstream)
            if (
                estimate_prompt_tokens(final.content, graph.metadata["task"], upstream, 2048)
                > 10000
            ):
                raise ValueError("Higher cap would change context truncation")
            call_path = source / "calls" / identity(item) / f"{final.node_id}.json"
            call = json.loads(call_path.read_text())
            if call["request_sha256"] != request_hash(config, final, prompt, 1024):
                raise ValueError("Reconstructed request differs from the original final call")
            prompt_total += call["usage"]["prompt_tokens"]
            maximum_reservation = max(
                maximum_reservation, len(final.content.encode()) + len(prompt.encode()) + 2048 + 512
            )
            cases.append(
                {
                    "task_id": task["task_id"],
                    "topology_id": candidate["topology_id"],
                    "workflow": candidate["name"],
                    "graph": candidate["graph"],
                    "output_node_id": final.node_id,
                    "prompt": prompt,
                    "baseline_attempt": str(path.relative_to(source)),
                    "baseline_attempt_sha256": digest(path),
                    "baseline_call_sha256": digest(call_path),
                    "baseline_request_sha256": call["request_sha256"],
                    "new_request_sha256": request_hash(config, final, prompt, 2048),
                }
            )
    random.Random(20261206).shuffle(cases)
    upper = prompt_total + len(cases) * 2048
    if upper + maximum_reservation > 100000:
        raise ValueError("Predeclared allowance cannot accommodate conservative reservations")
    return {
        "protocol": "paired-final-completion-cap-development-v1",
        "cases": cases,
        "original_manifest_sha256": digest(source / "manifest.json"),
        "original_evaluation_sha256": digest(source / "evaluation.json"),
        "original_rankings_sha256": digest(source / "predictions_before_validation.json"),
        "baseline_repeat": 0,
        "baseline_final_cap": 1024,
        "new_final_cap": 2048,
        "intermediate_cap": 1024,
        "campaign_token_limit": 100000,
        "new_final_calls": len(cases),
        "original_prompt_tokens": prompt_total,
        "new_usage_upper_bound_if_prompt_tokenization_unchanged": upper,
        "runtime_runner_sha256": manifest["source_sha256"]["src/topoflow/search/runner.py"],
        "scope": "Paired DEVELOPMENT sensitivity on all 24 previously inspected workflow inputs. "
        "Repeat 0 chosen uniformly, never selected by success/failure. Original upstream "
        "responses are fixed; only the final completion cap changes. Results condition "
        "on these cached prefixes, not new independent full executions. Original "
        "outcomes remain unchanged. Actual new-call cost is separate from counterfactual "
        "full-prefix-plus-new-final cost. No fresh-task or GNN-superiority claim.",
    }


def main():
    import requests

    from scripts.isolated_eval import evaluate_code, extract_python, image_identity
    from scripts.qwen_transfer import write_once
    from topoflow.experiments.collector import DurableRunner, accounted_tokens, digest, load_graph
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.transfer import checksum
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/qwen_final_budget_development_v1"
    )
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    directory, source = args.output, ROOT / "results/qwen_probability_transfer_v1"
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
            raise ValueError("Generation endpoint differs from the baseline")
        for key, value in original["llm"].items():
            if key != "endpoint_sha256":
                setattr(llm, key, value)
        plan = prepare(source, llm)
        write_once(directory / "plan.json", plan)
        image = image_identity()
        if image != original["evaluator_image"]:
            raise ValueError("Evaluator differs from baseline")
        llm.max_tokens = 2048
        sources = sorted((ROOT / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            ROOT / "scripts/isolated_eval.py",
            ROOT / "scripts/qwen_transfer.py",
        ]
        manifest = {
            "protocol": plan["protocol"],
            "plan_sha256": checksum(plan),
            "evaluator_image": image,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
            "llm": {k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}},
            "endpoint_sha256": original["llm"]["endpoint_sha256"],
        }
        if digest(ROOT / "src/topoflow/search/runner.py") != plan["runtime_runner_sha256"]:
            raise ValueError("Runner differs from original execution")
        write_once(directory / "manifest.json", manifest)
        archive_path = directory / "executed_source.zip"
        if not archive_path.exists():
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for p in sources:
                    archive.write(p, str(p.relative_to(ROOT)))
        with zipfile.ZipFile(archive_path) as archive:
            for name, sha in manifest["source_sha256"].items():
                if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                    raise ValueError("Paired execution source archive changed")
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
            advertised = [
                v for v in response.json()["data"] if v["id"] == original["served_model"]["id"]
            ]
            if advertised != [original["served_model"]]:
                raise ValueError("Advertised model differs")
        except Exception:
            raise RuntimeError("Authenticated served-model check failed") from None
        fixtures = json.loads((source / "fixtures.json").read_text())
        rows = []
        for case in plan["cases"]:
            key = f"{case['task_id']}_{case['workflow']}_r0_final2048"
            path = directory / "attempts" / f"{key}.json"
            if path.exists():
                record = json.loads(path.read_text())
                if record["status"] == "ok":
                    rows.append(record)
                    continue
            graph = load_graph(copy.deepcopy(case))
            node = graph.node_by_id(case["output_node_id"])
            runner = DurableRunner(llm, directory=directory, run_id=key, token_limit=100000)
            print(f"Paired final: {case['task_id']} {case['workflow']}", flush=True)
            response = runner._call_llm(node, case["prompt"])
            call_path = directory / "calls" / key / f"{node.node_id}.json"
            call = json.loads(call_path.read_text())
            if call["request_sha256"] != case["new_request_sha256"]:
                raise ValueError("Intervention request differs from frozen plan")
            output = response.choices[0].message.content or ""
            artifact = extract_python(output)
            evaluation = evaluate_code(
                artifact, fixtures[str(case["task_id"])]["test_list"], image=image, test_timeout=10
            )
            baseline = json.loads((source / case["baseline_attempt"]).read_text())
            old_final = next(
                a for a in baseline["execution"]["agent_results"] if a["node_id"] == node.node_id
            )
            record = {
                "status": "ok",
                "task_id": case["task_id"],
                "workflow": case["workflow"],
                "topology_id": case["topology_id"],
                "new_final_cap": 2048,
                "baseline_attempt_sha256": case["baseline_attempt_sha256"],
                "baseline_binary_success": int(baseline["score"] == 1),
                "binary_success": int(evaluation["score"] == 1),
                "evaluation": evaluation,
                "artifact": artifact,
                "output": output,
                "call_sha256": digest(call_path),
                "new_call_tokens": call["usage"]["total_tokens"],
                "counterfactual_full_workflow_tokens": baseline["execution"]["total_tokens"]
                - old_final["usage"]["total_tokens"]
                + call["usage"]["total_tokens"],
            }
            write_json(path, record)
            rows.append(record)
        total, unknown = accounted_tokens(directory)
        result = {
            "protocol": plan["protocol"],
            "scope": plan["scope"],
            "paired_inputs": len(rows),
            "baseline_successes": sum(r["baseline_binary_success"] for r in rows),
            "new_successes": sum(r["binary_success"] for r in rows),
            "improved_inputs": sum(
                r["binary_success"] > r["baseline_binary_success"] for r in rows
            ),
            "worsened_inputs": sum(
                r["binary_success"] < r["baseline_binary_success"] for r in rows
            ),
            "actual_new_call_tokens": total,
            "uncertain_calls": unknown,
            "plan_sha256": checksum(plan),
            "attempt_sha256": {
                p.name: digest(p) for p in sorted((directory / "attempts").glob("*.json"))
            },
        }
        write_once(directory / "evaluation.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
