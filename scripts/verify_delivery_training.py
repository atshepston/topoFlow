#!/usr/bin/env python3
"""Read-only delivery-protocol replay and broader-training split verification."""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def verify_delivery(directory, root=ROOT, replay=False):
    from scripts.isolated_eval import evaluate_code
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.experiments.code_delivery import (
        BLOCK_CONTRACT,
        apply_contract,
        python_block_source,
        python_source,
    )
    from topoflow.experiments.collector import accounted_tokens, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.graph.combined_dataset import _graph_to_dict
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig

    plan, manifest, result = (
        read(directory / name) for name in ["plan.json", "manifest.json", "evaluation.json"]
    )
    require(
        checksum(plan) == manifest["plan_sha256"] == result["plan_sha256"], "Delivery plan changed"
    )
    archived_sources(directory, manifest)
    source = root / "results/qwen_probability_transfer_v1"
    for key, name in [
        ("original_manifest_sha256", "manifest.json"),
        ("original_evaluation_sha256", "evaluation.json"),
        ("original_rankings_sha256", "predictions_before_validation.json"),
    ]:
        require(plan[key] == digest(source / name), "Original evidence changed")
    original = read(source / "manifest.json")
    require(
        manifest["endpoint_sha256"] == original["llm"]["endpoint_sha256"]
        and all(value == original["llm"][key] for key, value in manifest["llm"].items()),
        "Delivery changed original model/generation settings",
    )
    source_plan = read(source / "cohort_plan.json")
    expected = {
        (t["task_id"], c["topology_id"])
        for t in source_plan["partitions"]["test"]
        for c in t["candidates"]
    }
    require(
        len(plan["cases"]) == 24
        and {(c["task_id"], c["topology_id"]) for c in plan["cases"]} == expected,
        "Delivery study must cover all original workflow inputs",
    )
    block = plan["delivery_contract"] == BLOCK_CONTRACT
    parser = python_block_source if block else python_source
    fixtures = read(source / "fixtures.json")
    runner = MultiAgentRunner(LLMConfig(), scorer=lambda _: 0)
    valid, correct, prior, regressions, improved, tokens, replayed = 0, 0, 0, 0, 0, 0, 0
    paths = {}
    for case in plan["cases"]:
        baseline_path = source / case["baseline_attempt"]
        baseline = read(baseline_path)
        require(
            digest(baseline_path) == case["baseline_attempt_sha256"] and baseline["repeat"] == 0,
            "Delivery baseline changed",
        )
        require(baseline["graph"] == case["baseline_graph"], "Baseline graph differs")
        old = load_graph(
            {"graph": copy.deepcopy(case["baseline_graph"]), "topology_id": case["topology_id"]}
        )
        expected_graph = apply_contract(old, 99, plan["delivery_contract"])
        serialized = _graph_to_dict(expected_graph)
        serialized.pop("performance")
        serialized.pop("label")
        require(
            serialized == case["graph"] and checksum(serialized) == case["workflow_input_sha256"],
            "Delivery changed more than the final system prompt/public protocol metadata",
        )
        outputs = {a["node_id"]: a["output"] for a in baseline["execution"]["agent_results"]}
        prompt = runner._build_prompt(
            old.node_by_id(99),
            old.metadata["task"],
            [outputs[e.src] for e in old.edges if e.dst == 99],
        )
        require(prompt == case["prompt"], "Upstream user context changed")
        request = {
            "model": manifest["llm"]["model"],
            "endpoint_sha256": manifest["endpoint_sha256"],
            "system": old.node_by_id(99).content,
            "prompt": prompt,
            "max_tokens": 1024,
            "temperature": manifest["llm"]["temperature"],
            "reasoning_effort": manifest["llm"]["reasoning_effort"],
        }
        old_call_path = source / "calls" / baseline_path.stem / "99.json"
        old_call = read(old_call_path)
        require(
            checksum(request) == old_call["request_sha256"] == case["baseline_request_sha256"]
            and digest(old_call_path) == case["baseline_call_sha256"],
            "Original request binding differs",
        )
        request["system"] = expected_graph.node_by_id(99).content
        suffix = "python_block" if block else "source_only"
        key = f"{case['task_id']}_{case['workflow']}_r0_{suffix}"
        path = directory / "attempts" / f"{key}.json"
        call_path = directory / "calls" / key / "99.json"
        row, call = read(path), read(call_path)
        require(
            call["status"] == "completed" and row["status"] == "ok",
            "Unfinished delivery measurement",
        )
        require(
            checksum(request) == case["new_request_sha256"] == call["request_sha256"]
            and digest(call_path) == row["call_sha256"],
            "Delivery request/response changed",
        )
        require(
            manifest["llm"]["max_tokens"] == 1024
            and call["served_model"] == old_call["served_model"],
            "Delivery model or cap differs",
        )
        require(
            row["output"] == call["output"]
            and row["artifact"] == parser(call["output"])
            and row["delivery_valid"] == (row["artifact"] is not None),
            "Delivery parser arithmetic differs",
        )
        ev = row["evaluation"]
        fixture = fixtures[str(case["task_id"])]
        require(
            ev["total"] == len(fixture["test_list"])
            and ev["score"] == ev["passed"] / ev["total"]
            and row["binary_success"] == int(ev["score"] == 1)
            and row["baseline_binary_success"] == int(baseline["score"] == 1),
            "Delivery quality differs",
        )
        usage = call["usage"]["total_tokens"]
        old_final = next(a for a in baseline["execution"]["agent_results"] if a["node_id"] == 99)
        require(
            row["new_call_tokens"] == usage
            and row["counterfactual_full_workflow_tokens"]
            == baseline["execution"]["total_tokens"] - old_final["usage"]["total_tokens"] + usage,
            "Delivery cost accounting differs",
        )
        if replay:
            checked = evaluate_code(
                row["artifact"],
                fixture["test_list"],
                image=manifest["evaluator_image"],
                test_timeout=10,
            )
            require(checked["score"] == ev["score"], "Delivery artifact replay differs")
            replayed += 1
        valid += row["delivery_valid"]
        correct += row["binary_success"]
        prior += row["baseline_binary_success"]
        regressions += row["binary_success"] < row["baseline_binary_success"]
        improved += row["binary_success"] > row["baseline_binary_success"]
        tokens += usage
        paths[path.name] = digest(path)
    spent, unknown = accounted_tokens(directory)
    criterion = plan["success_criterion"]
    passed = (
        valid >= criterion["minimum_parseable_sources"]
        and correct >= criterion["minimum_correct_inputs"]
        and regressions <= criterion["maximum_regressions"]
    )
    require(
        spent == tokens == result["actual_new_call_tokens"] <= plan["campaign_token_limit"]
        and unknown == 0,
        "Delivery budget differs",
    )
    require(
        (valid, correct, prior, regressions, improved, passed)
        == (
            result["parseable_sources"],
            result["correct_inputs"],
            result["baseline_correct_inputs"],
            result["regressions"],
            result["improved_inputs"],
            result["development_gate_passed"],
        ),
        "Delivery gate arithmetic differs",
    )
    require(paths == result["attempt_sha256"], "Delivery outcome coverage changed")
    if block:
        prior_path = root / "results/qwen_code_delivery_development_v1/evaluation.json"
        require(
            digest(prior_path) == plan["prior_raw_delivery_evaluation_sha256"]
            and read(prior_path)["actual_new_call_tokens"] == plan["prior_actual_tokens"]
            and tokens + plan["prior_actual_tokens"] <= plan["combined_delivery_token_limit"],
            "Combined delivery allowance differs",
        )
    return {
        "paired_inputs": 24,
        "artifact_replays": replayed,
        "correct_inputs": correct,
        "parseable_sources": valid,
        "development_gate_passed": passed,
        "actual_new_call_tokens": spent,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def verify_training_plan(directory, root=ROOT):
    from scripts.collect_broader_training import make_plan
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.experiments.transfer import checksum

    plan = read(directory / "cohort_plan.json")
    fixtures = {int(k): v for k, v in read(directory / "fixtures.json").items()}
    manifest = read(directory / "audit_manifest.json")
    checks = read(directory / "oracle_checks.json")
    require(
        manifest["plan_sha256"] == checksum(plan)
        and manifest["fixtures_sha256"] == checksum(fixtures),
        "Training plan or fixtures changed",
    )
    archived_sources(directory, manifest)
    data = root / "data/raw/Coding-AF-train.jsonl"
    require(digest(data) == plan["source_data_sha256"], "Training source data changed")
    rows = [json.loads(s) for s in data.read_text().splitlines() if s.strip()]
    excluded = {int(r["task_id"]) for r in rows if r["source"].startswith("mbpp")}
    for name, sha in plan["exclusion_source_sha256"].items():
        path = root / name
        require(digest(path) == sha, "Prior exposure evidence changed")
        prior = read(path)
        excluded.update(
            int(t["task_id"]) for ts in prior.get("partitions", {}).values() for t in ts
        )
        excluded.update(int(t["task_id"]) for t in prior.get("tasks", []))
    require(
        set(fixtures).isdisjoint(excluded) and excluded == set(plan["excluded_task_ids"]),
        "Training task exposure overlaps",
    )
    rebuilt = make_plan(rows, fixtures, excluded)
    require(all(plan[k] == v for k, v in rebuilt.items()), "Training design differs")
    require(
        checks["fixtures_sha256"] == checksum(fixtures)
        and checks["image"] == manifest["evaluator_image"]
        and manifest["oracle_checks_sha256"] == digest(directory / "oracle_checks.json"),
        "Oracle provenance differs",
    )
    for tid, f in fixtures.items():
        checked = checks["checks"][str(tid)]
        require(
            checked["reference"]["passed"] == checked["reference"]["total"] == len(f["test_list"])
            and set(checked["mutants"]) == set(f["mutants"])
            and all(m["score"] < 1 for m in checked["mutants"].values()),
            "Broader reference/mutant audit failed",
        )
    test_ids = {t["task_id"] for t in plan["partitions"]["test"]}
    for folder in ["attempts", "paired_attempts"]:
        for path in (directory / folder).glob("*.json"):
            row = read(path)
            require(
                row["partition"] != "test" and row["task_id"] not in test_ids,
                "Reserved test labels were collected",
            )
    require(
        not any(p.name.startswith("test_") for p in (directory / "calls").glob("*")),
        "Reserved test calls were issued",
    )
    return {
        "task_partitions": {k: len(v) for k, v in plan["partitions"].items()},
        "oracle_assertions": sum(len(f["test_list"]) for f in fixtures.values()),
        "reserved_test_measurements": 0,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = {}
    for version in [1, 2]:
        p = ROOT / f"results/qwen_code_delivery_development_v{version}"
        if (p / "evaluation.json").exists():
            result[f"delivery_v{version}"] = verify_delivery(p, replay=args.replay)
    p = ROOT / "results/broader_qwen_training_v1"
    if (p / "audit_manifest.json").exists():
        result["broader_training"] = verify_training_plan(p)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
