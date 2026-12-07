#!/usr/bin/env python3
"""Read-only paired-budget and nested-calibration development verification."""

import argparse
import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def close(a, b):
    import numpy as np

    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return isinstance(b, (int, float)) and bool(np.isclose(a, b, rtol=1e-7, atol=1e-9))
    return a == b


def archived_sources(directory, manifest):
    with zipfile.ZipFile(directory / "executed_source.zip") as archive:
        for name, sha in manifest["source_sha256"].items():
            require(
                hashlib.sha256(archive.read(name)).hexdigest() == sha, "Archived source changed"
            )


def verify_pairs(root=ROOT, replay=False):
    from scripts.isolated_eval import evaluate_code, extract_python
    from topoflow.experiments.collector import accounted_tokens, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig

    directory = root / "results/qwen_final_budget_development_v1"
    source = root / "results/qwen_probability_transfer_v1"
    plan, manifest, result = (
        read(directory / name) for name in ["plan.json", "manifest.json", "evaluation.json"]
    )
    require(
        checksum(plan) == manifest["plan_sha256"] == result["plan_sha256"], "Paired plan changed"
    )
    archived_sources(directory, manifest)
    for key, name in [
        ("original_manifest_sha256", "manifest.json"),
        ("original_evaluation_sha256", "evaluation.json"),
        ("original_rankings_sha256", "predictions_before_validation.json"),
    ]:
        require(plan[key] == digest(source / name), "Original frozen evidence changed")
    original = read(source / "manifest.json")
    source_plan = read(source / "cohort_plan.json")
    expected = {
        (t["task_id"], c["topology_id"])
        for t in source_plan["partitions"]["test"]
        for c in t["candidates"]
    }
    require(
        len(plan["cases"]) == 24
        and {(c["task_id"], c["topology_id"]) for c in plan["cases"]} == expected,
        "Paired study must cover every baseline workflow, not only failures",
    )
    require(
        plan["baseline_repeat"] == 0
        and plan["baseline_final_cap"] == 1024
        and plan["new_final_cap"] == 2048
        and plan["intermediate_cap"] == 1024,
        "Unexpected paired generation intervention",
    )
    require(
        manifest["llm"]["max_tokens"] == 2048
        and manifest["endpoint_sha256"] == original["llm"]["endpoint_sha256"],
        "Generation binding differs",
    )
    for key, value in manifest["llm"].items():
        if key != "max_tokens":
            require(value == original["llm"][key], "More than the final completion cap changed")
    runner = MultiAgentRunner(LLMConfig(), scorer=lambda _: 0)
    fixtures = read(source / "fixtures.json")
    before, after, improved, worsened, total, replayed = 0, 0, 0, 0, 0, 0
    paths = {}
    for case in plan["cases"]:
        baseline_path = source / case["baseline_attempt"]
        require(digest(baseline_path) == case["baseline_attempt_sha256"], "Paired baseline changed")
        baseline = read(baseline_path)
        require(baseline["repeat"] == 0, "Baseline replicate selection differs")
        require(
            baseline["graph"] == case["graph"]
            and baseline["task_id"] == case["task_id"]
            and baseline["topology_id"] == case["topology_id"],
            "Paired workflow inputs differ",
        )
        graph = load_graph(copy.deepcopy(case))
        node = graph.node_by_id(case["output_node_id"])
        outputs = {a["node_id"]: a["output"] for a in baseline["execution"]["agent_results"]}
        prompt = runner._build_prompt(
            node,
            graph.metadata["task"],
            [outputs[e.src] for e in graph.edges if e.dst == node.node_id],
        )
        require(prompt == case["prompt"], "Cached-prefix context differs")
        request = {
            "model": manifest["llm"]["model"],
            "endpoint_sha256": manifest["endpoint_sha256"],
            "system": node.content,
            "prompt": prompt,
            "temperature": manifest["llm"]["temperature"],
            "reasoning_effort": manifest["llm"]["reasoning_effort"],
            "max_tokens": 1024,
        }
        require(
            checksum(request) == case["baseline_request_sha256"],
            "Baseline request reconstruction differs",
        )
        baseline_call_path = source / "calls" / baseline_path.stem / f"{node.node_id}.json"
        require(
            digest(baseline_call_path) == case["baseline_call_sha256"],
            "Baseline final response changed",
        )
        baseline_call = read(baseline_call_path)
        require(
            checksum(request) == baseline_call["request_sha256"],
            "Reconstructed baseline request does not bind its actual response",
        )
        request["max_tokens"] = 2048
        key = f"{case['task_id']}_{case['workflow']}_r0_final2048"
        call_path = directory / "calls" / key / f"{node.node_id}.json"
        path = directory / "attempts" / f"{key}.json"
        call, row = read(call_path), read(path)
        require(
            checksum(request) == case["new_request_sha256"] == call["request_sha256"],
            "Paired request differs",
        )
        require(
            call["served_model"] == baseline_call["served_model"],
            "Paired served-model identity differs",
        )
        require(
            call["status"] == "completed"
            and row["status"] == "ok"
            and digest(call_path) == row["call_sha256"],
            "Unfinished or changed paired response",
        )
        require(
            row["baseline_attempt_sha256"] == case["baseline_attempt_sha256"],
            "Outcome baseline differs",
        )
        require(
            row["output"] == call["output"] and row["artifact"] == extract_python(call["output"]),
            "Artifact extraction differs",
        )
        evaluation = row["evaluation"]
        require(
            evaluation["total"] == len(fixtures[str(case["task_id"])]["test_list"])
            and evaluation["score"] == evaluation["passed"] / evaluation["total"],
            "Paired score differs",
        )
        require(
            row["baseline_binary_success"] == int(baseline["score"] == 1)
            and row["binary_success"] == int(evaluation["score"] == 1),
            "Binary target differs",
        )
        old_final = next(
            a for a in baseline["execution"]["agent_results"] if a["node_id"] == node.node_id
        )
        usage = call["usage"]["total_tokens"]
        require(
            usage == row["new_call_tokens"]
            and row["counterfactual_full_workflow_tokens"]
            == baseline["execution"]["total_tokens"] - old_final["usage"]["total_tokens"] + usage,
            "Paired/counterfactual cost accounting differs",
        )
        if replay:
            checked = evaluate_code(
                row["artifact"],
                fixtures[str(case["task_id"])]["test_list"],
                image=manifest["evaluator_image"],
                test_timeout=10,
            )
            require(checked["score"] == evaluation["score"], "Paired artifact replay differs")
            replayed += 1
        before += row["baseline_binary_success"]
        after += row["binary_success"]
        improved += row["binary_success"] > row["baseline_binary_success"]
        worsened += row["binary_success"] < row["baseline_binary_success"]
        total += usage
        paths[path.name] = digest(path)
    require(paths == result["attempt_sha256"], "Paired outcome coverage changed")
    spent, unknown = accounted_tokens(directory)
    require(
        unknown == 0
        and spent == total == result["actual_new_call_tokens"] <= plan["campaign_token_limit"],
        "Paired token ledger/allowance differs",
    )
    require(
        (before, after, improved, worsened)
        == (
            result["baseline_successes"],
            result["new_successes"],
            result["improved_inputs"],
            result["worsened_inputs"],
        ),
        "Paired outcome arithmetic differs",
    )
    return {
        "paired_inputs": 24,
        "artifact_replays": replayed,
        "actual_new_call_tokens": spent,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def verify_calibration(directory, root=ROOT):
    import numpy as np
    from threadpoolctl import threadpool_limits

    from scripts.benchmark_qwen_calibration import (
        assess,
        fit_recipe,
        load_inputs,
        predict_recipe,
        select,
    )

    protocol = read(directory / "protocol.json")
    archived_sources(directory, protocol)
    for name, sha in protocol["input_sha256"].items():
        require(digest(root / name) == sha, "Calibration development input changed")
    paired = protocol["protocol"] == "qwen-budget-calibration-development-v2"
    require(
        paired or protocol["protocol"] == "qwen-target-calibration-development-v1",
        "Unknown calibration study",
    )
    data, plan, support = load_inputs(root, paired_budget=paired)
    require(support == protocol["supported_configuration"], "Calibration applicability changed")
    groups = sorted(set(data["groups"]))
    require(
        len(groups) == 6 and "DEVELOPMENT ONLY" in protocol["scope"], "Unsupported fresh-data claim"
    )
    predictions = {name: np.full(len(data["y"]), np.nan) for name in protocol["recipes"]}
    with threadpool_limits(limits=1):
        for outer, group in enumerate(groups):
            training_groups = set(groups) - {group}
            train = [i for i, g in enumerate(data["groups"]) if g in training_groups]
            test = [i for i, g in enumerate(data["groups"]) if g == group]
            for name, recipe in protocol["recipes"].items():
                saved = read(directory / f"fold{outer}/{name}.json")
                require(
                    saved["assessment_group"] == group
                    and saved["training_groups"] == sorted(training_groups),
                    "Task leakage in outer calibration fold",
                )
                parameter, trials = select(recipe, training_groups, data)
                require(
                    parameter == saved["selected_parameter"]
                    and close(trials, saved["inner_trials"]),
                    "Inner task-only selection differs",
                )
                fitted = fit_recipe(recipe, parameter, train, data)
                require(
                    close(fitted, saved["model"]), "Training-only calibration parameters differ"
                )
                values = predict_recipe(recipe, saved["model"], test, data)
                require(
                    [r["input_sha256"] for r in saved["predictions"]]
                    == [data["input_sha256"][i] for i in test]
                    and np.allclose(
                        values, [r["probability"] for r in saved["predictions"]], atol=1e-9
                    ),
                    "Excluded-task prediction replay differs",
                )
                predictions[name][test] = values
        summary = read(directory / "summary.json")
        expected = {name: assess(p, data, plan) for name, p in predictions.items()}
        expected.update({f"frozen_{name}": assess(p, data, plan) for name, p in data["p"].items()})
        require(close(expected, summary["models"]), "Calibration metric arithmetic differs")
        records = read(directory / "assessment_predictions.json")
        require(
            [r["input_sha256"] for r in records] == data["input_sha256"],
            "Assessment row coverage differs",
        )
        for i, row in enumerate(records):
            require(
                row["group"] == data["groups"][i]
                and row["target"] == data["y"][i]
                and row["trials"] == data["weights"][i]
                and all(
                    np.isclose(row["predictions"][name], p[i]) for name, p in predictions.items()
                ),
                "Calibration assessment record differs",
            )
        for name, recipe in protocol["recipes"].items():
            saved = read(directory / f"full_development_fits/{name}.json")
            parameter, trials = select(recipe, set(groups), data)
            require(
                saved["protocol_sha256"] == digest(directory / "protocol.json")
                and saved["training_groups"] == groups
                and saved["supported_configuration"] == support
                and saved["recipe"] == recipe
                and saved["feature_names"] == protocol["feature_names"]
                and saved["selected_parameter"] == parameter
                and close(saved["selection_trials"], trials)
                and close(
                    saved["model"], fit_recipe(recipe, parameter, list(range(len(data["y"]))), data)
                ),
                "Full-development fit provenance differs",
            )
    return {
        "task_groups": len(groups),
        "assessment_inputs": len(records),
        "calibrator_families": len(predictions),
        "nested_selection_and_fits_replayed": True,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Also execute paired artifacts in the isolated evaluator",
    )
    args = parser.parse_args()
    result = {}
    pairs = ROOT / "results/qwen_final_budget_development_v1/evaluation.json"
    if pairs.exists():
        result["budget_pairs"] = verify_pairs(replay=args.replay)
    for name in ["qwen_calibration_development_v1", "qwen_budget_calibration_development_v2"]:
        directory = ROOT / "artifacts" / name
        if (directory / "summary.json").exists():
            result[name] = verify_calibration(directory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
