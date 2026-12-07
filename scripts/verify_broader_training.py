#!/usr/bin/env python3
"""Read-only replay of broader target measurements and selected adapter fits."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def verify_collection(directory, root=ROOT, replay=False):
    from scripts.isolated_eval import evaluate_code
    from scripts.verify_delivery_training import verify_training_plan
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import accounted_tokens, identity, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig

    result = verify_training_plan(directory, root)
    plan, manifest, pairs, summary = (
        read(directory / n)
        for n in [
            "cohort_plan.json",
            "manifest.json",
            "paired_plan.json",
            "collection_summary.json",
        ]
    )
    audit = read(directory / "audit_manifest.json")
    require(all(manifest[k] == v for k, v in audit.items()), "Collection manifest changed")
    require(
        manifest["llm"]["max_tokens"] == 1024
        and manifest["llm"]["temperature"] == 0.0
        and manifest["llm"]["reasoning_effort"] == "none"
        and pairs["final_cap"] == 128
        and pairs["intermediate_cap"] == 1024,
        "Collection model settings or paired caps changed",
    )
    require(
        digest(root / "results/qwen_code_delivery_development_v2/evaluation.json")
        == plan["delivery_gate_sha256"],
        "Delivery gate changed",
    )
    fixtures = read(directory / "fixtures.json")
    runner = MultiAgentRunner(LLMConfig(), scorer=lambda _: 0)
    candidates = {
        (t["task_id"], c["topology_id"]): (part, c)
        for part in ["train", "validation"]
        for t in plan["partitions"][part]
        for c in t["candidates"]
    }
    expected_paths, expected_calls = set(), set()
    successes = {"1024": 0, "128": 0}
    tokens, replays = 0, 0

    def request(node, prompt, cap):
        return checksum(
            dict(
                model=manifest["llm"]["model"],
                endpoint_sha256=manifest["endpoint_sha256"],
                system=node.content,
                prompt=prompt,
                max_tokens=cap,
                temperature=manifest["llm"]["temperature"],
                reasoning_effort=manifest["llm"]["reasoning_effort"],
            )
        )

    def grade(row, output, tid, cap):
        nonlocal replays
        ev = row["evaluation"]
        tests = fixtures[str(tid)]["test_list"]
        require(row["artifact"] == python_block_source(output), "Strict artifact parser differs")
        require(
            ev["total"] == len(tests)
            and 0 <= ev["passed"] <= ev["total"]
            and ev["score"] == ev["passed"] / ev["total"],
            "Target grade arithmetic differs",
        )
        require(
            row.get("binary_success", int(row.get("score") == 1)) == int(ev["score"] == 1),
            "Target binary label differs",
        )
        if "score" in row:
            require(
                row["score"] == ev["score"] and row["execution"]["score"] is None,
                "Execution grade differs",
            )
        if row["artifact"] is None:
            require(ev["passed"] == 0, "Invalid delivery received credit")
        if replay:
            checked = evaluate_code(
                row["artifact"], tests, image=manifest["evaluator_image"], test_timeout=10
            )
            require(
                checked["passed"] == ev["passed"] and checked["total"] == ev["total"],
                "Target artifact replay differs",
            )
            replays += 1
        successes[str(cap)] += int(ev["score"] == 1)

    for item in plan["schedule"]:
        if item["partition"] == "test":
            continue
        key = identity(item)
        relative = f"attempts/{key}.json"
        expected_paths.add(relative)
        row = read(directory / relative)
        part, candidate = candidates[item["task_id"], item["topology_id"]]
        require(
            row["partition"] == part
            and row["task_id"] == item["task_id"]
            and row["topology_id"] == item["topology_id"]
            and row["repeat"] == 0
            and row["status"] == "ok"
            and row["graph"] == candidate["graph"],
            "Baseline task/workflow identity differs",
        )
        graph = load_graph(candidate)
        outputs = {a["node_id"]: a["output"] for a in row["execution"]["agent_results"]}
        require(
            set(outputs) == {n.node_id for n in graph.nodes} and not row["execution"]["error"],
            "Baseline execution incomplete",
        )
        subtotal = 0
        for agent in row["execution"]["agent_results"]:
            node = graph.node_by_id(agent["node_id"])
            prompt = runner._build_prompt(
                node,
                graph.metadata["task"],
                [outputs[e.src] for e in graph.edges if e.dst == node.node_id],
            )
            path = directory / "calls" / key / f"{node.node_id}.json"
            expected_calls.add(path.relative_to(directory).as_posix())
            call = read(path)
            require(
                call["status"] == "completed"
                and not agent["error"]
                and not agent["truncated"]
                and call["request_sha256"] == request(node, prompt, 1024)
                and call["output"] == agent["output"]
                and call["usage"] == agent["usage"],
                "Baseline frozen request/response differs",
            )
            require(
                call["served_model"] == manifest["served_model"]["id"],
                "Served model identity differs",
            )
            subtotal += call["usage"]["total_tokens"]
        require(subtotal == row["execution"]["total_tokens"], "Workflow cost differs")
        tokens += subtotal
        grade(row, outputs[99], item["task_id"], 1024)
    require(
        len(pairs["cases"]) == 32
        and {(c["task_id"], c["topology_id"]) for c in pairs["cases"]} == set(candidates),
        "Paired workflow coverage differs",
    )
    for case in pairs["cases"]:
        part, candidate = candidates[case["task_id"], case["topology_id"]]
        baseline_path = directory / case["baseline_attempt"]
        baseline = read(baseline_path)
        graph = load_graph(candidate)
        outputs = {a["node_id"]: a["output"] for a in baseline["execution"]["agent_results"]}
        node = graph.node_by_id(99)
        prompt = runner._build_prompt(
            node, graph.metadata["task"], [outputs[e.src] for e in graph.edges if e.dst == 99]
        )
        old_call_path = directory / "calls" / baseline_path.stem / "99.json"
        require(
            case["partition"] == part
            and case["graph"] == candidate["graph"]
            and case["prompt"] == prompt
            and digest(baseline_path) == case["baseline_attempt_sha256"]
            and digest(old_call_path) == case["baseline_call_sha256"]
            and request(node, prompt, 1024) == case["baseline_request_sha256"],
            "Paired baseline/context changed",
        )
        key = f"{part}_{case['task_id']}_{case['workflow']}_r0_final128"
        relative = f"paired_attempts/{key}.json"
        expected_paths.add(relative)
        row = read(directory / relative)
        path = directory / "calls" / key / "99.json"
        expected_calls.add(path.relative_to(directory).as_posix())
        call = read(path)
        require(
            call["served_model"] == manifest["served_model"]["id"],
            "Paired served model identity differs",
        )
        require(
            row["status"] == "ok"
            and call["status"] == "completed"
            and row["partition"] == part
            and row["task_id"] == case["task_id"]
            and row["topology_id"] == case["topology_id"]
            and row["final_cap"] == 128
            and row["baseline_attempt_sha256"] == case["baseline_attempt_sha256"]
            and row["call_sha256"] == digest(path)
            and row["output"] == call["output"]
            and request(node, prompt, 128) == case["new_request_sha256"] == call["request_sha256"],
            "Paired request/response changed",
        )
        tokens += call["usage"]["total_tokens"]
        grade(row, row["output"], case["task_id"], 128)
    actual_calls = {
        p.relative_to(directory).as_posix() for p in (directory / "calls").rglob("*.json")
    }
    actual_rows = {
        p.relative_to(directory).as_posix()
        for folder in ["attempts", "paired_attempts"]
        for p in (directory / folder).glob("*.json")
    }
    require(
        actual_calls == expected_calls
        and len(actual_calls) == 160
        and actual_rows == expected_paths == set(summary["evidence_sha256"]),
        "Unaccounted measurements or calls",
    )
    require(
        all(digest(directory / p) == sha for p, sha in summary["evidence_sha256"].items()),
        "Collection evidence changed",
    )
    spent, unknown = accounted_tokens(directory)
    require(
        tokens == spent == summary["actual_tokens"] <= plan["campaign_token_limit"]
        and unknown == summary["uncertain_calls"] == 0
        and successes == summary["successes_by_final_cap"]
        and summary["base_workflows"] == summary["low_cap_finals"] == 32
        and summary["reserved_test_measurements"] == 0,
        "Collection summary differs",
    )
    result.update(
        measurements=64,
        completed_calls=160,
        artifact_replays=replays,
        actual_tokens=spent,
        successes_by_final_cap=successes,
    )
    return result


def verify_adapters(directory, root=ROOT):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    from scripts.benchmark_qwen_calibration import losses
    from scripts.fit_broader_surrogates import training_task_pca
    from scripts.prepare_broader_training import prepare
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.probability_surrogate import load_probability_surrogate
    from topoflow.predictor.target_calibration import (
        fit_calibrator,
        predict_calibrator,
        runner_features,
    )

    protocol = read(directory / "protocol.json")
    archived_sources(directory, protocol)
    data_path = root / "artifacts/broader_qwen_training_data_v1.json"
    data = read(data_path)
    require(
        digest(data_path) == protocol["data_sha256"]
        and data == prepare(root / "results/broader_qwen_training_v1", root),
        "Adapter data changed",
    )
    source = root / "artifacts/probability_development_v1"
    require(
        digest(source / "protocol.json") == protocol["source_predictor_protocol_sha256"]
        and all(
            digest(source / f"{fold}/selection.json") == sha
            for fold, sha in protocol["source_predictor_selections_sha256"].items()
        ),
        "Source models changed",
    )
    train = data["training_graphs"] + data["auxiliary_training_graphs"]
    values = train + data["validation_graphs"]
    n = len(train)
    train_ids, val_ids = list(range(n)), list(range(n, len(values)))
    groups = [f"{v['metadata']['source']}:{v['metadata']['task_id']}" for v in values]
    require(
        sorted(set(groups[:n])) == protocol["training_groups"]
        and sorted(set(groups[n:])) == protocol["validation_groups"]
        and not set(groups[:n]) & set(groups[n:])
        and all(v["metadata"]["task_id"] not in protocol["reserved_test_task_ids"] for v in values),
        "Adapter task partition leakage",
    )
    embeddings = read(directory / "embeddings.json")
    em = read(directory / "embedding_manifest.json")
    source_em = read(source / "embedding_manifest.json")
    require(
        digest(directory / "embeddings.json") == em["sha256"]
        and em["dim"] == 1024
        and em["model"] == source_em["model"]
        and em["hash_fallback"] is False,
        "Embedding provenance differs",
    )
    graphs = [_dict_to_graph(v) for v in values]
    torch.set_num_threads(1)
    probabilities = {}
    for name, policy in protocol["source_policies"].items():
        model = load_probability_surrogate(source, policy, None)
        model.vectors = embeddings
        with torch.no_grad():
            probabilities[name] = np.array(
                [float(model(model.prepare_graph(g))[0].item()) for g in graphs]
            )
    pca, unique = training_task_pca(
        np.stack([embeddings[g.metadata["task"]] for g in graphs]),
        groups,
        train_ids,
        protocol["PCA_components"],
    )
    saved = read(directory / "task_PCA.json")
    require(
        np.allclose(pca.mean_, saved["mean"], atol=1e-12)
        and np.allclose(pca.components_, saved["components"], atol=1e-12)
        and sorted(unique) == saved["training_task_groups"]
        and len(unique) == saved["fit_unique_task_count"],
        "Training-only PCA differs",
    )
    semantic = pca.transform(np.stack([embeddings[g.metadata["task"]] for g in graphs]))
    features = np.stack(
        [
            runner_features(
                g, 99, g.metadata["intermediate_completion_cap"], g.metadata["final_completion_cap"]
            )
            for g in graphs
        ]
    )
    y = np.array([g.performance for g in graphs])
    weights = np.ones(len(graphs))
    predictions, metrics = {}, {}
    caps = [g.metadata["final_completion_cap"] for g in graphs]
    keys = {
        "cap_prior": [str(c) for c in caps],
        "topology_cap_prior": [
            f"{topology_key(g)}:{cap}" for g, cap in zip(graphs, caps, strict=True)
        ],
    }

    def model_file(name):
        stored = read(directory / f"models/{name}.json")
        require(
            stored["protocol_sha256"] == digest(directory / "protocol.json")
            and stored["training_groups"] == protocol["training_groups"]
            and stored["supported_final_caps"] == [128, 1024]
            and stored["delivery_contract"] == "single-python-block-v2",
            "Adapter scope changed",
        )
        return stored["fit"]

    for name, group_keys in keys.items():
        fallback = float((y[:n].sum() + 1) / (n + 2))
        by_key = {}
        for key in set(group_keys[:n]):
            ids = [i for i in train_ids if group_keys[i] == key]
            by_key[key] = float((y[ids].sum() + 1) / (len(ids) + 2))
        require(
            model_file(name) == dict(kind=name, values=by_key, fallback=fallback),
            "Training prior differs",
        )
        p = np.array([by_key.get(group_keys[i], fallback) for i in val_ids])
        predictions[name] = p
        metrics[name] = losses(y[val_ids], p, weights[val_ids])
    trials_checked = 0
    with threadpool_limits(limits=1):
        for name, (kind, family, use_semantic) in protocol["recipes"].items():
            x = np.column_stack([features, semantic]) if use_semantic else features
            trials = read(directory / f"trials/{name}.json")
            require([t["C"] for t in trials] == protocol["C_grid"], "Regularization grid differs")
            for trial in trials:
                fitted = fit_calibrator(
                    kind,
                    probabilities[family][train_ids],
                    x[train_ids],
                    y[train_ids],
                    weights[train_ids],
                    trial["C"],
                )
                p = predict_calibrator(fitted, probabilities[family][val_ids], x[val_ids])

                # Match fitted scaler/coefficients as well as their held-group predictions.
                def close(a, b):
                    if isinstance(a, dict):
                        return a.keys() == b.keys() and all(close(v, b[k]) for k, v in a.items())
                    if isinstance(a, (list, int, float)) and not isinstance(a, bool):
                        return bool(np.allclose(a, b, atol=1e-10, rtol=1e-9))
                    return a == b

                require(
                    close(fitted, trial["model"])
                    and np.allclose(p, trial["probabilities"], atol=1e-10)
                    and close(losses(y[val_ids], p, weights[val_ids]), trial["validation"]),
                    "Target fitting replay differs",
                )
                trials_checked += 1
            selected = min(trials, key=lambda t: (t["validation"]["log_loss"], t["C"]))
            require(
                model_file(name)
                == dict(
                    model=selected["model"],
                    recipe=protocol["recipes"][name],
                    selected_C=selected["C"],
                ),
                "Validation model selection differs",
            )
            predictions[name] = np.array(selected["probabilities"])
            metrics[name] = selected["validation"]
    for name, p in probabilities.items():
        metrics[f"frozen_{name}"] = losses(y[val_ids], p[val_ids], weights[val_ids])
    rows = read(directory / "validation_predictions.json")
    require(len(rows) == len(val_ids), "Validation prediction coverage differs")
    for j, i in enumerate(val_ids):
        row = rows[j]
        require(
            row["input_sha256"] == graphs[i].metadata["input_sha256"]
            and row["task_group"] == groups[i]
            and row["target"] == y[i]
            and row["final_cap"] == caps[i]
            and set(row["probabilities"]) == set(predictions)
            and all(
                np.isclose(row["probabilities"][name], p[j], atol=1e-10)
                for name, p in predictions.items()
            ),
            "Validation predictions changed",
        )
    summary = read(directory / "summary.json")
    require(
        set(metrics) == set(summary["validation"])
        and all(
            np.isclose(value, summary["validation"][name][key], atol=1e-10)
            for name, vals in metrics.items()
            for key, value in vals.items()
        ),
        "Validation metrics differ",
    )
    gate = all(
        metrics["gnn_task_semantic"][k] < metrics[b][k]
        for b in ["cap_prior", "topology_cap_prior", "runner_semantic"]
        for k in ["brier", "log_loss"]
    )
    require(
        gate == summary["prospective_readiness_gate_passed"]
        and summary["training_inputs"] == n == 72
        and summary["validation_inputs"] == len(rows) == 16
        and summary["training_task_groups"] == len(set(groups[:n])) == 12
        and summary["validation_task_groups"] == len(set(groups[n:])) == 2
        and summary["reserved_test_measurements"] == 0,
        "Adapter summary/gate differs",
    )
    return dict(
        training_inputs=n,
        validation_inputs=len(rows),
        fitting_trials_replayed=trials_checked,
        prospective_readiness_gate_passed=gate,
        reserved_test_measurements=0,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = {
        "collection": verify_collection(
            ROOT / "results/broader_qwen_training_v1", replay=args.replay
        ),
        "adapters": verify_adapters(ROOT / "artifacts/broader_target_adapters_v1"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
