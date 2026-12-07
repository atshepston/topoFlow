#!/usr/bin/env python3
"""Read-only verification and offline replay of the prospective Qwen transfer study."""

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


def verify(directory, frozen_only=False, replay=False, root=ROOT):
    import numpy as np
    import torch

    from scripts.qwen_transfer import cost_predict
    from topoflow.experiments.collector import accounted_tokens, digest, identity, load_graph
    from topoflow.experiments.transfer import checksum, make_plan, summarize
    from topoflow.predictor.probabilistic import ProbabilityPredictor
    from topoflow.predictor.probability_surrogate import ProbabilitySurrogate

    def read(path):
        return json.loads(path.read_text())

    def require(condition, message):
        if not condition:
            raise ValueError(message)

    torch.set_num_threads(1)
    plan = read(directory / "cohort_plan.json")
    manifest = read(directory / ("audit_manifest.json" if frozen_only else "manifest.json"))
    require(manifest["plan_sha256"] == checksum(plan), "Frozen plan changed")
    fixtures = {int(k): v for k, v in read(directory / "fixtures.json").items()}
    require(manifest["fixtures_sha256"] == checksum(fixtures), "Audited contracts changed")
    with zipfile.ZipFile(directory / "executed_source.zip") as archive:
        for name, sha in manifest["source_sha256"].items():
            require(
                hashlib.sha256(archive.read(name)).hexdigest() == sha, "Executed source changed"
            )
    source = root / "data/raw/Coding-AF-train.jsonl"
    require(digest(source) == plan["source_data_sha256"], "Source dataset changed")
    rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    excluded = {int(r["task_id"]) for r in rows if r["source"].startswith("mbpp")}
    for name, sha in plan["exclusion_source_sha256"].items():
        path = root / name
        require(digest(path) == sha, "Historical exclusion evidence changed")
        previous = read(path)
        for values in previous.get("partitions", {}).values():
            excluded.update(int(t["task_id"]) for t in values)
        excluded.update(int(t["task_id"]) for t in previous.get("tasks", []))
    require(
        excluded == set(plan["excluded_task_ids"]) and not set(fixtures) & excluded,
        "Prospective tasks overlap historical project exposure",
    )
    reconstructed = make_plan(rows, fixtures, excluded, plan["seed"])
    for key, value in reconstructed.items():
        require(plan[key] == value, "Frozen workflow design differs")
    checks_path = directory / "oracle_checks.json"
    checks = read(checks_path)
    require(
        checks["fixtures_sha256"] == checksum(fixtures)
        and checks["image"] == manifest["evaluator_image"],
        "Oracle audit identity differs",
    )
    for tid, fixture in fixtures.items():
        checked = checks["tasks"][str(tid)]
        require(
            checked["reference"]["passed"]
            == checked["reference"]["total"]
            == len(fixture["test_list"]),
            "Reference fails independent oracle",
        )
        require(
            set(checked["mutants"]) == set(fixture["mutants"])
            and all(v["score"] < 1 for v in checked["mutants"].values()),
            "Mutant checks incomplete",
        )
    freeze_path = directory / "predictions_before_validation.json"
    frozen = read(freeze_path)
    require(
        frozen["plan_sha256"] == checksum(plan) and frozen["development_records_sha256"] == {},
        "Target fitting evidence unexpected",
    )
    for name, sha in frozen["files_sha256"].items():
        path = (directory / name).resolve()
        require(
            path.is_relative_to(directory.resolve()) and digest(path) == sha,
            "Frozen model or feature file changed",
        )
    vectors = read(directory / "embeddings.json")
    task_ids = [str(t["task_id"]) for t in plan["partitions"]["test"]]
    graphs = [
        load_graph(copy.deepcopy(c)) for t in plan["partitions"]["test"] for c in t["candidates"]
    ]
    probabilities_replayed = 0
    require(
        {p["family"] for p in frozen["predictors"]}
        == {"gnn", "no_edge_gnn", "pooled", "task_only", "cost_logistic"},
        "Missing controls",
    )
    for policy in frozen["predictors"]:
        checkpoint = directory / policy["checkpoint"]
        require(digest(checkpoint) == policy["checkpoint_sha256"], "Policy checkpoint changed")
        require(set(policy["predictions"]) == set(task_ids), "Incomplete task predictions")
        original = []
        for task in plan["partitions"]["test"]:
            values = policy["predictions"][str(task["task_id"])]
            candidates = task["candidates"]
            require(
                set(values) == {c["topology_id"] for c in candidates}, "Incomplete pool predictions"
            )
            original.extend(values[c["topology_id"]] for c in candidates)
        require(all(np.isfinite(p) and 0 <= p <= 1 for p in original), "Invalid probability")
        if policy["family"] == "cost_logistic":
            actual = cost_predict(read(checkpoint), graphs)
        else:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            members = []
            for i, config in enumerate(saved["member_configs"]):
                model = ProbabilityPredictor(**config)
                prefix = f"models.{i}."
                model.load_state_dict(
                    {
                        k[len(prefix) :]: v
                        for k, v in saved["state_dict"].items()
                        if k.startswith(prefix)
                    }
                )
                members.append(model)
            model = ProbabilitySurrogate(members, vectors)
            with torch.no_grad():
                actual = [float(model(model.prepare_graph(g))[0].item()) for g in graphs]
        require(
            np.allclose(actual, original, atol=1e-7, rtol=1e-6), "Frozen probability replay differs"
        )
        probabilities_replayed += len(original)
    workflows, artifacts = 0, 0
    if not frozen_only:
        require(
            manifest["frozen_rankings_sha256"] == digest(freeze_path)
            and manifest["oracle_checks_sha256"] == digest(checks_path),
            "Live input bindings differ",
        )
        require(
            (directory / "frozen_test_rankings.json").read_bytes() == freeze_path.read_bytes(),
            "Collector executed against different rankings",
        )
        expected = {identity(item): item for item in plan["schedule"]}
        paths = {p.stem: p for p in (directory / "attempts").glob("*.json")}
        require(paths.keys() == expected.keys(), "Workflow coverage incomplete")
        total_tokens = 0
        for key, item in expected.items():
            row = read(paths[key])
            require(
                row["status"] == "ok" and all(row[k] == v for k, v in item.items()),
                "Unfinished or mismatched workflow",
            )
            task = next(t for t in plan["partitions"]["test"] if t["task_id"] == row["task_id"])
            candidate = next(
                c for c in task["candidates"] if c["topology_id"] == row["topology_id"]
            )
            require(row["graph"] == candidate["graph"], "Executed graph differs")
            require(
                row["frozen_rankings_sha256"] == digest(freeze_path), "Measurement rankings differ"
            )
            require(
                row["evaluation"]["total"] == len(fixtures[row["task_id"]]["test_list"])
                and row["score"] == row["evaluation"]["passed"] / row["evaluation"]["total"],
                "Measurement score arithmetic differs",
            )
            calls = [read(p) for p in (directory / "calls" / key).glob("*.json")]
            require(all(c["status"] == "completed" for c in calls), "Uncertain provider call")
            require(
                sum(c["usage"]["total_tokens"] for c in calls) == row["execution"]["total_tokens"],
                "Workflow token accounting differs",
            )
            total_tokens += row["execution"]["total_tokens"]
            if replay:
                from scripts.isolated_eval import evaluate_code

                result = evaluate_code(
                    row["artifact"],
                    fixtures[row["task_id"]]["test_list"],
                    image=manifest["evaluator_image"],
                    test_timeout=plan["test_timeout_seconds"],
                )
                require(result["score"] == row["score"], "Program artifact replay differs")
                artifacts += 1
            workflows += 1
        from scripts.resume_qwen_transfer import effective_budget

        limit = effective_budget(directory, plan, manifest)
        spent, unknown = accounted_tokens(directory)
        require(
            unknown == 0 and total_tokens == spent <= limit,
            "Campaign budget or accounting differs",
        )
        require(
            read(directory / "evaluation.json") == summarize(directory, plan, frozen),
            "Transfer metric or policy arithmetic differs",
        )
    return {
        "fresh_project_task_ids": len(fixtures),
        "probabilities_replayed": probabilities_replayed,
        "completed_workflows_verified": workflows,
        "program_artifacts_replayed": artifacts,
        "provider_calls_made": 0,
        "files_written": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/qwen_probability_transfer_v1"
    )
    parser.add_argument("--frozen-only", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--replay-completed",
        action="store_true",
        help="Replay completed measurements in a paused, incomplete study",
    )
    args = parser.parse_args()
    if args.replay_completed:
        result = verify_completed(args.directory)
    else:
        result = verify(args.directory, args.frozen_only, args.replay)
    print(json.dumps(result, indent=2))


def verify_completed(directory):
    from scripts.isolated_eval import evaluate_code
    from scripts.resume_qwen_transfer import effective_budget
    from topoflow.experiments.collector import accounted_tokens, digest, identity

    result = verify(directory, frozen_only=True)
    plan = json.loads((directory / "cohort_plan.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    fixtures = json.loads((directory / "fixtures.json").read_text())
    ranking_sha = digest(directory / "predictions_before_validation.json")
    if manifest["frozen_rankings_sha256"] != ranking_sha:
        raise ValueError("Live ranking binding differs")
    schedule = {identity(item): item for item in plan["schedule"]}
    partial, completed, charges = 0, 0, 0
    for path in sorted((directory / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        if path.stem not in schedule or any(row[k] != v for k, v in schedule[path.stem].items()):
            raise ValueError("Measurement identity differs")
        task = next(t for t in plan["partitions"]["test"] if t["task_id"] == row["task_id"])
        candidate = next(c for c in task["candidates"] if c["topology_id"] == row["topology_id"])
        if row["graph"] != candidate["graph"] or row["frozen_rankings_sha256"] != ranking_sha:
            raise ValueError("Executed inputs differ")
        calls = [
            json.loads(p.read_text()) for p in (directory / "calls" / path.stem).glob("*.json")
        ]
        if any(c["status"] != "completed" for c in calls):
            raise ValueError("Provider call needs reconciliation")
        charges += sum(c["usage"]["total_tokens"] for c in calls)
        if row["status"] != "ok":
            if row["score"] is not None:
                raise ValueError("Unfinished generation must not become a quality label")
            partial += 1
            continue
        fixture = fixtures[str(row["task_id"])]
        if (
            row["evaluation"]["total"] != len(fixture["test_list"])
            or row["score"] != row["evaluation"]["passed"] / row["evaluation"]["total"]
        ):
            raise ValueError("Completed score arithmetic differs")
        replay = evaluate_code(
            row["artifact"],
            fixture["test_list"],
            image=manifest["evaluator_image"],
            test_timeout=plan["test_timeout_seconds"],
        )
        if replay["score"] != row["score"]:
            raise ValueError("Completed program replay differs")
        completed += 1
    spent, unknown = accounted_tokens(directory)
    limit = effective_budget(directory, plan, manifest)
    if unknown or charges != spent or spent > limit:
        raise ValueError("Partial-study accounting differs or allowance exceeded")
    result.update(
        completed_workflows_verified=completed,
        program_artifacts_replayed=completed,
        unfinished_attempts_without_quality_labels=partial,
        unattempted_workflows=len(schedule) - completed - partial,
        actual_tokens=spent,
        authorized_token_limit=limit,
        measurement_matrix_complete=completed == len(schedule),
    )
    return result


if __name__ == "__main__":
    main()
