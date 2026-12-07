"""Read-only verification of repaired development controls and frozen evidence."""

import json
import math


def verify_development(directory, replay=False, evaluator=None):
    from topoflow.experiments.collector import accounted_tokens, identity, load_graph
    from topoflow.experiments.contract_development import checksum, validate_oracle_checks
    from topoflow.experiments.provenance import SourceArchives, require

    manifest = json.loads((directory / "manifest.json").read_text())
    plan = json.loads((directory / "cohort_plan.json").read_text())
    fixtures = {int(k): v for k, v in json.loads((directory / "fixtures.json").read_text()).items()}
    checks = json.loads((directory / "oracle_checks.json").read_text())
    require(checksum(plan) == manifest["plan_sha256"], "Development plan changed")
    require(checksum(fixtures) == manifest["fixtures_sha256"], "Audited fixtures changed")
    validate_oracle_checks(checks, fixtures, manifest["evaluator_image"])
    require(
        not plan["partitions"]["test"] and not plan["partitions"]["validation"],
        "This is development-only",
    )
    require(
        set(plan["future_holdout_exclusions"]) == set(fixtures),
        "Development tasks must stay excluded",
    )
    candidates = {}
    for task in plan["partitions"]["train"]:
        require(
            task["fixture_sha256"] == checksum(fixtures[task["task_id"]]), "Task contract changed"
        )
        for candidate in task["candidates"]:
            load_graph(candidate)
            require(
                checksum(candidate["graph"]) == candidate["workflow_input_sha256"],
                "Workflow inputs changed",
            )
            candidates[task["task_id"], candidate["topology_id"]] = candidate
        _, full, cut = task["candidates"]
        require(
            full["graph"]["nodes"] == cut["graph"]["nodes"],
            "Edge intervention changed node prompts",
        )
        require(
            full["graph"]["metadata"]["task"] == cut["graph"]["metadata"]["task"],
            "Shared task changed",
        )
        full_edges = {(e["src"], e["dst"]) for e in full["graph"]["edges"]}
        cut_edges = {(e["src"], e["dst"]) for e in cut["graph"]["edges"]}
        require(
            full_edges - cut_edges == {(1, 2)} and not cut_edges - full_edges,
            "Unexpected edge intervention",
        )
    means, rows, replayed = {}, [], 0
    scheduled = {identity(item): item for item in plan["schedule"]}
    paths = {path.stem: path for path in (directory / "attempts").glob("*.json")}
    require(set(paths) == set(scheduled), "Development collection is incomplete")
    json_relays, relay_count, exact_holder_relays = 0, 0, 0
    for key, item in scheduled.items():
        row = json.loads(paths[key].read_text())
        require(
            all(row[field] == value for field, value in item.items()),
            "Measurement identity changed",
        )
        require(row["status"] == "ok", "Development measurement is unfinished")
        require(
            row["graph"] == candidates[row["task_id"], row["topology_id"]]["graph"],
            "Measured graph changed",
        )
        require(
            math.isclose(row["score"], row["evaluation"]["passed"] / row["evaluation"]["total"]),
            "Score/evaluator mismatch",
        )
        require(
            row["evaluation"]["total"] == len(fixtures[row["task_id"]]["test_list"]),
            "Test coverage changed",
        )
        means.setdefault(str(row["task_id"]), {}).setdefault(row["topology"], []).append(
            row["score"]
        )
        rows.append(row)
        for agent in row["execution"]["agent_results"]:
            if agent["node_id"] == 3:
                continue
            relay_count += 1
            text = agent["output"].strip()
            if text.startswith("```") and text.endswith("```"):
                text = "\n".join(text.splitlines()[1:-1])
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                continue
            expected = {0: {"behavior"}, 1: {"contract"}, 2: {"behavior", "contract"}}[
                agent["node_id"]
            ]
            if isinstance(parsed, dict) and set(parsed) == expected:
                json_relays += 1
                if agent["node_id"] in {0, 1}:
                    field = "behavior" if agent["node_id"] == 0 else "contract"
                    exact_holder_relays += parsed[field] == fixtures[row["task_id"]][field]
        if replay:
            if evaluator is None:
                raise ValueError("Supply an isolated evaluator for artifact replay")

            fixture = fixtures[row["task_id"]]
            result = evaluator(
                row["artifact"], fixture["test_list"], image=manifest["evaluator_image"]
            )
            require(result["score"] == row["score"], "Development artifact replay differs")
            replayed += 1
    means = {
        tid: {condition: sum(values) / len(values) for condition, values in groups.items()}
        for tid, groups in means.items()
    }
    summary = json.loads((directory / "summary.json").read_text())
    require(means == summary["task_condition_means"], "Development means differ")
    tokens, unknown = accounted_tokens(directory)
    require(
        unknown == 0 and tokens == summary["actual_tokens"] <= plan["campaign_token_limit"],
        "Usage/cap mismatch",
    )
    require(
        tokens == sum(row["execution"]["total_tokens"] for row in rows),
        "Provider accounting differs",
    )
    rule = plan["success_criterion"]
    broadcast = sum(g["broadcast_chain"] for g in means.values()) / len(means)
    complete = sum(g["routed_complete"] for g in means.values()) / len(means)
    drops = {
        tid: g["routed_complete"] - g["routed_contract_edge_removed"] for tid, g in means.items()
    }
    passed = (
        broadcast >= rule["broadcast_mean_min"]
        and complete >= rule["routed_complete_mean_min"]
        and sum(d >= rule["minimum_mean_drop"] for d in drops.values())
        >= rule["minimum_tasks_with_drop"]
    )
    require(summary["development_gate_passed"] == passed, "Predeclared gate arithmetic differs")
    require(summary["contract_edge_removal_drops"] == drops, "Edge effects differ")
    if plan.get("smoke_only"):
        require(
            not summary["ready_for_fresh_evaluation"], "A single-repeat smoke is not a fresh study"
        )
    selections = {
        name: {} for name in ["reachability_then_prompt_cost", "fewest_edges", "broadcast"]
    }
    for task in plan["partitions"]["train"]:

        def coverage(candidate, output_id=task["output_node_id"]):
            graph = candidate["graph"]
            if graph["metadata"]["topology_name"] == "broadcast_chain":
                return 2
            covered = 0
            for holder in [0, 1]:
                visited, pending = set(), [holder]
                while pending:
                    node = pending.pop()
                    if node in visited:
                        continue
                    visited.add(node)
                    pending.extend(e["dst"] for e in graph["edges"] if e["src"] == node)
                covered += output_id in visited
            return covered

        def cost(candidate):
            return sum(n["token_cost"] for n in candidate["graph"]["nodes"])

        candidates = task["candidates"]
        ranked = {
            "reachability_then_prompt_cost": min(candidates, key=lambda c: (-coverage(c), cost(c))),
            "fewest_edges": min(candidates, key=lambda c: len(c["graph"]["edges"])),
            "broadcast": candidates[0],
        }
        for name, candidate in ranked.items():
            condition = candidate["graph"]["metadata"]["topology_name"]
            selections[name][str(task["task_id"])] = {
                "condition": condition,
                "score": means[str(task["task_id"])][condition],
            }
    SourceArchives(directory.rglob("*.zip")).verify(manifest["source_sha256"])
    return {
        "workflows_verified": len(rows),
        "actual_tokens": tokens,
        "development_gate_passed": passed,
        "ready_for_fresh_evaluation": summary.get("ready_for_fresh_evaluation", False),
        "artifacts_replayed": replayed,
        "json_relays": json_relays,
        "relay_count": relay_count,
        "verbatim_holder_relays": exact_holder_relays,
        "development_policy_controls": {
            name: {
                "mean_test_fraction": sum(t["score"] for t in values.values()) / len(values),
                "tasks": values,
            }
            for name, values in selections.items()
        },
        "provider_calls_made": 0,
        "files_written": 0,
    }
