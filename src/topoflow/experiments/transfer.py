"""Frozen task/model transfer evaluation: no fitting on prospective outcomes."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict

import numpy as np


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def make_plan(rows, fixtures, exclusions, seed=20261205):
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.combined_dataset import _graph_to_dict
    from topoflow.graph.protocol import Edge
    from topoflow.graph.topology import topological_order, topology_key

    if set(fixtures) & set(exclusions):
        raise ValueError("Prospective task has prior project exposure")
    templates = [next(i for i, r in enumerate(rows) if len(r["nodes"]) == n) for n in [2, 4, 6]]
    tasks, schedule = [], []
    for tid, fixture in sorted(fixtures.items()):
        candidates = []
        choices = [
            ("direct", templates[0], None),
            ("review_chain", templates[1], [(0, 1), (1, 2), (2, 3)]),
            ("review_bypass", templates[1], [(0, 1), (1, 2), (1, 3)]),
            ("ensemble", templates[2], None),
        ]
        for name, index, edges in choices:
            graph = row_to_graph(rows[index])
            if edges is not None:
                if [n.node_id for n in graph.nodes] != list(range(4)):
                    raise ValueError("Unexpected source template node IDs")
                graph.edges = [Edge(a, b, "dependency") for a, b in edges]
            output = topological_order(graph)[-1]
            for node in graph.nodes:
                node.content = (
                    node.content.replace("{problem}", fixture["public_task"])
                    .replace("{solution}", "Use only visible upstream outputs.")
                    .replace("{exec_pass}", "No execution feedback is available.")
                    .replace("{test_fail}", "Hidden tests are withheld.")
                )
                if node.node_id == output:
                    node.content += (
                        "\nSubmit the complete Python implementation in one "
                        "```python code block. Include imports. Return no tests or prose."
                    )
                node.token_cost = len(node.content) / 4
            for node in graph.nodes:
                if node.node_id == output:
                    node.node_id = 99
            for edge in graph.edges:
                if edge.src == output:
                    edge.src = 99
                if edge.dst == output:
                    edge.dst = 99
            graph.task_id = f"audited_qwen_transfer_{tid}"
            graph.metadata = {
                "source": "mbpp_aflow",
                "task_id": tid,
                "task": fixture["public_task"],
                "topology_name": name,
                "contract_version": fixture["contract_version"],
            }
            serialized = _graph_to_dict(graph)
            serialized.pop("label", None)
            serialized.pop("performance", None)
            candidate = {
                "topology_id": topology_key(graph),
                "name": name,
                "graph": serialized,
                "workflow_input_sha256": checksum(serialized),
                "source_template_row": index,
            }
            candidates.append(candidate)
            for repeat in range(2):
                schedule.append(
                    {
                        "partition": "test",
                        "task_id": tid,
                        "topology": name,
                        "topology_id": candidate["topology_id"],
                        "repeat": repeat,
                    }
                )
        if len({c["topology_id"] for c in candidates}) != len(candidates):
            raise ValueError("Candidate topology identity collision")
        tasks.append(
            {
                "task_id": tid,
                "fixture_sha256": checksum(fixture),
                "output_node_id": 99,
                "candidates": candidates,
            }
        )
    random.Random(seed).shuffle(schedule)
    return {
        "protocol": "frozen-probability-qwen-transfer-v1",
        "seed": seed,
        "repeats": 2,
        "partitions": {"train": [], "validation": [], "test": tasks},
        "schedule": schedule,
        "excluded_task_ids": sorted(exclusions),
        "completion_cap_per_agent": 1024,
        "reasoning_effort": "none",
        "temperature": 0.0,
        "test_timeout_seconds": 10,
        "campaign_token_limit": 220000,
        "workflow_runs": len(schedule),
        "agent_calls_upper_bound": sum(
            len(c["graph"]["nodes"]) * 2 for t in tasks for c in t["candidates"]
        ),
        "primary_target": "All hidden assertions pass (binary); partial test fraction secondary",
        "primary_metrics": ["binary_brier", "binary_log_loss", "task_macro_top1", "top2"],
        "probability_tie_tolerance": 1e-6,
        "failure_policy": "Known accounted empty length-limited completions have zero quality; "
        "preserve originals. Unknown/network/evaluator failures stop collection.",
        "scope": "Six curated fresh project task IDs with explicitly extended public contracts, "
        "not original MBPP scores or a random representative sample. Full public task "
        "broadcast at every node. Source operator prompts run through our generic "
        "message runner, without AFlow tool execution or hidden execution feedback. "
        "Workflow-design comparisons vary prompts/size; only the review chain/bypass "
        "pair holds prompts fixed for an edge replacement. Temperature-zero repeats "
        "are not independent tasks. No prospective labels used for fitting/selection.",
    }


def ranked_ids(task, values, seed, tolerance=1e-6):
    ids = [c["topology_id"] for c in task["candidates"]]
    random.Random(seed + task["task_id"]).shuffle(ids)
    ranked = []
    while ids:
        maximum = max(values[i] for i in ids)
        tied = [i for i in ids if maximum - values[i] <= tolerance]
        ranked.extend(tied)
        ids = [i for i in ids if i not in tied]
    return ranked


def summarize(directory, plan, frozen):
    from topoflow.experiments.collector import accounted_tokens, identity

    observed = defaultdict(lambda: defaultdict(list))
    evidence, records = {}, []
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        row = json.loads(path.read_text())
        if row["status"] != "ok":
            raise ValueError("Prospective evaluation is incomplete")
        records.append(row)
        observed[str(item["task_id"])][item["topology_id"]].append(row)
        evidence[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
    policies, probability_metrics = {}, {}
    for policy in frozen["predictors"]:
        probabilities = policy["predictions"]
        errors, losses = [], []
        for row in records:
            p = probabilities[str(row["task_id"])][row["topology_id"]]
            y = float(row["score"] == 1)
            errors.append((y - p) ** 2)
            clipped = np.clip(p, 1e-7, 1 - 1e-7)
            losses.append(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)))
        probability_metrics[policy["family"]] = {
            "binary_brier": float(np.mean(errors)),
            "binary_log_loss": float(np.mean(losses)),
        }
    rankings = {entry["family"]: entry["predictions"] for entry in frozen["predictors"]}
    for name in ["fewest_agents", "estimated_context_cost", "direct"]:
        rankings[name] = {}
        for task in plan["partitions"]["test"]:
            values = {}
            for c in task["candidates"]:
                graph = c["graph"]
                cost = sum(
                    len(n["content"]) / 4 + len(graph["metadata"]["task"]) / 4
                    for n in graph["nodes"]
                ) + 1024 * len(graph["edges"])
                values[c["topology_id"]] = (
                    -len(graph["nodes"])
                    if name == "fewest_agents"
                    else -cost
                    if name == "estimated_context_cost"
                    else float(c["name"] == "direct")
                )
            rankings[name][str(task["task_id"])] = values
    per_task = {}
    for task in plan["partitions"]["test"]:
        tid = str(task["task_id"])
        means = {
            cid: float(np.mean([r["score"] == 1 for r in repeats]))
            for cid, repeats in observed[tid].items()
        }
        per_task[tid] = {
            "binary_candidate_means": means,
            "partial_candidate_means": {
                cid: float(np.mean([r["score"] for r in rs])) for cid, rs in observed[tid].items()
            },
            "random_top1": float(np.mean(list(means.values()))),
            "oracle_top1": max(means.values()),
        }
    for name, predictions in rankings.items():
        selected = {}
        for task in plan["partitions"]["test"]:
            tid = str(task["task_id"])
            ranked = ranked_ids(task, predictions[tid], plan["seed"])
            means = per_task[tid]["binary_candidate_means"]
            selected[tid] = {
                "ranking": ranked,
                "top1": means[ranked[0]],
                "top2_best_measured_mean": max(means[i] for i in ranked[:2]),
                "top1_subset_tokens": sum(
                    r["execution"]["total_tokens"] for r in observed[tid][ranked[0]]
                ),
            }
        policies[name] = {
            "per_task": selected,
            "mean_top1": float(np.mean([v["top1"] for v in selected.values()])),
            "mean_top2": float(np.mean([v["top2_best_measured_mean"] for v in selected.values()])),
            "top1_subset_tokens": sum(v["top1_subset_tokens"] for v in selected.values()),
        }
    spent, unknown = accounted_tokens(directory)
    return {
        "protocol": plan["protocol"],
        "scope": plan["scope"],
        "workflows": len(records),
        "actual_tokens": spent,
        "uncertain_calls": unknown,
        "probability_metrics": probability_metrics,
        "policies": policies,
        "per_task": per_task,
        "tasks_with_candidate_mean_variation": sum(
            len(set(v["binary_candidate_means"].values())) > 1 for v in per_task.values()
        ),
        "random_top1": float(np.mean([v["random_top1"] for v in per_task.values()])),
        "evidence_sha256": evidence,
        "interpretation": "Fresh source-to-Qwen transfer diagnostic with six task clusters. "
        "Policy subset costs are retrospective; actual collection cost is "
        "charged in full. top2 measures best observed candidate mean in the "
        "shortlist, not a deployed oracle choosing correct code. "
        "No adaptation or model reselection on these outcomes.",
    }
