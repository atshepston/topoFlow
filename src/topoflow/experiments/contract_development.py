"""Audited, explicitly repaired development contracts and information-routing controls.

These are new versions of previously observed published tasks, never fresh test
data. Reference implementations and tests stay outside workflow prompts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter

from topoflow.graph.combined_dataset import _graph_to_dict
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.graph.topology import topological_order, topology_key


def independent_pair_count(values):
    counts = Counter(values)
    return sum(
        count * (count - 1) // 2 if a == b else count * counts[b, a]
        for (a, b), count in counts.items()
        if a <= b
    )


def independent_divisor_sum(number):
    return sum(
        {d for i in range(1, math.isqrt(number) + 1) if number % i == 0 for d in (i, number // i)}
    )


def independent_string_result(value):
    return "Valid" if value and next(iter(value)) == next(reversed(value)) else "Invalid"


def fixtures():
    """Expected values use independent arithmetic/counter formulations."""
    pair_inputs = [
        list(values)
        for n in range(4)
        for values in itertools.product([(0, 0), (0, 1), (1, 0), (1, 1)], repeat=n)
    ]
    pair_inputs += [
        [(1, 2), (2, 3)],
        [(1, 2), (2, 1), (2, 1)],
        [(5, 6), (1, 2), (6, 5), (9, 2), (6, 5), (2, 1)],
    ]
    definitions = {
        295: {
            "interface": "sum_div(number)",
            "behavior": "For a positive Python integer number (1 <= number <= 1000), "
            "compute the sum of its positive integer divisors.",
            "contract": "Return a Python int. Include BOTH 1 and number itself. Count each "
            "distinct divisor once, including a square root only once. For 1, "
            "return 1. Inputs outside the stated domain are not evaluated.",
            "repair": "Replace the proper-divisor oracle with the literal all-divisors definition.",
            "code": "def sum_div(number):\n"
            "    return sum(i for i in range(1, number + 1) if number % i == 0)\n",
            "test_list": [
                f"result = sum_div({n}); "
                f"assert type(result) is int and result == {independent_divisor_sum(n)}"
                for n in [1, 2, 7, 8, 12, 36, 49, 100, 1000]
            ],
            "mutants": {
                "proper_divisors": "def sum_div(number):\n"
                "    return sum(i for i in range(1, number) if number % i == 0)\n",
                "double_square_root": "def sum_div(number):\n"
                "    return sum(i + number//i for i in range(1, int(number**0.5)+1) "
                "if number%i==0)\n",
            },
        },
        396: {
            "interface": "check_char(string)",
            "behavior": "Determine whether a nonempty Python string has identical first "
            "and last characters. Comparison is case-sensitive and supports Unicode.",
            "contract": "Return the exact Python string 'Valid' when the condition holds, "
            "otherwise 'Invalid'. Empty input returns 'Invalid'. Any single "
            "character returns 'Valid'. This is NOT a palindrome test; interior "
            "characters do not matter. Do not return a Boolean.",
            "repair": "Expose the return format and define empty/Unicode behavior explicitly.",
            "code": "def check_char(string):\n"
            "    return 'Valid' if string and string[0] == string[-1] else 'Invalid'\n",
            "test_list": [
                f"result = check_char({s!r}); "
                f"assert type(result) is str and result == {independent_string_result(s)!r}"
                for s in ["", "a", "abba", "abcd", "abca", "aa", "AbaA", "🙂x🙂", "\nq\n"]
            ],
            "mutants": {
                "boolean_return": "def check_char(string):\n"
                "    return bool(string) and string[0] == string[-1]\n",
                "palindrome": "def check_char(string):\n"
                "    return 'Valid' if string and string == string[::-1] else 'Invalid'\n",
            },
        },
        438: {
            "interface": "count_bidirectional(test_list)",
            "behavior": "Input is a Python list of at most 50 ordered pairs of integers. "
            "Count bidirectional (reversed) tuple pairs. Do not mutate the input.",
            "contract": "Return a Python int counting unordered pairs of DISTINCT indices i < j. "
            "Duplicate entries have multiplicity: each "
            "distinct pair of indices counts separately, not each unique tuple "
            "value. Two occurrences of (a,a) form one pair; an entry cannot pair "
            "with itself. An empty list returns 0. BOTH coordinates must be reversed.",
            "repair": "Fix the reference comparison; define duplicate/self-pair semantics.",
            "code": "def count_bidirectional(test_list):\n"
            "    return sum(1 for i in range(len(test_list)) "
            "for j in range(i+1, len(test_list)) "
            "if test_list[i][0] == test_list[j][1] "
            "and test_list[i][1] == test_list[j][0])\n",
            "test_list": [
                f"values = {values!r}; original = list(values); "
                "result = count_bidirectional(values); "
                f"assert type(result) is int and result == {independent_pair_count(values)} "
                "and values == original"
                for values in pair_inputs
            ],
            "mutants": {
                "one_coordinate_only": "def count_bidirectional(test_list):\n"
                "    return sum(1 for i in range(len(test_list)) "
                "for j in range(i+1,len(test_list)) "
                "if test_list[i][1] == test_list[j][0])\n",
                "unique_values": "def count_bidirectional(test_list):\n"
                "    return len({tuple(sorted((a,b))) "
                "for a,b in test_list if (b,a) in test_list})\n",
            },
        },
    }
    return {tid: dict(value, task_id=tid, test_imports=[]) for tid, value in definitions.items()}


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_oracle_checks(checks, data, image):
    if checks.get("fixtures_sha256") != checksum(data) or checks.get("evaluator_image") != image:
        raise ValueError("Oracle checks belong to another fixture/image version")
    if set(checks.get("tasks", {})) != {str(tid) for tid in data}:
        raise ValueError("Oracle checks do not cover every development task")
    for tid, fixture in data.items():
        row = checks["tasks"][str(tid)]
        total = len(fixture["test_list"])
        reference = row["reference"]
        if (
            reference["status"] != "evaluated"
            or reference["score"] != 1
            or reference["passed"] != total
            or reference["total"] != total
        ):
            raise ValueError("Reference assertions failed; inference is blocked")
        if set(row["mutants"]) != set(fixture["mutants"]):
            raise ValueError("Mutation coverage is incomplete")
        for mutant in row["mutants"].values():
            if (
                mutant["status"] != "evaluated"
                or mutant["total"] != total
                or mutant["passed"] >= total
                or mutant["score"] != mutant["passed"] / total
            ):
                raise ValueError("A declared mutant survived or was not evaluated")


def make_plan(seed=20261204, relay_format="free_text"):
    if relay_format not in {"free_text", "json", "verified_json"}:
        raise ValueError("Unknown relay format")
    version = {"free_text": 2, "json": 3, "verified_json": 4}[relay_format]
    data, tasks, schedule = fixtures(), [], []
    for tid, fixture in data.items():
        public_task = (
            f"Implement the Python interface {fixture['interface']} from the supplied requirements."
        )
        full = fixture["behavior"] + "\n" + fixture["contract"]
        candidates = []
        for condition in ["broadcast_chain", "routed_complete", "routed_contract_edge_removed"]:
            edges = (
                [(0, 1), (1, 2), (2, 3)]
                if condition == "broadcast_chain"
                else [(0, 2), (1, 2), (2, 3)]
            )
            if condition == "routed_contract_edge_removed":
                edges.remove((1, 2))
            prompts = [
                "You hold behavioral requirements. Relay them and propose an approach.\n"
                + fixture["behavior"],
                "You hold the output and boundary contract. Relay it accurately, "
                "including exact return types and multiplicities.\n" + fixture["contract"],
                "Integrate the requirements received from predecessor agents. Relay ALL received "
                "requirements accurately, then propose a complete implementation. "
                "Do not invent missing requirements.",
                "Implement the required interface using the requirements available in predecessor "
                "outputs. Return one complete Python code block with imports. "
                "No tests or prose outside the implementation.",
            ]
            if relay_format != "free_text":
                prompts = [
                    "Relay the following behavior VERBATIM as a JSON object with the single "
                    'key "behavior". Do not write code, add requirements, or choose return types.\n'
                    + fixture["behavior"],
                    "Relay the following contract VERBATIM as a JSON object with the single "
                    'key "contract". Do not write an implementation or substitute a summary.\n'
                    + fixture["contract"],
                    "Merge the received requirement objects into one JSON object with keys "
                    '"behavior" and "contract". Preserve their text verbatim. Use null for '
                    "missing fields; never guess missing rules. Do not write code. The contract "
                    "is authoritative for output types, boundaries, and multiplicity.",
                    "You are the final coder. Implement the interface from the received behavior "
                    "and contract. A null field means those requirements were not delivered; "
                    "use the available information without claiming absent rules were supplied. "
                    "Return one complete Python code block with imports, no tests or prose.",
                ]
            if condition == "broadcast_chain":
                prompts = [p + "\nFull public task contract:\n" + full for p in prompts]
            graph = WorkflowGraph(
                nodes=[
                    Node(i, role, i, prompt, len(prompt) / 4)
                    for i, (role, prompt) in enumerate(
                        zip(["planner", "reviewer", "coordinator", "coder"], prompts, strict=True)
                    )
                ],
                edges=[Edge(a, b, "dependency") for a, b in edges],
                task_id=f"contract_dev_{tid}",
                task_domain="coding",
                metadata={
                    "source": "mbpp_aflow",
                    "task_id": tid,
                    "task": public_task
                    if relay_format == "free_text"
                    else f"Python interface: {fixture['interface']}. Follow your assigned role; "
                    "only the final coder writes an implementation.",
                    "topology_name": condition,
                    "measurement_status": "pending",
                    "contract_protocol": f"audited-development-v{version}",
                    "underlying_published_task_id": tid,
                },
            )
            if relay_format == "verified_json":
                graph.metadata["owned_payloads"] = {
                    "0": {"behavior": fixture["behavior"]},
                    "1": {"contract": fixture["contract"]},
                }
                graph.metadata["public_contract_payload"] = {
                    "behavior": fixture["behavior"],
                    "contract": fixture["contract"],
                }
            topological_order(graph)
            serialized = _graph_to_dict(graph)
            serialized.pop("performance")
            serialized.pop("label")
            candidate = {
                "topology_id": topology_key(graph),
                "graph": serialized,
                "workflow_input_sha256": checksum(serialized),
            }
            candidates.append(candidate)
            for repeat in range(1 if relay_format == "verified_json" else 2):
                schedule.append(
                    {
                        "partition": "train",
                        "task_id": tid,
                        "topology": condition,
                        "topology_id": candidate["topology_id"],
                        "repeat": repeat,
                    }
                )
        tasks.append(
            {
                "task_id": tid,
                "fixture_sha256": checksum(fixture),
                "output_node_id": 3,
                "candidates": candidates,
            }
        )
    random.Random(seed).shuffle(schedule)
    return {
        "protocol": f"audited-routing-development-v{version}",
        "seed": seed,
        "scope": "Development positive/negative controls on previously observed, explicitly "
        "repaired published tasks. Routed visibility differs from normal broadcast. "
        "Reachability is a necessary strong baseline; this cannot establish GNN utility "
        "or fresh-task generalization. No new held-out tasks selected yet.",
        "partitions": {"train": tasks, "validation": [], "test": []},
        "schedule": schedule,
        "repeats": 1 if relay_format == "verified_json" else 2,
        "workflow_runs": len(schedule),
        "agent_calls_upper_bound": 4 * len(schedule),
        "completion_cap_per_agent": 1024,
        "reasoning_effort": "none",
        "temperature": 0.0,
        "test_timeout_seconds": 10,
        "campaign_token_limit": {"free_text": 75000, "json": 40000, "verified_json": 18000}[
            relay_format
        ],
        "smoke_only": relay_format == "verified_json",
        "success_criterion": {
            "broadcast_mean_min": 0.9,
            "routed_complete_mean_min": 0.9,
            "minimum_tasks_with_drop": 2,
            "minimum_mean_drop": 0.25,
        },
        "future_holdout_exclusions": sorted(data),
        "design_expectations": {
            "295": "Redundant-contract negative control: all-divisor semantics are in behavior.",
            "396": "The routed contract supplies the otherwise unspecified return strings.",
            "438": "The routed contract supplies index multiplicity and self-pair semantics.",
        },
        "inference_allowed_only_after": "All reference tests pass and all mutants are rejected.",
    }
