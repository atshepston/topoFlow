#!/usr/bin/env python3
"""Audit training/validation edge contrasts without scoring test graphs."""

import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def audit_graphs(graphs):
    from topoflow.predictor.models import graph_to_pyg
    from topoflow.predictor.splits import task_group

    tasks, fixed_nodes, exact_inputs = defaultdict(list), defaultdict(list), defaultdict(list)
    for graph in graphs:
        data = graph_to_pyg(graph)
        nodes = sorted((node.node_id, data.x[i].tolist()) for i, node in enumerate(graph.nodes))
        edges = sorted(
            (edge.src, edge.dst, data.edge_attr[i].tolist()) for i, edge in enumerate(graph.edges)
        )
        task = task_group(graph)
        node_key = signature([graph.metadata.get("task"), nodes])
        input_key = signature([task, node_key, edges])
        topology = signature([(src, dst) for src, dst, _ in edges])
        value = (topology, graph.performance)
        tasks[task].append(value)
        fixed_nodes[task, node_key].append(value)
        exact_inputs[input_key].append(graph.performance)
    topology_pairs, informative_pairs = 0, 0
    contrast_tasks, controlled_groups = set(), 0
    for (task, _), values in fixed_nodes.items():
        if len({topology for topology, _ in values}) > 1:
            controlled_groups += 1
        for (left, a), (right, b) in combinations(values, 2):
            if left != right:
                topology_pairs += 1
                if a != b:
                    informative_pairs += 1
                    contrast_tasks.add(task)
    conflicting = [scores for scores in exact_inputs.values() if len(set(scores)) > 1]
    squared_error = 0.0
    for scores in exact_inputs.values():
        mean = sum(scores) / len(scores)
        squared_error += sum((score - mean) ** 2 for score in scores)
    return {
        "graphs": len(graphs),
        "tasks": len(tasks),
        "single_graph_tasks": sum(len(values) == 1 for values in tasks.values()),
        "tasks_with_mixed_outcomes": sum(
            len({score for _, score in values}) > 1 for values in tasks.values()
        ),
        "fixed_node_groups_with_multiple_topologies": controlled_groups,
        "fixed_node_cross_topology_pairs": topology_pairs,
        "fixed_node_cross_topology_pairs_with_different_outcomes": informative_pairs,
        "tasks_with_fixed_node_topology_outcome_contrasts": len(contrast_tasks),
        "conflicting_exact_input_groups": len(conflicting),
        "graphs_in_conflicting_exact_input_groups": sum(map(len, conflicting)),
        "empirical_exact_input_mse_floor": squared_error / len(graphs) if graphs else None,
    }


def main():
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.splits import task_group

    configure_embedder()
    data = ROOT / "data/raw/Coding-AF-train.jsonl"
    expected = "fc84b9b9833bbb8ed3229a7b8adf9cbb588f0fa247e45c214b56bf29386ae866"
    if hashlib.sha256(data.read_bytes()).hexdigest() != expected:
        raise ValueError("Pinned dataset hash mismatch")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    results = []
    for filename in ["predictor_hash.json", "predictor_seed7.json", "predictor_seed21.json"]:
        source = json.loads((ROOT / "artifacts" / filename).read_text())
        result = {"seed": source["seed"], "parts": {}}
        for part in ["train", "validation"]:
            allowed = set(source["split"][part]["tasks"])
            graphs = []
            for index in source["sampled_row_indices"]:
                row = rows[index]
                if f"{row['source']}:{row['task_id']}" in allowed:
                    graphs.append(row_to_graph(row))
            assert {task_group(g) for g in graphs} == allowed
            result["parts"][part] = audit_graphs(graphs)
        results.append(result)
    output = ROOT / "artifacts/conditioning_supervision.json"
    value = {
        "protocol": "training-validation-topology-supervision-audit-v1",
        "data_sha256": expected,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "node_mode": "hash",
        "scope": (
            "Fixed-node contrasts hold task text and node features constant. Pair counts "
            "are dependent descriptive counts, not independent causal observations. "
            "Exact-input conflicts describe this sample only. No test graphs inspected."
        ),
        "splits": results,
    }
    output.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
