"""Controlled-cohort data boundaries, predictor recipes, and validation selection."""

from __future__ import annotations

import hashlib
import json
import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from topoflow.experiments.budget import aggregate_repeats
from topoflow.experiments.collector import digest, load_graph, records_for_phase
from topoflow.predictor.baselines import PooledNodePredictor, TaskOnlyPredictor
from topoflow.predictor.conditioned import TaskConditionedPredictor
from topoflow.predictor.models import prepare_model_graph
from topoflow.predictor.scaling import ScaledPredictor
from topoflow.predictor.train import _compute_metrics


class FrozenTaskVectors:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, text):
        vector = np.asarray(self.vectors[text], dtype=np.float32)
        if vector.shape != (64,) or not np.isfinite(vector).all():
            raise ValueError("Invalid frozen task vector")
        return vector


def recipes():
    result = []
    for family in ["gnn", "no_edge_gnn", "pooled", "task_only"]:
        for backbone in ["gcn", "gat"] if family in {"gnn", "no_edge_gnn"} else [None]:
            for task in [True] if family == "task_only" else [True, False]:
                for scaling in [False, True] if family == "pooled" else [family != "task_only"]:
                    for decay in [0.0001, 0.01]:
                        result.append(
                            {
                                "family": family,
                                "backbone": backbone,
                                "use_task": task,
                                "scaling": scaling,
                                "weight_decay": decay,
                            }
                        )
    return result


def recipe_key(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]


def make_model(recipe, vectors):
    embedder = FrozenTaskVectors(vectors)
    if recipe["family"] == "task_only":
        model = TaskOnlyPredictor(task_embedder=embedder)
    elif recipe["family"] == "pooled":
        model = PooledNodePredictor(use_task=recipe["use_task"], task_embedder=embedder)
    elif recipe["family"] in {"gnn", "no_edge_gnn"}:
        model = TaskConditionedPredictor(
            backbone=recipe["backbone"],
            use_task=recipe["use_task"],
            use_edges=recipe["family"] == "gnn",
            task_embedder=embedder,
        )
    else:
        raise ValueError("Unknown predictor family")
    return ScaledPredictor(model) if recipe["scaling"] else model


def ensure_test_unexecuted(directory):
    if list((directory / "attempts").glob("test_*.json")) or list(
        (directory / "calls").glob("test_*")
    ):
        raise ValueError("Test collection has started; predictor reselection is forbidden")


def development_data(directory: Path, plan: dict):
    """Load complete measured phases; unmeasured plan defaults never become targets."""
    ensure_test_unexecuted(directory)
    parts, bindings = {}, {}
    for phase in ["train", "validation"]:
        records = records_for_phase(directory, plan, phase)
        candidates = {
            (t["task_id"], c["topology_id"]): c
            for t in plan["partitions"][phase]
            for c in t["candidates"]
        }
        graphs = []
        for path, record in records:
            candidate = candidates[record["task_id"], record["topology_id"]]
            if record["graph"] != candidate["graph"] or record["partition"] != phase:
                raise ValueError("Measured graph differs from the frozen candidate")
            score = record["score"]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Need a finite measured score, never an unmeasured graph label")
            graph = load_graph(deepcopy(candidate))
            graph.performance, graph.label = score, int(score > 0.5)
            graph.metadata["measurement_status"] = "measured"
            graph.metadata["measured_tokens"] = record["execution"]["total_tokens"]
            graphs.append(graph)
            bindings[str(path.relative_to(directory))] = digest(path)
        parts[phase] = sorted(
            aggregate_repeats(graphs),
            key=lambda g: (g.metadata["task_id"], g.metadata["topology_name"]),
        )
    return parts, bindings


@torch.no_grad()
def predict(model, graphs):
    model.eval()
    values = [model(prepare_model_graph(model, graph))[0].item() for graph in graphs]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Nonfinite surrogate prediction")
    return values


def tie_seed(task_id, seed=42):
    return int.from_bytes(hashlib.sha256(f"{seed}:{task_id}".encode()).digest()[:4], "big")


def validation_metrics(graphs, predictions):
    """Choose top-1 workflow quality first; task-macro MSE breaks selection ties."""
    groups = {}
    for graph, score in zip(graphs, predictions, strict=True):
        groups.setdefault(graph.metadata["task_id"], []).append((graph, score))
    selected, regrets, errors = [], [], []
    for task, rows in groups.items():
        rows.sort(key=lambda row: row[0].metadata["topology_name"])
        order = list(range(len(rows)))
        random.Random(tie_seed(task)).shuffle(order)
        best = max(order, key=lambda i: rows[i][1])
        selected.append(rows[best][0].performance)
        regrets.append(max(g.performance for g, _ in rows) - rows[best][0].performance)
        errors.append(np.mean([(g.performance - p) ** 2 for g, p in rows]))
    return {
        "mean_top1_quality": float(np.mean(selected)),
        "mean_top1_regret": float(np.mean(regrets)),
        "task_macro_mse": float(np.mean(errors)),
        "regression": _compute_metrics(
            np.array([g.performance for g in graphs]), np.array(predictions)
        ),
    }


def selection_key(result):
    metrics = result["validation"]
    return (-metrics["mean_top1_quality"], metrics["task_macro_mse"], result["key"])


def static_test_policies(plan, training_records):
    """Freeze simple quality/cost priors using training data and public test inputs."""
    priors = {}
    agents = []
    for _, record in training_records:
        priors.setdefault(record["topology"], []).append(record["score"])
        agents.extend(a for a in record["execution"]["agent_results"] if a["output"])
    visible = float(np.mean([len(a["output"]) / 4 for a in agents]))
    completion = float(np.mean([a["usage"]["completion_tokens"] for a in agents]))
    result = {
        name: {}
        for name in [
            "edge_count",
            "estimated_context_cost",
            "training_topology_prior",
            "base_chain",
        ]
    }
    for task in plan["partitions"]["test"]:
        estimates = {name: {} for name in result}
        for candidate in task["candidates"]:
            graph = load_graph(deepcopy(candidate))
            name, key = graph.metadata["topology_name"], candidate["topology_id"]
            cost = sum(
                len(n.content) / 4 + len(graph.metadata["task"]) / 4 + completion
                for n in graph.nodes
            )
            cost += graph.num_edges * visible
            estimates["edge_count"][key] = -graph.num_edges
            estimates["estimated_context_cost"][key] = -cost
            estimates["training_topology_prior"][key] = float(np.mean(priors[name]))
            estimates["base_chain"][key] = float(name == "chain")
        for name in result:
            result[name][str(task["task_id"])] = estimates[name]
    return result
