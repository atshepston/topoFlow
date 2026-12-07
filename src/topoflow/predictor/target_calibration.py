"""Small target-model calibrators using strictly pre-execution runner features."""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.special import expit, logit

FEATURE_NAMES = (
    "log_nodes",
    "log_edges",
    "log_task_characters",
    "log_system_characters",
    "log_final_system_characters",
    "final_in_degree",
    "final_ancestor_fraction",
    "estimated_final_input_per_completion_token",
    "requests_reflection",
    "requests_code_only",
)


def runner_features(graph, final_node_id, intermediate_cap, final_cap):
    """Use prompt text, declared edges, and configured caps; never responses/usage.

    Context pressure conservatively assumes direct predecessors use their caps.
    It is a pre-execution estimate, not a measured token count or tokenizer output.
    """
    if any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1
        for v in [intermediate_cap, final_cap]
    ):
        raise ValueError("Completion caps must be positive integers")
    if not graph.nodes:
        raise ValueError("Empty workflow")
    final = graph.node_by_id(final_node_id)
    ids = {node.node_id for node in graph.nodes}
    predecessors = {i: set() for i in ids}
    for edge in graph.edges:
        if edge.src not in ids or edge.dst not in ids:
            raise ValueError("Edge references an absent node")
        predecessors[edge.dst].add(edge.src)
    ancestors, pending = set(), list(predecessors[final_node_id])
    while pending:
        i = pending.pop()
        if i == final_node_id:
            raise ValueError("Cycle reaches final node")
        if i not in ancestors:
            ancestors.add(i)
            pending.extend(predecessors[i])
    task = graph.metadata["task"]
    system = final.content or ""
    indegree = len(predecessors[final_node_id])
    pressure = ((len(task) + len(system)) / 4 + indegree * intermediate_cap) / final_cap
    return np.array(
        [
            math.log1p(len(graph.nodes)),
            math.log1p(len(graph.edges)),
            math.log1p(len(task)),
            math.log1p(sum(len(n.content or "") for n in graph.nodes)),
            math.log1p(len(system)),
            indegree,
            len(ancestors) / len(graph.nodes),
            pressure,
            float(bool(re.search(r"reflection|thought process|analy[sz]e", system, re.I))),
            float(bool(re.search(r"no .*prose|only .*code|return no tests", system, re.I))),
        ],
        dtype=np.float64,
    )


def _inputs(probabilities, features):
    p, x = np.asarray(probabilities, dtype=float), np.asarray(features, dtype=float)
    if p.ndim != 1 or x.ndim != 2 or len(p) != len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid calibration inputs")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid source probabilities")
    return p, x


def fit_calibrator(kind, probabilities, features, targets, weights, parameter):
    """Fit only explicitly supplied training rows; return portable JSON parameters."""
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import LogisticRegression

    p, x = _inputs(probabilities, features)
    y, w = np.asarray(targets, dtype=float), np.asarray(weights, dtype=float)
    if (
        len(y) != len(p)
        or y.shape != w.shape
        or y.ndim != 1
        or not len(y)
        or not np.isfinite(y).all()
        or not np.isfinite(w).all()
        or not np.isin(y, [0, 1]).all()
        or (w <= 0).any()
    ):
        raise ValueError("Expected binary training targets and positive trial weights")
    if kind not in {"offset", "runner", "source_runner"} or parameter <= 0:
        raise ValueError("Invalid calibrator recipe")
    if len(set(y)) == 1:
        return {
            "kind": "constant",
            "probability": float((np.dot(w, y) + 1) / (w.sum() + 2)),
            "reason": "single_class_training",
            "input_features": x.shape[1],
        }
    source = logit(np.clip(p, 1e-6, 1 - 1e-6))
    if kind == "offset":

        def objective(offset):
            logits = source + offset
            return float(
                np.average(np.logaddexp(0, logits) - y * logits, weights=w) + parameter * offset**2
            )

        solution = minimize_scalar(objective, bounds=(-8, 8), method="bounded")
        if not solution.success:
            raise ValueError("Offset optimizer did not converge")
        return {
            "kind": kind,
            "offset": float(solution.x),
            "penalty": parameter,
            "input_features": x.shape[1],
        }
    features = np.column_stack([source, x]) if kind == "source_runner" else x
    mean = np.average(features, axis=0, weights=w)
    scale = np.sqrt(np.average((features - mean) ** 2, axis=0, weights=w))
    scale = np.where(scale < 1e-8, 1, scale)
    model = LogisticRegression(C=parameter, max_iter=1000, random_state=20261206)
    model.fit((features - mean) / scale, y, sample_weight=w)
    if model.n_iter_[0] >= 1000:
        raise ValueError("Calibration optimizer reached iteration limit")
    return {
        "kind": kind,
        "C": parameter,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coefficient": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "input_features": x.shape[1],
    }


def predict_calibrator(model, probabilities, features):
    p, x = _inputs(probabilities, features)
    if x.shape[1] != model["input_features"]:
        raise ValueError("Calibration feature dimension differs")
    if model["kind"] == "constant":
        return np.full(len(p), model["probability"])
    source = logit(np.clip(p, 1e-6, 1 - 1e-6))
    if model["kind"] == "offset":
        return expit(source + model["offset"])
    values = np.column_stack([source, x]) if model["kind"] == "source_runner" else x
    return expit(
        ((values - model["mean"]) / model["scale"]) @ np.array(model["coefficient"])
        + model["intercept"]
    )
