"""Task-grouped partitions: workflow variants never cross split boundaries."""

import random

from topoflow.graph.protocol import WorkflowGraph


def task_group(graph: WorkflowGraph) -> str:
    if "task_id" in graph.metadata and "source" in graph.metadata:
        return f"{graph.metadata['source']}:{graph.metadata['task_id']}"
    # Exact task text also groups graphs imported with workflow-specific IDs.
    return graph.metadata.get("task") or graph.task_id


def assert_disjoint(train, test) -> None:
    overlap = {task_group(g) for g in train} & {task_group(g) for g in test}
    if overlap:
        raise ValueError(f"Training/evaluation task overlap: {len(overlap)} groups")


def grouped_split(graphs, seed=42, test_fraction=0.2, validation_fraction=0.2):
    if not (
        0 < test_fraction < 1
        and 0 <= validation_fraction < 1
        and test_fraction + validation_fraction < 1
    ):
        raise ValueError("Invalid split fractions")
    groups = sorted({task_group(g) for g in graphs})
    minimum = 3 if validation_fraction else 2
    if len(groups) < minimum:
        raise ValueError(f"Need at least {minimum} distinct tasks for held-out evaluation")
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(len(groups) * test_fraction))
    n_val = max(1, round(len(groups) * validation_fraction)) if validation_fraction else 0
    if n_test + n_val >= len(groups):
        raise ValueError("Split leaves no training tasks")
    test_ids, val_ids = set(groups[:n_test]), set(groups[n_test : n_test + n_val])
    train, validation, test = [], [], []
    for graph in graphs:
        key = task_group(graph)
        target = test if key in test_ids else validation if key in val_ids else train
        target.append(graph)
    return train, validation, test


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
