"""Strict delivery is separate from historical prompt/evaluation evidence."""

import copy

import pytest

from topoflow.experiments.code_delivery import (
    BLOCK_CONTRACT,
    BLOCK_SYSTEM,
    CONTRACT,
    SYSTEM,
    apply_contract,
    python_block_source,
    python_source,
)
from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def test_new_contract_changes_only_final_prompt_and_public_protocol_metadata():
    graph = WorkflowGraph(
        nodes=[Node(0, "planner", 0, "Plan", 1), Node(99, "coder", 1, "Reflect first", 3)],
        edges=[Edge(0, 99)],
        metadata={"task": "Sort values"},
    )
    before = copy.deepcopy(graph)
    changed = apply_contract(graph, 99)
    assert graph == before
    assert changed.nodes[0] == graph.nodes[0] and changed.edges == graph.edges
    assert changed.node_by_id(99).content == SYSTEM
    assert changed.node_by_id(99).token_cost == len(SYSTEM) / 4
    assert changed.metadata["task"] == graph.metadata["task"]
    assert changed.metadata["delivery_contract"] == CONTRACT


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "# only a comment",
        "```python\ndef f(): return 1\n```",
        "Here is the implementation:\ndef f(): return 1",
        "def f(:",
    ],
)
def test_delivery_does_not_strip_fences_repair_or_accept_prose(text):
    assert python_source(text) is None


def test_delivery_accepts_source_without_grading_or_executing_it():
    # Parsing establishes format only; hidden assertions determine correctness.
    text = "def f():\n    raise RuntimeError('not executed while parsing')"
    assert python_source(text) == text


def test_block_contract_requires_exactly_one_block_and_preserves_raw_contract():
    source = "def f():\n    return 1"
    wrapped = "```python\n" + source + "\n```"
    assert python_block_source(wrapped) == source
    assert python_source(wrapped) is None
    assert python_block_source(source) is None
    assert python_block_source("Explanation\n" + wrapped) is None
    assert python_block_source(wrapped + "\nExplanation") is None
    assert python_block_source(wrapped + "\n" + wrapped) is None
    graph = WorkflowGraph(nodes=[Node(99, "coder", 0, "Old", 1)])
    result = apply_contract(graph, 99, BLOCK_CONTRACT)
    assert result.node_by_id(99).content == BLOCK_SYSTEM
    assert graph.node_by_id(99).content == "Old"


def test_broader_plan_reserves_task_groups_and_excludes_hidden_material():
    from scripts.collect_broader_training import make_plan
    from topoflow.experiments.training_contracts import TASK_IDS, contracts
    from topoflow.experiments.transfer import checksum

    rows = [
        {
            "nodes": {str(i): "Plan" for i in range(n)},
            "edge_index": [[i, i + 1] for i in range(n - 1)],
            "task": "Old",
            "source": "mbpp_aflow",
            "task_id": 1,
            "workflow_id": n,
            "label": 1,
        }
        for n in [2, 4, 6]
    ]
    fixtures = contracts()
    plan = make_plan(rows, fixtures, [])
    assert {k: len(v) for k, v in plan["partitions"].items()} == {
        "train": 6,
        "validation": 2,
        "test": 4,
    }
    assert plan == make_plan(rows, fixtures, [])
    groups = [t["task_id"] for values in plan["partitions"].values() for t in values]
    assert len(set(groups)) == 12 and set(groups) == set(TASK_IDS)
    assert len(plan["schedule"]) == 48 and {r["repeat"] for r in plan["schedule"]} == {0}
    for values in plan["partitions"].values():
        for task in values:
            for c in task["candidates"]:
                assert "performance" not in c["graph"] and "label" not in c["graph"]
                assert c["workflow_input_sha256"] == checksum(c["graph"])
                assert (
                    next(n["content"] for n in c["graph"]["nodes"] if n["node_id"] == 99)
                    == BLOCK_SYSTEM
                )
    assert all("NoneType" not in test for f in fixtures.values() for test in f["test_list"])
    with pytest.raises(ValueError, match="prior project exposure"):
        make_plan(rows, fixtures, [TASK_IDS[0]])


def test_task_pca_excludes_validation_vectors_and_deduplicates_workflows():
    import numpy as np

    from scripts.fit_broader_surrogates import training_task_pca

    groups = ["train_a"] * 4 + ["train_b"] * 4 + ["validation"] * 4
    vectors = np.repeat(np.random.default_rng(7).normal(size=(3, 8)), 4, axis=0)
    fitted, _ = training_task_pca(vectors, groups, list(range(8)), components=1)
    changed = vectors.copy()
    changed[8:] *= 100000
    refitted, _ = training_task_pca(changed, groups, list(range(8)), components=1)
    deduplicated, _ = training_task_pca(vectors, groups, [0, 4], components=1)
    np.testing.assert_allclose(fitted.mean_, refitted.mean_)
    np.testing.assert_allclose(fitted.components_, refitted.components_)
    np.testing.assert_allclose(fitted.components_, deduplicated.components_)
    changed[1] += 1
    with pytest.raises(ValueError, match="inconsistent public task"):
        training_task_pca(changed, groups, list(range(8)), components=1)
