"""Tests for complex tasks module."""

from __future__ import annotations

from topoflow.graph.complex_tasks import (
    COMPLEX_TASKS,
    ComplexTask,
    get_all_complex_task_graphs,
    get_complex_tasks,
    task_to_graph,
)


def test_complex_tasks_count():
    assert len(COMPLEX_TASKS) == 10
    assert all(isinstance(t, ComplexTask) for t in COMPLEX_TASKS)


def test_complex_task_fields():
    for t in COMPLEX_TASKS:
        assert t.task_id
        assert t.description
        assert t.task_type
        assert 1 <= t.complexity <= 5
        assert t.expected_steps >= 1
        assert isinstance(t.success_criteria, list)


def test_complex_task_types():
    types = {t.task_type for t in COMPLEX_TASKS}
    assert "multi-file" in types
    assert "design" in types
    assert "debugging" in types
    assert "optimization" in types
    assert "multi-agent" in types
    assert "security" in types
    assert "data-pipeline" in types


def test_get_complex_tasks_filter():
    all_tasks = get_complex_tasks()
    assert len(all_tasks) == 10

    high = get_complex_tasks(min_complexity=5)
    assert len(high) < len(all_tasks)
    assert all(t.complexity >= 5 for t in high)

    design = get_complex_tasks(task_types=["design"])
    assert len(design) == 2
    assert all(t.task_type == "design" for t in design)


def test_task_to_graph():
    task = COMPLEX_TASKS[0]
    g = task_to_graph(task)
    assert g.num_nodes == 16
    assert g.num_edges == 15  # chain of 16 roles
    assert g.task_id == task.task_id
    assert g.task_domain == task.task_type
    assert g.metadata["complexity"] == task.complexity
    assert g.metadata["task"] == task.description
    assert g.metadata["roles"][0] == "planner"
    assert g.nodes[0].agent_id == "planner"
    assert g.nodes[1].agent_id == "coder"


def test_task_to_graph_num_agents():
    task = COMPLEX_TASKS[0]
    g = task_to_graph(task, num_agents=3)
    assert g.num_nodes == 3
    assert g.nodes[0].agent_id == "planner"
    assert g.nodes[1].agent_id == "coder"
    assert g.nodes[2].agent_id == "reviewer"


def test_get_all_complex_task_graphs():
    graphs = get_all_complex_task_graphs()
    assert len(graphs) == 10
    assert all(g.num_nodes > 0 for g in graphs)


def test_complex_tasks_are_hard():
    """All complex tasks have complexity >= 4 (multi-step)."""
    assert all(t.complexity >= 4 for t in COMPLEX_TASKS)


def test_complex_task_success_criteria():
    """All tasks have measurable success criteria."""
    for t in COMPLEX_TASKS:
        assert len(t.success_criteria) >= 3
