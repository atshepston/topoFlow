"""Regression checks for leakage, invalid workflows, and noisy measurements."""

import pytest

from topoflow.experiments.topology_gen import generate_topologies
from topoflow.graph.protocol import Edge, Node, WorkflowGraph
from topoflow.graph.topology import topological_order, topology_key
from topoflow.predictor.splits import assert_disjoint, grouped_split, task_group
from topoflow.search.candidates import generate_all_candidates


def graph(task="task", ids=(10, 30, 50)):
    return WorkflowGraph(
        nodes=[Node(i, "coder", j, "role", 0) for j, i in enumerate(ids)],
        edges=[Edge(ids[0], ids[1]), Edge(ids[1], ids[2])],
        task_id=task,
        metadata={"task": task},
    )


def test_candidates_preserve_dag_and_noncontiguous_node_ids():
    original = graph()
    candidates = generate_all_candidates(original)
    assert len(candidates) == 3  # one forward addition, two removals
    assert all(len(topological_order(c.graph)) == 3 for c in candidates)
    assert original.num_edges == 2
    assert {(c.edge.src, c.edge.dst) for c in candidates} == {(10, 50), (10, 30), (30, 50)}


def test_cycles_rejected_before_execution():
    original = graph()
    original.edges.append(Edge(50, 10))
    with pytest.raises(ValueError, match="DAG"):
        topological_order(original)
    with pytest.raises(ValueError, match="DAG"):
        generate_all_candidates(original)


def test_topology_generation_deduplicates_base_chain_and_honors_random_count():
    topologies = generate_topologies(graph(), num_random=0)
    assert len({topology_key(g) for g in topologies}) == len(topologies)
    assert topologies[0].metadata["topology_name"] == "base"
    assert all(not g.metadata["topology_name"].startswith("random") for g in topologies)
    for g in topologies:
        topological_order(g)


def test_grouped_split_keeps_workflow_variants_together_and_is_repeatable():
    graphs = [graph(f"task_{i}") for i in range(10) for _ in range(3)]
    splits = grouped_split(graphs, seed=7)
    assert [len(part) for part in splits] == [18, 6, 6]
    assert [[task_group(g) for g in part] for part in splits] == [
        [task_group(g) for g in part] for part in grouped_split(graphs, seed=7)
    ]
    assert_disjoint(splits[0], splits[1] + splits[2])
    assert_disjoint(splits[1], splits[2])
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(graphs[:1], graphs[:1])


def test_flora_task_identity_ignores_workflow_id():
    first, second = graph("workflow_1"), graph("workflow_2")
    for g in [first, second]:
        g.metadata.update(source="mbpp", task_id=12)
    assert task_group(first) == task_group(second)


def test_too_few_tasks_fails_instead_of_training_set_evaluation():
    with pytest.raises(ValueError, match="distinct tasks"):
        grouped_split([graph(), graph()])


def test_budget_comparison_exact_random_distribution_and_fixed_budget():
    from topoflow.experiments.budget import budget_comparison

    candidates = [graph() for _ in range(3)]
    candidates[0].metadata["topology_name"] = "base"
    candidates[0].performance = 0.2
    candidates[1].edges = [Edge(10, 50)]
    candidates[1].performance = 0.5
    candidates[2].edges = []
    candidates[2].performance = 0.8
    result = budget_comparison(candidates, [0.1, 0.2, 0.3], k_values=[1, 3])
    first = result["curves"]["1"]
    assert first["gnn"]["best_score"] == 0.8
    assert first["gnn"]["workflow_validations"] == 1
    assert first["random"]["expected_best_score"] == pytest.approx(0.5)
    assert first["random"]["exact"]
    assert first["random"]["draws"] == 3
    assert result["cost_heuristic_unique_scores"] == 1
    assert result["curves"]["3"]["random"]["expected_regret"] == 0


def test_duplicate_scores_aggregate_without_counting_as_unique_candidates():
    from topoflow.experiments.budget import aggregate_repeats, budget_comparison

    first, second = graph(), graph()
    first.performance, second.performance = 0.4, 0.8
    aggregated = aggregate_repeats([first, second])
    assert len(aggregated) == 1
    assert aggregated[0].performance == pytest.approx(0.6)
    assert aggregated[0].metadata["replicate_scores"] == [0.4, 0.8]
    with pytest.raises(ValueError, match="Aggregate"):
        budget_comparison([first, second], [0.1, 0.2])


def test_judge_rejects_invalid_scores_and_preserves_response(monkeypatch):
    from types import SimpleNamespace

    import litellm

    from topoflow.search.runner import llm_judge_scorer
    from topoflow.search.validate import LLMConfig

    scorer = llm_judge_scorer(LLMConfig(), "task")
    for content in ['{"score": true}', '{"score": 2}', "rating: 0.7", ""]:
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )
        monkeypatch.setattr(litellm, "completion", lambda response=response, **kw: response)
        with pytest.raises((ValueError, KeyError)):
            scorer(["output"])
        assert scorer.last_result["response"] == content


def test_runner_reports_actual_agent_and_judge_usage(monkeypatch):
    from types import SimpleNamespace

    import litellm

    from topoflow.search.runner import MultiAgentRunner, llm_judge_scorer
    from topoflow.search.validate import LLMConfig

    def completion(**kwargs):
        is_judge = len(kwargs["messages"]) == 1
        content = '{"score": 0.7, "reason": "valid"}' if is_judge else "agent output"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
        )

    monkeypatch.setattr(litellm, "completion", completion)
    config = LLMConfig()
    result = MultiAgentRunner(config, scorer=llm_judge_scorer(config, "task")).run_full(graph())
    assert result.score == 0.7
    assert result.total_tokens == 120  # 3 agent calls plus one judge
    assert result.error is None
    assert result.judge_result["reason"] == "valid"
    assert all(r.tokens_used == 30 for r in result.agent_results)


def test_runner_failure_is_not_a_valid_zero_score(monkeypatch):
    import litellm

    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig

    def fail(**kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(litellm, "completion", fail)
    runner = MultiAgentRunner(LLMConfig())
    result = runner.run_full(graph())
    assert result.error
    assert result.score != result.score  # NaN: excluded from research records
    with pytest.raises(RuntimeError, match="offline"):
        runner.run(graph())


def test_pilot_resumes_completed_measurements_and_redacts_keys(tmp_path):
    import json

    from topoflow.experiments.pilot import run_pilot
    from topoflow.search.runner import WorkflowResult

    calls = []

    class Runner:
        def run_full(self, graph):
            calls.append(graph.task_id)
            return WorkflowResult(task_id=graph.task_id, score=0.7, total_tokens=40)

    config = tmp_path / "config.yaml"
    config.write_text("llm:\n  model: openai/test\n  api_key: secret-test-key\n")
    output = tmp_path / "pilot"
    kwargs = dict(
        config_path=config,
        output_dir=output,
        task_ids=["debugging_1"],
        names=["base"],
        repeats=2,
        runner_factory=lambda _: Runner(),
    )
    summary = run_pilot(**kwargs)
    assert len(calls) == 2
    assert summary["completed"] == 2
    assert summary["actual_tokens"] == 80
    manifest = (output / "manifest.json").read_text()
    assert "secret-test-key" not in manifest
    assert json.loads(manifest)["config"]["llm"]["api_key"] == "[redacted]"
    run_pilot(**kwargs)
    assert len(calls) == 2
    with pytest.raises(ValueError, match="differs"):
        run_pilot(**dict(kwargs, repeats=3))


def test_controlled_search_freezes_predictions_before_collecting_labels(tmp_path, monkeypatch):
    import json

    from topoflow.experiments import controlled_search
    from topoflow.graph.combined_dataset import _graph_to_dict

    def collect(**kwargs):
        output = kwargs["output_dir"]
        frozen = json.loads((output / "predictions_before_validation.json").read_text())
        assert frozen["predictions"]
        assert "score" not in frozen["predictions"]["debugging_2"][0]
        attempts = output / "attempts"
        attempts.mkdir()
        for i, candidate in enumerate(kwargs["prepared_graphs"]["debugging_2"]):
            record = {
                "task_id": candidate.task_id,
                "topology_id": topology_key(candidate),
                "repeat": 0,
                "status": "ok",
                "score": 0.3 + i * 0.1,
                "graph": _graph_to_dict(candidate),
                "execution": {"total_tokens": 100},
            }
            (attempts / f"{i:06d}.json").write_text(json.dumps(record))

    monkeypatch.setattr(controlled_search, "run_pilot", collect)
    result = controlled_search.run_controlled_search(
        [graph("unrelated-training-task")],
        ["debugging_2"],
        output_dir=tmp_path,
        epochs=1,
        pool_size=2,
        k_values=[1],
    )
    assert result["tasks"][0]["candidate_count"] == 3
    assert (tmp_path / "predictor.pt").exists()
    assert (tmp_path / "budget_comparison.json").exists()
