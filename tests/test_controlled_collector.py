"""Durable generation, conservative accounting, evaluator recovery, and phase gates."""

import json
from types import SimpleNamespace

import pytest

from scripts.plan_controlled_cohort import prepare_cohort
from topoflow.experiments.collector import (
    CollectionPaused,
    DurableRunner,
    accounted_tokens,
    authorize_phase,
    collect_phase,
    digest,
    load_graph,
)
from topoflow.experiments.pilot import write_json
from topoflow.experiments.recovery import reconcile_empty_completions
from topoflow.search.runner import MultiAgentRunner
from topoflow.search.validate import LLMConfig


@pytest.fixture
def cohort():
    fixtures = {
        i: {
            "task_id": i,
            "prompt": f"Public problem {i}",
            "code": "def solve(x): return 'HIDDEN_REFERENCE'",
            "test_list": ["assert solve(1) == 'HIDDEN_REFERENCE'"],
        }
        for i in [11, 12, 13]
    }
    return prepare_cohort(list(fixtures.values()), set(), counts=(1, 1, 1)), fixtures


@pytest.fixture
def calls(monkeypatch):
    requests = []

    def completion(self, node, prompt):
        requests.append(prompt)
        assert "HIDDEN_REFERENCE" not in prompt
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="```python\ndef solve(x): return x\n```"),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=8, completion_tokens=16, total_tokens=24),
            model="test-model",
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", completion)
    return requests


def collect(tmp_path, cohort, **kwargs):
    plan, fixtures = cohort
    defaults = dict(
        directory=tmp_path,
        plan=plan,
        phase="train",
        config=LLMConfig(max_tokens=100),
        fixtures=fixtures,
        image="test-image",
        token_limit=100000,
        evaluator=lambda *args: ({"score": 1.0}, "def solve(x): return x"),
    )
    defaults.update(kwargs)
    return collect_phase(**defaults)


def test_agent_cache_reuses_response_and_rejects_changed_prompt(tmp_path, cohort, calls):
    graph = load_graph(cohort[0]["partitions"]["train"][0]["candidates"][0])
    runner = DurableRunner(LLMConfig(), directory=tmp_path, run_id="one", token_limit=100000)
    node = graph.nodes[0]
    runner._call_llm(node, "public request")
    runner._call_llm(node, "public request")
    assert len(calls) == 1
    assert accounted_tokens(tmp_path) == (24, 0)
    with pytest.raises(CollectionPaused, match="changed"):
        runner._call_llm(node, "changed request")


def test_evaluation_failure_resumes_without_regenerating_agents(tmp_path, cohort, calls):
    def failing(*args):
        raise RuntimeError("Evaluator unavailable")

    first = collect(tmp_path, cohort, evaluator=failing)
    assert first["pause_reason"] == "evaluation_error"
    assert len(calls) == 4
    record = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert record["score"] is None and record["status"] == "evaluation_error"
    second = collect(tmp_path, cohort, max_workflows=1)
    assert second["completed"] == 1
    assert len(calls) == 4
    assert len(list((tmp_path / "evaluations").glob("*/*.json"))) == 2


def test_budget_blocks_provider_call_and_unknown_calls_are_never_retried(
    tmp_path, cohort, calls, monkeypatch
):
    result = collect(tmp_path, cohort, token_limit=1)
    assert result["pause_reason"] == "generation_error"
    assert not calls

    def disconnected(*args):
        calls.append("failed")
        raise ConnectionError("Provider may already have accepted this call")

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", disconnected)
    result = collect(tmp_path, cohort)
    assert result["uncertain_calls"] == 1
    assert len(calls) == 1
    charged = accounted_tokens(tmp_path)[0]
    assert charged > 100
    collect(tmp_path, cohort)
    assert len(calls) == 1
    assert accounted_tokens(tmp_path)[0] == charged


def test_phase_gates_and_frozen_rankings_bind_checkpoints_and_measurements(tmp_path, cohort, calls):
    plan, _ = cohort
    with pytest.raises(CollectionPaused, match="train"):
        authorize_phase(tmp_path, plan, "validation")
    train = collect(tmp_path, cohort)
    assert train["completed"] == train["planned"] == 6
    authorize_phase(tmp_path, plan, "validation")
    with pytest.raises(CollectionPaused, match="validation"):
        authorize_phase(tmp_path, plan, "test")
    collect(tmp_path, cohort, phase="validation")
    with pytest.raises(CollectionPaused, match="frozen"):
        authorize_phase(tmp_path, plan, "test")
    import hashlib

    model = tmp_path / "model.pt"
    model.write_bytes(b"frozen checkpoint")
    test_task = plan["partitions"]["test"][0]
    predictions = {
        str(test_task["task_id"]): {c["topology_id"]: 0.5 for c in test_task["candidates"]}
    }
    frozen = {
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "development_records_sha256": {
            str(p.relative_to(tmp_path)): digest(p) for p in (tmp_path / "attempts").glob("*.json")
        },
        "predictors": [
            {
                "family": family,
                "checkpoint": "model.pt",
                "checkpoint_sha256": digest(model),
                "predictions": predictions,
            }
            for family in ["gnn", "no_edge_gnn", "pooled", "task_only"]
        ],
    }
    freeze = tmp_path / "input_freeze.json"
    write_json(freeze, frozen)
    authorize_phase(tmp_path, plan, "test", freeze)
    model.write_bytes(b"modified checkpoint")
    with pytest.raises(ValueError, match="checkpoint changed"):
        authorize_phase(tmp_path, plan, "test", freeze)


def test_completed_measurements_are_skipped_on_resume(tmp_path, cohort, calls):
    first = collect(tmp_path, cohort)
    count = len(calls)
    second = collect(tmp_path, cohort)
    assert first["completed"] == second["completed"] == 6
    assert second["processed_this_batch"] == 0
    assert len(calls) == count == 24
    assert second["accounted_tokens"] == 24 * 24


def test_missing_provider_usage_pauses_instead_of_claiming_zero_cost(tmp_path, cohort, monkeypatch):
    invoked = []

    def missing_usage(*args):
        invoked.append(True)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Some output"), finish_reason="stop"
                )
            ],
            usage=None,
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", missing_usage)
    result = collect(tmp_path, cohort)
    assert result["uncertain_calls"] == 1
    assert result["accounted_tokens"] > 0
    assert result["completed"] == 0
    assert len(invoked) == 1


def test_empty_cached_content_stops_without_generating_downstream_agents(
    tmp_path, cohort, monkeypatch
):
    invoked = []

    def empty_content(*args):
        invoked.append(True)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=""), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=0, total_tokens=3),
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", empty_content)
    collect(tmp_path, cohort)
    collect(tmp_path, cohort)
    assert len(invoked) == 1
    assert accounted_tokens(tmp_path) == (3, 0)


def test_completion_limit_failure_is_measured_once_with_full_usage(tmp_path, cohort, monkeypatch):
    def limited(self, node, prompt):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="" if node.node_id == 2 else "Work"),
                    finish_reason="length" if node.node_id == 2 else "stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", limited)
    collect(tmp_path, cohort)
    path = next((tmp_path / "attempts").glob("*.json"))
    before = path.read_bytes()
    assert reconcile_empty_completions(tmp_path, cohort[1]) == 1
    record = json.loads(path.read_text())
    assert record["status"] == "ok" and record["score"] == 0
    assert record["quality_failure_reason"] == "completion_limit_without_content"
    assert record["execution"]["total_tokens"] == 9
    assert record["execution"]["truncated_agents"] == 1
    assert (tmp_path / "generation_failures" / path.name).read_bytes() == before
    assert accounted_tokens(tmp_path) == (9, 0)
    assert reconcile_empty_completions(tmp_path, cohort[1]) == 0


def test_budget_and_unknown_failures_are_never_reclassified_as_quality_zero(
    tmp_path, cohort, monkeypatch
):
    collect(tmp_path, cohort, token_limit=1)
    assert reconcile_empty_completions(tmp_path, cohort[1]) == 0

    def failed(*args):
        raise ConnectionError("Uncertain request")

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", failed)
    collect(tmp_path, cohort)
    assert reconcile_empty_completions(tmp_path, cohort[1]) == 0
    record = json.loads(next((tmp_path / "attempts").glob("*.json")).read_text())
    assert record["status"] == "generation_error" and record["score"] is None


def test_budget_extension_preserves_execution_settings_and_previous_manifest(tmp_path):
    from scripts.extend_campaign_budget import extend_budget

    original = {
        "campaign_token_limit": 250000,
        "llm": {"max_tokens": 2000},
        "source_sha256": {"runner.py": "frozen"},
    }
    write_json(tmp_path / "manifest.json", original)
    extend_budget(tmp_path, 750000, "User authorized")
    updated = json.loads((tmp_path / "manifest.json").read_text())
    assert updated == dict(original, campaign_token_limit=750000)
    assert json.loads((tmp_path / "budget_history/0000_manifest.json").read_text()) == original
    with pytest.raises(ValueError, match="increase"):
        extend_budget(tmp_path, 750000, "No increase")
