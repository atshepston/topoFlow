"""Independent oracle formulations, visibility controls, and fail-closed audit gates."""

import itertools
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from topoflow.experiments.collector import load_graph
from topoflow.experiments.contract_development import (
    checksum,
    fixtures,
    independent_divisor_sum,
    independent_pair_count,
    make_plan,
    validate_oracle_checks,
)
from topoflow.experiments.requirement_relay import VerifiedRequirementRunner
from topoflow.graph.features import configure_embedder
from topoflow.predictor.models import graph_to_pyg
from topoflow.search.runner import MultiAgentRunner
from topoflow.search.validate import LLMConfig


def test_divisor_expectations_match_independent_full_enumeration():
    for n in range(1, 1001):
        assert independent_divisor_sum(n) == sum(i for i in range(1, n + 1) if n % i == 0)


def test_counter_oracle_matches_brute_pairs_including_duplicates_and_negatives():
    alphabet = [(-1, 0), (0, -1), (0, 0), (-1, -1)]
    for n in range(5):
        for values in itertools.product(alphabet, repeat=n):
            expected = sum(values[i] == values[j][::-1] for i in range(n) for j in range(i + 1, n))
            assert independent_pair_count(values) == expected
    assert independent_pair_count([(1, 2), (2, 3)]) == 0
    assert independent_pair_count([(1, 2), (2, 1), (2, 1)]) == 2


@pytest.mark.parametrize("relay_format", ["free_text", "json"])
def test_plan_keeps_edge_intervention_features_fixed_and_references_hidden(relay_format):
    configure_embedder()
    plan = make_plan(relay_format=relay_format)
    assert plan == make_plan(relay_format=relay_format)
    assert plan["workflow_runs"] == 18 and len(plan["schedule"]) == 18
    assert plan["future_holdout_exclusions"] == [295, 396, 438]
    for task in plan["partitions"]["train"]:
        baseline, full, removed = task["candidates"]
        assert len({c["topology_id"] for c in task["candidates"]}) == 3
        assert full["graph"]["nodes"] == removed["graph"]["nodes"]
        assert baseline["graph"]["nodes"] != full["graph"]["nodes"]
        a, b = graph_to_pyg(load_graph(full)), graph_to_pyg(load_graph(removed))
        assert torch.equal(a.x, b.x)
        assert not torch.equal(a.edge_index, b.edge_index)
        for candidate in task["candidates"]:
            text = "\n".join(n["content"] for n in candidate["graph"]["nodes"])
            fixture = fixtures()[task["task_id"]]
            assert fixture["code"] not in text
            assert all(test not in text for test in fixture["test_list"])
            assert "performance" not in candidate["graph"] and "label" not in candidate["graph"]


def test_oracle_gate_rejects_missing_checks_and_surviving_mutants():
    data = fixtures()
    checks = {"fixtures_sha256": checksum(data), "evaluator_image": "pinned", "tasks": {}}
    with pytest.raises(ValueError, match="every development"):
        validate_oracle_checks(checks, data, "pinned")
    for tid, fixture in data.items():
        n = len(fixture["test_list"])
        checks["tasks"][str(tid)] = {
            "reference": {"status": "evaluated", "score": 1, "passed": n, "total": n},
            "mutants": {
                name: {"status": "evaluated", "score": 0, "passed": 0, "total": n}
                for name in fixture["mutants"]
            },
        }
    validate_oracle_checks(checks, data, "pinned")
    tampered = deepcopy(checks)
    reference = tampered["tasks"]["295"]["reference"]
    tampered["tasks"]["295"]["mutants"]["proper_divisors"] = reference
    with pytest.raises(ValueError, match="survived"):
        validate_oracle_checks(tampered, data, "pinned")
    with pytest.raises(ValueError, match="fixture/image"):
        validate_oracle_checks(checks, data, "other image")


def test_verified_transport_delivers_only_requirements_reachable_by_edges(tmp_path, monkeypatch):
    plan = make_plan(relay_format="verified_json")
    assert plan["workflow_runs"] == 9 and plan["smoke_only"] and plan["repeats"] == 1
    observed, calls = {}, []

    def echo(self, node, prompt):
        payload = json.JSONDecoder().raw_decode(
            prompt.split("PAYLOAD (the source text, not the interface line):\n")[1]
        )[0]
        observed[self.run_id, node.node_id] = payload
        calls.append(node.node_id)
        content = (
            "```python\ndef result(): return 0\n```" if node.node_id == 3 else json.dumps(payload)
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", echo)
    task = next(t for t in plan["partitions"]["train"] if t["task_id"] == 396)
    for name, candidate in zip(["broadcast", "full", "cut"], task["candidates"], strict=True):
        runner = VerifiedRequirementRunner(
            LLMConfig(), directory=tmp_path, run_id=name, token_limit=100000
        )
        assert not runner.run_full(load_graph(deepcopy(candidate))).error
    assert observed["full", 3]["contract"] == fixtures()[396]["contract"]
    assert observed["cut", 3]["contract"] is None
    assert observed["cut", 3]["behavior"] == fixtures()[396]["behavior"]
    assert observed["broadcast", 3]["contract"] == fixtures()[396]["contract"]
    replay = VerifiedRequirementRunner(
        LLMConfig(), directory=tmp_path, run_id="full", token_limit=100000
    )
    assert not replay.run_full(load_graph(deepcopy(task["candidates"][1]))).error
    assert len(calls) == 12


def test_verified_transport_stops_at_a_corrupted_relay(tmp_path, monkeypatch):
    invoked = []

    def corrupted(*args):
        invoked.append(True)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"behavior":"wrong"}'), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )

    monkeypatch.setattr(MultiAgentRunner, "_call_llm", corrupted)
    candidate = make_plan(relay_format="verified_json")["partitions"]["train"][0]["candidates"][1]
    runner = VerifiedRequirementRunner(
        LLMConfig(), directory=tmp_path, run_id="bad", token_limit=100000
    )
    result = runner.run_full(load_graph(candidate))
    assert result.error and len(invoked) == 1
