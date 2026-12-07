"""Guard independent repeat accounting and reconstruction of original proposal evidence."""

import copy
from pathlib import Path

import pytest

from scripts.published_search import aggregate_measurements
from topoflow.graph.combined_dataset import _graph_to_dict
from topoflow.graph.protocol import Edge, Node, WorkflowGraph


def test_repeat_costs_do_not_alias_shared_in_memory_metadata():
    graph = WorkflowGraph(
        nodes=[Node(0, "a", 0, "Plan", 1), Node(1, "b", 1, "Answer", 1)],
        edges=[Edge(0, 1)],
        metadata=dict(source="fixture", task_id=1, topology_name="base"),
    )
    shared = _graph_to_dict(graph)
    rows = [
        dict(status="ok", graph=shared, score=score, execution=dict(total_tokens=cost))
        for score, cost in [(0.0, 3142), (1.0, 3693)]
    ]
    before = copy.deepcopy(shared)
    [combined] = aggregate_measurements(rows)
    assert combined.metadata["replicate_tokens"] == [3142, 3693]
    assert sum(combined.metadata["replicate_tokens"]) == 6835
    assert combined.performance == 0.5
    assert shared == before


def test_proposal_reconstruction_rejects_quality_changes_but_records_old_cost_discrepancies():
    from scripts.build_proposal_assets import PHASES, read, reconstruct

    path = Path(__file__).resolve().parents[1] / "artifacts/proposal_analysis_v1/evidence.json"
    if not path.exists():
        pytest.skip("Proposal evidence not installed")
    evidence = read(path)
    rebuilt = reconstruct(evidence)
    assert len(rebuilt["single_edge_removals.csv"]) == 24
    assert len(rebuilt["subset_cost_discrepancies.csv"]) > 0
    changed = copy.deepcopy(evidence)
    changed[PHASES[0]]["report"]["tasks"][0]["curves"]["1"]["gnn"]["best_score"] = 0.123
    with pytest.raises(ValueError, match="quality, ranking, or call-budget"):
        reconstruct(changed)
