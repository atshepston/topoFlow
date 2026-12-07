"""Reconcile fully accounted, completion-limited empty responses without regeneration."""

import hashlib
import json
from pathlib import Path

from topoflow.experiments.collector import digest
from topoflow.experiments.pilot import write_json


def reconcile_empty_completions(directory: Path, fixtures: dict) -> int:
    """An exhausted completion with no artifact has measured quality zero.

    This applies only to saved, successful provider responses with known usage.
    Network failures, uncertain usage, and budget-exceeded calls stay unresolved.
    The original generation-error record and all response files are preserved.
    Caller must hold the campaign's exclusive lock.
    """
    count = 0
    for path in sorted((directory / "attempts").glob("*.json")):
        original_bytes = path.read_bytes()
        record = json.loads(original_bytes)
        if record["status"] != "generation_error":
            continue
        calls = [
            json.loads(p.read_text())
            for p in sorted((directory / "calls" / path.stem).glob("*.json"))
        ]
        if not calls or any(c["status"] != "completed" for c in calls):
            continue
        if any(
            not isinstance(c.get("usage", {}).get(key), int)
            or isinstance(c["usage"][key], bool)
            or c["usage"][key] < 0
            for c in calls
            for key in ["total_tokens", "prompt_tokens", "completion_tokens"]
        ):
            continue
        empty = [c for c in calls if not c["output"].strip()]
        if len(empty) != 1 or empty[0]["finish_reason"] != "length":
            continue
        if not any(
            a["node_id"] == empty[0]["node_id"] and a["error"]
            for a in record["execution"]["agent_results"]
        ):
            continue
        preserved = directory / "generation_failures" / path.name
        if preserved.exists() and preserved.read_bytes() != original_bytes:
            raise ValueError("Original failure archive differs; refusing to overwrite")
        write_json(preserved, record)
        # Keep the original error attached; quality zero reflects no completed artifact.
        record.update(
            status="ok",
            score=0.0,
            artifact=None,
            quality_failure_reason="completion_limit_without_content",
            evaluation={
                "score": 0.0,
                "passed": 0,
                "total": len(fixtures[record["task_id"]]["test_list"]),
                "status": "invalid_artifact",
                "tests": [],
            },
            reconciliation={
                "policy": "known-empty-completion-quality-zero-v1",
                "original_record_sha256": hashlib.sha256(original_bytes).hexdigest(),
                "policy_source_sha256": digest(Path(__file__)),
            },
        )
        by_id = {c["node_id"]: c for c in calls}
        for agent in record["execution"]["agent_results"]:
            if agent["node_id"] in by_id:
                call = by_id[agent["node_id"]]
                agent.update(
                    usage=call["usage"],
                    tokens_used=call["usage"]["total_tokens"],
                    finish_reason=call["finish_reason"],
                )
        record["execution"]["total_tokens"] = sum(c["usage"]["total_tokens"] for c in calls)
        record["execution"]["truncated_agents"] = sum(c["finish_reason"] == "length" for c in calls)
        write_json(path, record)
        count += 1
    return count
