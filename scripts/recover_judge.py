#!/usr/bin/env python3
"""Recover a judge-only failure without repeating its successful agent calls."""

import argparse
import hashlib
import json
import sys
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.pilot import write_json
    from topoflow.search.runner import llm_judge_scorer
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.source)
    original = json.loads(source.read_text())
    execution = original.get("execution", {})
    if not execution.get("error", "").startswith("judge_failed:"):
        raise ValueError("Recovery is restricted to judge-only failures")
    if any(a["error"] for a in execution["agent_results"]):
        raise ValueError("Agent errors require rerunning the workflow")
    if len(execution["agent_results"]) != len(original["graph"]["nodes"]):
        raise ValueError("Cannot recover an incomplete agent trace")
    cfg = load_config(str(ROOT / "config/default.yaml"))
    original_manifest = json.loads((source.parents[1] / "manifest.json").read_text())
    for key in ("model", "api_base", "temperature", "max_tokens", "reasoning_effort"):
        if original_manifest["config"]["llm"][key] != getattr(cfg.llm, key):
            raise ValueError(f"Agent configuration differs: {key}")
    config = LLMConfig(
        **{k: v for k, v in cfg.llm.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    scorer = llm_judge_scorer(config, original["graph"]["metadata"]["task"])
    start = time.monotonic()
    score = scorer([a["output"] for a in execution["agent_results"]])
    record = deepcopy(original)
    record.update(
        status="ok",
        score=score,
        elapsed_seconds=original["elapsed_seconds"] + time.monotonic() - start,
    )
    record["recovery"] = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "recovered_at": datetime.now(UTC).isoformat(),
        "agent_calls_reused": len(execution["agent_results"]),
        "old_judge": execution["judge_result"],
        "judge_protocol": "schema-constrained-short-reason-no-reasoning-v2",
    }
    record["execution"].update(error=None, score=score, judge_result=scorer.last_result)
    # Include the failed judge's cost as well as the replacement judge.
    old_tokens = execution.get("total_tokens")
    new_tokens = scorer.last_result.get("usage", {}).get("total_tokens")
    record["execution"]["total_tokens"] = (
        old_tokens + new_tokens if old_tokens is not None and new_tokens is not None else None
    )
    destination = Path(args.output) / "attempts" / "000000.json"
    if destination.exists():
        raise ValueError("Destination already contains a measurement")
    write_json(destination, record)
    print(
        json.dumps(
            {
                "score": score,
                "saved": str(destination),
                "reused_agent_calls": len(execution["agent_results"]),
            }
        )
    )


if __name__ == "__main__":
    main()
