#!/usr/bin/env python3
"""Record an explicitly authorized token-cap increase without changing execution settings."""

import argparse
import fcntl
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def extend_budget(directory, token_limit, reason):
    from topoflow.experiments.pilot import write_json

    path = directory / "manifest.json"
    previous_bytes = path.read_bytes()
    previous = json.loads(previous_bytes)
    old_limit = previous["campaign_token_limit"]
    if token_limit <= old_limit:
        raise ValueError("Extension must increase the current token cap")
    history = directory / "budget_history"
    index = len(list(history.glob("*_change.json")))
    write_json(history / f"{index:04d}_manifest.json", previous)
    updated = dict(previous, campaign_token_limit=token_limit)
    write_json(path, updated)
    write_json(
        history / f"{index:04d}_change.json",
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "reason": reason,
            "old_token_limit": old_limit,
            "new_token_limit": token_limit,
            "previous_manifest_sha256": hashlib.sha256(previous_bytes).hexdigest(),
            "updated_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "generation_and_source_settings_unchanged": True,
        },
    )
    return {"old_token_limit": old_limit, "new_token_limit": token_limit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--token-limit", type=int, required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument(
        "--wait", action="store_true", help="Wait for the active collector to release its lock"
    )
    args = parser.parse_args()
    with (args.output / "collector.lock").open("a") as lock:
        flags = fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB)
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            parser.error("Collector is active; wait for a safe pause before extending the budget")
        print(json.dumps(extend_budget(args.output, args.token_limit, args.reason)))


if __name__ == "__main__":
    main()
