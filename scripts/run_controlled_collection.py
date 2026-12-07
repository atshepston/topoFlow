#!/usr/bin/env python3
"""Resume frozen collection, recording known completion failures as zero quality."""

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.collector import digest
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.recovery import reconcile_empty_completions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--phase", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--token-limit", type=int, required=True)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    plan = json.loads((args.output / "cohort_plan.json").read_text())
    fixtures_path = ROOT / "data/raw/sanitized-mbpp.json"
    if digest(fixtures_path) != plan["data_sha256"]["mbpp"]:
        raise ValueError("Fixture checksum mismatch")
    fixtures = {int(f["task_id"]): f for f in json.loads(fixtures_path.read_text())}
    command = [
        sys.executable,
        str(ROOT / "scripts/collect_controlled_cohort.py"),
        "--output",
        str(args.output),
        "--phase",
        args.phase,
        "--token-limit",
        str(args.token_limit),
    ]
    if args.freeze:
        command += ["--freeze", str(args.freeze)]
    with (args.output / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policy = {
            "policy": "known-empty-completion-quality-zero-v1",
            "scope": "Only fully recorded provider completions ending at their token limit "
            "with empty content. No retries or generation-setting changes.",
            "source_sha256": {
                "src/topoflow/experiments/recovery.py": digest(
                    ROOT / "src/topoflow/experiments/recovery.py"
                ),
                "scripts/run_controlled_collection.py": digest(Path(__file__)),
            },
        }
        policy_path = args.output / "reconciliation_policy.json"
        if policy_path.exists() and json.loads(policy_path.read_text()) != policy:
            raise ValueError("Reconciliation policy changed")
        write_json(policy_path, policy)
        reconcile_empty_completions(args.output, fixtures)
    while True:
        result = subprocess.run(command)
        if result.returncode == 0:
            return
        if result.returncode != 2:
            raise SystemExit(result.returncode)
        with (args.output / "collector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            recovered = reconcile_empty_completions(args.output, fixtures)
        if not recovered:
            raise SystemExit(2)
        print(f"Recorded {recovered} known completion-limit failure(s); resuming", flush=True)


if __name__ == "__main__":
    main()
