#!/usr/bin/env python3
"""Replay original search artifacts in the public isolated evaluator; no model calls."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def replay(directory, root=ROOT):
    from scripts.build_proposal_assets import read, verify
    from scripts.download_benchmarks import FILES
    from scripts.isolated_eval import evaluate_code, extract_python, image_identity

    verify(directory)
    dataset = root / "data/raw/sanitized-mbpp.json"
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != FILES[dataset.name][1]:
        raise ValueError("Pinned MBPP fixtures changed")
    fixtures = {int(f["task_id"]): f for f in read(dataset)}
    evidence = read(directory / "evidence.json")
    image = image_identity()
    count = 0
    for phase, part in evidence.items():
        original = root / "results" / phase / "attempts"
        for name, expected in part["original_attempt_sha256"].items():
            path = original / name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Saved original attempt file changed or is missing")
        task_outputs = {t["task_id"]: t["output_node"] for t in part["public_plan"]["tasks"]}
        for row in part["attempts"]:
            fixture = fixtures[row["task_id"]]
            output = next(
                a["output"]
                for a in row["execution"]["agent_results"]
                if a["node_id"] == task_outputs[row["task_id"]]
            )
            if extract_python(output) != row["artifact"]:
                raise ValueError("Original artifact extraction differs")
            grade = evaluate_code(
                row["artifact"],
                fixture["test_list"],
                fixture.get("test_imports", []),
                image=image,
                test_timeout=10,
            )
            if (
                grade["passed"] != row["evaluation"]["passed"]
                or grade["total"] != row["evaluation"]["total"]
            ):
                raise ValueError("Original saved grade differs in public runtime replay")
            count += 1
    return dict(
        artifact_replays=count,
        score_mismatches=0,
        image=image,
        test_timeout_seconds=10,
        scope="Public runtime replay, not a recreation of the original provider/runtime. "
        "All historical saved grades are preserved.",
        provider_calls_made=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "artifacts/proposal_analysis_v1")
    args = parser.parse_args()
    print(json.dumps(replay(args.input), indent=2))


if __name__ == "__main__":
    main()
