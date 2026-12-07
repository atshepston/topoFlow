#!/usr/bin/env python3
"""Post-hoc oracle diagnostics; preserves frozen labels, rankings, and evaluation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from isolated_eval import evaluate_code

    from topoflow.experiments.collector import digest, records_for_phase
    from topoflow.experiments.pilot import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--output", type=Path, help="Write a separate replay/audit result")
    args = parser.parse_args()
    directory = args.campaign
    plan = json.loads((directory / "cohort_plan.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    fixtures_path = ROOT / "data/raw/sanitized-mbpp.json"
    if digest(fixtures_path) != plan["data_sha256"]["mbpp"]:
        raise ValueError("Pinned fixtures changed")
    fixtures = {int(f["task_id"]): f for f in json.loads(fixtures_path.read_text())}
    records = records_for_phase(directory, plan, "test")
    frozen_paths = [directory / "evaluation.json", directory / "frozen_test_rankings.json"]
    frozen_paths += [path for path, _ in records]
    before = {str(p.relative_to(directory)): digest(p) for p in frozen_paths}
    replay = []
    for index, (path, row) in enumerate(records):
        fixture = fixtures[row["task_id"]]
        result = evaluate_code(
            row["artifact"],
            fixture["test_list"],
            fixture.get("test_imports", []),
            image=manifest["evaluator_image"],
            test_timeout=plan["test_timeout_seconds"],
        )
        replay.append(
            {
                "record": str(path.relative_to(directory)),
                "original_score": row["score"],
                "replayed_score": result["score"],
                "matches": result["score"] == row["score"],
            }
        )
        print(f"Replayed {index + 1}/{len(records)} artifacts", flush=True)
    cases = {
        295: {
            "issue": "Prompt/reference mismatch: all divisors versus proper divisors.",
            "diagnostic": ["assert sum_div(6) == 12"],
            "interpretation": "The prompt says all divisors, which includes the input itself. "
            "The reference and published tests omit it.",
        },
        396: {
            "issue": "Unspecified return format: Boolean predicate versus Valid/Invalid strings.",
            "diagnostic": [
                "assert check_char('abba') is True",
                "assert check_char('abcd') is False",
            ],
            "interpretation": "The prompt and required interface do not specify return strings. "
            "These diagnostics illustrate the alternative Boolean contract; "
            "they do not establish a uniquely correct contract.",
        },
        438: {
            "issue": "Reference repeats one comparison instead of checking both tuple coordinates.",
            "diagnostic": ["assert count_bidirectional([(1, 2), (2, 3)]) == 0"],
            "interpretation": "These tuples are not reverses, yet the reference counts them "
            "because its condition checks the same equality twice. The prompt "
            "also leaves duplicate-pair multiplicity unspecified.",
        },
    }
    diagnostics = []
    test_ids = {r["task_id"] for _, r in records}
    for tid, case in cases.items():
        if tid not in test_ids:
            continue
        path, row = next(
            (p, r) for p, r in records if r["task_id"] == tid and r["topology"] == "chain"
        )
        fixture = fixtures[tid]
        reference = evaluate_code(
            fixture["code"],
            case["diagnostic"],
            fixture.get("test_imports", []),
            image=manifest["evaluator_image"],
            test_timeout=plan["test_timeout_seconds"],
        )
        generated = evaluate_code(
            row["artifact"],
            case["diagnostic"],
            fixture.get("test_imports", []),
            image=manifest["evaluator_image"],
            test_timeout=plan["test_timeout_seconds"],
        )
        diagnostics.append(
            dict(
                case,
                task_id=tid,
                public_prompt=fixture["prompt"],
                reference_sha256=hashlib.sha256(fixture["code"].encode()).hexdigest(),
                generated_record=str(path.relative_to(directory)),
                reference_diagnostic=reference,
                generated_diagnostic=generated,
            )
        )
    after = {str(p.relative_to(directory)): digest(p) for p in frozen_paths}
    if after != before:
        raise ValueError("Audit changed frozen benchmark evidence")
    value = {
        "protocol": "posthoc-controlled-oracle-audit-v1",
        "script_sha256": digest(Path(__file__)),
        "fixture_sha256": digest(fixtures_path),
        "original_evidence_sha256": before,
        "artifact_replay": replay,
        "all_replay_scores_match": all(r["matches"] for r in replay),
        "diagnostics": diagnostics,
        "scope": "Post-hoc diagnosis after the frozen test evaluation. These illustrative "
        "contracts are not a new benchmark metric. No prompts, labels, checkpoints, "
        "rankings, or reported benchmark scores were changed. No provider calls.",
    }
    write_json(args.output or directory / "oracle_audit.json", value)
    print(
        json.dumps(
            {
                "replays": len(replay),
                "all_match": value["all_replay_scores_match"],
                "oracle_issues": len(diagnostics),
            }
        )
    )


if __name__ == "__main__":
    main()
