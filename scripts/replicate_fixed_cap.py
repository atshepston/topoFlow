#!/usr/bin/env python3
"""Freeze, collect, and verify one complete repeat of the 4B development pilot."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
ORIGINAL = "results/fixed_cap_qwen4b_pilot_v1"


def protocol(root=ROOT):
    from scripts.verify_qwen_development import digest

    return dict(
        protocol="fixed-cap-4b-replication-v1",
        original=ORIGINAL,
        original_sha256={
            name: digest(root / ORIGINAL / name)
            for name in ["manifest.json", "cohort_plan.json", "evaluation.json"]
        },
        new_full_workflows=12,
        new_agent_calls=39,
        token_limit=150000,
        selection="Every original task and workflow, unchanged original schedule; "
        "no subset selection.",
        stability_gate=dict(
            minimum_binary_agreements=11,
            minimum_variable_task_families=2,
            minimum_valid_finals=11,
            maximum_final_length_limits=1,
            require_route_fan_in_above_chain_and_bypass=True,
            maximum_context_truncations=0,
        ),
        scope="Complete temperature-zero repeat on the same three development families, not "
        "independent fresh tasks or a new GNN evaluation. No task/prompt/test/cap tuning. "
        "New calls generate every prefix independently; original responses are never reused. "
        "Report every changed outcome and intermediate length limit. A passing stability "
        "screen justifies limited further task design, not deployment or a GNN advantage. "
        "Reserved MBPP tasks and final handoff v3 remain untouched.",
    )


def compare(original, repeat, rules):
    rows = []
    for tid, designs in original["tasks"].items():
        for name, a in designs.items():
            b = repeat["tasks"][tid][name]
            rows.append(
                dict(
                    task_id=int(tid),
                    workflow=name,
                    original_success=a["binary_success"],
                    repeat_success=b["binary_success"],
                    original_score=a["score"],
                    repeat_score=b["score"],
                    binary_agreement=a["binary_success"] == b["binary_success"],
                    absolute_score_change=abs(a["score"] - b["score"]),
                )
            )
    agreement = sum(r["binary_agreement"] for r in rows)
    route = repeat["tasks"]["910001"]
    ordering = route["fan_in"]["score"] > max(route[d]["score"] for d in ["chain", "bypass"])
    truncated = sum(
        r["context_truncated"] for group in repeat["tasks"].values() for r in group.values()
    )
    g = rules["stability_gate"]
    passed = (
        agreement >= g["minimum_binary_agreements"]
        and repeat["tasks_with_binary_workflow_variation"] >= g["minimum_variable_task_families"]
        and repeat["format_valid"] >= g["minimum_valid_finals"]
        and repeat["final_length_limited"] <= g["maximum_final_length_limits"]
        and (ordering or not g["require_route_fan_in_above_chain_and_bypass"])
        and truncated <= g["maximum_context_truncations"]
    )
    return dict(
        protocol=rules["protocol"],
        scope=rules["scope"],
        comparisons=rows,
        binary_agreements=agreement,
        conditions=12,
        route_ordering_preserved=ordering,
        stability_gate_passed=passed,
        repeat_actual_tokens=repeat["actual_tokens"],
        task_families=3,
        reserved_test_measurements=0,
        gnn_evaluated=False,
    )


def verify(directory, root=ROOT, replay=False):
    from scripts.run_fixed_cap_pilot import verify as verify_pilot
    from scripts.verify_qwen_development import digest, read, require

    rules = read(directory / "replication_protocol.json")
    require(rules == protocol(root), "Replication protocol or original evidence changed")
    with zipfile.ZipFile(directory / "replication_source.zip") as z:
        require(
            digest_bytes(z.read("scripts/replicate_fixed_cap.py"))
            == read(directory / "replication_source_manifest.json")["sha256"],
            "Replication wrapper source changed",
        )
    original = root / rules["original"]
    verify_pilot(original, root)
    checked = verify_pilot(directory, root, replay=replay)
    require(
        read(original / "cohort_plan.json") == read(directory / "cohort_plan.json"),
        "Replication workflow plan differs",
    )
    old, new = (read(p / "manifest.json") for p in [original, directory])
    require(
        old["llm"] == new["llm"]
        and old["endpoint_sha256"] == new["endpoint_sha256"]
        and old["served_model"]["id"] == new["served_model"]["id"],
        "Replication model/runner settings differ",
    )
    expected = compare(
        read(original / "evaluation.json"), read(directory / "evaluation.json"), rules
    )
    result = read(directory / "replication_evaluation.json")
    require(all(result[k] == v for k, v in expected.items()), "Replication comparison differs")
    require(
        result["repeat_evaluation_sha256"] == digest(directory / "evaluation.json"),
        "Replication result binding changed",
    )
    checked.update(
        binary_agreements=result["binary_agreements"],
        stability_gate_passed=result["stability_gate_passed"],
    )
    return checked


def digest_bytes(value):
    import hashlib

    return hashlib.sha256(value).hexdigest()


def main():
    from scripts.qwen_transfer import write_once
    from scripts.run_fixed_cap_pilot import collect
    from scripts.verify_qwen_development import digest, read

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/fixed_cap_qwen4b_replication_v1"
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--config", type=Path, default=ROOT / "config/qwen4b.local.yaml")
    args = parser.parse_args()
    if args.verify or args.replay:
        print(json.dumps(verify(args.directory, replay=args.replay), indent=2))
        return
    rules = protocol()
    if args.directory.resolve() == (ROOT / ORIGINAL).resolve():
        parser.error("Preserve original pilot")
    args.directory.mkdir(parents=True, exist_ok=True)
    write_once(args.directory / "replication_protocol.json", rules)
    source = Path(__file__).read_bytes()
    write_once(
        args.directory / "replication_source_manifest.json", dict(sha256=digest_bytes(source))
    )
    archive = args.directory / "replication_source.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("scripts/replicate_fixed_cap.py", source)
    if not args.run:
        print(json.dumps(rules, indent=2))
        return
    collect(args.directory, config_path=args.config)
    result = compare(
        read(ROOT / ORIGINAL / "evaluation.json"), read(args.directory / "evaluation.json"), rules
    )
    result["repeat_evaluation_sha256"] = digest(args.directory / "evaluation.json")
    write_once(args.directory / "replication_evaluation.json", result)
    print(json.dumps(verify(args.directory), indent=2))


if __name__ == "__main__":
    main()
