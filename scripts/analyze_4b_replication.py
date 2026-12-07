#!/usr/bin/env python3
"""Read-only matched diagnostics for the complete 4B replication."""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def analysis(root=ROOT):
    from scripts.replicate_fixed_cap import verify as verify_repeat
    from scripts.verify_qwen_development import digest, read
    from topoflow.experiments.collector import identity

    original = root / "results/fixed_cap_qwen4b_pilot_v1"
    repeat = root / "results/fixed_cap_qwen4b_replication_v1"
    verify_repeat(repeat, root)
    result = read(repeat / "replication_evaluation.json")
    agents = []
    limits = []
    for item in read(original / "cohort_plan.json")["schedule"]:
        key = identity(item)
        for node in read(original / "attempts" / f"{key}.json")["execution"]["agent_results"]:
            a_path = original / "calls" / key / f"{node['node_id']}.json"
            b_path = repeat / "calls" / key / f"{node['node_id']}.json"
            a, b = read(a_path), read(b_path)
            agents.append(
                dict(
                    task_id=item["task_id"],
                    workflow=item["topology"],
                    node_id=node["node_id"],
                    same_request=a["request_sha256"] == b["request_sha256"],
                    same_output=a["output"] == b["output"],
                    original_tokens=a["usage"]["total_tokens"],
                    repeat_tokens=b["usage"]["total_tokens"],
                    original_length_limited=a["finish_reason"] == "length",
                    repeat_length_limited=b["finish_reason"] == "length",
                    original_call_sha256=digest(a_path),
                    repeat_call_sha256=digest(b_path),
                )
            )
    for name, column in [
        ("original", "original_length_limited"),
        ("repeat", "repeat_length_limited"),
    ]:
        limits.append(
            dict(
                study=name,
                intermediate_length_limits=sum(r[column] for r in agents if r["node_id"] != 99),
                final_length_limits=sum(r[column] for r in agents if r["node_id"] == 99),
            )
        )
    summary = dict(
        protocol="4b-replication-diagnostics-v1",
        task_families=3,
        workflow_conditions=12,
        binary_agreements=result["binary_agreements"],
        exact_partial_score_agreements=sum(
            r["absolute_score_change"] == 0 for r in result["comparisons"]
        ),
        agent_request_agreements=sum(r["same_request"] for r in agents),
        agent_output_agreements=sum(r["same_output"] for r in agents),
        agent_calls_per_study=39,
        original_tokens=sum(r["original_tokens"] for r in agents),
        repeat_tokens=sum(r["repeat_tokens"] for r in agents),
        stability_gate_passed=result["stability_gate_passed"],
        length_diagnostics=limits,
        study_sha256={
            str(p.relative_to(root)): digest(p)
            for d in [original, repeat]
            for p in [d / "manifest.json", d / "evaluation.json"]
        },
        replication_protocol_sha256=digest(repeat / "replication_protocol.json"),
        scope="Matched consistency check of the same three development families, not independent "
        "task replication. Frozen binary stability gate passed; exact-score/output determinism "
        "is a separate diagnostic. No fresh-task or GNN advantage claim.",
    )
    return summary, {
        "workflow_comparison.csv": result["comparisons"],
        "agent_comparison.csv": agents,
    }


def csv_data(rows):
    s = io.StringIO(newline="")
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def verify(directory, root=ROOT):
    from scripts.verify_qwen_development import archived_sources, digest, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    for name, sha in manifest["files"].items():
        require(digest(directory / name) == sha, "Replication diagnostic changed")
    summary, tables = analysis(root)
    require(summary == read(directory / "summary.json"), "Replication diagnostic summary differs")
    for name, rows in tables.items():
        require(
            (directory / name).read_bytes() == csv_data(rows),
            "Replication diagnostic table differs",
        )
    return dict(
        binary_agreements=summary["binary_agreements"],
        workflow_conditions=12,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/4b_replication_analysis_v1"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior analysis; choose a new directory")
    summary, tables = analysis()
    args.output.mkdir(parents=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, rows in tables.items():
        (args.output / name).write_bytes(csv_data(rows))
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(Path(__file__), "scripts/analyze_4b_replication.py")
    manifest = dict(
        source_sha256={
            "scripts/analyze_4b_replication.py": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest()
        },
        files={
            str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.output.rglob("*")
            if p.is_file()
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
