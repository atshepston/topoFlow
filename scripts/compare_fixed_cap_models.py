#!/usr/bin/env python3
"""Compare matched fixed-cap development pilots without fitting or test claims."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def compare(reference_plan, reference, candidate_plan, candidate):
    if reference_plan != candidate_plan:
        raise ValueError("Model comparison requires identical frozen tasks, workflows, and caps")
    expected = {
        str(t["task_id"]): {c["name"] for c in t["candidates"]}
        for t in reference_plan["partitions"]["train"]
    }
    for result in [reference, candidate]:
        if set(result["tasks"]) != set(expected) or any(
            set(result["tasks"][tid]) != names for tid, names in expected.items()
        ):
            raise ValueError("Model comparison has incomplete or extra workflow outcomes")
    rows = []
    for tid in sorted(expected):
        for name in sorted(expected[tid]):
            a, b = reference["tasks"][tid][name], candidate["tasks"][tid][name]
            rows.append(
                dict(
                    task_id=int(tid),
                    workflow=name,
                    reference_success=a["binary_success"],
                    candidate_success=b["binary_success"],
                    reference_assertion_fraction=a["score"],
                    candidate_assertion_fraction=b["score"],
                    candidate_minus_reference_quality=b["binary_success"] - a["binary_success"],
                    reference_tokens=a["tokens"],
                    candidate_tokens=b["tokens"],
                    candidate_delivery_valid=b["delivery_valid"],
                    candidate_final_length_limited=b["final_length_limited"],
                )
            )

    def metrics(result):
        return dict(
            successes=sum(
                r["binary_success"] for rs in result["tasks"].values() for r in rs.values()
            ),
            direct_successes=sum(rs["direct"]["binary_success"] for rs in result["tasks"].values()),
            fixed_node_successes=sum(
                r["binary_success"]
                for rs in result["tasks"].values()
                for name, r in rs.items()
                if name != "direct"
            ),
            tasks_with_binary_workflow_variation=result["tasks_with_binary_workflow_variation"],
            tasks_with_fixed_node_binary_variation=result["tasks_with_fixed_node_binary_variation"],
            format_valid=result["format_valid"],
            final_length_limited=result["final_length_limited"],
            actual_tokens=result["actual_tokens"],
            continuation_gate_passed=result["continuation_gate_passed"],
        )

    return dict(
        protocol="matched-fixed-cap-model-comparison-development-v1",
        reference=metrics(reference),
        candidate=metrics(candidate),
        paired_workflows=rows,
        task_families=len(expected),
        workflow_conditions=len(rows),
        gnn_predictions_evaluated=False,
        reserved_test_measurements=0,
        interpretation="Matched development comparison on three public algorithm families, "
        "one execution per model/workflow. Workflow variants are correlated, not independent "
        "tasks. No graph predictor is fitted or assessed. A change in model also changes "
        "architecture/training and quantization; this does not isolate parameter-count effects. "
        "Quality variation, if present, justifies further data design, not a GNN advantage. "
        "Token counts are actual inference usage, not a latency or compute benchmark.",
    )


def evidence(studies, root=ROOT):
    from scripts.run_fixed_cap_pilot import verify
    from scripts.verify_qwen_development import digest, read
    from topoflow.experiments.collector import identity

    for study in studies:
        verify(study, root)
    plans = [read(p / "cohort_plan.json") for p in studies]
    results = [read(p / "evaluation.json") for p in studies]
    output = compare(plans[0], results[0], plans[1], results[1])
    output["study_evidence"] = {
        str(p.relative_to(root)): {
            name: digest(p / name)
            for name in ["manifest.json", "cohort_plan.json", "evaluation.json"]
        }
        for p in studies
    }
    output["model_ids"] = [read(p / "manifest.json")["llm"]["model"] for p in studies]
    diagnostics = []
    for study, plan in zip(studies, plans, strict=True):
        rows = [read(study / "attempts" / f"{identity(item)}.json") for item in plan["schedule"]]
        agents = [a for row in rows for a in row["execution"]["agent_results"]]
        diagnostics.append(
            dict(
                agent_calls=len(agents),
                intermediate_length_limited=sum(
                    a["finish_reason"] == "length" for a in agents if a["node_id"] != 99
                ),
                final_length_limited=sum(
                    a["finish_reason"] == "length" for a in agents if a["node_id"] == 99
                ),
                context_truncated=sum(a["truncated"] for a in agents),
                invalid_final_artifacts=sum(row["artifact"] is None for row in rows),
            )
        )
    output["generation_diagnostics"] = diagnostics
    if output["model_ids"][0] == output["model_ids"][1]:
        raise ValueError("Expected different model IDs")
    return output


def verify_comparison(directory, root=ROOT):
    from scripts.verify_qwen_development import archived_sources, read, require

    manifest = read(directory / "manifest.json")
    archived_sources(directory, manifest)
    studies = [root / p for p in manifest["studies"]]
    require(
        evidence(studies, root) == read(directory / "comparison.json"),
        "Matched model comparison changed",
    )
    return dict(
        model_pilots=2,
        paired_workflows=12,
        task_families=3,
        gnn_predictions_evaluated=False,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    from scripts.verify_qwen_development import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "results/fixed_cap_qwen_pilot_v1")
    parser.add_argument(
        "--candidate", type=Path, default=ROOT / "results/fixed_cap_qwen4b_pilot_v1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/fixed_cap_model_comparison_v1"
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_comparison(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior analyses; choose a new output directory")
    studies = [p.resolve() for p in [args.reference, args.candidate]]
    result = evidence(studies)
    manifest = dict(
        studies=[str(p.relative_to(ROOT)) for p in studies],
        source_sha256={str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))},
    )
    args.output.mkdir(parents=True)
    for name, value in [("manifest.json", manifest), ("comparison.json", result)]:
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(Path(__file__), str(Path(__file__).relative_to(ROOT)))
    print(json.dumps({k: v for k, v in result.items() if k != "paired_workflows"}, indent=2))


if __name__ == "__main__":
    main()
