#!/usr/bin/env python3
"""Prepare target train/validation graphs while excluding reserved test tasks."""

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def prepare(directory, root=ROOT):
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.transfer import checksum

    plan = read(directory / "cohort_plan.json")
    manifest = read(directory / "manifest.json")
    summary = read(directory / "collection_summary.json")
    excluded = {t["task_id"] for t in plan["partitions"]["test"]}
    partitions = {"train": [], "validation": []}
    bindings = {}
    candidates = {
        (t["task_id"], c["topology_id"]): c
        for part in ["train", "validation"]
        for t in plan["partitions"][part]
        for c in t["candidates"]
    }
    for relative, sha in summary["evidence_sha256"].items():
        path = directory / relative
        row = read(path)
        require(
            digest(path) == sha and row["status"] == "ok", "Training evidence changed or unfinished"
        )
        part = row["partition"]
        require(part in partitions and row["task_id"] not in excluded, "Reserved test leakage")
        paired = relative.startswith("paired_attempts/")
        candidate = candidates[row["task_id"], row["topology_id"]]
        graph = copy.deepcopy(candidate["graph"])
        if not paired:
            require(graph == row["graph"], "Measured baseline graph differs")
        target = int(row["evaluation"]["passed"] == row["evaluation"]["total"])
        graph.update(performance=float(target), label=target)
        graph["metadata"].update(
            model=manifest["llm"]["model"],
            data_use=part,
            final_completion_cap=128 if paired else 1024,
            intermediate_completion_cap=1024,
            label_definition="all_assertions_pass_binary",
            measurement_sha256=sha,
            context_sampling="cached_prefix" if paired else "full_workflow",
        )
        graph["metadata"]["input_sha256"] = checksum(
            {
                "graph": candidate["graph"],
                "final_cap": graph["metadata"]["final_completion_cap"],
                "intermediate_cap": 1024,
            }
        )
        partitions[part].append(graph)
        bindings[relative] = sha
    require(
        tuple(map(len, partitions.values())) == (48, 16),
        "Target development split coverage differs",
    )
    old = root / "results/qwen_code_delivery_development_v2"
    old_plan, old_summary = (read(old / name) for name in ["plan.json", "evaluation.json"])
    require(old_summary["development_gate_passed"], "Earlier delivery data failed its gate")
    auxiliary = []
    for case in old_plan["cases"]:
        name = f"{case['task_id']}_{case['workflow']}_r0_python_block.json"
        path = old / "attempts" / name
        row = read(path)
        require(
            digest(path) == old_summary["attempt_sha256"][name] and row["status"] == "ok",
            "Earlier delivery evidence differs",
        )
        require(case["task_id"] not in excluded, "Earlier data overlaps reserved tests")
        graph = copy.deepcopy(case["graph"])
        graph.update(performance=float(row["binary_success"]), label=row["binary_success"])
        graph["metadata"].update(
            model=manifest["llm"]["model"],
            data_use="auxiliary_train_inspected",
            final_completion_cap=1024,
            intermediate_completion_cap=1024,
            label_definition="all_assertions_pass_binary",
            measurement_sha256=digest(path),
            context_sampling="cached_prefix",
            input_sha256=checksum(
                {"graph": case["graph"], "final_cap": 1024, "intermediate_cap": 1024}
            ),
        )
        auxiliary.append(graph)
    all_groups = [
        {f"{g['metadata']['source']}:{g['metadata']['task_id']}" for g in values}
        for values in partitions.values()
    ]
    require(all_groups[0].isdisjoint(all_groups[1]), "Training/validation task overlap")
    return {
        "protocol": "broader-target-training-data-v1",
        "training_graphs": partitions["train"],
        "validation_graphs": partitions["validation"],
        "auxiliary_training_graphs": auxiliary,
        "reserved_test_task_ids": sorted(excluded),
        "training_task_groups": sorted(all_groups[0]),
        "validation_task_groups": sorted(all_groups[1]),
        "collection_summary_sha256": digest(directory / "collection_summary.json"),
        "earlier_delivery_evaluation_sha256": digest(old / "evaluation.json"),
        "evidence_sha256": bindings,
        "scope": "Target training/validation preparation only. Six new training and two validation "
        "groups, plus six optional previously inspected auxiliary training groups. Four reserved "
        "test groups have no labels here. Paired low-cap records share cached prefixes with "
        "their baseline; keep all variants/caps of each task together. Metadata outcome hashes "
        "and sampling/partition fields are provenance, never pre-execution model features. "
        "Final/intermediate caps, task text, graph, and delivery contract are public inputs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/broader_qwen_training_v1")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/broader_qwen_training_data_v1.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing data; choose another output")
    value = prepare(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                k: len(value[k])
                for k in ["training_graphs", "validation_graphs", "auxiliary_training_graphs"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
