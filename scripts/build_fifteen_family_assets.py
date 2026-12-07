#!/usr/bin/env python3
"""Freeze completed fifteen-family development results, including the fixed baseline."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tables(inputs):
    from scripts.build_target_training_assets import csv_bytes

    assessment = json.loads((inputs / "assessment.json").read_text())
    rows = [dict(policy=name, **metrics) for name, metrics in assessment["metrics"].items()]
    folds = [
        dict(policy=f["recipe"], assessment_family=f["assessment_family"], **f["selected"])
        for f in assessment["folds"]
    ]
    return {
        "prediction_metrics.csv": csv_bytes(rows),
        "nested_selection.csv": csv_bytes(folds),
        "search_budgets.csv": (inputs / "policy_summary.csv").read_bytes(),
    }


def figures(directory):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader((directory / "search_budgets.csv").open()))
    policies = [
        ("nested_gat_rank", "GAT ranking"),
        ("nested_no_edge_rank", "No-edge ranking"),
        ("fixed_fan_in_bypass_chain", "Fixed fan-in first"),
        ("uniform_random_alternatives", "Exact random expectation"),
    ]
    values = [
        next(
            float(r["mean_success"])
            for r in rows
            if r["policy"] == policy and r["budget_agent_turns"] == "5"
        )
        for policy, _ in policies
    ]
    direct = next(float(r["mean_success"]) for r in rows if r["budget_agent_turns"] == "1")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.barh([label for _, label in policies] + ["Always direct"], values + [direct])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set(
        xlabel="Family-macro all-assertion success",
        title="15-family development: maximum five planned agent turns",
    )
    for i, value in enumerate(values + [direct]):
        ax.text(value + 0.015, i, f"{value:.1%}", va="center")
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"five_call_selection.{suffix}", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for policy, label in policies:
        subset = [r for r in rows if r["policy"] == policy]
        ax.plot(
            [int(r["budget_agent_turns"]) for r in subset],
            [float(r["mean_success"]) for r in subset],
            marker="o",
            label=label,
        )
    ax.set(
        xlabel="Maximum planned agent turns",
        ylabel="Family-macro success",
        title="Post-hoc development; retrospective measured-pool policies",
        xticks=[1, 5, 9, 13],
    )
    ax.legend(fontsize=8)
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"development_search.{suffix}", dpi=200)
    plt.close(fig)


def verify(directory):
    from scripts.build_target_training_assets import digest

    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Fifteen-family asset changed")
    for name, content in tables(directory / "inputs").items():
        if (directory / name).read_bytes() != content:
            raise ValueError("Fifteen-family table differs")
    return dict(tables=3, figure_pairs=2, files_written=0)


def main():
    from scripts.build_target_training_assets import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/fifteen_family_assets_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve earlier assets")
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True)
    parent = ROOT / "artifacts/expanded_target_gnn_v1"
    bindings = {}
    for name in ["assessment.json", "policy_summary.csv"]:
        shutil.copyfile(parent / name, inputs / name)
        bindings[str((parent / name).relative_to(ROOT))] = digest(parent / name)
    for name, content in tables(inputs).items():
        (args.output / name).write_bytes(content)
    figures(args.output)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "FIFTEEN-FAMILY DEVELOPMENT, not independent confirmation.\n"
        "Includes all 96 trials / 60 distinct inputs; repeats/designs stay within family.\n"
        "At five calls GAT and no-edge both reach 66.7%; exact random is 57.8%.\n"
        "Fixed fan-in first also reaches 66.7%; no learned advantage over that policy is shown.\n"
        "The fixed comparator was chosen from development outcomes, before new confirmation.\n"
        "Search costs are counterfactual from the measured pool, not realized savings.\n"
        "Figures include every named main control. Full budgets and fixed orders remain in CSV.\n"
        "New six-family confirmation outcomes are separate and must never train these selectors.\n"
    )
    files = {
        str(p.relative_to(args.output)): digest(p) for p in args.output.rglob("*") if p.is_file()
    }
    (args.output / "manifest.json").write_text(
        json.dumps(dict(files=files, input_bindings=bindings), indent=2) + "\n"
    )
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
