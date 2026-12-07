#!/usr/bin/env python3
"""Freeze final confirmation tables and scientific figures without editing the report."""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TABLES = [
    "policy_summary.csv",
    "policy_by_family.csv",
    "paired_comparisons.csv",
    "prediction_metrics.csv",
]


def figures(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((directory / "inputs/summary.json").read_text())
    rows = list(csv.DictReader((directory / "policy_summary.csv").open()))
    choices = [
        ("nested_gat_rank", "GAT"),
        ("nested_no_edge_rank", "No-edge"),
        ("nested_pooled_rank", "Pooled"),
        (summary["fixed_policy"], "Fixed fan-in first"),
        ("uniform_random_alternatives", "Exact random expectation"),
    ]
    values = [
        next(r for r in rows if r["policy"] == name and r["budget_agent_turns"] == "5")
        for name, _ in choices
    ]
    labels = [label for _, label in choices] + ["Direct only"]
    quality = [float(r["mean_success"]) for r in values] + [
        summary["metrics"]["always_direct"]["mean_selected_binary_quality"]
    ]
    cost = [float(r["mean_estimated_tokens"]) for r in values] + [
        summary["metrics"]["always_direct"]["mean_selected_estimated_tokens"]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained", sharey=True)
    axes[0].barh(labels, quality)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Family-macro success")
    axes[1].barh(labels, cost)
    axes[1].set_xlabel("Estimated tokens per task/run")
    for i, (q, c) in enumerate(zip(quality, cost, strict=True)):
        axes[0].text(q + 0.015, i, f"{q:.1%}", va="center", fontsize=8)
        axes[1].text(c + 120, i, f"{c:,.0f}", va="center", fontsize=8)
    axes[1].set_xlim(0, max(cost) * 1.25)
    fig.suptitle(
        "Six-family frozen confirmation: maximum five agent turns\n"
        "Measured-pool estimates; direct-only uses one turn"
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"confirmation_selection.{suffix}", dpi=200)
    plt.close(fig)
    paired = [r for r in summary["paired_comparisons"] if r["measure"] == "success"]
    means = [100 * r["mean_difference"] for r in paired]
    lower = [100 * (r["mean_difference"] - r["lower_95"]) for r in paired]
    upper = [100 * (r["upper_95"] - r["mean_difference"]) for r in paired]
    names = {
        "uniform_random_alternatives": "Random",
        summary["fixed_policy"]: "Fixed fan-in",
        "nested_no_edge_rank": "No-edge",
        "nested_pooled_rank": "Pooled",
    }
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    ax.errorbar(means, range(len(paired)), xerr=[lower, upper], fmt="o", capsize=4)
    ax.set_yticks(range(len(paired)), ["GAT minus " + names[r["comparator"]] for r in paired])
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linestyle="--")
    ax.set(
        xlabel="Success difference (percentage points)",
        title="Paired 95% family-bootstrap intervals; six authored families",
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"confirmation_uncertainty.{suffix}", dpi=200)
    plt.close(fig)


def verify(directory):
    from scripts.build_target_training_assets import digest

    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Confirmation asset changed")
    for name in TABLES:
        if (directory / name).read_bytes() != (directory / "inputs" / name).read_bytes():
            raise ValueError("Confirmation table differs from frozen analysis")
    return dict(tables=4, figure_pairs=2, files_written=0)


def main():
    from scripts.build_target_training_assets import digest
    from scripts.confirmation_analysis import verify as verify_analysis

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/confirmation_assets_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve earlier assets")
    parent = ROOT / "artifacts/confirmation_4b_analysis_v1"
    verify_analysis(parent)
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True)
    bindings = {}
    for name in ["summary.json", *TABLES]:
        shutil.copyfile(parent / name, inputs / name)
        bindings[str((parent / name).relative_to(ROOT))] = digest(parent / name)
        if name in TABLES:
            shutil.copyfile(parent / name, args.output / name)
    figures(args.output)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "FINAL CONFIRMATION: 48 workflows / 156 calls / 364,782 actual collection tokens.\n"
        "All 48 programs replayed; all predictions frozen before generation; zero new fits.\n"
        "Five-turn GAT/no-edge/pooled/fan-in-first success: 50%; random expectation: 44.4%.\n"
        "Direct-only success: 33.3%, using one turn.\n"
        "GAT minus random: +5.56 points, paired family-bootstrap 95% interval [-16.67,33.33].\n"
        "GAT estimated tokens 9,491.33 versus random 7,839.33; same quality/cost as fan-in.\n"
        "Confirmation screens fail. No reliable learned-ranking or message-passing gain.\n"
        "Six curated authored families are not a representative public benchmark.\n"
        "Family intervals have limited resolution. Counterfactual costs are not realized savings.\n"
        "Previous studies and ZIPs are unchanged. These later assets are local supplements.\n"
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
