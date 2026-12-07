#!/usr/bin/env python3
"""Freeze supplementary development tables and standalone figures without editing the report."""

import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "expanded.json": "results/expanded_fixed_cap_4b_v1/evaluation.json",
    "calibration.json": "artifacts/followup_calibration_v1/assessment.json",
    "kernels.json": "artifacts/followup_kernel_heads_v1/assessment.json",
    "search.csv": "artifacts/followup_search_v1/policy_summary.csv",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def tables(inputs):
    expanded = json.loads((inputs / "expanded.json").read_text())
    rows = [
        dict(task_id=task, design=design, **record)
        for task, designs in sorted(expanded["tasks"].items())
        for design, record in sorted(designs.items())
    ]
    comparisons = []
    for stage in ["calibration", "kernels"]:
        data = json.loads((inputs / f"{stage}.json").read_text())
        for recipe, metrics in data["metrics"].items():
            comparisons.append(
                dict(
                    assessment=stage,
                    recipe=recipe,
                    brier=metrics.get("brier", ""),
                    log_loss=metrics.get("log_loss", ""),
                    selected_binary_quality=metrics.get(
                        "mean_top1_binary_quality", metrics.get("mean_selected_binary_quality", "")
                    ),
                )
            )
    return {
        "expanded_workflows.csv": csv_bytes(rows),
        "held_out_comparisons.csv": csv_bytes(comparisons),
        "budgeted_search.csv": (inputs / "search.csv").read_bytes(),
    }


def figures(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = list(csv.DictReader((directory / "expanded_workflows.csv").open()))
    tasks = sorted({r["task_id"] for r in rows})
    designs = ["direct", "chain", "bypass", "fan_in"]
    values = np.array(
        [
            [
                next(float(r["score"]) for r in rows if r["task_id"] == t and r["design"] == d)
                for d in designs
            ]
            for t in tasks
        ]
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
    image = ax.imshow(values, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(4), ["Direct", "Chain", "Bypass", "Fan-in"])
    ax.set_yticks(
        range(6),
        [
            "Matching",
            "Intervals",
            "Cycle coloring",
            "Rooted tree",
            "Feedback removal",
            "Bottleneck path",
        ],
    )
    for i in range(6):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if values[i, j] > 0.75 else "black",
            )
    ax.set_title("Six authored development families; one trial per design")
    fig.colorbar(image, ax=ax, label="Fraction of assertions passed")
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"expanded_workflows.{suffix}", dpi=200)
    plt.close(fig)
    rows = list(csv.DictReader((directory / "budgeted_search.csv").open()))
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    for policy, label in [
        ("gat_runner", "Calibrated GAT"),
        ("uniform_random_alternatives", "Exact random-order expectation"),
    ]:
        subset = [r for r in rows if r["policy"] == policy]
        ax.plot(
            [int(r["budget_agent_turns"]) for r in subset],
            [float(r["mean_success"]) for r in subset],
            marker="o",
            label=label,
        )
    ax.axhline(5 / 9, linestyle=":", color="gray", label="Always direct: 5/9")
    ax.axhline(8 / 9, linestyle="--", color="gray", label="Candidate-pool oracle: 8/9")
    ax.set(
        xlabel="Maximum planned agent turns (direct first)",
        ylabel="Family-macro all-assertion success",
        xticks=[1, 5, 9, 13],
        ylim=(0.5, 0.95),
        title="Retrospective measured-pool simulation; nine development families",
    )
    ax.legend(fontsize=8)
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"budgeted_search.{suffix}", dpi=200)
    plt.close(fig)


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha(directory / name) != digest:
            raise ValueError(f"Follow-up asset changed: {name}")
    for name, expected in tables(directory / "inputs").items():
        if (directory / name).read_bytes() != expected:
            raise ValueError(f"Follow-up table arithmetic differs: {name}")
    return dict(tables=3, figure_pairs=2, files_written=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/followup_assets_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior assets; choose a new output")
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True)
    for name, relative in INPUTS.items():
        shutil.copyfile(ROOT / relative, inputs / name)
    for name, content in tables(inputs).items():
        (args.output / name).write_bytes(content)
    figures(args.output)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "SUPPLEMENTARY DEVELOPMENT EVIDENCE. Not an independent test.\n"
        "Six new authored families have one trial/design; three earlier families have two.\n"
        "Predictors exclude all designs and repeats of the assessment family.\n"
        "Calibration choices were fixed after six follow-up outcomes were observed.\n"
        "Kernel heads and budget simulations are post-hoc follow-ups to failed comparisons.\n"
        "Both predictor screens failed. No advantage over non-graph controls is established.\n"
        "Budget curves use saved outcomes and executable test feedback, not fresh policy runs.\n"
        "Estimated policy costs are counterfactual, not realized savings.\n"
        "All six fixed alternative orders are included in the CSV, without selecting a winner.\n"
        "The previous v3 bundle remains unchanged; these assets are a separate local supplement.\n"
    )
    files = {
        str(p.relative_to(args.output)): sha(p)
        for p in sorted(args.output.rglob("*"))
        if p.is_file()
    }
    manifest = dict(files=files, original_inputs={v: sha(ROOT / v) for v in INPUTS.values()})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
