#!/usr/bin/env python3
"""Standalone tables/figures for the two preserved target-training assessments."""

import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {"fixed_epoch": "target_trained_gnn_v1", "nested": "target_regularized_gnn_v1"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_bytes(rows):
    buffer = io.StringIO(newline="")
    keys = sorted(set().union(*(r.keys() for r in rows)))
    writer = csv.DictWriter(buffer, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def tables(inputs):
    metrics, selections, budgets = [], [], []
    for stage in STUDIES:
        assessment = json.loads((inputs / f"{stage}_assessment.json").read_text())
        metrics.extend(
            dict(stage=stage, recipe=name, **m) for name, m in assessment["metrics"].items()
        )
        if stage == "nested":
            for fold in assessment["folds"]:
                selections.append(
                    dict(
                        recipe=fold["recipe"],
                        assessment_family=fold["assessment_family"],
                        **fold["selected"],
                    )
                )
        budgets.extend(
            dict(stage=stage, **row)
            for row in csv.DictReader((inputs / f"{stage}_search.csv").open())
        )
    return {
        "prediction_metrics.csv": csv_bytes(metrics),
        "nested_selections.csv": csv_bytes(selections),
        "search_budgets.csv": csv_bytes(budgets),
    }


def figures(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = list(csv.DictReader((directory / "prediction_metrics.csv").open()))
    choices = [
        ("fixed_epoch", "previous_training_prevalence", "Prevalence"),
        ("fixed_epoch", "gat_rank", "Fixed-epoch GAT"),
        ("nested", "nested_gat_rank", "Nested GAT"),
        ("nested", "nested_no_edge_rank", "Nested no-edge"),
        ("nested", "nested_pooled_rank", "Nested pooled"),
    ]
    values = [
        next(float(r["brier"]) for r in metrics if r["stage"] == stage and r["recipe"] == recipe)
        for stage, recipe, _ in choices
    ]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.barh([label for _, _, label in choices], values)
    ax.invert_yaxis()
    ax.set(
        xlabel="Family-held-out Brier score (lower is better)",
        title="Nine-family post-hoc development; all three seeds ensembled",
    )
    for i, value in enumerate(values):
        ax.text(value + 0.005, i, f"{value:.3f}", va="center")
    ax.set_xlim(0, max(values) + 0.07)
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"target_prediction.{suffix}", dpi=200)
    plt.close(fig)
    rows = list(csv.DictReader((directory / "search_budgets.csv").open()))
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for stage, policy, label in [
        ("fixed_epoch", "gat_rank", "Fixed-epoch GAT"),
        ("nested", "nested_gat_rank", "Nested GAT"),
        ("nested", "uniform_random_alternatives", "Exact random-order expectation"),
    ]:
        subset = [r for r in rows if r["stage"] == stage and r["policy"] == policy]
        ax.plot(
            [int(r["budget_agent_turns"]) for r in subset],
            [float(r["mean_success"]) for r in subset],
            marker="o",
            label=label,
        )
    ax.axhline(5 / 9, color="gray", linestyle=":", label="Always direct")
    ax.set(
        xlabel="Maximum planned agent turns",
        ylabel="Family-macro all-assertion success",
        title="Direct-first retrospective search; saved outcomes and test feedback",
        xticks=[1, 5, 9, 13],
        ylim=(0.5, 0.95),
    )
    ax.legend(fontsize=8)
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"target_search.{suffix}", dpi=200)
    plt.close(fig)


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Target-training asset changed")
    for name, content in tables(directory / "inputs").items():
        if (directory / name).read_bytes() != content:
            raise ValueError("Target-training table arithmetic differs")
    return dict(tables=3, figure_pairs=2, files_written=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/target_training_assets_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve old assets; choose a new output")
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True)
    bindings = {}
    for stage, name in STUDIES.items():
        for source, target in [
            ("assessment.json", "assessment.json"),
            ("policy_summary.csv", "search.csv"),
        ]:
            path = ROOT / "artifacts" / name / source
            shutil.copyfile(path, inputs / f"{stage}_{target}")
            bindings[str(path.relative_to(ROOT))] = digest(path)
    for name, content in tables(inputs).items():
        (args.output / name).write_bytes(content)
    figures(args.output)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "POST-HOC TARGET TRAINING; nine authored development families, not independent tests.\n"
        "All designs/repeats of an assessment family are excluded from training.\n"
        "Fixed-epoch study precedes nested regularization; both are preserved in full.\n"
        "Nested duration/shrinkage choices use inner training-family outcomes only.\n"
        "Every model receives the same public runner summaries, including topology summaries.\n"
        "A no-edge comparison isolates message passing beyond those structural summaries.\n"
        "All three seeds contribute equally; individual fixed-epoch seeds remain in the CSV.\n"
        "Search costs are retrospective estimates, not realized savings or fresh policy runs.\n"
        "These methods adapt ideas from prior work; they do not reproduce those papers.\n"
    )
    files = {
        str(p.relative_to(args.output)): digest(p)
        for p in sorted(args.output.rglob("*"))
        if p.is_file()
    }
    (args.output / "manifest.json").write_text(
        json.dumps(dict(files=files, original_inputs=bindings), indent=2) + "\n"
    )
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
