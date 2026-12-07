#!/usr/bin/env python3
"""Freeze report-ready data and figures from completed studies; no inference/report edits."""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

INPUTS = {
    "source": "artifacts/probability_development_v1/summary.json",
    "source_protocol": "artifacts/probability_development_v1/protocol.json",
    "transfer": "results/qwen_probability_transfer_v1/evaluation.json",
    "paired_calibration": "artifacts/qwen_budget_calibration_development_v2/summary.json",
    "budget_pairs": "results/qwen_final_budget_development_v1/evaluation.json",
    "raw_delivery": "results/qwen_code_delivery_development_v1/evaluation.json",
    "block_delivery": "results/qwen_code_delivery_development_v2/evaluation.json",
    "training": "results/broader_qwen_training_v1/collection_summary.json",
    "adapters": "artifacts/broader_target_adapters_v1/summary.json",
    "model_comparison": "artifacts/fixed_cap_model_comparison_v1/comparison.json",
    "pilot_27b": "results/fixed_cap_qwen_pilot_v1/evaluation.json",
    "pilot_4b": "results/fixed_cap_qwen4b_pilot_v1/evaluation.json",
}
SOURCE_LABELS = {
    "selected_gat": "GAT",
    "selected_no_edges": "No-edge GAT",
    "selected_pooled": "Pooled nodes",
    "cost_logistic": "Cost/size",
    "training_prevalence": "Prevalence",
}


def tables(inputs):
    source = [
        dict(
            model=label,
            **{
                k: inputs["source"]["models"][name][k]
                for k in [
                    "brier",
                    "log_loss",
                    "r2",
                    "within_task_concordance",
                    "recorded_pool_top1_quality",
                ]
            },
            scope="Nested task-grouped source development; observational recorded-pool selection",
        )
        for name, label in SOURCE_LABELS.items()
    ]
    transfer = [
        dict(
            policy=name,
            **{k: row[k] for k in ["mean_top1", "mean_top2", "top1_subset_tokens"]},
            scope="Six curated target tasks; exhaustive reference cost separate from policy tokens",
        )
        for name, row in inputs["transfer"]["policies"].items()
    ]
    adapters = [
        dict(
            model=name,
            **metrics,
            scope="Two validation task groups used for regularization selection; not a fresh test",
        )
        for name, metrics in inputs["adapters"]["validation"].items()
    ]
    calibration = [
        dict(
            model=name,
            brier=row["brier"],
            log_loss=row["log_loss"],
            mean_top1=row["mean_top1"],
            scope="Nested six-task development on paired cached prefixes",
        )
        for name, row in inputs["paired_calibration"]["models"].items()
    ]
    workflows = []
    for model, key in [("27B", "pilot_27b"), ("4B Q8", "pilot_4b")]:
        for tid, designs in inputs[key]["tasks"].items():
            for design, row in designs.items():
                workflows.append(
                    dict(
                        model=model,
                        task_id=tid,
                        workflow=design,
                        **row,
                        scope="Three-family development pilot; one execution per model/workflow",
                    )
                )
    delivery = []
    for name, key in [("Raw source v1", "raw_delivery"), ("Single block v2", "block_delivery")]:
        r = inputs[key]
        delivery.append(
            dict(
                contract=name,
                inputs=24,
                format_valid=r["parseable_sources"],
                correct=r["correct_inputs"],
                baseline_correct=r["baseline_correct_inputs"],
                new_call_tokens=r["actual_new_call_tokens"],
                gate_passed=r["development_gate_passed"],
                scope="Inspected development tasks; final-only calls with cached prefixes",
            )
        )
    # Disjoint accounting units: each collector directory contributes once.
    ledger = [
        dict(
            study=key,
            workflows_or_conditions=counts,
            actual_new_tokens=inputs[key][field],
            scope=scope,
        )
        for key, field, counts, scope in [
            ("transfer", "actual_tokens", 48, "Full workflows"),
            ("raw_delivery", "actual_new_call_tokens", 24, "Final-only cached-prefix calls"),
            ("block_delivery", "actual_new_call_tokens", 24, "Final-only cached-prefix calls"),
            ("training", "actual_tokens", 64, "32 full workflows plus 32 final-only calls"),
            ("pilot_27b", "actual_tokens", 12, "Full workflows"),
            ("pilot_4b", "actual_tokens", 12, "Full workflows"),
        ]
    ]
    if "budget_pairs" in inputs:
        ledger.insert(
            1,
            dict(
                study="budget_pairs",
                workflows_or_conditions=24,
                actual_new_tokens=inputs["budget_pairs"]["actual_new_call_tokens"],
                scope="Final-only cached-prefix calls at cap 2048",
            ),
        )
    return {
        "source_prediction.csv": source,
        "target_selection.csv": transfer,
        "target_adapters_validation.csv": adapters,
        "paired_calibration_development.csv": calibration,
        "fixed_cap_workflows.csv": workflows,
        "delivery_contracts.csv": delivery,
        "collection_costs.csv": ledger,
    }


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def figures(inputs, output):
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/.plot_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    saved = []

    def save(fig, name):
        fig.tight_layout()
        for ext in ["pdf", "png"]:
            path = output / f"{name}.{ext}"
            fig.savefig(path, dpi=220, bbox_inches="tight")
            saved.append(path.name)
        plt.close(fig)

    rows = tables(inputs)["source_prediction.csv"]
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    ax.barh(
        [r["model"] for r in rows],
        [r["brier"] for r in rows],
        color=["#276A9C", "#879BAA", "#879BAA", "#C48A39", "#B7B7B7"],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 0.25)
    ax.set_xlabel("Brier error (lower is better)")
    ax.set_title("Source development: 5,889 workflows / 233 task groups")
    save(fig, "source_prediction_controls")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True, layout="constrained")
    designs = ["direct", "chain", "bypass", "fan_in"]
    tids = ["910001", "910002", "910003"]
    for ax, key, title in zip(
        axes, ["pilot_27b", "pilot_4b"], ["27B reference", "4B Q8"], strict=True
    ):
        matrix = np.array(
            [[inputs[key]["tasks"][tid][d]["score"] for d in designs] for tid in tids]
        )
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(4), ["Direct", "Chain", "Bypass", "Fan-in"], rotation=20)
        ax.set_yticks(range(3), ["Route", "Scheduling", "Exact cover"])
        ax.set_title(title)
        for i in range(3):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.2f}",
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > 0.6 else "black",
                )
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Fraction of assertions passed", shrink=0.8)
    # Colorbar layout uses explicit margins instead of tight_layout.
    for ext in ["pdf", "png"]:
        path = output / f"fixed_cap_model_comparison.{ext}"
        fig.savefig(path, dpi=220, bbox_inches="tight")
        saved.append(path.name)
    plt.close(fig)
    names = ["frozen_gnn_selected", "gnn_selected_runner", "runner", "cap_prior"]
    labels = ["Frozen GNN", "GNN + runner", "Runner only", "Cap prior"]
    vals = inputs["adapters"]["validation"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, metric, label in zip(
        axes, ["brier", "log_loss"], ["Brier error", "Log loss"], strict=True
    ):
        ax.barh(
            labels,
            [vals[name][metric] for name in names],
            color=["#879BAA", "#276A9C", "#879BAA", "#C48A39"],
        )
        ax.invert_yaxis()
        ax.set_xlabel(label + " (lower is better)")
    fig.suptitle("Target adapter validation: 16 conditions / 2 task groups", fontsize=11)
    save(fig, "target_adapter_validation")
    return saved


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        path = (directory / name).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or hashlib.sha256(path.read_bytes()).hexdigest() != sha
        ):
            raise ValueError("Final asset checksum or path differs")
    inputs = {
        key: json.loads((directory / "evidence" / f"{key}.json").read_text())
        for key in manifest["inputs"]
    }
    for name, rows in tables(inputs).items():
        if (directory / name).read_bytes() != csv_bytes(rows):
            raise ValueError("Final table arithmetic differs")
    for key, item in manifest["inputs"].items():
        if (
            hashlib.sha256((directory / "evidence" / f"{key}.json").read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Frozen summary differs from original evidence binding")
    return dict(tables_reconstructed=7, figure_files=6, provider_calls_made=0, files_written=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/final_assets_v2")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve frozen assets; choose a new output")
    inputs = {key: json.loads((ROOT / path).read_text()) for key, path in INPUTS.items()}
    args.output.mkdir(parents=True)
    (args.output / "evidence").mkdir()
    import zipfile

    source_bytes = Path(__file__).read_bytes()
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("scripts/build_final_assets.py", source_bytes)
    for key, path in INPUTS.items():
        (args.output / "evidence" / f"{key}.json").write_bytes((ROOT / path).read_bytes())
    for name, rows in tables(inputs).items():
        (args.output / name).write_bytes(csv_bytes(rows))
    figures(inputs, args.output)
    (args.output / "README.txt").write_text(
        "Frozen data/figure handoff; no manuscript generation.\n"
        "source_prediction_controls: nested source development, not Qwen accuracy.\n"
        "fixed_cap_model_comparison: 3 curated families, "
        "1 execution/design/model; partial scores.\n"
        "target_adapter_validation: 2 task groups used for selection; "
        "not independent test evidence.\n"
        "Do not combine studies or count workflow variants as independent tasks.\n"
        "Collection costs count each listed collector once; this is not all project spending.\n"
        "No GNN advantage over no-edge/pooled/direct controls is established.\n"
        "The four reserved target tasks remain unmeasured.\n"
        "Figure captions must retain these limits. Original measurements remain unchanged.\n"
    )
    manifest = dict(
        protocol="final-report-assets-v1",
        inputs={
            key: dict(path=path, sha256=hashlib.sha256((ROOT / path).read_bytes()).hexdigest())
            for key, path in INPUTS.items()
        },
        files={
            str(p.relative_to(args.output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.output.rglob("*")
            if p.is_file()
        },
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        scope="Selected completed evidence and derived assets; "
        "no new trials, report text, or fresh tests.",
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
