#!/usr/bin/env python3
"""Compact family-level replacement for the sparse confirmation interval plot."""

import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
POLICIES = ["nested_gat_rank", "fixed_fan_in_bypass_chain", "uniform_random_alternatives"]
LABELS = ["Min-cost flow", "Quorum", "Graph game", "Crossings", "Superstring", "Tree partition"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(directory):
    import numpy as np

    rows = list(csv.DictReader((directory / "inputs/policy_by_family.csv").open()))
    ids = sorted({r["task_id"] for r in rows})
    if ids != [str(i) for i in range(940001, 940007)]:
        raise ValueError("Unexpected confirmation family coverage")
    lookup = {
        (r["task_id"], r["policy"]): float(r["success"])
        for r in rows
        if r["budget_agent_turns"] == "5"
    }
    values = np.array([[lookup[tid, p] for p in POLICIES] for tid in ids])
    for tid in ids:
        for policy in ["nested_no_edge_rank", "nested_pooled_rank", POLICIES[1]]:
            if lookup[tid, policy] != lookup[tid, POLICIES[0]]:
                raise ValueError("Caption assumes these policies match in every family")
    comparison = json.loads((directory / "inputs/summary.json").read_text())
    interval = next(
        r
        for r in comparison["paired_comparisons"]
        if r["measure"] == "success" and r["comparator"] == POLICIES[2]
    )
    return ids, np.vstack([values, values.mean(axis=0)]), interval


def table_bytes(ids, values):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["task_id", "family", *POLICIES])
    for tid, label, row in zip([*ids, "macro_mean"], [*LABELS, "Mean"], values, strict=True):
        writer.writerow([tid, label, *map(float, row)])
    return stream.getvalue().encode()


def render(directory, values, interval):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with plt.rc_context(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    ):
        fig, ax = plt.subplots(figsize=(3.5, 3.25))
        fig.subplots_adjust(left=0.31, right=0.98, top=0.79, bottom=0.18)
        ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_xticks(range(3), ["GAT", "Fixed\nfan-in", "Random\nexpectation"])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=5)
        ax.set_yticks(range(7), [*LABELS, "Mean"])
        for i in range(7):
            for j in range(3):
                value = values[i, j]
                label = f"{100 * value:.1f}%" if i == 6 or 0 < value < 1 else f"{100 * value:.0f}%"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold" if i == 6 else "normal",
                    color="white" if value >= 0.65 else "black",
                )
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        ax.axhline(5.5, color="black", linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.suptitle("Confirmation success by family", y=0.98, fontsize=10)
        fig.text(
            0.5, 0.91, "Five-agent-turn ceiling; two runs per layout", ha="center", fontsize=7.5
        )
        fig.text(
            0.5,
            0.105,
            f"GAT − random: {100 * interval['mean_difference']:+.1f} percentage points",
            ha="center",
            fontsize=7.5,
        )
        fig.text(
            0.5,
            0.055,
            f"95% family-bootstrap interval: [{100 * interval['lower_95']:.1f}, "
            f"{100 * interval['upper_95']:+.1f}]",
            ha="center",
            fontsize=7.5,
        )
        for suffix in ["pdf", "png"]:
            fig.savefig(directory / f"confirmation_by_family.{suffix}", dpi=240)
        plt.close(fig)


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Readable confirmation asset changed")
    ids, values, _ = data(directory)
    if (directory / "confirmation_by_family.csv").read_bytes() != table_bytes(ids, values):
        raise ValueError("Family figure values differ from frozen source table")
    return dict(families=6, tables=1, figure_pairs=1, experiment_results_changed=False)


def main():
    from scripts.build_confirmation_assets import verify as verify_original

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/confirmation_assets_v2")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve prior figures; choose a new output")
    parent = ROOT / "artifacts/confirmation_assets_v1"
    verify_original(parent)
    (args.output / "inputs").mkdir(parents=True)
    sources = {
        "policy_by_family.csv": parent / "policy_by_family.csv",
        "summary.json": parent / "inputs/summary.json",
    }
    for name, path in sources.items():
        shutil.copyfile(path, args.output / "inputs" / name)
    ids, values, interval = data(args.output)
    (args.output / "confirmation_by_family.csv").write_bytes(table_bytes(ids, values))
    render(args.output, values, interval)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "Visual replacement only; all source measurements, scores and intervals are unchanged.\n"
        "Cell values average the two paired direct-first runs within each family.\n"
        "Random cells are exact expectations over alternative permutations, not a single run.\n"
        "GAT, fixed fan-in, no-edge and pooled match in every measured family at this budget.\n"
        "Zero-width paired bootstrap intervals reflect observed ties, not population equivalence.\n"
        "Caption should state that no-edge/pooled match GAT and that six authored "
        "families limit inference.\n"
    )
    files = {
        str(p.relative_to(args.output)): digest(p) for p in args.output.rglob("*") if p.is_file()
    }
    (args.output / "manifest.json").write_text(
        json.dumps(
            dict(
                files=files,
                input_bindings={str(p.relative_to(ROOT)): digest(p) for p in sources.values()},
            ),
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
