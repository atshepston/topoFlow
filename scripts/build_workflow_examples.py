#!/usr/bin/env python3
"""Draw measured workflow examples, preserving provenance and interpretation limits."""

import argparse
import csv
import io
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def evidence(root=ROOT):
    from scripts.build_target_training_assets import digest

    path = root / "data/raw/Coding-AF-train.jsonl"
    rows = [json.loads(line) for line in path.open()]
    pair = []
    for workflow in [20, 22]:
        matches = [
            r
            for r in rows
            if r["source"] == "humaneval_aflow"
            and r["task_id"] == 18
            and r["workflow_id"] == workflow
        ]
        if len(matches) != 1:
            raise ValueError("Source example must have one recorded outcome per graph")
        pair.append(matches[0])
    a, b = pair
    if a["nodes"] != b["nodes"] or len(a["nodes"]) != 8 or a["task"] != b["task"]:
        raise ValueError("Source pair must hold task and prompts fixed")
    if (a["label"], b["label"]) != (0, 1):
        raise ValueError("Source outcome labels changed")
    if set(map(tuple, b["edge_index"])) - set(map(tuple, a["edge_index"])) != {(0, 7)} or not (
        set(map(tuple, a["edge_index"])) < set(map(tuple, b["edge_index"]))
    ):
        raise ValueError("Source graphs must differ only by initialization-to-repair edge")
    directory = root / "results/confirmation_4b_v1"
    plan = json.loads((directory / "cohort_plan.json").read_text())
    tasks = {t["task_id"]: t for t in plan["partitions"]["train"]}
    graphs = {}
    trials = []
    bindings = {str(path.relative_to(root)): digest(path)}
    for tid in [940004, 940005]:
        graphs[str(tid)] = {
            c["name"]: c["graph"]
            for c in tasks[tid]["candidates"]
            if c["name"] in ["chain", "fan_in"]
        }
        if graphs[str(tid)]["chain"]["nodes"] != graphs[str(tid)]["fan_in"]["nodes"]:
            raise ValueError("Qwen pair must hold node prompts fixed")
        for design in ["chain", "fan_in"]:
            for repeat in range(2):
                path = directory / "attempts" / f"train_{tid}_{design}_r{repeat}.json"
                row = json.loads(path.read_text())
                if row["graph"] != graphs[str(tid)][design] or row["status"] != "ok":
                    raise ValueError("Qwen graph/measurement mismatch")
                final = next(v for v in row["execution"]["agent_results"] if v["node_id"] == 99)
                trials.append(
                    dict(
                        task_id=tid,
                        design=design,
                        repeat=repeat,
                        passed=row["evaluation"]["passed"],
                        total=row["evaluation"]["total"],
                        final_finish_reason=final["finish_reason"],
                    )
                )
                bindings[str(path.relative_to(root))] = digest(path)
    return dict(
        source_rows=pair,
        qwen_graphs=graphs,
        qwen_trials=trials,
        input_bindings=bindings,
        scope="Illustrative cases selected after observing outcomes; no new experiment "
        "or learned topology-discovery claim. Source rows are benchmark-provided "
        "operator graphs with one recorded outcome each, not replicated Qwen executions. "
        "Qwen layouts were predefined and measured twice; no causal or general superiority claim.",
    )


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def box(ax, xy, text, width=1.55, height=0.56, face="#edf3f8"):
    from matplotlib.patches import FancyBboxPatch

    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.035,rounding_size=0.1",
            facecolor=face,
            edgecolor="#243d52",
            linewidth=1,
            zorder=3,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color="#172b3b", zorder=4)


def arrow(ax, start, end, **kwargs):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.1,
            color="#6b7c8a",
            zorder=1,
            **kwargs,
        )
    )


def source_figure(directory, data):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MPath

    positions = {
        0: (0, 0),
        1: (-1.9, -1.45),
        2: (0, -1.45),
        3: (1.9, -1.45),
        4: (0, -2.9),
        5: (0, -4.1),
        6: (0, -5.3),
        7: (0, -6.5),
    }
    labels = {
        0: "0  Initialize",
        1: "1  Code A",
        2: "2  Code B",
        3: "3  Code C",
        4: "4  Aggregate",
        5: "5  Review",
        6: "6  Validate",
        7: "7  Reflect / repair",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 5.25))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.04, wspace=0.06)
    for ax, row in zip(axes, data["source_rows"], strict=True):
        for src, dst in row["edge_index"]:
            if (src, dst) == (0, 7):
                path = MPath(
                    [(1.07, 0), (4.7, 0), (4.7, -6.5), (1.07, -6.5)],
                    [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4],
                )
                ax.add_patch(
                    FancyArrowPatch(
                        path=path,
                        arrowstyle="-|>",
                        mutation_scale=12,
                        linewidth=2.0,
                        color="#c36813",
                        zorder=2,
                    )
                )
                ax.text(
                    3.48,
                    -3.3,
                    "Extra edge: 0 → 7",
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#a35208",
                )
            elif (src, dst) == (0, 4):
                arrow(ax, (-1.07, 0), (-1.07, -2.9), connectionstyle="arc3,rad=1.55")
            else:
                x1, y1 = positions[src]
                x2, y2 = positions[dst]
                arrow(ax, (x1, y1 - 0.32), (x2, y2 + 0.32))
        for node, xy in positions.items():
            label = "7  Reflect /\nrepair" if node == 7 else labels[node]
            box(
                ax,
                xy,
                label,
                width=1.55 if node in [1, 2, 3] else 2.05,
                height=0.66 if node == 7 else 0.56,
            )
        ax.set(xlim=(-3.9, 3.9), ylim=(-7, -0.0 + 1.05))
        ax.axis("off")
        result = "Recorded fail (label 0)" if row["label"] == 0 else "Recorded pass (label 1)"
        ax.text(0, 0.72, result, ha="center", fontsize=10, fontweight="bold")
        ax.text(
            0,
            0.39,
            f"Workflow {row['workflow_id']} · 8 nodes · {len(row['edge_index'])} edges",
            ha="center",
            fontsize=8,
            color="#4b5965",
        )
    fig.suptitle("Same task and node prompts; one additional dependency", fontsize=11, y=0.98)
    fig.text(
        0.5,
        0.93,
        "Source benchmark: counting n-digit numbers that start or end with 1",
        ha="center",
        fontsize=9,
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"source_eight_node_comparison.{suffix}", dpi=240)
    plt.close(fig)


def qwen_figure(directory, data):
    import matplotlib.pyplot as plt

    positions = {0: (-1.9, 0), 1: (0, 0), 2: (1.9, 0), 99: (0, -1.75)}
    labels = {0: "Planner", 1: "Implementer", 2: "Reviewer", 99: "Final answer"}
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.75, bottom=0.27, wspace=0.08)
    for ax, design in zip(axes, ["chain", "fan_in"], strict=True):
        graph = data["qwen_graphs"]["940004"][design]
        for edge in graph["edges"]:
            src, dst = edge["src"], edge["dst"]
            x1, y1 = positions[src]
            x2, y2 = positions[dst]
            if y1 == y2:
                arrow(ax, (x1 + 0.79, y1), (x2 - 0.79, y2))
            else:
                arrow(ax, (x1, y1 - 0.32), (x2, y2 + 0.32))
        for node, xy in positions.items():
            box(ax, xy, labels[node])
        ax.set(xlim=(-3, 3), ylim=(-2.3, 0.6))
        ax.axis("off")
        ax.set_title("Chain" if design == "chain" else "Fan-in", fontsize=11, pad=12)
        lines = []
        for tid, label in [(940004, "Crossings"), (940005, "Superstring")]:
            rows = [r for r in data["qwen_trials"] if r["task_id"] == tid and r["design"] == design]
            if len({(r["passed"], r["total"]) for r in rows}) != 1:
                raise ValueError("Show each repeat separately if grades disagree")
            first = rows[0]
            outcome = "PASS" if first["passed"] == first["total"] else "FAIL"
            lines.append(f"{label}: {first['passed']}/{first['total']} assertions — {outcome}")
        ax.text(
            0.5,
            -0.03,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            linespacing=1.7,
        )
    fig.suptitle("A layout that helps one task can fail on another", fontsize=12, y=0.98)
    fig.text(
        0.5,
        0.9,
        "Same four prompts and three edges; each displayed grade repeated in both runs",
        ha="center",
        fontsize=9,
    )
    for suffix in ["pdf", "png"]:
        fig.savefig(directory / f"qwen_layout_comparison.{suffix}", dpi=240)
    plt.close(fig)


def verify(directory, root=ROOT):
    from scripts.build_target_training_assets import digest

    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Workflow illustration changed")
    actual = evidence(root)
    if actual != json.loads((directory / "evidence.json").read_text()):
        raise ValueError("Workflow illustration evidence differs")
    if (directory / "qwen_selected_trials.csv").read_bytes() != csv_bytes(actual["qwen_trials"]):
        raise ValueError("Workflow illustration grades differ")
    return dict(source_graphs=2, measured_qwen_trials=8, figure_pairs=2, new_provider_calls=0)


def main():
    import matplotlib

    matplotlib.use("Agg")
    from scripts.build_target_training_assets import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/workflow_examples_v1")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve old illustrations")
    data = evidence()
    args.output.mkdir(parents=True)
    (args.output / "evidence.json").write_text(json.dumps(data, indent=2) + "\n")
    (args.output / "qwen_selected_trials.csv").write_bytes(csv_bytes(data["qwen_trials"]))
    source_figure(args.output, data)
    qwen_figure(args.output, data)
    shutil.copyfile(__file__, args.output / "generator.py")
    (args.output / "README.txt").write_text(
        "Source graph pair: benchmark-provided 8-node templates, not discovered by TopoFlow.\n"
        "Task group humaneval_aflow:18 is a dataset-local ID, not official HumanEval problem 18.\n"
        "Task: starts_one_ends; same node prompts; "
        "only extra edge is initialization 0 to repair 7.\n"
        "One recorded GPT-4o-mini label per graph; "
        "not a controlled causal or repeated comparison.\n"
        "Node labels abbreviate extracted workflow operators; "
        "not every operator is an LLM invocation.\n"
        "Qwen illustration: predefined chain/fan-in layouts, "
        "fixed nodes/prompts, two complete runs.\n"
        "Crossings: chain 39/44, fan-in 44/44. Superstring: chain 46/46, fan-in 45/46.\n"
        "Every displayed grade agrees across both runs; final outputs are uncapped.\n"
        "Illustrations are selected after outcomes "
        "and do not demonstrate a GNN selection advantage.\n"
        "Original source records, experiments, aggregate results "
        "and earlier figures are unchanged.\n"
    )
    files = {
        str(p.relative_to(args.output)): digest(p) for p in args.output.rglob("*") if p.is_file()
    }
    (args.output / "manifest.json").write_text(
        json.dumps(dict(files=files, input_bindings=data["input_bindings"]), indent=2) + "\n"
    )
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
