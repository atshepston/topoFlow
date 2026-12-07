#!/usr/bin/env python3
"""Draw the four actual experimental layouts without outcome annotations."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = ["direct", "chain", "bypass", "fan_in"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definitions(root=ROOT):
    path = root / "results/confirmation_4b_v1/cohort_plan.json"
    plan = json.loads(path.read_text())
    layouts = {}
    for task in plan["partitions"]["train"]:
        current = {
            c["name"]: dict(
                nodes=[
                    dict(
                        node_id=n["node_id"],
                        role=n["agent_id"],
                        prompt_sha256=hashlib.sha256(n["content"].encode()).hexdigest(),
                    )
                    for n in c["graph"]["nodes"]
                ],
                edges=[(e["src"], e["dst"]) for e in c["graph"]["edges"]],
            )
            for c in task["candidates"]
        }
        if layouts and layouts != current:
            raise ValueError("Layouts differ between task families")
        layouts = current
    expected = {
        "direct": [],
        "chain": [(0, 1), (1, 2), (2, 99)],
        "bypass": [(0, 1), (1, 2), (1, 99)],
        "fan_in": [(0, 99), (1, 99), (2, 99)],
    }
    for name in NAMES:
        if layouts[name]["edges"] != expected[name]:
            raise ValueError("Diagram routing assumptions differ")
        if len(layouts[name]["nodes"]) != (1 if name == "direct" else 4):
            raise ValueError("Unexpected number of invocations")
    return dict(
        layouts=layouts, source_plan=str(path.relative_to(root)), source_sha256=digest(path)
    )


def render(directory, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    xy = {0: (0, 0), 1: (-0.85, -1.2), 2: (0.85, -1.2), 99: (0, -2.4)}
    labels = {0: "Planner", 1: "Implementer", 2: "Reviewer", 99: "Final answer"}
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 4, figsize=(7.5, 2.35))
        fig.subplots_adjust(left=0.015, right=0.985, top=0.82, bottom=0.06, wspace=0.12)
        for ax, name in zip(axes, NAMES, strict=True):
            layout = data["layouts"][name]
            boxes = {}
            for node in layout["nodes"]:
                i = node["node_id"]
                x, y = xy[i]
                patch = FancyBboxPatch(
                    (x - 0.67, y - 0.25),
                    1.34,
                    0.5,
                    boxstyle="round,pad=0.035,rounding_size=.08",
                    linewidth=0.9,
                    facecolor="#edf3f8",
                    edgecolor="#29465c",
                    zorder=3,
                )
                ax.add_patch(patch)
                boxes[i] = patch
                ax.text(x, y, labels[i], ha="center", va="center", fontsize=7.4, zorder=4)
            for src, dst in layout["edges"]:
                ax.add_patch(
                    FancyArrowPatch(
                        xy[src],
                        xy[dst],
                        patchA=boxes[src],
                        patchB=boxes[dst],
                        shrinkA=1.5,
                        shrinkB=2,
                        arrowstyle="-|>",
                        mutation_scale=9,
                        linewidth=1.1,
                        color="#b66116" if dst == 99 else "#718392",
                        zorder=2,
                    )
                )
            ax.set(xlim=(-1.7, 1.7), ylim=(-2.95, 0.6))
            ax.axis("off")
            title = {"direct": "Direct", "chain": "Chain", "bypass": "Bypass", "fan_in": "Fan-in"}[
                name
            ]
            ax.set_title(title, fontsize=10, fontweight="bold", pad=18)
            ax.text(
                0.5,
                1.025,
                f"{len(layout['nodes'])} turn{'s' if name != 'direct' else ''} · "
                f"{len(layout['edges'])} edges",
                transform=ax.transAxes,
                ha="center",
                fontsize=7.5,
            )
        for suffix in ["pdf", "png"]:
            fig.savefig(directory / f"workflow_layouts.{suffix}", dpi=240)
        plt.close(fig)


def verify(directory, root=ROOT):
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, sha in manifest["files"].items():
        if digest(directory / name) != sha:
            raise ValueError("Layout overview changed")
    saved = json.loads((directory / "definitions.json").read_text())
    actual = json.loads(json.dumps(definitions(root)))
    if actual != saved:
        raise ValueError("Diagram differs from actual saved layouts")
    return dict(layouts=4, figure_pairs=1, source_plan_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/layout_overview_v2")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve earlier figures")
    data = definitions()
    args.output.mkdir(parents=True)
    (args.output / "definitions.json").write_text(json.dumps(data, indent=2) + "\n")
    render(args.output, data)
    shutil.copyfile(__file__, args.output / "generator.py")
    files = {p.name: digest(p) for p in args.output.iterdir() if p.is_file()}
    (args.output / "manifest.json").write_text(json.dumps(dict(files=files), indent=2) + "\n")
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
