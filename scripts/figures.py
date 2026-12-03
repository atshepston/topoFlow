"""Export measurement figures; legacy scores are explicitly exploratory."""

import json
from pathlib import Path


def generate_figures(results_dir, output_dir):
    import os
    import tempfile

    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "topoflow-mpl"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "topoflow-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root, output = Path(results_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = root / "summary.json"
    if summary.exists():
        rows = json.loads(summary.read_text())["topologies"]
        tasks = sorted({r["task_id"] for r in rows})
        groups = [
            [r for r in rows if r["task_id"] == task and r["mean"] is not None] for task in tasks
        ]
        title = "Repeated pilot: points are independent workflow scores"
    else:
        tasks, groups = [], []
        for path in sorted(root.glob("*.json")):
            data = json.loads(path.read_text())
            rows = [entry for entry in data.get("topologies", []) if "graph" in entry]
            if rows:
                tasks.append(data["task_id"])
                groups.append(
                    [{"name": r["name"], "scores": [r["score"]], "mean": r["score"]} for r in rows]
                )
        title = "Exploratory legacy scores: no uncertainty estimates"
    if not groups:
        raise ValueError("No measured results to plot")
    fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 4.5), squeeze=False)
    for ax, task, rows in zip(axes[0], tasks, groups, strict=True):
        for i, row in enumerate(rows):
            ax.scatter([i] * len(row["scores"]), row["scores"], color="#2563eb", s=25)
            ax.plot([i - 0.2, i + 0.2], [row["mean"]] * 2, color="#111827")
        ax.set_xticks(range(len(rows)), [r["name"] for r in rows], rotation=45, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("LLM judge score")
        ax.set_title(task)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    paths = []
    for suffix in ("png", "pdf"):
        path = output / f"topology_scores.{suffix}"
        fig.savefig(path, dpi=200)
        paths.append(str(path))
    plt.close(fig)
    return {"figures": paths}
