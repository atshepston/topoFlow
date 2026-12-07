"""Build the standalone paper architecture figure without changing the report."""

import matplotlib

matplotlib.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "architecture_figure_v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(3.55, 4.75))
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 10), ylim=(0, 13))
    ax.axis("off")
    ink, muted = "#20272D", "#52616B"
    teal, orange = "#227C83", "#A76622"

    def box(x, y, w, h, title, detail=None, color=muted, fill="#F5F7F8"):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.035,rounding_size=0.12",
            linewidth=0.9, edgecolor=color, facecolor=fill, zorder=2,
        ))
        if detail:
            ax.text(x+w/2, y+h*0.65, title, ha="center", va="center",
                    color=ink, fontsize=8, fontweight="normal")
            ax.text(x+w/2, y+h*0.29, detail, ha="center", va="center",
                    color=muted, fontsize=7)
        else:
            ax.text(x+w/2, y+h/2, title, ha="center", va="center", color=ink)

    def arrow(points, color=muted):
        for a, b in zip(points[:-2], points[1:-1], strict=True):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.9, zorder=1)
        ax.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="->", mutation_scale=9,
            linewidth=0.9, color=color, shrinkA=0, shrinkB=0, zorder=1,
        ))

    def stage(y, h, heading, color):
        ax.add_patch(FancyBboxPatch(
            (0.16, y), 9.68, h,
            boxstyle="round,pad=0.025,rounding_size=0.16",
            linewidth=0.85, linestyle=(0, (4, 3)),
            edgecolor=color, facecolor="white", zorder=0,
        ))
        ax.text(5, y+h-0.43, heading, fontsize=7.8,
                color=color, fontweight="bold", va="center", ha="center")

    box(0.45, 11.85, 4.15, 0.78, "Task specification")
    box(5.4, 11.85, 4.15, 0.78, "Candidate workflows")
    stage(5.55, 5.83, "1  Pre-execution scoring", teal)
    box(0.58, 9.32, 4.02, 1.12, "Task embedding", "Task semantics")
    box(5.4, 9.32, 4.02, 1.12, "Workflow encoding", "Prompts and structure")
    arrow([(2.525, 11.85), (2.525, 10.44)])
    arrow([(7.475, 11.85), (7.475, 10.44)])
    box(1.12, 7.48, 7.76, 1.18, "Task-conditioned GAT",
        "Message passing and pooling", color=teal, fill="#EDF6F6")
    arrow([(2.59, 9.32), (2.59, 8.99), (5, 8.99), (5, 8.66)])
    ax.plot([7.41, 7.41, 5], [9.32, 8.99, 8.99], color=muted, lw=0.9)
    box(1.12, 5.98, 7.76, 0.94, "Ranked candidate workflows",
        "Predicted success probabilities", color=teal, fill="#EDF6F6")
    arrow([(5, 7.48), (5, 6.92)])

    stage(0.35, 4.57, "2  Budgeted validation", orange)
    ax.text(5, 3.96, "Direct first; then ranked alternatives",
            ha="center", color=muted, fontsize=7.1)
    box(0.63, 2.5, 2.53, 0.99, "Select\ncandidate",
        color=orange, fill="#FBF3E9")
    box(3.74, 2.5, 2.53, 0.99, "Execute\nworkflow",
        color=orange, fill="#FBF3E9")
    box(6.85, 2.5, 2.53, 0.99, "Check\nsolution",
        color=orange, fill="#FBF3E9")
    # Ranking feeds selection, rather than bypassing it to feed execution.
    arrow([(5, 5.98), (5, 5.25), (0.39, 5.25),
           (0.39, 3.75), (1.895, 3.75), (1.895, 3.49)])
    arrow([(3.16, 2.995), (3.74, 2.995)])
    arrow([(6.27, 2.995), (6.85, 2.995)])
    arrow([(8.115, 2.5), (8.115, 1.48), (1.895, 1.48), (1.895, 2.5)])
    ax.text(5, 1.81, "Retry if failed and budget permits",
            ha="center", va="center", fontsize=7, color=muted,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.text(5, 0.78, "Stop on success or exhausted budget",
            ha="center", va="center", fontsize=7, color=ink)

    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"topoflow_architecture.{ext}", dpi=300,
                    facecolor="white", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


if __name__ == "__main__":
    main()
