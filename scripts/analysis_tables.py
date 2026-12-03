"""Generate final analysis tables from saved, completed experiment artifacts."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(path, caption, label, header, rows, columns):
    content = [
        r"\begin{table}[t]",
        r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + columns + "}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
    ]
    content.extend(" & ".join(row) + r" \\" for row in rows)
    content.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "report/generated" / path).write_text("\n".join(content) + "\n")


def main():
    strong = json.loads((ROOT / "artifacts/strong_baselines.json").read_text())["seeds"]
    ablations = json.loads((ROOT / "artifacts/topology_ablation.json").read_text())["results"]
    rows = []
    for model in ["GCN", "GAT"]:
        values = [r for r in ablations if r["model"] == model]
        rows.append([model + " full", f"{statistics.mean(r['full']['r2'] for r in values):.3f}"])
        rows.append(
            [
                model + " no edges",
                f"{statistics.mean(r['without_edges']['r2'] for r in values):.3f}",
            ]
        )
    for model in ["Ridge", "HistogramGBR"]:
        rows.append([model, f"{statistics.mean(r['metrics'][model]['r2'] for r in strong):.3f}"])
    table(
        "topology_table.tex",
        "Mean held-out R² over three seeded samples/splits. "
        "No-edge controls retain node features and model capacity.",
        "tab:topology-control",
        r"Predictor & Mean $R^2$",
        rows,
        "lr",
    )

    edge_rows = []
    for name in ["published_search", "published_search_adapted"]:
        data = json.loads((ROOT / "artifacts" / name / "budget_comparison.json").read_text())
        for task in data["tasks"]:
            for edge in task["edge_validation"]:
                edge_rows.append(
                    [
                        str(task["task_id"]),
                        f"{edge['src']}$\\to${edge['dst']}",
                        f"{edge['predicted_delta']:.3f}",
                        f"{edge['observed_delta']:.3f}",
                    ]
                )
    # Report one complete four-edge case, with all 24 available in CSV/JSON.
    selected = [r for r in edge_rows if r[0] == "223"]
    table(
        "edge_table.tex",
        "Single-edge removal on MBPP/223. Positive drops mean removal hurt. "
        "Outcomes use shared base repetitions.",
        "tab:edges",
        r"Task & Removed edge & Predicted drop & Observed drop",
        selected,
        "llrr",
    )

    path = ROOT / "artifacts/output_budget_sensitivity.json"
    if path.exists():
        data = json.loads(path.read_text())
        bases = {}
        for name in ["published_search", "published_search_adapted"]:
            for task in json.loads(
                (ROOT / "artifacts" / name / "budget_comparison.json").read_text()
            )["tasks"]:
                bases[str(task["task_id"])] = task["base_score"]
        rows = [
            [tid, f"{bases[tid]:.3f}", f"{statistics.mean(scores):.3f}"]
            for tid, scores in sorted(data["scores"].items(), key=lambda item: int(item[0]))
        ]
        table(
            "budget_sensitivity_table.tex",
            "Exploratory base-workflow sensitivity to the "
            "per-agent completion cap; two runs per condition.",
            "tab:output-budget",
            r"Task & 1,024 tokens & 2,048 tokens",
            rows,
            "lrr",
        )


if __name__ == "__main__":
    main()
