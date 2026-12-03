"""Export objective search results, edge checks, and surrogate timing."""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "topoflow-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "topoflow-cache"))


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from topoflow.experiments.pilot import write_json
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.predictor.models import GCNPredictor, graph_to_pyg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/published_search_20261203"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/published_search")
    parser.add_argument("--table-name", default="published_table.tex")
    args = parser.parse_args()
    source = args.directory
    report = json.loads((source / "budget_comparison.json").read_text())
    plan = json.loads((source / "predictions_before_validation.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((source / "attempts").glob("*.json"))]
    out = args.output
    adapted = plan.get("adaptation_graphs", 0) > 0
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "budget_comparison.json", report)
    counts = Counter(r["evaluation"]["status"] for r in rows)
    truncated = sum(
        next(
            a
            for a in r["execution"]["agent_results"]
            if a["node_id"]
            == next(t["output_node"] for t in plan["tasks"] if t["task_id"] == r["task_id"])
        ).get("finish_reason")
        == "length"
        for r in rows
    )

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, len(report["tasks"]), figsize=(9, 3.6), squeeze=False)
    table = [
        r"\begin{table}[t]",
        r"\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Objective MBPP search: best mean test fraction found. "
        r"Random is the exact subset expectation.}",
        r"\label{tab:search-adapted}" if adapted else r"\label{tab:search}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        (
            r"Task & Base & Src$_1$ & Adapt$_1$ & Rnd$_1$ & Src$_3$ & Adapt$_3$ \\"
            if adapted
            else r"Task & Base & GNN$_1$ & Rnd$_1$ & Cost$_1$ & GNN$_3$ & Rnd$_3$ \\"
        ),
        r"\midrule",
    ]
    for ax, task in zip(axes[0], report["tasks"], strict=True):
        tid = task["task_id"]
        labels = []
        task_plan = next(t for t in plan["tasks"] if t["task_id"] == tid)
        for candidate in task["candidate_scores"]:
            i, mean, scores = candidate["id"], candidate["mean"], candidate["scores"]
            if i == 0:
                label = "base"
            else:
                identity = task_plan["candidates"][i]["topology_id"]
                edit = task_plan["edits"][identity]
                label = (
                    f"{'−' if edit['operation'] == 'remove' else '+'}{edit['src']}→{edit['dst']}"
                )
            labels.append(label)
            ax.scatter([i] * len(scores), scores, color="#2563eb", alpha=0.65)
            ax.plot([i - 0.2, i + 0.2], [mean] * 2, color="#111827")
        ax.set_title(f"MBPP/{tid}")
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel("Hidden-test fraction passed")
        ax.grid(axis="y", alpha=0.2)
        first, third = task["curves"]["1"], task["curves"]["3"]
        values = [
            task["base_score"],
            first["gnn"]["best_score"],
            first["random"]["expected_best_score"],
            first["cost"]["best_score"],
            third["gnn"]["best_score"],
            third["random"]["expected_best_score"],
        ]
        if adapted:
            original = task["flora_only"]["curves"]
            values = [
                task["base_score"],
                original["1"]["gnn"]["best_score"],
                first["gnn"]["best_score"],
                first["random"]["expected_best_score"],
                original["3"]["gnn"]["best_score"],
                third["gnn"]["best_score"],
            ]
        table.append(str(tid) + " & " + " & ".join(f"{v:.3f}" for v in values) + r" \\")
    fig.suptitle("Published tasks, fixed output node, two executions per candidate")
    fig.tight_layout()
    for suffix in ["pdf", "png"]:
        fig.savefig(out / f"objective_scores.{suffix}", dpi=200)
    plt.close(fig)
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (ROOT / "report/generated" / args.table_name).write_text("\n".join(table) + "\n")

    import csv

    edge_rows = [
        {"task_id": task["task_id"], **edge}
        for task in report["tasks"]
        for edge in task["edge_validation"]
    ]
    with (out / "edge_validation.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(edge_rows[0]))
        writer.writeheader()
        writer.writerows(edge_rows)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for task in report["tasks"]:
        edges = task["edge_validation"]
        ax.scatter(
            [e["predicted_delta"] for e in edges],
            [e["observed_delta"] for e in edges],
            label=f"MBPP/{task['task_id']}",
        )
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Surrogate score drop after edge removal")
    ax.set_ylabel("Observed test-fraction drop")
    ax.legend(fontsize=9)
    fig.tight_layout()
    for suffix in ["pdf", "png"]:
        fig.savefig(out / f"edge_validation.{suffix}", dpi=200)
    plt.close(fig)

    torch.set_num_threads(1)
    configure_embedder()
    model = GCNPredictor()
    model.load_state_dict(
        torch.load(source / "predictor.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    graphs = [_dict_to_graph(c["graph"]) for t in plan["tasks"] for c in t["candidates"]]
    times = []
    with torch.no_grad():
        for _ in range(21):
            start = time.perf_counter()
            for graph in graphs:
                model(graph_to_pyg(graph))
            times.append(time.perf_counter() - start)
    timing = {
        "unique_candidates": len(graphs),
        "parameters": sum(p.numel() for p in model.parameters()),
        "median_pool_seconds": statistics.median(times[1:]),
        "repetitions": 20,
        "feature_mode": "hash",
        "includes_feature_construction": True,
        "median_workflow_seconds": statistics.median(r["elapsed_seconds"] for r in rows),
    }
    summary = {
        "workflow_runs": len(rows),
        "agent_calls": sum(len(r["execution"]["agent_results"]) for r in rows),
        "actual_tokens": report["actual_tokens"],
        "evaluation_status": dict(counts),
        "output_token_limit_stops": truncated,
        "surrogate_timing": timing,
    }
    write_json(out / "execution_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
