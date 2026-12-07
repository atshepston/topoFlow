#!/usr/bin/env python3
"""Reconstruct original proposal search/edge results without inference or report edits."""

import argparse
import copy
import csv
import hashlib
import io
import json
import os
import statistics
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
PHASES = ["published_search_20261203", "published_search_adapted_20261203"]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct(evidence):
    from topoflow.experiments.budget import aggregate_repeats, budget_comparison
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.topology import topology_key

    policy_rows, edge_rows, reference_rows, timing_rows = [], [], [], []
    cost_discrepancies = []

    def check_report(actual, recorded, phase, tid, label):
        actual, recorded = copy.deepcopy(actual), copy.deepcopy(recorded)
        for k, policies in actual["curves"].items():
            for name, row in policies.items():
                old = recorded["curves"][k][name]
                if "measured_tokens" in row and row["measured_tokens"] != old["measured_tokens"]:
                    cost_discrepancies.append(
                        dict(
                            phase=phase,
                            task_id=tid,
                            k=int(k),
                            comparison=label,
                            policy=name,
                            original_cached_tokens=old["measured_tokens"],
                            reconstructed_raw_tokens=row["measured_tokens"],
                            reason="Sum saved execution totals; retain original summary",
                        )
                    )
                row.pop("measured_tokens", None)
                old.pop("measured_tokens", None)
        if actual != recorded:
            raise ValueError("Original quality, ranking, or call-budget arithmetic differs")

    for phase in PHASES:
        part = evidence[phase]
        plan = part["public_plan"]
        raw = part["attempts"]
        report = part["report"]
        expected = {tuple(r) for r in plan["schedule"]}
        identities = [(r["task_id"], r["candidate"], r["repeat"]) for r in raw]
        if set(identities) != expected or len(set(identities)) != len(identities):
            raise ValueError("Original search coverage differs")
        tasks = {t["task_id"]: t for t in plan["tasks"]}
        graphs = []
        for row in raw:
            candidate = tasks[row["task_id"]]["candidates"][row["candidate"]]
            if (
                row["status"] != "ok"
                or row["graph"] != candidate["graph"]
                or row["topology_id"] != candidate["topology_id"]
                or row["score"] != row["evaluation"]["passed"] / row["evaluation"]["total"]
            ):
                raise ValueError("Original graph/grade identity differs")
            graph = _dict_to_graph(copy.deepcopy(row["graph"]))
            graph.performance = row["score"]
            graph.label = int(row["score"] > 0.5)
            graph.metadata["measured_tokens"] = row["execution"]["total_tokens"]
            agents = row["execution"]["agent_results"]
            if sum(a["usage"]["total_tokens"] for a in agents) != row["execution"]["total_tokens"]:
                raise ValueError("Original agent costs differ")
            graphs.append(graph)
        aggregated = aggregate_repeats(graphs)
        total_tokens = sum(r["execution"]["total_tokens"] for r in raw)
        if total_tokens != report["actual_tokens"] or len(raw) != report["workflow_runs"]:
            raise ValueError("Original reference budget differs")
        reference_rows.append(
            dict(
                phase=phase,
                task_groups=len(tasks),
                workflow_runs=len(raw),
                agent_calls=sum(len(r["execution"]["agent_results"]) for r in raw),
                actual_tokens=total_tokens,
                cost_type="Actual exhaustive reference collection",
            )
        )
        for task in plan["tasks"]:
            tid = task["task_id"]
            candidates = task["candidates"]
            by_key = {topology_key(g): g for g in aggregated if g.metadata["task_id"] == tid}
            pool = [by_key[c["topology_id"]] for c in candidates]
            source_p = [c.get("baseline_prediction", c["prediction"]) for c in candidates]
            primary_p = [c["prediction"] for c in candidates]
            source = budget_comparison(pool, source_p, plan["k_values"], plan["seed"])
            primary = budget_comparison(pool, primary_p, plan["k_values"], plan["seed"])
            recorded = next(r for r in report["tasks"] if r["task_id"] == tid)
            check_report(
                {"curves": primary["curves"]},
                {"curves": recorded["curves"]},
                phase,
                tid,
                "original_primary",
            )
            if "flora_only" in recorded:
                check_report(source, recorded["flora_only"], phase, tid, "source_only")
            node_counts = [g.num_nodes for g in pool]
            if len(set(node_counts)) != 1 or len(pool) != 7 or plan["repeats"] != 2:
                raise ValueError("Unexpected original candidate design")
            base = pool[0].performance
            for k, curve in source["curves"].items():
                policies = {name: dict(value) for name, value in curve.items()}
                policies["source_gnn"] = policies.pop("gnn")
                if "baseline_prediction" in candidates[0]:
                    policies["adapted_gnn"] = primary["curves"][k]["gnn"]
                for name, value in policies.items():
                    number = int(k) if name != "exhaustive" else len(pool)
                    quality = value.get("best_score", value.get("expected_best_score"))
                    tokens = value.get("measured_tokens")
                    if name == "random":
                        tokens = (
                            number
                            / len(pool)
                            * sum(sum(g.metadata["replicate_tokens"]) for g in pool)
                        )
                    if name == "exhaustive":
                        tokens = sum(sum(g.metadata["replicate_tokens"]) for g in pool)
                    policy_rows.append(
                        dict(
                            phase=phase,
                            task_id=tid,
                            k=int(k),
                            policy=name,
                            best_measured_mean_quality=quality,
                            base_mean_quality=base,
                            gain_over_base=quality - base,
                            regret=max(g.performance for g in pool) - quality,
                            selected_candidates=number,
                            workflow_runs=number * plan["repeats"],
                            agent_calls=number * plan["repeats"] * node_counts[0],
                            selected_subset_tokens=tokens,
                            cost_prior_distinct_scores=source["cost_heuristic_unique_scores"],
                            cost_type="Counterfactual subset of measured reference "
                            "pool; not realized savings",
                        )
                    )
            removed = []
            for i, candidate in enumerate(candidates):
                edit = task["edits"].get(candidate["topology_id"])
                if edit and edit["operation"] == "remove":
                    measured = base - pool[i].performance
                    original = next(
                        r
                        for r in recorded["edge_validation"]
                        if r["src"] == edit["src"] and r["dst"] == edit["dst"]
                    )
                    if measured != original["observed_delta"] or (
                        primary_p[0] - primary_p[i] != original["predicted_delta"]
                    ):
                        raise ValueError("Original removal comparison differs")
                    removed.append(
                        dict(
                            phase=phase,
                            task_id=tid,
                            src=edit["src"],
                            dst=edit["dst"],
                            base_mean_quality=base,
                            removed_mean_quality=pool[i].performance,
                            observed_drop=measured,
                            source_predicted_drop=source_p[0] - source_p[i],
                            adapted_predicted_drop=(
                                primary_p[0] - primary_p[i]
                                if "baseline_prediction" in candidates[0]
                                else None
                            ),
                            repeats=plan["repeats"],
                            scope="Shared base per task; dependent edge interventions",
                        )
                    )
            for edge in removed:
                edge["observed_rank"] = 1 + sum(
                    r["observed_drop"] > edge["observed_drop"] for r in removed
                )
                edge["source_rank"] = 1 + sum(
                    r["source_predicted_drop"] > edge["source_predicted_drop"] for r in removed
                )
                edge["adapted_rank"] = (
                    1
                    + sum(
                        r["adapted_predicted_drop"] > edge["adapted_predicted_drop"]
                        for r in removed
                    )
                    if edge["adapted_predicted_drop"] is not None
                    else None
                )
            edge_rows.extend(removed)
        timing = part["timing"]
        if timing["actual_tokens"] != total_tokens or timing["workflow_runs"] != len(raw):
            raise ValueError("Historical timing study identity differs")
        timing_rows.append(
            dict(
                phase=phase,
                **timing["surrogate_timing"],
                scope="Historical hash-feature GCN timing; pool scoring vs "
                "one workflow, not modern GAT timing",
            )
        )
    summary = []
    for k in [1, 3, 5]:
        for policy in ["source_gnn", "cost", "random", "exhaustive"]:
            rows = [r for r in policy_rows if r["k"] == k and r["policy"] == policy]
            summary.append(
                dict(
                    k=k,
                    policy=policy,
                    task_groups=len(rows),
                    mean_best_measured_quality=statistics.mean(
                        r["best_measured_mean_quality"] for r in rows
                    ),
                    mean_gain_over_base=statistics.mean(r["gain_over_base"] for r in rows),
                    total_policy_agent_calls=sum(r["agent_calls"] for r in rows),
                    total_policy_subset_tokens=sum(r["selected_subset_tokens"] for r in rows),
                    matches_pool_oracle_tasks=sum(abs(r["regret"]) < 1e-12 for r in rows),
                    scope="Six curated original edge-edit tasks; equal task "
                    "weighting; no confidence claim",
                )
            )
    return {
        "search_budget_by_task.csv": policy_rows,
        "search_budget_summary.csv": summary,
        "single_edge_removals.csv": edge_rows,
        "reference_collection_costs.csv": reference_rows,
        "historical_surrogate_timing.csv": timing_rows,
        "subset_cost_discrepancies.csv": cost_discrepancies,
    }


def csv_data(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def plot(data, directory):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "artifacts/.plot_cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    summary = data["search_budget_summary.csv"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for name, label, color, style in [
        ("source_gnn", "Source GCN", "#276A9C", "-o"),
        ("cost", "Cost prior (ties)", "#C48A39", "--s"),
        ("random", "Uniform random", "#808080", ":^"),
    ]:
        rows = [r for r in summary if r["policy"] == name]
        axes[0].plot(
            [r["k"] for r in rows],
            [r["mean_best_measured_quality"] for r in rows],
            style,
            label=label,
            color=color,
        )
    axes[0].set(
        xlabel="Selected candidate budget k",
        ylabel="Mean best measured quality",
        ylim=(0, 1.05),
        xticks=[1, 3, 5],
        title="Original edge-edit study: 6 tasks",
    )
    axes[0].legend(fontsize=8)
    rows = [r for r in summary if r["policy"] == "source_gnn"]
    axes[1].plot(
        [r["k"] for r in rows],
        [r["total_policy_agent_calls"] / 6 for r in rows],
        "-o",
        color="#276A9C",
    )
    axes[1].axhline(56, color="#808080", linestyle="--", label="Exhaustive reference: 56")
    axes[1].set(
        xlabel="Selected candidate budget k",
        ylabel="Policy agent calls per task",
        xticks=[1, 3, 5],
        title="Two repeats / four agents per workflow",
        ylim=(0, 60),
    )
    axes[1].legend(fontsize=8)
    for ext in ["pdf", "png"]:
        fig.savefig(directory / f"search_quality_budget.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    edges = data["single_edge_removals.csv"]
    tids = [74, 223, 129, 67, 123, 71]
    pairs = [(0, 1), (0, 3), (1, 2), (2, 3)]
    matrix = np.array(
        [
            [
                next(
                    r["observed_drop"]
                    for r in edges
                    if r["task_id"] == tid and (r["src"], r["dst"]) == pair
                )
                for pair in pairs
            ]
            for tid in tids
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    im = axes[0].imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    axes[0].set_xticks(range(4), [f"{a}→{b}" for a, b in pairs])
    axes[0].set_yticks(range(6), tids)
    axes[0].set(
        xlabel="Removed edge", ylabel="MBPP task ID", title="Observed base − removal quality"
    )
    for i in range(6):
        for j in range(4):
            axes[0].text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if abs(matrix[i, j]) > 0.6 else "black",
            )
    fig.colorbar(im, ax=axes[0], label="Positive: removal hurts", shrink=0.8)
    axes[1].scatter(
        [r["source_predicted_drop"] for r in edges],
        [r["observed_drop"] for r in edges],
        color="#276A9C",
        alpha=0.7,
    )
    marked = next(r for r in edges if r["task_id"] == 223 and (r["src"], r["dst"]) == (1, 2))
    axes[1].annotate(
        "223: 1→2\nsource rank 2",
        xy=(marked["source_predicted_drop"], marked["observed_drop"]),
        xytext=(-0.02, 0.6),
        arrowprops={"arrowstyle": "->"},
        fontsize=8,
    )
    axes[1].axhline(0, color="grey", linewidth=0.7)
    axes[1].axvline(0, color="grey", linewidth=0.7)
    axes[1].set(
        xlabel="Source GCN predicted quality drop",
        ylabel="Observed quality drop",
        title="24 removals; shared bases per task",
        ylim=(-1.1, 1.1),
    )
    for ext in ["pdf", "png"]:
        fig.savefig(directory / f"edge_removal_comparison.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def verify(directory):
    manifest = read(directory / "manifest.json")
    for name, expected in manifest["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != expected:
            raise ValueError("Proposal asset hash/path differs")
    rebuilt = reconstruct(read(directory / "evidence.json"))
    for name, rows in rebuilt.items():
        if (directory / name).read_bytes() != csv_data(rows):
            raise ValueError("Proposal table reconstruction differs")
    with zipfile.ZipFile(directory / "executed_source.zip") as archive:
        if (
            hashlib.sha256(archive.read("scripts/build_proposal_assets.py")).hexdigest()
            != manifest["source_sha256"]
        ):
            raise ValueError("Proposal analysis source differs")
    return dict(
        tables_reconstructed=6,
        reference_workflows=84,
        unique_edge_removals=24,
        provider_calls_made=0,
        files_written=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/proposal_analysis_v1")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--evidence", type=Path, help="Rebuild from a public evidence snapshot")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.output), indent=2))
        return
    if args.output.exists():
        parser.error("Preserve earlier analyses; choose a new output directory")
    evidence = {}
    for phase in PHASES:
        if args.evidence:
            break
        directory = ROOT / "results" / phase
        plan = read(directory / "predictions_before_validation.json")
        evidence[phase] = dict(
            public_plan={
                key: plan[key]
                for key in ["protocol", "seed", "repeats", "k_values", "schedule", "tasks"]
            },
            private_parent_plan_sha256=sha(directory / "predictions_before_validation.json"),
            report=read(directory / "budget_comparison.json"),
            timing=read(
                ROOT
                / "artifacts"
                / ("published_search" if phase == PHASES[0] else "published_search_adapted")
                / "execution_summary.json"
            ),
            attempts=[read(p) for p in sorted((directory / "attempts").glob("*.json"))],
            original_attempt_sha256={
                p.name: sha(p) for p in sorted((directory / "attempts").glob("*.json"))
            },
        )
    if args.evidence:
        evidence = read(args.evidence)
    data = reconstruct(evidence)
    args.output.mkdir(parents=True)
    source = Path(__file__).read_bytes()
    (args.output / "evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    with zipfile.ZipFile(args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("scripts/build_proposal_assets.py", source)
    for name, rows in data.items():
        (args.output / name).write_bytes(csv_data(rows))
    plot(data, args.output)
    (args.output / "README.txt").write_text(
        "Proposal expectations 3 and 4: original edge-edit search and real single-edge removals.\n"
        "Different cohort/model from the later six-task Qwen probability-transfer study.\n"
        "Search: compare source-only GCN across all six tasks; "
        "adapted model rows cover only phase 2.\n"
        "All seven candidates were measured twice. Policy "
        "calls/tokens are subsets, not realized savings.\n"
        "Some cached subset costs disagree with raw saved execution totals.\n"
        "New tables use raw sums; subset_cost_discrepancies.csv records the differences.\n"
        "Original reference totals, quality, selections, and call budgets are unchanged.\n"
        "Cost/size prior ties every candidate; its seeded tie order is not learned ranking.\n"
        "Random best-quality expectations are exact "
        "uniform-subset averages. No uncertainty claim.\n"
        "Edge drop = base mean minus removal mean. Positive means "
        "removal hurts; negative means it helps.\n"
        "24 unique removals share six measured base workflows: do "
        "not treat them as independent tasks.\n"
        "Observed importance does not establish that the "
        "surrogate ranks critical edges correctly.\n"
        "Historical timing concerns the original hash-feature GCN, not the newer semantic GAT.\n"
        "evidence.json preserves raw measurements and a public "
        "projection of original frozen rankings.\n"
        "Private parent plans/source defaults remain local. Original SHA values are retained;\n"
        "portable reconstruction checks budgets/grades/ranks, not "
        "full historical provenance or retraining.\n"
        "No new model calls, model fitting, report editing, or "
        "selection based on revised outcomes.\n"
    )
    manifest = dict(
        protocol="proposal-search-edge-assets-v1",
        source_sha256=hashlib.sha256(source).hexdigest(),
        files={
            str(p.relative_to(args.output)): sha(p) for p in args.output.rglob("*") if p.is_file()
        },
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(verify(args.output), indent=2))


if __name__ == "__main__":
    main()
