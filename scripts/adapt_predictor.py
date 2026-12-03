"""Retrospective task-held-out adaptation using measured Qwen outcomes."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import torch

    from topoflow.experiments.budget import aggregate_repeats, budget_comparison
    from topoflow.experiments.pilot import write_json
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.graph.features import configure_embedder
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.models import GCNPredictor, graph_to_pyg
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import evaluate_gnn, train_gnn

    torch.set_num_threads(1)
    configure_embedder()
    source = ROOT / "results/published_search_20261203"
    plan = json.loads((source / "predictions_before_validation.json").read_text())
    rows = [
        json.loads(line)
        for line in (ROOT / "data/raw/Coding-AF-train.jsonl").read_text().splitlines()
    ]
    flora = [row_to_graph(rows[i]) for i in plan["training_row_indices"]]
    measured = []
    for path in sorted((source / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        if row["status"] != "ok":
            raise ValueError("Resolve failed measurements before adaptation")
        graph = _dict_to_graph(row["graph"])
        graph.performance, graph.label = row["score"], int(row["score"] > 0.5)
        measured.append(graph)
    measured = aggregate_repeats(measured)
    results = []
    for task in plan["tasks"]:
        tid = task["task_id"]
        complex_train = [g for g in measured if int(g.metadata["task_id"]) != tid]
        test_by_id = {topology_key(g): g for g in measured if int(g.metadata["task_id"]) == tid}
        test = [test_by_id[c["topology_id"]] for c in task["candidates"]]
        train = flora + complex_train
        assert_disjoint(train, test)
        seed_everything(plan["seed"])
        model = GCNPredictor()
        train_gnn(model, train, epochs=plan["epochs"], verbose=False)
        model.eval()
        with torch.no_grad():
            predictions = [model(graph_to_pyg(g))[0].item() for g in test]
        results.append(
            {
                "held_out_task": tid,
                "qwen_training_tasks": sorted({task_group(g) for g in complex_train}),
                "qwen_training_graphs": len(complex_train),
                "held_out_graphs": len(test),
                "regression": evaluate_gnn(model, test),
                "adapted": budget_comparison(test, predictions, [1, 3, 5], plan["seed"]),
                "original": budget_comparison(
                    test, [c["prediction"] for c in task["candidates"]], [1, 3, 5], plan["seed"]
                ),
            }
        )
    write_json(
        ROOT / "artifacts/qwen_adaptation.json",
        {
            "protocol": "retrospective-leave-one-published-task-out-v1",
            "seed": plan["seed"],
            "epochs": plan["epochs"],
            "folds": results,
            "source_plan_sha256": hashlib.sha256(
                (source / "predictions_before_validation.json").read_bytes()
            ).hexdigest(),
            "scope": "Cached cross-validation; no new LLM calls or prospective search claims.",
        },
    )
    print(
        json.dumps(
            [
                {
                    "task": r["held_out_task"],
                    "original_k1": r["original"]["curves"]["1"]["gnn"]["best_score"],
                    "adapted_k1": r["adapted"]["curves"]["1"]["gnn"]["best_score"],
                }
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
