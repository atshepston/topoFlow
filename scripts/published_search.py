"""Prospective edge-edit search on published MBPP tasks with isolated hidden tests.

Task selection uses reference-program AST size before observing model outputs.
Predictions and the complete experiment plan are saved before new LLM labels.
"""

import argparse
import ast
import hashlib
import json
import logging
import random
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

try:
    from .isolated_eval import evaluate_code, extract_python, image_identity
except ImportError:
    from isolated_eval import evaluate_code, extract_python, image_identity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_tasks(rows, fixtures, count=3, offset=0):
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.topology import topological_order

    fixtures = {int(t["task_id"]): t for t in fixtures if 11 <= int(t["task_id"]) <= 510}
    matched = {}
    for row in rows:
        tid = int(row["task_id"])
        if row["source"] != "mbpp_aflow" or tid not in fixtures or len(row["nodes"]) != 4:
            continue
        graph = row_to_graph(row)
        try:
            topological_order(graph)
        except ValueError:
            continue
        matched.setdefault(tid, []).append(row)
    ranked = sorted(
        matched, key=lambda tid: (-len(list(ast.walk(ast.parse(fixtures[tid]["code"])))), tid)
    )
    if offset < 0 or count < 1 or len(ranked) < count + offset:
        raise ValueError("Not enough matching published tasks")
    result = []
    for tid in ranked[offset : offset + count]:
        row = min(matched[tid], key=lambda r: int(r["workflow_id"]))
        fixture = fixtures[tid]
        graph = row_to_graph(row)
        output_id = topological_order(graph)[-1]
        signatures = [
            f"{n.name}({ast.unparse(n.args)})"
            for n in ast.parse(fixture["code"]).body
            if isinstance(n, ast.FunctionDef)
        ]
        graph.metadata["task"] = (
            fixture["prompt"]
            + "\nRequired interface: "
            + "; ".join(signatures)
            + ". Include necessary imports."
        )
        graph.metadata["topology_name"] = "base"
        graph.task_id = f"mbpp_{tid}"
        graph.performance, graph.label = 0.0, 0
        for node in graph.nodes:
            node.content = (
                node.content.replace("{problem}", fixture["prompt"])
                .replace("{solution}", "See upstream outputs in the user message.")
                .replace("{exec_pass}", "Execution feedback is withheld.")
                .replace("{test_fail}", "Hidden tests are withheld.")
            )
            if node.node_id == output_id:
                node.content += (
                    "\nSubmit the complete working implementation in one ```python code block. "
                    "Do not return tests, examples, or prose outside the implementation."
                )
            node.token_cost = len(node.content) / 4
        result.append({"id": tid, "graph": graph, "fixture": fixture, "output_id": output_id})
    return result


def run(args):
    import torch

    from topoflow.experiments.budget import aggregate_repeats, budget_comparison
    from topoflow.experiments.pilot import public_config, write_json
    from topoflow.graph.build import row_to_graph
    from topoflow.graph.combined_dataset import _dict_to_graph, _graph_to_dict
    from topoflow.graph.features import configure_embedder
    from topoflow.graph.topology import topology_key
    from topoflow.predictor.models import GCNPredictor, graph_to_pyg
    from topoflow.predictor.splits import assert_disjoint, seed_everything, task_group
    from topoflow.predictor.train import train_gnn
    from topoflow.search.candidates import generate_all_candidates
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    torch.set_num_threads(1)
    configure_embedder()  # Fixed hash features; never silently mixed.
    flora_path, mbpp_path = (
        ROOT / "data/raw/Coding-AF-train.jsonl",
        ROOT / "data/raw/sanitized-mbpp.json",
    )
    rows = [json.loads(line) for line in flora_path.read_text().splitlines() if line.strip()]
    if args.repeats < 2 or args.pool_size < 1:
        raise ValueError("Use at least two repeats and a positive pool size")
    tasks = prepare_tasks(rows, json.loads(mbpp_path.read_text()), args.tasks, args.task_offset)
    selected_ids = {t["id"] for t in tasks}
    adaptation_graphs = []
    adaptation_plan_sha = None
    if args.adapt_from:
        adaptation_source = Path(args.adapt_from)
        adaptation_plan_sha = digest(adaptation_source / "predictions_before_validation.json")
        for path in sorted((adaptation_source / "attempts").glob("*.json")):
            row = json.loads(path.read_text())
            if row["status"] != "ok":
                raise ValueError("Adaptation input contains failed measurements")
            graph = _dict_to_graph(row["graph"])
            graph.performance, graph.label = row["score"], int(row["score"] > 0.5)
            adaptation_graphs.append(graph)
        adaptation_graphs = aggregate_repeats(adaptation_graphs)
        if not adaptation_graphs:
            raise ValueError("No adaptation measurements")
    blocked_ids = selected_ids | {int(g.metadata["task_id"]) for g in adaptation_graphs}
    train_indices = [
        i
        for i, r in enumerate(rows)
        if not (r["source"].startswith("mbpp") and int(r["task_id"]) in blocked_ids)
    ]
    train_indices = random.Random(args.seed).sample(train_indices, min(500, len(train_indices)))
    train = [row_to_graph(rows[i]) for i in train_indices]
    for task in tasks:
        assert_disjoint(train + adaptation_graphs, [task["graph"]])
        all_candidates = generate_all_candidates(task["graph"])
        candidates = [
            c for c in all_candidates if not any(e.src == task["output_id"] for e in c.graph.edges)
        ]
        removes = [c for c in candidates if c.operation == "remove"]
        adds = [c for c in candidates if c.operation == "add"]
        random.Random(args.seed).shuffle(adds)
        # All edge removals are retained for measured edge-importance checks.
        candidates = removes + adds[: max(0, args.pool_size - len(removes))]
        task["pool"] = [task["graph"]] + [c.graph for c in candidates]
        task["edits"] = {
            topology_key(c.graph): {"operation": c.operation, "src": c.edge.src, "dst": c.edge.dst}
            for c in candidates
        }
        for i, graph in enumerate(task["pool"][1:]):
            graph.metadata["topology_name"] = f"edit_{i}"

    image = image_identity(args.image)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    references = {}
    for task in tasks:
        result = evaluate_code(
            task["fixture"]["code"],
            task["fixture"]["test_list"],
            task["fixture"].get("test_imports", []),
            image=image,
            test_timeout=args.test_timeout,
        )
        if result["score"] != 1:
            write_json(output / "reference_failure.json", {"task_id": task["id"], "result": result})
            raise RuntimeError("Published reference failed; investigate before generating labels")
        references[str(task["id"])] = result
    seed_everything(args.seed)
    baseline_model = GCNPredictor()
    train_gnn(baseline_model, train, epochs=args.epochs, verbose=False)
    model = baseline_model
    if adaptation_graphs:
        seed_everything(args.seed)
        model = GCNPredictor()
        train_gnn(model, train + adaptation_graphs, epochs=args.epochs, verbose=False)
    model.eval()
    baseline_model.eval()
    with torch.no_grad():
        for task in tasks:
            task["predictions"] = [model(graph_to_pyg(g))[0].item() for g in task["pool"]]
            task["baseline_predictions"] = [
                baseline_model(graph_to_pyg(g))[0].item() for g in task["pool"]
            ]
    config = load_config(str(ROOT / "config/default.yaml"))
    llm = LLMConfig(
        **{k: v for k, v in config.llm.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    llm.max_tokens, llm.reasoning_effort = args.max_tokens, "none"
    schedule = [
        (t["id"], i, repeat)
        for t in tasks
        for repeat in range(args.repeats)
        for i in range(len(t["pool"]))
    ]
    random.Random(args.seed).shuffle(schedule)
    plan = {
        "protocol": "published-mbpp-prospective-objective-v3",
        "task_offset": args.task_offset,
        "adaptation_graphs": len(adaptation_graphs),
        "adaptation_tasks": sorted({task_group(g) for g in adaptation_graphs}),
        "adaptation_source_plan_sha256": adaptation_plan_sha,
        "seed": args.seed,
        "epochs": args.epochs,
        "repeats": args.repeats,
        "k_values": [1, 3, 5],
        "selection_rule": (
            "Largest reference ASTs among official MBPP test IDs with four-node DAG workflows"
        ),
        "training_model": "GCN",
        "training_label_model": "gpt-4o-mini",
        "feature_mode": "hash",
        "llm": public_config(asdict(llm)),
        "image": image,
        "test_timeout_seconds": args.test_timeout,
        "flora_sha256": digest(flora_path),
        "mbpp_sha256": digest(mbpp_path),
        "mbpp_provenance": json.loads((ROOT / "data/raw/mbpp-provenance.json").read_text()),
        "script_sha256": digest(Path(__file__)),
        "evaluator_sha256": digest(ROOT / "scripts/isolated_eval.py"),
        "source_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in sorted((ROOT / "src/topoflow").rglob("*.py"))
        },
        "training_row_indices": train_indices,
        "training_tasks": sorted({task_group(g) for g in train}),
        "reference_checks": references,
        "schedule": schedule,
        "tasks": [
            {
                "task_id": t["id"],
                "output_node": t["output_id"],
                "reference_ast_nodes": len(list(ast.walk(ast.parse(t["fixture"]["code"])))),
                "edits": t["edits"],
                "candidates": [
                    {
                        "graph": _graph_to_dict(g),
                        "prediction": pred,
                        "baseline_prediction": base_pred,
                        "topology_id": topology_key(g),
                    }
                    for g, pred, base_pred in zip(
                        t["pool"], t["predictions"], t["baseline_predictions"], strict=True
                    )
                ],
            }
            for t in tasks
        ],
        "artifact_rule": (
            "Fixed output node, first Python code block; hidden tests never enter agent prompts"
        ),
    }
    path = output / "predictions_before_validation.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Frozen plan differs; use a new output directory")
    else:
        write_json(path, plan)
        torch.save(model.state_dict(), output / "predictor.pt")
        torch.save(baseline_model.state_dict(), output / "predictor_flora_only.pt")
    by_id = {t["id"]: t for t in tasks}
    existing = [json.loads(p.read_text()) for p in sorted((output / "attempts").glob("*.json"))]
    done = {(r["task_id"], r["candidate"], r["repeat"]) for r in existing if r["status"] == "ok"}
    for tid, candidate, repeat in schedule:
        if (tid, candidate, repeat) in done:
            continue
        task, start = by_id[tid], time.monotonic()
        graph = task["pool"][candidate]
        print(f"MBPP/{tid} candidate={candidate} repeat={repeat + 1}/{args.repeats}", flush=True)
        # Defer quality measurement until the fixed output artifact has executed.
        runner = MultiAgentRunner(llm, scorer=lambda _: float("nan"))
        execution = runner.run_full(graph)
        execution.score = None
        record = {
            "task_id": tid,
            "candidate": candidate,
            "repeat": repeat,
            "topology_id": topology_key(graph),
            "graph": _graph_to_dict(graph),
            "status": "error",
            "score": None,
        }
        if not execution.error:
            try:
                final_output = next(
                    a.output for a in execution.agent_results if a.node_id == task["output_id"]
                )
                code = extract_python(final_output)
                result = evaluate_code(
                    code,
                    task["fixture"]["test_list"],
                    task["fixture"].get("test_imports", []),
                    image=image,
                    test_timeout=args.test_timeout,
                )
                record.update(status="ok", score=result["score"], evaluation=result, artifact=code)
                execution.score = result["score"]
            except Exception as exc:
                record["error"] = str(exc)
        record["execution"] = asdict(execution)
        record["elapsed_seconds"] = time.monotonic() - start
        write_json(output / "attempts" / f"{len(existing):06d}.json", record)
        existing.append(record)
        write_json(
            output / "progress.json",
            {
                "completed": sum(r["status"] == "ok" for r in existing),
                "planned": len(schedule),
                "last": record["status"],
            },
        )
        if record["status"] != "ok":
            raise RuntimeError(f"Execution/evaluation failed; inspect {output}")
        print(f"  pass_rate={record['score']:.3f}, tokens={execution.total_tokens}", flush=True)

    aggregated = aggregate_measurements(existing)
    reports = []
    for task in tasks:
        measured = {
            topology_key(g): g for g in aggregated if int(g.metadata["task_id"]) == task["id"]
        }
        pool = [measured[topology_key(g)] for g in task["pool"]]
        base_score = pool[0].performance
        edges = [
            {
                **edit,
                "predicted_delta": task["predictions"][0] - task["predictions"][i],
                "observed_delta": base_score - pool[i].performance,
                "removed_scores": pool[i].metadata["replicate_scores"],
            }
            for i, g in enumerate(task["pool"])
            if (edit := task["edits"].get(topology_key(g))) and edit["operation"] == "remove"
        ]
        reports.append(
            {
                "task_id": task["id"],
                **budget_comparison(pool, task["predictions"], [1, 3, 5], args.seed),
                "flora_only": budget_comparison(
                    pool, task["baseline_predictions"], [1, 3, 5], args.seed
                ),
                "edge_validation": edges,
                "candidate_scores": [
                    {"id": i, "mean": g.performance, "scores": g.metadata["replicate_scores"]}
                    for i, g in enumerate(pool)
                ],
            }
        )
    report = {
        "protocol": plan["protocol"],
        "tasks": reports,
        "workflow_runs": len(existing),
        "actual_tokens": sum(r["execution"]["total_tokens"] or 0 for r in existing),
        "reference_collection_cost_is_separate": True,
        "scope": "Transfer from FLORA/GPT-4o-mini labels to Qwen on fixed published tasks.",
    }
    write_json(output / "budget_comparison.json", report)
    return report


def aggregate_measurements(records):
    """Keep per-repeat token costs independent when in-memory graph metadata aliases."""
    from topoflow.experiments.budget import aggregate_repeats
    from topoflow.graph.combined_dataset import _dict_to_graph

    graphs = []
    for row in records:
        if row["status"] != "ok":
            continue
        graph = _dict_to_graph(deepcopy(row["graph"]))
        graph.performance, graph.label = row["score"], int(row["score"] > 0.5)
        graph.metadata["measured_tokens"] = row["execution"]["total_tokens"]
        graphs.append(graph)
    return aggregate_repeats(graphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/published_search_20261203")
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--adapt-from", default=None)
    parser.add_argument("--pool-size", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--image", default="topoflow-evaluator:py311")
    parser.add_argument("--test-timeout", type=float, default=10)
    args = parser.parse_args()
    logger = logging.getLogger("topoflow.search.runner")
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
