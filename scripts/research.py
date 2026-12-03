#!/usr/bin/env python3
"""Research commands usable without the optional Typer/PyTorch CLI imports."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def audit(results_dir):
    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        data = json.loads(path.read_text())
        if "topologies" not in data:
            continue
        grouped = {}
        scores = []
        for entry in data["topologies"]:
            if "graph" not in entry:
                continue
            graph = entry["graph"]
            key = tuple(sorted((e["src"], e["dst"]) for e in graph["edges"]))
            grouped.setdefault(key, []).append({"name": entry["name"], "score": entry["score"]})
            scores.append(entry["score"])
        if scores:
            rows.append(
                {
                    "file": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "evaluations": len(scores),
                    "unique_topologies": len(grouped),
                    "mean": statistics.mean(scores),
                    "std": statistics.pstdev(scores),
                    "range": [min(scores), max(scores)],
                    "duplicates": [v for v in grouped.values() if len(v) > 1],
                }
            )
    return {
        "kind": "legacy-exploratory-audit",
        "tasks": rows,
        "limitations": [
            "Single measurements do not separate topology effects from noise.",
            "Historical predictor metrics are training-set diagnostics.",
        ],
    }


def preflight(config_path):
    import yaml

    config = yaml.safe_load(Path(config_path).read_text())
    base = os.getenv("TOPOFLOW_LLM_API_BASE", config["llm"]["api_base"])
    key = os.getenv("TOPOFLOW_LLM_API_KEY", config["llm"]["api_key"])
    model = os.getenv("TOPOFLOW_LLM_MODEL", config["llm"]["model"])
    # litellm's provider prefix is not part of the OpenAI-compatible model ID.
    model = model.removeprefix("openai/")
    checks = [
        ("llm_models", base.rstrip("/") + "/models", None, {"Authorization": f"Bearer {key}"}),
        (
            "llm_completion",
            base.rstrip("/") + "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 64,
                "temperature": 0,
            },
            {"Authorization": f"Bearer {key}"},
        ),
    ]
    embedding_base = os.getenv("TOPOFLOW_EMBEDDING_API_BASE", config["embeddings"]["api_base"])
    if embedding_base:
        checks.append(
            (
                "embeddings",
                embedding_base.rstrip("/") + "/embeddings",
                {"model": config["embeddings"]["model"], "input": "TopoFlow preflight"},
                {},
            )
        )
    result = {}
    for name, url, body, headers in checks:
        try:
            headers["Content-Type"] = "application/json"
            request = urllib.request.Request(
                url, data=json.dumps(body).encode() if body else None, headers=headers
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.load(response)
            detail = {"ok": True, "url": url}
            if name == "llm_models":
                detail["models"] = [m["id"] for m in payload["data"]]
            elif name == "llm_completion":
                detail["content"] = payload["choices"][0]["message"].get("content")
                detail["usage"] = payload.get("usage")
                detail["ok"] = bool(detail["content"])
            else:
                detail["dimension"] = len(payload["data"][0]["embedding"])
            result[name] = detail
        except Exception as exc:
            result[name] = {"ok": False, "url": url, "error": str(exc)}
    return result


def measured_graphs(results_dir):
    from topoflow.graph.combined_dataset import _dict_to_graph, load_serialized_graphs

    root = Path(results_dir)
    graphs = []
    if (root / "attempts").exists():
        latest = {}
        for path in sorted((root / "attempts").glob("*.json")):
            record = json.loads(path.read_text())
            latest[(record["task_id"], record["topology_id"], record["repeat"])] = record
        for record in latest.values():
            if record["status"] != "ok":
                continue
            graph = _dict_to_graph(record["graph"])
            graph.performance = record["score"]
            graph.label = int(graph.performance > 0.5)
            graphs.append(graph)
    else:
        for path in sorted(root.glob("*.json")):
            graphs.extend(load_serialized_graphs(str(path)))
    return graphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["audit", "preflight", "pilot", "budget", "figures", "controlled-search"]
    )
    parser.add_argument("--config", default=str(ROOT / "config/default.yaml"))
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output", default=None)
    parser.add_argument("--tasks", nargs="+", default=["debugging_1", "system_design_1"])
    parser.add_argument("--topologies", nargs="+", default=["base", "star", "layered"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--candidate-mode", choices=["named", "edge-edits"], default="named")
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--train-dir", default="results/pilot")
    parser.add_argument("--pool-size", type=int, default=8)
    args = parser.parse_args()
    if args.command in {"pilot", "controlled-search"}:
        import logging

        logger = logging.getLogger("topoflow.search.runner")
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
    if args.command == "audit":
        result = audit(args.results_dir)
    elif args.command == "preflight":
        result = preflight(args.config)
    elif args.command == "pilot":
        from topoflow.experiments.pilot import run_pilot

        result = run_pilot(
            args.config,
            args.output or "results/pilot",
            args.tasks,
            args.topologies,
            args.repeats,
            args.seed,
            args.candidate_mode,
            args.max_candidates,
        )
    elif args.command == "controlled-search":
        from topoflow.experiments.controlled_search import run_controlled_search
        from topoflow.graph.features import configure_embedder

        configure_embedder()
        result = run_controlled_search(
            measured_graphs(args.train_dir),
            task_ids=args.tasks,
            config_path=args.config,
            output_dir=args.output or "results/controlled_search",
            pool_size=args.pool_size,
            repeats=args.repeats,
            epochs=args.epochs,
            seed=args.seed,
            k_values=args.k,
        )
    elif args.command == "budget":
        from topoflow.experiments.budget import leave_one_task_out
        from topoflow.graph.features import configure_embedder

        configure_embedder()  # Explicit, fixed hash features for this protocol.
        result = leave_one_task_out(
            measured_graphs(args.results_dir), epochs=args.epochs, seed=args.seed, k_values=args.k
        )
    else:
        from figures import generate_figures

        result = generate_figures(args.results_dir, args.output or "artifacts/figures")
    if args.output and args.command not in {"pilot", "figures", "controlled-search"}:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "preflight" and not all(v["ok"] for v in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
