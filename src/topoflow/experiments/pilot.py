"""Resumable repeated LLM measurements with explicit failures and provenance."""

import hashlib
import json
import os
import random
import statistics
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from topoflow.experiments.topology_gen import generate_topologies
from topoflow.graph.combined_dataset import _graph_to_dict
from topoflow.graph.complex_tasks import COMPLEX_TASKS, task_to_graph
from topoflow.graph.topology import topology_key
from topoflow.search.runner import MultiAgentRunner, llm_judge_scorer
from topoflow.search.validate import LLMConfig


def public_config(config: dict) -> dict:
    """Keep credentials out of result snapshots, including nested keys."""
    return {
        key: (
            "[redacted]"
            if any(s in key.lower() for s in ("key", "secret", "token", "password"))
            and not any(s in key.lower() for s in ("max_tokens", "total_tokens"))
            else public_config(value)
            if isinstance(value, dict)
            else value
        )
        for key, value in config.items()
    }


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summarize_records(records: list[dict]) -> dict:
    # Retrying a failed record does not count as another independent replicate.
    latest = {(r["task_id"], r["topology_id"], r["repeat"]): r for r in records}
    grouped = {}
    for record in latest.values():
        key = (record["task_id"], record["topology_id"])
        grouped.setdefault(key, []).append(record)
    summaries = []
    for (task, identity), rows in sorted(grouped.items()):
        values = [r["score"] for r in rows if r["status"] == "ok"]
        summaries.append(
            {
                "task_id": task,
                "topology_id": identity,
                "name": rows[0]["name"],
                "n": len(values),
                "failures": sum(r["status"] != "ok" for r in rows),
                "scores": values,
                "mean": statistics.mean(values) if values else None,
                "std": statistics.stdev(values) if len(values) > 1 else None,
                "range": [min(values), max(values)] if values else None,
            }
        )
    token_values = [r["execution"].get("total_tokens") for r in records if r.get("execution")]
    return {
        "topologies": summaries,
        "attempts": len(records),
        "completed": sum(r["status"] == "ok" for r in latest.values()),
        "actual_tokens": (
            sum(token_values) if token_values and all(v is not None for v in token_values) else None
        ),
        "interpretation": "Pilot measurements; variation alone is not a topology effect.",
    }


def run_pilot(
    config_path="config/default.yaml",
    output_dir="results/pilot",
    task_ids=None,
    names=None,
    repeats=3,
    seed=42,
    candidate_mode="named",
    max_candidates=3,
    runner_factory=None,
    prepared_graphs=None,
) -> dict:
    import yaml

    if repeats < 2 or max_candidates < 1:
        raise ValueError("Use at least two repeats and one candidate")
    config = yaml.safe_load(Path(config_path).read_text())
    llm = config["llm"].copy()
    for env, key in [
        ("TOPOFLOW_LLM_API_BASE", "api_base"),
        ("TOPOFLOW_LLM_API_KEY", "api_key"),
        ("TOPOFLOW_LLM_MODEL", "model"),
    ]:
        if env in os.environ:
            llm[key] = os.environ[env]
    llm_cfg = LLMConfig(**{k: v for k, v in llm.items() if k in LLMConfig.__dataclass_fields__})
    task_ids = task_ids or ["debugging_1", "system_design_1"]
    names = names or ["base", "star", "layered"]
    tasks = {t.task_id: t for t in COMPLEX_TASKS}
    unknown = set(task_ids) - tasks.keys()
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    if candidate_mode not in {"named", "edge-edits"}:
        raise ValueError("candidate_mode must be named or edge-edits")
    schedule = []
    for task_id in task_ids:
        base = task_to_graph(tasks[task_id], num_agents=16)
        if prepared_graphs is not None:
            candidates = prepared_graphs[task_id]
        elif candidate_mode == "named":
            candidates = generate_topologies(base, seed=seed)
            candidates = [g for g in candidates if g.metadata["topology_name"] in names]
            missing = set(names) - {g.metadata["topology_name"] for g in candidates}
            if missing:
                raise ValueError(f"Unknown or duplicate topology names: {sorted(missing)}")
        else:
            from topoflow.search.candidates import generate_all_candidates

            pool = generate_all_candidates(base)
            random.Random(seed).shuffle(pool)
            candidates = [base] + [c.graph for c in pool[:max_candidates]]
            base.metadata["topology_name"] = "base"
            for i, graph in enumerate(candidates[1:]):
                graph.metadata["topology_name"] = f"edge_edit_{i}"
        for repeat in range(repeats):
            schedule.extend((task_id, graph, repeat) for graph in candidates)
    random.Random(seed).shuffle(schedule)
    manifest = {
        "schema_version": 1,
        "protocol": "repeated-pilot-v1",
        "config": public_config(dict(config, llm=llm)),
        "seed": seed,
        "repeats": repeats,
        "candidate_mode": candidate_mode,
        "schedule": [
            {"task_id": t, "graph": _graph_to_dict(g), "repeat": r} for t, g, r in schedule
        ],
        "feature_mode": "not used: this pilot only executes workflows",
    }
    # Bind resume to both the exact protocol and implementation.
    source_root = Path(__file__).parents[1]
    manifest["source_sha256"] = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_root.rglob("*.py"))
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Resume configuration/source differs; use a new output directory")
    else:
        write_json(manifest_path, manifest)
    journal = output / "measurements.jsonl"
    records = []
    if (output / "attempts").exists():
        # Each completed attempt is one atomically replaced JSON file. The JSONL
        # is rebuilt below, so interrupted writes cannot invalidate resume.
        records = [json.loads(p.read_text()) for p in sorted((output / "attempts").glob("*.json"))]
    done = {(r["task_id"], r["topology_id"], r["repeat"]) for r in records if r["status"] == "ok"}
    for task_id, graph, repeat in schedule:
        identity = topology_key(graph)
        if (task_id, identity, repeat) in done:
            continue
        print(
            f"{task_id} {graph.metadata['topology_name']} repeat={repeat + 1}/{repeats}", flush=True
        )
        runner = (
            runner_factory(task_id)
            if runner_factory
            else MultiAgentRunner(
                llm_cfg,
                total_budget=llm.get("total_budget", 250000),
                max_context_per_agent=llm.get("max_context_per_agent", 10000),
                scorer=llm_judge_scorer(llm_cfg, tasks[task_id].description),
            )
        )
        record = {
            "task_id": task_id,
            "topology_id": identity,
            "name": graph.metadata["topology_name"],
            "repeat": repeat,
            "graph": _graph_to_dict(graph),
            "started_at": datetime.now(UTC).isoformat(),
        }
        start = time.monotonic()
        try:
            result = runner.run_full(graph)
            record["execution"] = asdict(result)
            record["status"] = "error" if result.error else "ok"
            record["score"] = result.score if not result.error else None
            if result.error:
                record["execution"]["score"] = None
        except Exception as exc:
            record.update(status="error", score=None, error=str(exc))
        record["elapsed_seconds"] = time.monotonic() - start
        write_json(output / "attempts" / f"{len(records):06d}.json", record)
        records.append(record)
        journal.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
        write_json(output / "summary.json", summarize_records(records))
        if record["status"] == "error":
            raise RuntimeError(f"Pilot stopped after failed measurement; inspect {output}")
    summary = summarize_records(records)
    write_json(output / "summary.json", summary)
    return summary
