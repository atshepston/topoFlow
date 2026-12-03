"""Exploratory baseline-only robustness check at a doubled completion budget."""

import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

from isolated_eval import evaluate_code, extract_python

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.pilot import public_config, write_json
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    fixtures = {
        int(t["task_id"]): t
        for t in json.loads((ROOT / "data/raw/sanitized-mbpp.json").read_text())
    }
    tasks = {}
    sources = {}
    for name in ["published_search_20261203", "published_search_adapted_20261203"]:
        path = ROOT / "results" / name / "predictions_before_validation.json"
        plan = json.loads(path.read_text())
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for task in plan["tasks"]:
            tasks[task["task_id"]] = {
                "graph": task["candidates"][0]["graph"],
                "output_node": task["output_node"],
                "image": plan["image"],
                "test_timeout": plan.get("test_timeout_seconds", 2),
            }
    config = load_config(str(ROOT / "config/default.yaml"))
    llm = LLMConfig(
        **{k: v for k, v in config.llm.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    llm.max_tokens, llm.reasoning_effort = 2048, "none"
    schedule = [(tid, repeat) for tid in sorted(tasks) for repeat in range(2)]
    random.Random(42).shuffle(schedule)
    output = ROOT / "results/output_budget_2048_20261203"
    manifest = {
        "protocol": "exploratory-all-six-base-workflows-double-budget-v1",
        "llm": public_config(asdict(llm)),
        "source_plans": sources,
        "schedule": schedule,
        "tasks": tasks,
        "scope": "Post-hoc sensitivity; same original grader image and test timeout.",
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Sensitivity plan differs")
    write_json(path, manifest)
    records = [json.loads(p.read_text()) for p in sorted((output / "attempts").glob("*.json"))]
    done = {(r["task_id"], r["repeat"]) for r in records if r["status"] == "ok"}
    for tid, repeat in schedule:
        if (tid, repeat) in done:
            continue
        task, fixture = tasks[tid], fixtures[tid]
        start = time.monotonic()
        print(f"Double-budget MBPP/{tid} repeat={repeat + 1}/2", flush=True)
        execution = MultiAgentRunner(llm, scorer=lambda _: float("nan")).run_full(
            _dict_to_graph(task["graph"])
        )
        execution.score = None
        record = {"task_id": tid, "repeat": repeat, "status": "error", "score": None}
        if not execution.error:
            final = next(
                a.output for a in execution.agent_results if a.node_id == task["output_node"]
            )
            code = extract_python(final)
            result = evaluate_code(
                code,
                fixture["test_list"],
                fixture.get("test_imports", []),
                image=task["image"],
                test_timeout=task["test_timeout"],
            )
            record.update(status="ok", score=result["score"], artifact=code, evaluation=result)
            execution.score = result["score"]
        record.update(execution=asdict(execution), elapsed_seconds=time.monotonic() - start)
        write_json(output / "attempts" / f"{len(records):06d}.json", record)
        records.append(record)
        if record["status"] != "ok":
            raise RuntimeError("Sensitivity measurement failed")
    summary = {
        "protocol": manifest["protocol"],
        "max_tokens": 2048,
        "scores": {str(tid): [r["score"] for r in records if r["task_id"] == tid] for tid in tasks},
        "workflow_runs": len(records),
        "actual_tokens": sum(r["execution"]["total_tokens"] for r in records),
    }
    write_json(output / "summary.json", summary)
    write_json(ROOT / "artifacts/output_budget_sensitivity.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
