"""Durable workflow calls, campaign accounting, and whole-task collection gates."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from topoflow.experiments.pilot import write_json
from topoflow.graph.combined_dataset import _dict_to_graph
from topoflow.graph.topology import topological_order, topology_key
from topoflow.search.runner import MultiAgentRunner, response_usage


class CollectionPaused(RuntimeError):
    """No further generation is allowed until the recorded condition is resolved."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(row: dict) -> str:
    return f"{row['partition']}_{row['task_id']}_{row['topology']}_r{row['repeat']}"


def load_graph(candidate):
    """Plan graphs intentionally omit outcome labels; only evaluation supplies them."""
    value = dict(candidate["graph"], performance=0.0, label=0)
    graph = _dict_to_graph(value)
    topological_order(graph)
    if topology_key(graph) != candidate["topology_id"]:
        raise ValueError("Candidate topology differs from frozen plan")
    return graph


def accounted_tokens(directory: Path) -> tuple[int, int]:
    """Charge actual provider usage, reserving uncertain/in-flight calls in full."""
    total, uncertain = 0, 0
    for path in (directory / "calls").glob("*/*.json"):
        record = json.loads(path.read_text())
        usage = record.get("usage", {}).get("total_tokens")
        if (
            record["status"] == "completed"
            and isinstance(usage, int)
            and not isinstance(usage, bool)
            and usage >= 0
        ):
            total += usage
        else:
            total += record["reservation"]
            uncertain += 1
    return total, uncertain


class DurableRunner(MultiAgentRunner):
    """Cache each response before moving to another agent or evaluating code.

    A persisted in-flight marker is intentionally not retried automatically: a
    process interruption may have occurred after the provider charged the call.
    The collector holds an exclusive campaign lock around this runner.
    """

    def __init__(self, config, *, directory, run_id, token_limit, **kwargs):
        super().__init__(config, scorer=lambda _: 0.0, **kwargs)
        self.directory = Path(directory)
        self.run_id = run_id
        self.token_limit = token_limit
        self.blocked = False

    def _call_llm(self, node, prompt):
        if self.blocked:
            raise CollectionPaused("Collection paused after an earlier agent failure")
        path = self.directory / "calls" / self.run_id / f"{node.node_id}.json"
        request = {
            "model": self.config.model,
            "endpoint_sha256": hashlib.sha256(self.config.api_base.encode()).hexdigest(),
            "system": node.content,
            "prompt": prompt,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "reasoning_effort": self.config.reasoning_effort,
        }
        fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if path.exists():
            cached = json.loads(path.read_text())
            if cached["request_sha256"] != fingerprint:
                self.blocked = True
                raise CollectionPaused("Cached agent request changed")
            if cached["status"] != "completed":
                self.blocked = True
                raise CollectionPaused("Uncertain provider call requires explicit reconciliation")
            if not cached["output"].strip():
                self.blocked = True
                raise CollectionPaused("Cached agent content is empty")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=cached["output"]),
                        finish_reason=cached["finish_reason"],
                    )
                ],
                usage=SimpleNamespace(**cached["usage"]),
            )
        spent, uncertain = accounted_tokens(self.directory)
        # Conservative byte-based reservation plus output cap and template allowance.
        # Provider usage is authoritative; an unexpectedly larger charge stops later calls.
        reservation = (
            len((node.content or "").encode()) + len(prompt.encode()) + self.config.max_tokens + 512
        )
        if uncertain or spent + reservation > self.token_limit:
            self.blocked = True
            raise CollectionPaused("Campaign token allowance unavailable or usage uncertain")
        record = {
            "status": "in_flight",
            "request_sha256": fingerprint,
            "reservation": reservation,
            "node_id": node.node_id,
        }
        write_json(path, record)
        try:
            response = super()._call_llm(node, prompt)
            usage = response_usage(response)
            values = list(usage.values())
            if any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in values):
                raise CollectionPaused("Provider response lacks valid token usage")
            output = response.choices[0].message.content or ""
            record.update(
                status="completed",
                output=output,
                usage=usage,
                finish_reason=getattr(response.choices[0], "finish_reason", None),
                served_model=getattr(response, "model", None),
            )
            write_json(path, record)
            if not output.strip():
                raise CollectionPaused("Provider returned empty agent content")
            return response
        except Exception as exc:
            self.blocked = True
            # Preserve successful-but-empty responses and every uncertain reservation.
            if record["status"] != "completed":
                record.update(status="uncertain", error_type=type(exc).__name__)
                write_json(path, record)
            raise CollectionPaused(f"Agent call stopped: {type(exc).__name__}") from None


def records_for_phase(directory, plan, phase):
    result = []
    for row in plan["schedule"]:
        if row["partition"] != phase:
            continue
        path = directory / "attempts" / f"{identity(row)}.json"
        if not path.exists():
            raise CollectionPaused(f"Complete the {phase} phase before proceeding")
        record = json.loads(path.read_text())
        if record["status"] != "ok":
            raise CollectionPaused(f"Resolve unsuccessful {phase} measurements first")
        result.append((path, record))
    return result


def authorize_phase(directory, plan, phase, freeze=None):
    if phase not in {"train", "validation", "test"}:
        raise ValueError("Unknown collection phase")
    if phase == "train":
        return None
    training = records_for_phase(directory, plan, "train")
    if phase == "validation":
        return None
    validation = records_for_phase(directory, plan, "validation")
    if freeze is None:
        raise CollectionPaused(
            "Test collection requires frozen checkpoints and complete test rankings"
        )
    freeze = Path(freeze)
    frozen = json.loads(freeze.read_text())
    plan_sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if frozen.get("plan_sha256") != plan_sha:
        raise ValueError("Frozen rankings belong to a different cohort")
    required = {str(path.relative_to(directory)): digest(path) for path, _ in training + validation}
    if frozen.get("development_records_sha256") != required:
        raise ValueError("Frozen rankings do not bind the complete development measurements")
    families = {entry["family"] for entry in frozen.get("predictors", [])}
    if not {"gnn", "no_edge_gnn", "pooled", "task_only"} <= families:
        raise ValueError("Frozen rankings must include all four learned controls")
    expected = {
        str(task["task_id"]): {c["topology_id"] for c in task["candidates"]}
        for task in plan["partitions"]["test"]
    }
    for entry in frozen["predictors"]:
        checkpoint = directory / entry["checkpoint"]
        if not checkpoint.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Checkpoint must be inside the campaign directory")
        if digest(checkpoint) != entry["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint changed")
        predictions = entry["predictions"]
        if set(predictions) != set(expected):
            raise ValueError("Need predictions for every reserved task")
        for task, candidates in expected.items():
            if set(predictions[task]) != candidates or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in predictions[task].values()
            ):
                raise ValueError("Need one finite prediction for every reserved candidate")
    bound = directory / "frozen_test_rankings.json"
    if bound.exists() and json.loads(bound.read_text()) != frozen:
        raise ValueError("Test rankings already frozen with different content")
    write_json(bound, frozen)
    return digest(bound)


def collect_phase(
    *,
    directory,
    plan,
    phase,
    config,
    fixtures,
    evaluator,
    image,
    token_limit,
    max_workflows=None,
    freeze=None,
    runner_class=DurableRunner,
    runner_options=None,
):
    """Run one gated phase; persist generation before quality evaluation."""
    directory = Path(directory)
    frozen_sha = authorize_phase(directory, plan, phase, freeze)
    by_id = {task["task_id"]: task for task in plan["partitions"][phase]}
    done, processed, pause = 0, 0, None
    for row in plan["schedule"]:
        if row["partition"] != phase:
            continue
        run_id = identity(row)
        path = directory / "attempts" / f"{run_id}.json"
        old = json.loads(path.read_text()) if path.exists() else None
        if old and old["status"] == "ok":
            done += 1
            continue
        if max_workflows is not None and processed >= max_workflows:
            pause = "batch_limit"
            break
        task = by_id[row["task_id"]]
        candidate = next(c for c in task["candidates"] if c["topology_id"] == row["topology_id"])
        graph = load_graph(candidate)
        record = dict(
            row,
            status="generated",
            score=None,
            graph=candidate["graph"],
            frozen_rankings_sha256=frozen_sha,
        )
        if old and old.get("execution") and not old["execution"].get("error"):
            record["execution"] = old["execution"]
        else:
            print(f"{phase}/{row['task_id']} {row['topology']} repeat={row['repeat']}", flush=True)
            runner = runner_class(
                config,
                directory=directory,
                run_id=run_id,
                token_limit=token_limit,
                **(runner_options or {}),
            )
            execution = runner.run_full(graph)
            execution.score = None
            record["execution"] = asdict(execution)
            if execution.error:
                record.update(status="generation_error", error=execution.error)
                write_json(path, record)
                pause = "generation_error"
                break
        write_json(path, record)
        output = next(
            a["output"]
            for a in record["execution"]["agent_results"]
            if a["node_id"] == task["output_node_id"]
        )
        fixture = fixtures[row["task_id"]]
        try:
            evaluation, artifact = evaluator(output, fixture, image, plan["test_timeout_seconds"])
            score = evaluation["score"]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("Evaluator returned an invalid quality score")
            record.update(status="ok", score=score, evaluation=evaluation, artifact=artifact)
            done += 1
        except Exception as exc:
            record.update(status="evaluation_error", error_type=type(exc).__name__)
            pause = "evaluation_error"
        history = directory / "evaluations" / run_id
        index = len(list(history.glob("*.json")))
        write_json(
            history / f"{index:04d}.json", {k: v for k, v in record.items() if k != "execution"}
        )
        write_json(path, record)
        processed += 1
        if pause:
            break
    tokens, uncertain = accounted_tokens(directory)
    progress = {
        "phase": phase,
        "completed": done,
        "processed_this_batch": processed,
        "planned": sum(r["partition"] == phase for r in plan["schedule"]),
        "accounted_tokens": tokens,
        "uncertain_calls": uncertain,
        "token_limit": token_limit,
        "pause_reason": pause,
    }
    write_json(directory / f"progress_{phase}.json", progress)
    return progress
