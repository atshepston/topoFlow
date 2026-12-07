#!/usr/bin/env python3
"""Collect or independently replay the frozen, bounded fixed-cap development pilot."""

import argparse
import fcntl
import hashlib
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


def summarize(directory):
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.collector import accounted_tokens, identity

    plan = read(directory / "cohort_plan.json")
    results, evidence = {}, {}
    valid = limited = 0
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        row = read(path)
        require(row["status"] == "ok", "Pilot incomplete")
        final = next(a for a in row["execution"]["agent_results"] if a["node_id"] == 99)
        is_valid = row["artifact"] is not None
        is_limited = final["finish_reason"] == "length"
        valid += is_valid
        limited += is_limited
        results.setdefault(str(item["task_id"]), {})[item["topology"]] = dict(
            binary_success=int(row["score"] == 1),
            score=row["score"],
            delivery_valid=is_valid,
            final_length_limited=is_limited,
            context_truncated=any(a["truncated"] for a in row["execution"]["agent_results"]),
            tokens=row["execution"]["total_tokens"],
        )
        evidence[str(path.relative_to(directory))] = digest(path)
    variation = sum(
        len({r["binary_success"] for r in rows.values()}) > 1 for rows in results.values()
    )
    fixed_variation = sum(
        len({r["binary_success"] for name, r in rows.items() if name != "direct"}) > 1
        for rows in results.values()
    )
    total = len(plan["schedule"])
    gate = plan["continuation_gate"]
    passed = (
        variation >= gate["minimum_tasks_with_binary_workflow_variation"]
        and valid / total >= gate["minimum_overall_format_valid_fraction"]
        and limited / total <= gate["maximum_final_length_limited_fraction"]
    )
    spent, unknown = accounted_tokens(directory)
    require(unknown == 0 and spent <= plan["campaign_token_limit"], "Uncertain or exceeded budget")
    return dict(
        protocol=plan["protocol"],
        scope=plan["scope"],
        tasks=results,
        workflows=total,
        tasks_with_binary_workflow_variation=variation,
        tasks_with_fixed_node_binary_variation=fixed_variation,
        format_valid=valid,
        final_length_limited=limited,
        continuation_gate_passed=passed,
        actual_tokens=spent,
        uncertain_calls=unknown,
        reserved_test_measurements=0,
        evidence_sha256=evidence,
        interpretation="Development screen only; three algorithm families, one execution per "
        "workflow, no fresh test or fitted GNN assessment. A passing screen does not establish "
        "GNN benefit; direct comparisons vary node count, fixed-node comparisons vary edges.",
    )


def verify(directory, root=ROOT, replay=False):
    from scripts.isolated_eval import evaluate_code
    from scripts.prepare_fixed_cap_pilot import make_plan
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import identity, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.search.runner import MultiAgentRunner
    from topoflow.search.validate import LLMConfig

    plan, fixtures, manifest = (
        read(directory / n) for n in ["cohort_plan.json", "fixtures.json", "manifest.json"]
    )
    require(
        checksum(plan) == manifest["plan_sha256"]
        and plan == make_plan({int(k): v for k, v in fixtures.items()})
        and checksum(fixtures) == manifest["fixtures_sha256"],
        "Frozen pilot inputs changed",
    )
    archived_sources(directory, manifest)
    for name, sha in manifest["audit_evidence_sha256"].items():
        require(digest(directory / "audit" / name) == sha, "Original pilot audit changed")
    audit = read(directory / "audit/manifest.json")
    require(
        audit["fixtures_sha256"] == manifest["fixtures_sha256"]
        and audit["plan_sha256"] == manifest["plan_sha256"]
        and audit["evaluator_image"] == manifest["evaluator_image"],
        "Audit binding differs",
    )
    archived_sources(directory / "audit", audit)
    checks = read(directory / "audit/oracle_checks.json")
    for tid, f in fixtures.items():
        c = checks[tid]
        require(
            c["reference"]["passed"] == c["reference"]["total"] == len(f["test_list"])
            and set(c["mutants"]) == set(f["mutants"])
            and all(m["score"] < 1 for m in c["mutants"].values()),
            "Oracle gate failed",
        )
    config = manifest["llm"]
    require(
        config["max_tokens"] == 2048
        and config["temperature"] == 0
        and config["reasoning_effort"] == "none",
        "Pilot generation settings changed",
    )
    runner = MultiAgentRunner(LLMConfig(), scorer=lambda _: 0)
    tasks = {t["task_id"]: t for t in plan["partitions"]["train"]}
    calls = set()
    tokens = replayed = 0
    for item in plan["schedule"]:
        key = identity(item)
        row = read(directory / "attempts" / f"{key}.json")
        candidate = next(
            c
            for c in tasks[item["task_id"]]["candidates"]
            if c["topology_id"] == item["topology_id"]
        )
        require(
            row["status"] == "ok"
            and row["graph"] == candidate["graph"]
            and all(row[k] == v for k, v in item.items()),
            "Workflow identity differs",
        )
        graph = load_graph(candidate)
        agents = row["execution"]["agent_results"]
        outputs = {a["node_id"]: a["output"] for a in agents}
        require(
            set(outputs) == {n.node_id for n in graph.nodes} and not row["execution"]["error"],
            "Workflow execution incomplete",
        )
        subtotal = 0
        for agent in agents:
            node = graph.node_by_id(agent["node_id"])
            require(
                not agent["truncated"] and not agent["error"],
                "Cannot reconstruct failed/truncated context",
            )
            prompt = runner._build_prompt(
                node,
                graph.metadata["task"],
                [outputs[e.src] for e in graph.edges if e.dst == node.node_id],
            )
            path = directory / "calls" / key / f"{node.node_id}.json"
            call = read(path)
            request = dict(
                model=config["model"],
                endpoint_sha256=manifest["endpoint_sha256"],
                system=node.content,
                prompt=prompt,
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort="none",
            )
            require(
                call["status"] == "completed"
                and call["request_sha256"] == checksum(request)
                and call["output"] == agent["output"]
                and call["usage"] == agent["usage"]
                and call["finish_reason"] == agent["finish_reason"]
                and call["served_model"] == manifest["served_model"]["id"],
                "Request, response, or model identity differs",
            )
            subtotal += call["usage"]["total_tokens"]
            calls.add(str(path.relative_to(directory)))
        require(subtotal == row["execution"]["total_tokens"], "Workflow token ledger differs")
        tokens += subtotal
        fixture = fixtures[str(item["task_id"])]
        ev = row["evaluation"]
        require(
            row["artifact"] == python_block_source(outputs[99])
            and ev["total"] == len(fixture["test_list"])
            and ev["score"] == ev["passed"] / ev["total"]
            and row["score"] == ev["score"],
            "Delivery or grade arithmetic differs",
        )
        if replay:
            checked = evaluate_code(
                row["artifact"], fixture["test_list"], image=manifest["evaluator_image"]
            )
            require(
                checked["passed"] == ev["passed"] and checked["total"] == ev["total"],
                "Program replay grade differs",
            )
            replayed += 1
    actual = {str(p.relative_to(directory)) for p in (directory / "calls").rglob("*.json")}
    expected_attempts = {f"{identity(item)}.json" for item in plan["schedule"]}
    require(
        {p.name for p in (directory / "attempts").glob("*.json")} == expected_attempts,
        "Unaccounted pilot measurements",
    )
    summary = read(directory / "evaluation.json")
    require(
        calls == actual
        and len(calls) == 39
        and summarize(directory) == summary
        and tokens == summary["actual_tokens"],
        "Pilot coverage, costs, or continuation gate differs",
    )
    return dict(
        workflows=12,
        verified_calls=39,
        artifact_replays=replayed,
        actual_tokens=tokens,
        continuation_gate_passed=summary["continuation_gate_passed"],
        provider_calls_made=0,
        files_written=0,
    )


def collect(directory, root=ROOT, model_name=None, config_path=None):
    import requests

    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.qwen_transfer import write_once
    from scripts.verify_qwen_development import read
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import collect_phase, digest
    from topoflow.experiments.transfer import checksum
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    audit = root / "results/fixed_cap_pilot_plan_v1"
    plan, fixtures, audit_manifest = (
        read(audit / n) for n in ["cohort_plan.json", "fixtures.json", "manifest.json"]
    )
    if image_identity() != audit_manifest["evaluator_image"]:
        raise ValueError("Audited evaluator changed")
    config = load_config(str(config_path or root / "config/default.yaml")).llm
    llm = LLMConfig(
        **{k: v for k, v in config.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    if model_name is not None:
        llm.model = model_name if model_name.startswith("openai/") else "openai/" + model_name
    llm.max_tokens = 2048
    llm.temperature = 0.0
    llm.reasoning_effort = "none"
    try:
        r = requests.get(
            llm.api_base.rstrip("/") + "/models",
            headers={"Authorization": "Bearer " + llm.api_key},
            timeout=20,
        )
        r.raise_for_status()
        served = [v for v in r.json()["data"] if v["id"] == llm.model.removeprefix("openai/")]
        if len(served) != 1:
            raise ValueError("Model identity ambiguous")
    except Exception:
        raise RuntimeError(
            "Authenticated model preflight failed; private details suppressed"
        ) from None
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (directory / "audit").mkdir(exist_ok=True)
        for name in [
            "cohort_plan.json",
            "fixtures.json",
            "oracle_checks.json",
            "manifest.json",
            "executed_source.zip",
        ]:
            dest = directory / "audit" / name
            if dest.exists() and dest.read_bytes() != (audit / name).read_bytes():
                raise ValueError("Original audit snapshot changed")
            if not dest.exists():
                dest.write_bytes((audit / name).read_bytes())
        source = sorted((root / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            root / "scripts/isolated_eval.py",
            root / "scripts/prepare_fixed_cap_pilot.py",
            root / "scripts/qwen_transfer.py",
        ]
        manifest = dict(
            plan_sha256=checksum(plan),
            fixtures_sha256=checksum(fixtures),
            evaluator_image=audit_manifest["evaluator_image"],
            llm={k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}},
            endpoint_sha256=hashlib.sha256(llm.api_base.encode()).hexdigest(),
            served_model=served[0],
            audit_evidence_sha256={
                p.name: digest(p) for p in sorted(audit.iterdir()) if p.is_file()
            },
            source_sha256={str(p.relative_to(root)): digest(p) for p in source},
        )
        write_once(directory / "manifest.json", manifest)
        write_once(directory / "cohort_plan.json", plan)
        write_once(directory / "fixtures.json", fixtures)
        archive_path = directory / "executed_source.zip"
        if not archive_path.exists():
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
                for p in source:
                    archive.write(p, str(p.relative_to(root)))

        def evaluator(output, fixture, image, timeout):
            artifact = python_block_source(output)
            return evaluate_code(
                artifact, fixture["test_list"], image=image, test_timeout=timeout
            ), artifact

        progress = collect_phase(
            directory=directory,
            plan=plan,
            phase="train",
            config=llm,
            fixtures={int(k): v for k, v in fixtures.items()},
            evaluator=evaluator,
            image=manifest["evaluator_image"],
            token_limit=plan["campaign_token_limit"],
        )
        if progress["pause_reason"] is not None:
            print(json.dumps(progress, indent=2))
            raise SystemExit(2)
        result = summarize(directory)
        write_once(directory / "evaluation.json", result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/fixed_cap_qwen_pilot_v1")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--model", help="Served model ID; requires a separate --directory")
    parser.add_argument("--config", type=Path, help="Private local configuration path")
    args = parser.parse_args()
    if args.model and args.directory.resolve() == (ROOT / "results/fixed_cap_qwen_pilot_v1"):
        parser.error("A model comparison requires a separate --directory")
    if args.run:
        collect(args.directory, model_name=args.model, config_path=args.config)
    else:
        print(json.dumps(verify(args.directory, replay=args.replay), indent=2))


if __name__ == "__main__":
    main()
