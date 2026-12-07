#!/usr/bin/env python3
"""Conditional, bounded follow-up collection after the complete 4B stability screen."""

import argparse
import fcntl
import hashlib
import json
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def summarize(directory):
    from scripts.verify_qwen_development import digest, read, require
    from topoflow.experiments.collector import accounted_tokens, identity

    plan = read(directory / "cohort_plan.json")
    tasks = {}
    hashes = {}
    valid = limited = context = intermediate = 0
    for item in plan["schedule"]:
        path = directory / "attempts" / f"{identity(item)}.json"
        row = read(path)
        require(row["status"] == "ok", "Follow-up collection incomplete")
        agents = row["execution"]["agent_results"]
        final = next(a for a in agents if a["node_id"] == 99)
        valid += row["artifact"] is not None
        limited += final["finish_reason"] == "length"
        context += sum(a["truncated"] for a in agents)
        intermediate += sum(a["finish_reason"] == "length" for a in agents if a["node_id"] != 99)
        tasks.setdefault(str(item["task_id"]), {})[item["topology"]] = dict(
            binary_success=int(row["score"] == 1),
            score=row["score"],
            delivery_valid=row["artifact"] is not None,
            final_length_limited=final["finish_reason"] == "length",
            tokens=row["execution"]["total_tokens"],
        )
        hashes[str(path.relative_to(directory))] = digest(path)
    variable = sum(len({r["binary_success"] for r in rows.values()}) > 1 for rows in tasks.values())
    fixed = sum(
        len({r["binary_success"] for name, r in rows.items() if name != "direct"}) > 1
        for rows in tasks.values()
    )
    rescues = sum(
        rows["direct"]["binary_success"] == 0
        and any(r["binary_success"] for name, r in rows.items() if name != "direct")
        for rows in tasks.values()
    )
    g = plan["continuation_gate"]
    passed = (
        variable >= g["minimum_variable_families"]
        and fixed >= g["minimum_fixed_node_variable_families"]
        and rescues >= g["minimum_direct_rescued_families"]
        and valid >= g["minimum_format_valid"]
        and limited <= g["maximum_final_length_limits"]
    )
    spent, unknown = accounted_tokens(directory)
    require(unknown == 0 and spent <= plan["campaign_token_limit"], "Budget uncertain or exceeded")
    return dict(
        protocol=plan["protocol"],
        scope=plan["scope"],
        tasks=tasks,
        workflow_runs=len(hashes),
        variable_task_families=variable,
        fixed_node_variable_families=fixed,
        direct_rescued_families=rescues,
        valid_finals=valid,
        final_length_limits=limited,
        intermediate_length_limits=intermediate,
        context_truncations=context,
        continuation_gate_passed=passed,
        actual_tokens=spent,
        uncertain_calls=unknown,
        reserved_test_measurements=0,
        gnn_evaluated=False,
        evidence_sha256=hashes,
    )


def verify(directory, root=ROOT, replay=False, *, plan_builder=None, summary_builder=None):
    from scripts.isolated_eval import evaluate_code
    from scripts.prepare_expanded_pilot import make_plan
    from scripts.replicate_fixed_cap import verify as verify_replication
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import identity, load_graph
    from topoflow.experiments.transfer import checksum
    from topoflow.search.runner import MultiAgentRunner, estimate_prompt_tokens
    from topoflow.search.validate import LLMConfig

    if plan_builder is not None:
        make_plan = plan_builder
    summarize_result = summary_builder or summarize

    plan, fixtures, manifest = (
        read(directory / n) for n in ["cohort_plan.json", "fixtures.json", "manifest.json"]
    )
    require(
        plan == make_plan({int(k): v for k, v in fixtures.items()})
        and checksum(plan) == manifest["plan_sha256"]
        and checksum(fixtures) == manifest["fixtures_sha256"],
        "Follow-up plan or fixtures changed",
    )
    archived_sources(directory, manifest)
    audit = read(directory / "audit/manifest.json")
    archived_sources(directory / "audit", audit)
    require(
        audit["plan_sha256"] == manifest["plan_sha256"]
        and audit["fixtures_sha256"] == manifest["fixtures_sha256"]
        and audit["evaluator_image"] == manifest["evaluator_image"],
        "Audited contracts differ",
    )
    for name, sha in manifest["audit_sha256"].items():
        require(digest(directory / "audit" / name) == sha, "Audit snapshot changed")
    checks = read(directory / "audit/oracle_checks.json")
    for tid, f in fixtures.items():
        c = checks[tid]
        require(
            c["reference"]["passed"] == c["reference"]["total"] == len(f["test_list"])
            and set(c["mutants"]) == set(f["mutants"])
            and all(m["score"] < 1 for m in c["mutants"].values()),
            "Follow-up oracle gate failed",
        )
    rep = root / manifest["replication_directory"]
    rep_result = verify_replication(rep, root)
    require(
        rep_result["stability_gate_passed"]
        and digest(rep / "replication_evaluation.json")
        == manifest["replication_evaluation_sha256"],
        "Required replication screen changed or failed",
    )
    original = read(root / "results/fixed_cap_qwen4b_pilot_v1/manifest.json")
    require(
        manifest["llm"] == original["llm"]
        and manifest["endpoint_sha256"] == original["endpoint_sha256"]
        and manifest["served_model"]["id"] == original["served_model"]["id"],
        "Follow-up model settings changed",
    )
    runner = MultiAgentRunner(LLMConfig(), scorer=lambda _: 0)
    tasks = {t["task_id"]: t for t in plan["partitions"]["train"]}
    calls = set()
    paths = set()
    tokens = replayed = 0
    for item in plan["schedule"]:
        key = identity(item)
        path = directory / "attempts" / f"{key}.json"
        paths.add(path.name)
        row = read(path)
        candidate = next(
            c
            for c in tasks[item["task_id"]]["candidates"]
            if c["topology_id"] == item["topology_id"]
        )
        require(
            row["status"] == "ok"
            and row["graph"] == candidate["graph"]
            and all(row[k] == v for k, v in item.items()),
            "Follow-up workflow identity differs",
        )
        graph = load_graph(candidate)
        agents = row["execution"]["agent_results"]
        outputs = {a["node_id"]: a["output"] for a in agents}
        require(
            set(outputs) == {n.node_id for n in graph.nodes} and not row["execution"]["error"],
            "Follow-up workflow incomplete",
        )
        subtotal = 0
        for agent in agents:
            node = graph.node_by_id(agent["node_id"])
            task = graph.metadata["task"]
            upstream = [outputs[e.src] for e in graph.edges if e.dst == node.node_id]
            truncated = estimate_prompt_tokens(node.content, task, upstream, 2048) > 10000
            if truncated:
                overhead = estimate_prompt_tokens(node.content, task, [], 2048)
                upstream = runner._truncate_upstream(upstream, max(0, 10000 - overhead))
            prompt = runner._build_prompt(node, task, upstream)
            call_path = directory / "calls" / key / f"{node.node_id}.json"
            call = read(call_path)
            request = dict(
                model=manifest["llm"]["model"],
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
                and not agent["error"]
                and agent["truncated"] == truncated
                and call["served_model"] == manifest["served_model"]["id"],
                "Follow-up request/response differs",
            )
            subtotal += call["usage"]["total_tokens"]
            calls.add(str(call_path.relative_to(directory)))
        require(subtotal == row["execution"]["total_tokens"], "Follow-up token accounting differs")
        tokens += subtotal
        ev = row["evaluation"]
        f = fixtures[str(item["task_id"])]
        require(
            row["artifact"] == python_block_source(outputs[99])
            and ev["total"] == len(f["test_list"])
            and row["score"] == ev["score"] == ev["passed"] / ev["total"],
            "Follow-up artifact grade differs",
        )
        if replay:
            checked = evaluate_code(
                row["artifact"], f["test_list"], image=manifest["evaluator_image"], test_timeout=10
            )
            require(
                checked["passed"] == ev["passed"] and checked["total"] == ev["total"],
                "Follow-up program replay differs",
            )
            replayed += 1
    require(
        calls == {str(p.relative_to(directory)) for p in (directory / "calls").rglob("*.json")}
        and len(calls) == plan["agent_calls_upper_bound"]
        and paths == {p.name for p in (directory / "attempts").glob("*.json")},
        "Unexpected follow-up calls/measurements",
    )
    summary = read(directory / "evaluation.json")
    require(
        summary == summarize_result(directory) and tokens == summary["actual_tokens"],
        "Follow-up summary arithmetic differs",
    )
    return dict(
        workflows=len(plan["schedule"]),
        task_families=len(tasks),
        verified_calls=len(calls),
        artifact_replays=replayed,
        continuation_gate_passed=summary["continuation_gate_passed"],
        actual_tokens=tokens,
        provider_calls_made=0,
        files_written=0,
        reserved_test_measurements=0,
    )


def collect(
    directory,
    root=ROOT,
    *,
    audit_directory=None,
    plan_builder=None,
    summary_builder=None,
    extra_source=(),
):
    import requests

    from scripts.isolated_eval import evaluate_code, image_identity
    from scripts.qwen_transfer import write_once
    from scripts.replicate_fixed_cap import verify as verify_replication
    from scripts.verify_qwen_development import archived_sources, digest, read, require
    from topoflow.experiments.code_delivery import python_block_source
    from topoflow.experiments.collector import collect_phase
    from topoflow.experiments.transfer import checksum
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    rep = root / "results/fixed_cap_qwen4b_replication_v1"
    if not verify_replication(rep, root)["stability_gate_passed"]:
        raise ValueError("Frozen replication screen did not pass; do not expand collection")
    audit = audit_directory or root / "results/expanded_fixed_cap_audit_v1"
    plan, fixtures, am = (
        read(audit / n) for n in ["cohort_plan.json", "fixtures.json", "manifest.json"]
    )
    from scripts.prepare_expanded_pilot import make_plan

    if plan_builder is not None:
        make_plan = plan_builder
    summarize_result = summary_builder or summarize

    require(
        checksum(plan) == am["plan_sha256"]
        and checksum(fixtures) == am["fixtures_sha256"]
        and plan == make_plan({int(k): v for k, v in fixtures.items()}),
        "Follow-up audit inputs changed before collection",
    )
    archived_sources(audit, am)
    for tid, fixture in fixtures.items():
        checked = read(audit / "oracle_checks.json")[tid]
        require(
            checked["reference"]["passed"]
            == checked["reference"]["total"]
            == len(fixture["test_list"])
            and set(checked["mutants"]) == set(fixture["mutants"])
            and all(row["score"] < 1 for row in checked["mutants"].values()),
            "Follow-up oracle screen failed before collection",
        )
    image = image_identity()
    if image != am["evaluator_image"]:
        raise ValueError("Audited runtime changed")
    config = load_config(str(root / "config/qwen4b.local.yaml")).llm
    llm = LLMConfig(
        **{k: v for k, v in config.model_dump().items() if k in LLMConfig.__dataclass_fields__}
    )
    llm.max_tokens = 2048
    llm.temperature = 0.0
    llm.reasoning_effort = "none"
    try:
        r = requests.get(
            llm.api_base.rstrip("/") + "/models",
            headers={"Authorization": "Bearer " + llm.api_key},
            timeout=15,
        )
        r.raise_for_status()
        served = [v for v in r.json()["data"] if v["id"] == llm.model.removeprefix("openai/")]
        if len(served) != 1:
            raise ValueError("Ambiguous model identity")
    except Exception:
        raise RuntimeError("Local model preflight failed; private details suppressed") from None
    original = read(root / "results/fixed_cap_qwen4b_pilot_v1/manifest.json")
    public = {k: v for k, v in asdict(llm).items() if k not in {"api_base", "api_key"}}
    endpoint = hashlib.sha256(llm.api_base.encode()).hexdigest()
    if (
        public != original["llm"]
        or endpoint != original["endpoint_sha256"]
        or served[0]["id"] != original["served_model"]["id"]
    ):
        raise ValueError("Keep the original 4B generation settings for the follow-up")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (directory / "audit").mkdir(exist_ok=True)
        for p in audit.iterdir():
            if not p.is_file():
                continue
            dest = directory / "audit" / p.name
            if dest.exists() and dest.read_bytes() != p.read_bytes():
                raise ValueError("Audit snapshot changed")
            if not dest.exists():
                dest.write_bytes(p.read_bytes())
        source = sorted((root / "src/topoflow").rglob("*.py")) + [
            Path(__file__),
            root / "scripts/prepare_expanded_pilot.py",
            root / "scripts/prepare_fixed_cap_pilot.py",
            root / "scripts/replicate_fixed_cap.py",
            root / "scripts/run_fixed_cap_pilot.py",
            root / "scripts/isolated_eval.py",
            root / "scripts/qwen_transfer.py",
        ]
        source += list(extra_source)
        manifest = dict(
            plan_sha256=checksum(plan),
            fixtures_sha256=checksum(fixtures),
            evaluator_image=image,
            llm=public,
            endpoint_sha256=endpoint,
            served_model=served[0],
            replication_directory=str(rep.relative_to(root)),
            replication_evaluation_sha256=digest(rep / "replication_evaluation.json"),
            audit_sha256={p.name: digest(p) for p in audit.iterdir() if p.is_file()},
            source_sha256={str(p.relative_to(root)): digest(p) for p in source},
        )
        write_once(directory / "manifest.json", manifest)
        write_once(directory / "cohort_plan.json", plan)
        write_once(directory / "fixtures.json", fixtures)
        archive = directory / "executed_source.zip"
        if not archive.exists():
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for p in source:
                    z.write(p, str(p.relative_to(root)))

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
            image=image,
            token_limit=plan["campaign_token_limit"],
        )
        if progress["pause_reason"] is not None:
            print(json.dumps(progress, indent=2))
            raise SystemExit(2)
        result = summarize_result(directory)
        write_once(directory / "evaluation.json", result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/expanded_fixed_cap_4b_v1")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.run:
        collect(args.directory)
    else:
        print(json.dumps(verify(args.directory, replay=args.replay), indent=2))


if __name__ == "__main__":
    main()
