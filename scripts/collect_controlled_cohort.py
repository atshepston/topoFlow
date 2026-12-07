#!/usr/bin/env python3
"""Collect a frozen controlled cohort in resumable, gated phases."""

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


def main():
    import requests
    from isolated_eval import evaluate_code, extract_python, image_identity

    from topoflow.experiments.collector import authorize_phase, collect_phase, digest
    from topoflow.experiments.pilot import write_json
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "artifacts/controlled_cohort_plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled_cohort")
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--phase", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--token-limit", type=int)
    parser.add_argument("--max-workflows", type=int)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--image", default="topoflow-evaluator:py311")
    args = parser.parse_args()
    if args.max_workflows is not None and args.max_workflows < 1:
        parser.error("max-workflows must be positive")
    config = load_config(str(args.config))
    token_limit = args.token_limit if args.token_limit is not None else config.llm.total_budget
    if token_limit < 1:
        parser.error("token-limit must be positive")
    plan = json.loads(args.plan.read_text())
    if plan["protocol"] != "fresh-fixed-node-topology-cohort-v1":
        parser.error("Unsupported cohort protocol")
    if (
        config.llm.max_tokens != plan["completion_cap_per_agent"]
        or config.llm.temperature != plan["temperature"]
    ):
        parser.error("Local generation settings differ from the frozen cohort plan")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "collector.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another collector holds this campaign lock")
        freeze = args.freeze
        if freeze is None and (args.output / "frozen_test_rankings.json").exists():
            freeze = args.output / "frozen_test_rankings.json"
        authorize_phase(args.output, plan, args.phase, freeze)
        fixtures_path = ROOT / "data/raw/sanitized-mbpp.json"
        if digest(fixtures_path) != plan["data_sha256"]["mbpp"]:
            raise ValueError("Pinned MBPP fixtures differ from the frozen plan")
        fixtures = {int(f["task_id"]): f for f in json.loads(fixtures_path.read_text())}
        for task in plan["partitions"][args.phase]:
            fixture = fixtures[task["task_id"]]
            actual = hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest()
            if actual != task["fixture_sha256"]:
                raise ValueError("Task fixture changed")
        service = requests.get(
            config.llm.api_base.rstrip("/") + "/models",
            headers={"Authorization": "Bearer " + config.llm.api_key},
            timeout=15,
        )
        service.raise_for_status()
        model_id = config.llm.model.removeprefix("openai/")
        matching = [m for m in service.json()["data"] if m["id"] == model_id]
        if len(matching) != 1:
            raise ValueError("Configured model not uniquely advertised by the service")
        llm = LLMConfig(
            **{
                key: value
                for key, value in config.llm.model_dump().items()
                if key in LLMConfig.__dataclass_fields__
            }
        )
        public_llm = {
            key: value for key, value in asdict(llm).items() if key not in {"api_base", "api_key"}
        }
        public_llm["endpoint_sha256"] = hashlib.sha256(llm.api_base.encode()).hexdigest()
        image = image_identity(args.image)
        source_paths = [
            ROOT / "src/topoflow" / path
            for path in [
                "experiments/collector.py",
                "experiments/pilot.py",
                "graph/combined_dataset.py",
                "graph/protocol.py",
                "graph/topology.py",
                "search/runner.py",
                "search/context.py",
                "search/validate.py",
                "utils/config.py",
            ]
        ] + [Path(__file__), Path(__file__).with_name("isolated_eval.py")]
        manifest = {
            "protocol": "durable-controlled-collection-v1",
            "plan_sha256": digest(args.plan),
            "llm": public_llm,
            "served_model": matching[0],
            "evaluator_image": image,
            "workflow_context_budget": config.llm.total_budget,
            "max_context_per_agent": config.llm.max_context_per_agent,
            "campaign_token_limit": token_limit,
            "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source_paths},
        }
        path = args.output / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(
                    "Campaign configuration/source changed; preserve this run and use a new output"
                )
        else:
            write_json(path, manifest)
            write_json(args.output / "cohort_plan.json", plan)
            with zipfile.ZipFile(
                args.output / "executed_source.zip", "w", zipfile.ZIP_DEFLATED
            ) as archive:
                for source in source_paths:
                    archive.write(source, str(source.relative_to(ROOT)))
        for task in plan["partitions"][args.phase]:
            path = args.output / "references" / f"{task['task_id']}.json"
            if path.exists() and json.loads(path.read_text())["score"] == 1:
                continue
            fixture = fixtures[task["task_id"]]
            result = evaluate_code(
                fixture["code"],
                fixture["test_list"],
                fixture.get("test_imports", []),
                image=image,
                test_timeout=plan["test_timeout_seconds"],
            )
            write_json(path, result)
            if result["score"] != 1:
                raise ValueError(
                    "Published reference failed; no generation is allowed for this phase"
                )
        if args.references_only:
            print(
                json.dumps(
                    {"phase": args.phase, "references_passed": len(plan["partitions"][args.phase])}
                )
            )
            return

        def evaluator(output, fixture, image, timeout):
            artifact = extract_python(output)
            result = evaluate_code(
                artifact,
                fixture["test_list"],
                fixture.get("test_imports", []),
                image=image,
                test_timeout=timeout,
            )
            return result, artifact

        progress = collect_phase(
            directory=args.output,
            plan=plan,
            phase=args.phase,
            config=llm,
            fixtures=fixtures,
            evaluator=evaluator,
            image=image,
            token_limit=token_limit,
            max_workflows=args.max_workflows,
            freeze=freeze,
            runner_options={
                "total_budget": config.llm.total_budget,
                "max_context_per_agent": config.llm.max_context_per_agent,
            },
        )
        print(json.dumps(progress, indent=2))
        if progress["pause_reason"] not in {None, "batch_limit"}:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
