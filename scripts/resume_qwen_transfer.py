#!/usr/bin/env python3
"""Resume unchanged frozen transfer inputs with an explicitly authorized token allowance."""

import argparse
import fcntl
import hashlib
import json
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def effective_budget(directory, plan, manifest):
    from topoflow.experiments.collector import digest
    from topoflow.experiments.transfer import checksum

    path = directory / "campaign_allowance.json"
    if not path.exists():
        return plan["campaign_token_limit"]
    value = json.loads(path.read_text())
    if (
        value["original_manifest_sha256"] != digest(directory / "manifest.json")
        or value["plan_sha256"] != checksum(plan)
        or value["frozen_rankings_sha256"] != manifest["frozen_rankings_sha256"]
        or value["initial_token_limit"] != plan["campaign_token_limit"]
        or value["token_limit"] < value["initial_token_limit"]
        or not value["reason"].strip()
    ):
        raise ValueError("Token allowance evidence does not match frozen experiment")
    for name, sha in value["resume_source_sha256"].items():
        with zipfile.ZipFile(directory / value["resume_source_archive"]) as archive:
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError("Archived resume source changed")
    return value["token_limit"]


def record_allowance(directory, plan, manifest, token_limit, reason):
    from topoflow.experiments.collector import digest
    from topoflow.experiments.pilot import write_json
    from topoflow.experiments.transfer import checksum

    current = effective_budget(directory, plan, manifest)
    if token_limit < current:
        raise ValueError("Cannot lower an already authorized allowance through resume")
    if token_limit == current:
        return current
    if not reason or not reason.strip():
        raise ValueError("An increased allowance requires an explicit authorization reason")
    history = directory / "budget_history"
    history.mkdir(exist_ok=True)
    index = len(list(history.glob("*_change.json")))
    allowance_path = directory / "campaign_allowance.json"
    previous = allowance_path.read_bytes() if allowance_path.exists() else None
    if previous is not None:
        (history / f"{index:04d}_previous_allowance.json").write_bytes(previous)
    source_path = Path(__file__)
    source_name = "scripts/resume_qwen_transfer.py"
    archive_path = history / f"{index:04d}_resume_source.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(source_path, source_name)
    value = {
        "initial_token_limit": plan["campaign_token_limit"],
        "token_limit": token_limit,
        "reason": reason,
        "timestamp": datetime.now(UTC).isoformat(),
        "original_manifest_sha256": digest(directory / "manifest.json"),
        "plan_sha256": checksum(plan),
        "frozen_rankings_sha256": manifest["frozen_rankings_sha256"],
        "resume_source_sha256": {source_name: digest(source_path)},
        "resume_source_archive": str(archive_path.relative_to(directory)),
    }
    write_json(allowance_path, value)
    write_json(
        history / f"{index:04d}_change.json",
        {
            "old_token_limit": current,
            "new_token_limit": token_limit,
            "reason": reason,
            "previous_allowance_sha256": hashlib.sha256(previous).hexdigest() if previous else None,
            "updated_allowance_sha256": digest(allowance_path),
            "original_plan_models_rankings_settings_unchanged": True,
        },
    )
    return token_limit


def main():
    from scripts.isolated_eval import evaluate_code, extract_python
    from scripts.qwen_transfer import write_once
    from scripts.verify_qwen_transfer import verify
    from topoflow.experiments.collector import collect_phase, digest
    from topoflow.experiments.recovery import reconcile_empty_completions
    from topoflow.experiments.transfer import summarize
    from topoflow.search.validate import LLMConfig
    from topoflow.utils.config import load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=ROOT / "results/qwen_probability_transfer_v1"
    )
    parser.add_argument("--token-limit", type=int, required=True)
    parser.add_argument("--reason")
    args = parser.parse_args()
    directory = args.directory
    with (directory / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(directory, frozen_only=True)
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, sha in manifest["source_sha256"].items():
            if digest(ROOT / name) != sha:
                raise ValueError("Original runtime source differs; cannot resume")
        plan = json.loads((directory / "cohort_plan.json").read_text())
        frozen = json.loads((directory / "predictions_before_validation.json").read_text())
        data = {int(k): v for k, v in json.loads((directory / "fixtures.json").read_text()).items()}
        config = load_config(str(ROOT / "config/default.yaml"))
        llm = LLMConfig(
            **{
                k: v
                for k, v in config.llm.model_dump().items()
                if k in LLMConfig.__dataclass_fields__
            }
        )
        original = dict(manifest["llm"])
        endpoint_sha = original.pop("endpoint_sha256")
        if hashlib.sha256(llm.api_base.encode()).hexdigest() != endpoint_sha:
            raise ValueError("Generation endpoint differs")
        for name, value in original.items():
            setattr(llm, name, value)
        limit = record_allowance(directory, plan, manifest, args.token_limit, args.reason)
        for path in (directory / "attempts").glob("*.json"):
            if json.loads(path.read_text())["status"] != "ok":
                preserved = directory / "budget_history" / "paused_attempts" / path.name
                preserved.parent.mkdir(parents=True, exist_ok=True)
                if not preserved.exists():
                    preserved.write_bytes(path.read_bytes())

        def evaluator(output, fixture, image, timeout):
            artifact = extract_python(output)
            return evaluate_code(
                artifact, fixture["test_list"], image=image, test_timeout=timeout
            ), artifact

        reconcile_empty_completions(directory, data)
        while True:
            progress = collect_phase(
                directory=directory,
                plan=plan,
                phase="test",
                config=llm,
                fixtures=data,
                evaluator=evaluator,
                image=manifest["evaluator_image"],
                token_limit=limit,
                freeze=directory / "predictions_before_validation.json",
            )
            if progress["pause_reason"] is None:
                value = summarize(directory, plan, frozen)
                write_once(directory / "evaluation.json", value)
                print(
                    json.dumps(
                        {
                            k: v
                            for k, v in value.items()
                            if k not in {"policies", "per_task", "evidence_sha256"}
                        },
                        indent=2,
                    )
                )
                return
            if not reconcile_empty_completions(directory, data):
                print(json.dumps(progress, indent=2))
                raise SystemExit(2)


if __name__ == "__main__":
    main()
