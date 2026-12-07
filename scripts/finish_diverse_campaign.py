#!/usr/bin/env python3
"""Finish one already-authorized collection's replay, analysis, and frozen training.

Waits only for the specifically named durable campaign, with an eight-hour
deadline; never retries uncertain provider calls or restarts model generation.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main(status_only=False):
    from scripts.collect_diverse_4b import COLLECTION
    from scripts.collect_diverse_4b import verify as verify_collection
    from scripts.diverse_4b_analysis import analyze
    from scripts.diverse_4b_analysis import verify as verify_analysis
    from scripts.expanded_target_gnn import OUTPUT, run
    from scripts.expanded_target_gnn import verify as verify_training
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest, read

    collection = ROOT / COLLECTION
    status = ROOT / "artifacts/diverse_campaign_completion_v1.json"
    if status_only:
        from topoflow.experiments.collector import accounted_tokens

        calls = [read(p) for p in (collection / "calls").rglob("*.json")]
        attempts = [read(p) for p in (collection / "attempts").glob("*.json")]
        spent, uncertain = accounted_tokens(collection)
        print(
            json.dumps(
                dict(
                    pipeline=read(status) if status.exists() else {"stage": "collecting"},
                    completed_workflows=sum(r["status"] == "ok" for r in attempts),
                    planned_workflows=48,
                    completed_calls=sum(r["status"] == "completed" for r in calls),
                    in_flight_calls=sum(r["status"] == "in_flight" for r in calls),
                    uncertain_or_in_flight_calls=uncertain,
                    accounted_tokens=spent,
                    new_provider_calls=0,
                ),
                indent=2,
            )
        )
        return
    started = time.monotonic()

    def update(stage, **details):
        write(
            status,
            dict(stage=stage, elapsed_seconds=round(time.monotonic() - started, 1), **details),
        )
        print(json.dumps(read(status)), flush=True)

    update("waiting_for_collection", target_workflows=48)
    while not (collection / "evaluation.json").exists():
        progress = collection / "progress_train.json"
        if progress.exists() and read(progress).get("pause_reason"):
            update("collection_paused", pause_reason=read(progress)["pause_reason"])
            return
        if time.monotonic() - started > 8 * 3600:
            update("waiting_deadline", note="Collection remains durable; no provider calls retried")
            return
        time.sleep(15)
    update("replaying_48_programs")
    replay = verify_collection(collection, replay=True)
    update("analyzing_frozen_rankings", replay=replay)
    output = ROOT / "artifacts/diverse_4b_analysis_v1"
    if not (output / "manifest.json").exists():
        if output.exists():
            raise ValueError("Partial analysis requires inspection")
        summary, tables = analyze()
        output.mkdir(parents=True)
        write(output / "summary.json", summary)
        for name, content in tables.items():
            (output / name).write_bytes(content)
        (output / "generator.py").write_bytes(
            (ROOT / "scripts/diverse_4b_analysis.py").read_bytes()
        )
        write(
            output / "manifest.json",
            dict(files={p.name: digest(p) for p in output.iterdir() if p.is_file()}),
        )
    verify_analysis(output)
    update("training_fifteen_family_assessment")
    target = ROOT / OUTPUT
    if not (target / "manifest.json").exists():
        run(target)
    verification = verify_training(target)
    update(
        "complete",
        training_verification=verification,
        note="Results remain development evidence; inspect declared screens before claims",
    )


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--status", action="store_true")
        main(status_only=parser.parse_args().status)
    except Exception as exc:
        from scripts.train_target_gnn import write

        write(
            ROOT / "artifacts/diverse_campaign_completion_v1.json",
            dict(
                stage="failed",
                error_type=type(exc).__name__,
                note="No automatic generation retry or relabeling; inspect logs",
            ),
        )
        raise
