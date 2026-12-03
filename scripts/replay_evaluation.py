"""Replay saved artifacts under a public evaluator image, without LLM calls."""

import json
import sys
from pathlib import Path

from isolated_eval import evaluate_code, image_identity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.pilot import write_json

    fixtures = {
        int(t["task_id"]): t
        for t in json.loads((ROOT / "data/raw/sanitized-mbpp.json").read_text())
    }
    image = image_identity("topoflow-evaluator:py311")
    results = []
    for name in ["published_search_20261203", "published_search_adapted_20261203"]:
        directory = ROOT / "results" / name
        plan = json.loads((directory / "predictions_before_validation.json").read_text())
        records = [
            json.loads(p.read_text()) for p in sorted((directory / "attempts").glob("*.json"))
        ]
        if len(records) != len(plan["schedule"]):
            raise ValueError("Complete experiment collection before reporting evaluator replay")
        for tid in {r["task_id"] for r in records}:
            fixture = fixtures[tid]
            result = evaluate_code(
                fixture["code"], fixture["test_list"], fixture.get("test_imports", []), image=image
            )
            if result["score"] != 1:
                raise ValueError(f"Reference failed in public image: {tid}")
        for record in records:
            fixture = fixtures[record["task_id"]]
            result = evaluate_code(
                record["artifact"],
                fixture["test_list"],
                fixture.get("test_imports", []),
                image=image,
                test_timeout=10,
            )
            results.append(
                {
                    "experiment": name,
                    "task_id": record["task_id"],
                    "candidate": record["candidate"],
                    "repeat": record["repeat"],
                    "original_score": record["score"],
                    "public_image_score": result["score"],
                    "matches": result["score"] == record["score"],
                }
            )
    write_json(
        ROOT / "artifacts/evaluator_replay.json",
        {
            "image": image,
            "test_timeout_seconds": 10,
            "original_test_timeout_seconds": 2,
            "scope": (
                "Portability sensitivity check with larger reference-calibrated runtime allowance."
            ),
            "recipe": "Dockerfile.evaluator",
            "records": results,
            "all_scores_match": all(r["matches"] for r in results),
            "llm_calls": 0,
        },
    )
    print(
        "Replayed",
        len(results),
        "artifacts; matching:",
        sum(r["matches"] for r in results),
        flush=True,
    )


if __name__ == "__main__":
    main()
