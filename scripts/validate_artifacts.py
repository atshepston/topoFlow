"""Check persisted experiment arithmetic, held-out groups, and report length."""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import pymupdf

    from topoflow.predictor.train import _compute_metrics

    for name in [
        "predictor_hash.json",
        "predictor_semantic.json",
        "predictor_seed7.json",
        "predictor_seed21.json",
    ]:
        data = json.loads((ROOT / "artifacts" / name).read_text())
        split = data["split"]
        train, val, test = (set(split[k]["tasks"]) for k in ["train", "validation", "test"])
        assert not (train & val or train & test or val & test), name
        for model, predictions in data["predictions"].items():
            calculated = _compute_metrics(data["test_targets"], predictions)
            assert all(
                math.isclose(v, data["metrics"][model][k], abs_tol=1e-12)
                for k, v in calculated.items()
            )
    count = 0
    for name in ["published_search_20261203", "published_search_adapted_20261203"]:
        root = ROOT / "results" / name
        plan = json.loads((root / "predictions_before_validation.json").read_text())
        for filename, checksum in plan["source_sha256"].items():
            assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename
        train = set(plan["training_tasks"]) | set(plan.get("adaptation_tasks", []))
        held_out = {
            f"{c['graph']['metadata']['source']}:{c['graph']['metadata']['task_id']}"
            for t in plan["tasks"]
            for c in t["candidates"]
        }
        assert not train & held_out
        records = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
        assert len(records) == len(plan["schedule"]) == 42
        for row in records:
            assert row["status"] == "ok"
            evaluation = row["evaluation"]
            assert row["score"] == evaluation["passed"] / evaluation["total"]
            assert row["score"] == row["execution"]["score"]
            assert row["execution"]["total_tokens"] > 0
        count += len(records)
        for key, file in [
            ("script_sha256", "published_search.py"),
            ("evaluator_sha256", "isolated_eval.py"),
        ]:
            assert hashlib.sha256((root / "source" / file).read_bytes()).hexdigest() == plan[key]
    assert (
        json.loads((ROOT / "results/pilot_20261203_v2/summary.json").read_text())["completed"] == 18
    )
    assert (
        json.loads((ROOT / "artifacts/output_budget_sensitivity.json").read_text())["workflow_runs"]
        == 12
    )
    replay = json.loads((ROOT / "artifacts/evaluator_replay.json").read_text())
    assert replay["all_scores_match"] and len(replay["records"]) == count
    with pymupdf.open(ROOT / "report/build/main.pdf") as pdf:
        assert 7 <= len(pdf) <= 8, f"Report has {len(pdf)} pages"
        text = "\n".join(page.get_text() for page in pdf)
        assert "in progress" not in text.lower(), "Report still contains pending results"
        print("Report:", len(pdf), "pages")
    manifest_path = ROOT / "artifacts/reproduction_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, checksum in manifest["files"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum, name
    print(
        "Validated splits, stored predictor metrics,",
        count,
        "objective records, replay, and source snapshots.",
    )


if __name__ == "__main__":
    main()
