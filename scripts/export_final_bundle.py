#!/usr/bin/env python3
"""Export a privacy-checked handoff with replayable source/pilots and final assets."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def files(root, assets):
    selected = set()
    for folder in ["src", "scripts", "tests"]:
        selected.update((root / folder).rglob("*.py"))
    for name in [
        "README.md",
        "ROADMAP.md",
        "EXPERIMENTS.md",
        "REPORT_WRITING_GUIDE.md",
        "DESIGN.md",
        "pyproject.toml",
        "requirements-lock.txt",
        "reproduce.sh",
        "Dockerfile.evaluator",
        ".gitignore",
        "config/example.yaml",
        "data/raw/Coding-AF-train.jsonl",
        "data/raw/sanitized-mbpp.json",
    ]:
        selected.add(root / name)
    for folder in [
        root / "artifacts/probability_development_v1",
        root / "artifacts/fixed_cap_model_comparison_v1",
        root / "artifacts/dependency_inventory_v1",
        root / "artifacts/proposal_analysis_v1",
        assets,
        root / "results/fixed_cap_pilot_plan_v1",
        root / "results/fixed_cap_qwen_pilot_v1",
        root / "results/fixed_cap_qwen4b_pilot_v1",
    ]:
        selected.update(
            p
            for p in folder.rglob("*")
            if p.is_file() and p.suffix not in {".log", ".lock", ".pyc"}
        )
    for phase in ["published_search_20261203", "published_search_adapted_20261203"]:
        selected.update((root / "results" / phase / "attempts").glob("*.json"))
        selected.add(root / "results" / phase / "budget_comparison.json")
    if any(
        "report" in p.relative_to(root).parts or p.name.endswith(".local.yaml") for p in selected
    ):
        raise ValueError("Report/private configuration selected unexpectedly")
    return selected


def main():
    from scripts.build_final_assets import verify
    from scripts.compare_fixed_cap_models import verify_comparison
    from scripts.verify_probabilities import verify as verify_source
    from topoflow.experiments.export import export_selected_bundle, verify_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "artifacts/final_assets_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/final_handoff_v3.zip")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(dict(verified_files=verify_bundle(args.output)), indent=2))
        return
    verify(args.assets)
    verify_source(ROOT / "artifacts/probability_development_v1")
    verify_comparison(ROOT / "artifacts/fixed_cap_model_comparison_v1")
    from scripts.build_proposal_assets import verify as verify_proposal

    verify_proposal(ROOT / "artifacts/proposal_analysis_v1")
    result = export_selected_bundle(
        ROOT,
        args.output,
        files(ROOT, args.assets),
        protocol="final-core-evidence-bundle-v1",
        scope="Current source/tests, pinned source data, full probability study and matched "
        "27B/4B fixed-cap pilots can be verified offline. "
        "Original search/edge public projections and 84 raw attempts support independent "
        "budget reconstruction and public-runtime program replay; private parent plans "
        "and original private source versions are excluded. Final assets include frozen "
        "supplementary summaries and derived tables/plots, not full supplementary raw studies. "
        "Historical private exposure files, service config, manuscript, earlier large exports, "
        "and all logs are excluded. No live inference is needed. Run reproduce.sh --verify, "
        "build_final_assets.py --verify, verify_probabilities.py --replay, and both pilot "
        "artifact replays after installing locked dependencies and the pinned Docker evaluator. "
        "No new model training or publication is performed.",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
