#!/usr/bin/env python3
"""Export the original core plus explicit public development follow-ups."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def selected(root=ROOT):
    from scripts.export_final_bundle import files

    paths = files(root, root / "artifacts/final_assets_v2")
    for name in [
        "artifacts/4b_replication_analysis_v1",
        "artifacts/followup_calibration_v1",
        "artifacts/followup_input_diagnostics_v1",
        "artifacts/followup_kernel_heads_v1",
        "artifacts/followup_search_v1",
        "artifacts/followup_assets_v1",
        "artifacts/target_trained_gnn_v1",
        "artifacts/target_regularized_gnn_v1",
        "artifacts/target_training_assets_v1",
        "results/fixed_cap_qwen4b_replication_v1",
        "results/expanded_fixed_cap_4b_v1",
    ]:
        paths.update(
            p
            for p in (root / name).rglob("*")
            if p.is_file() and p.suffix not in {".log", ".lock", ".pyc", ".tmp"}
        )
    paths.add(root / "artifacts/followup_calibration_protocol_v1.json")
    return paths


def main():
    from scripts.build_target_training_assets import verify as verify_assets
    from scripts.regularize_target_gnn import verify as verify_nested
    from scripts.train_target_gnn import verify as verify_target
    from topoflow.experiments.export import export_selected_bundle, verify_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/final_handoff_v4.zip")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(dict(verified_files=verify_bundle(args.output)), indent=2))
        return
    verify_target(ROOT / "artifacts/target_trained_gnn_v1")
    verify_nested(ROOT / "artifacts/target_regularized_gnn_v1")
    verify_assets(ROOT / "artifacts/target_training_assets_v1")
    result = export_selected_bundle(
        ROOT,
        args.output,
        selected(),
        protocol="final-core-plus-development-bundle-v2",
        scope="Original v3 core evidence scope plus full public 4B replication and six-family "
        "collection, frozen calibration/kernel assessments, input diagnostics, budget simulations, "
        "target-trained checkpoints and nested regularization traces, and supplementary figures. "
        "Offline verification replays predictions, fold exclusions, nested selection and tables; "
        "it does not rerun all training trajectories by default. Only model-group-held-out "
        "post-hoc development, not a fresh test or demonstrated GNN benefit. Older supplementary "
        "studies outside this list remain summary-only. Private service configuration, private "
        "parent plans, report files, logs, caches and older ZIPs are excluded. No live provider "
        "calls are needed after locked dependencies are installed. v3 is preserved unchanged.",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
