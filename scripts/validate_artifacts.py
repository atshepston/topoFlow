"""Read-only verification of frozen experiment evidence; report checks are opt-in."""

import argparse
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def verify_legacy(root, archives):
    from topoflow.experiments.provenance import require
    from topoflow.predictor.train import _compute_metrics

    predictions, objective = 0, 0
    for name in [
        "predictor_hash.json",
        "predictor_semantic.json",
        "predictor_seed7.json",
        "predictor_seed21.json",
    ]:
        path = root / "artifacts" / name
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        split = [set(data["split"][part]["tasks"]) for part in ["train", "validation", "test"]]
        require(
            not any(split[i] & split[j] for i in range(3) for j in range(i)),
            "Prediction task overlap",
        )
        for model, values in data["predictions"].items():
            calculated = _compute_metrics(data["test_targets"], values)
            require(
                all(
                    math.isclose(value, data["metrics"][model][key], abs_tol=1e-12)
                    for key, value in calculated.items()
                ),
                f"Predictor arithmetic differs: {name}/{model}",
            )
        predictions += 1
    for name in ["published_search_20261203", "published_search_adapted_20261203"]:
        directory = root / "results" / name
        path = directory / "predictions_before_validation.json"
        if not path.exists():
            continue
        plan = json.loads(path.read_text())
        archives.verify(plan["source_sha256"])
        train = set(plan["training_tasks"]) | set(plan.get("adaptation_tasks", []))
        held = {
            f"{c['graph']['metadata']['source']}:{c['graph']['metadata']['task_id']}"
            for task in plan["tasks"]
            for c in task["candidates"]
        }
        require(not train & held, "Historical training/evaluation overlap")
        rows = [json.loads(p.read_text()) for p in (directory / "attempts").glob("*.json")]
        require(len(rows) == len(plan["schedule"]), "Historical collection incomplete")
        for row in rows:
            require(
                row["status"] == "ok"
                and row["score"] == row["evaluation"]["passed"] / row["evaluation"]["total"],
                "Historical score differs",
            )
            require(
                row["score"] == row["execution"]["score"] and row["execution"]["total_tokens"] > 0,
                "Historical execution differs",
            )
        for key, filename in [
            ("script_sha256", "published_search.py"),
            ("evaluator_sha256", "isolated_eval.py"),
        ]:
            require(
                hashlib.sha256((directory / "source" / filename).read_bytes()).hexdigest()
                == plan[key],
                "Historical collector snapshot changed",
            )
        objective += len(rows)
    # Validate the original release archive, not today's editable source or report.
    manifest_path = root / "artifacts/reproduction_manifest.json"
    if manifest_path.exists():
        files = json.loads(manifest_path.read_text())["files"]
        found = set()
        for filename in ["source_snapshot.zip", "experiment_traces.zip"]:
            with zipfile.ZipFile(root / "artifacts" / filename) as archive:
                for entry in archive.infolist():
                    if entry.filename in files:
                        require(
                            hashlib.sha256(archive.read(entry)).hexdigest()
                            == files[entry.filename],
                            "Original release archive changed",
                        )
                        found.add(entry.filename)
        require(found == set(files), "Original release archive missing evidence")
    return {"prediction_studies": predictions, "objective_workflows": objective}


def main():
    from topoflow.experiments.contract_verification import verify_development
    from topoflow.experiments.provenance import SourceArchives, require, verify_controlled

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--require-artifacts", action="store_true")
    parser.add_argument(
        "--check-report",
        action="store_true",
        help="Additionally inspect the user's local PDF; never build or edit it",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    paths = list((root / "artifacts").rglob("*.zip")) + list((root / "results").rglob("*.zip"))
    archives = SourceArchives(paths)
    result = {
        "legacy": verify_legacy(root, archives),
        "controlled": None,
        "report_checked": False,
        "provider_calls_made": 0,
        "files_written": 0,
    }
    campaign = root / "results/controlled_cohort"
    if (campaign / "manifest.json").exists():
        result["controlled"] = verify_controlled(campaign, archives)
    result["development"] = {
        path.name: verify_development(path)
        for path in sorted((root / "results").glob("contract_development_v*"))
        if (path / "manifest.json").exists()
    }
    probability_study = root / "artifacts/probability_development_v1"
    result["probability_development"] = None
    if (probability_study / "summary.json").exists():
        from scripts.verify_probabilities import verify as verify_probabilities

        result["probability_development"] = verify_probabilities(probability_study, root=root)
    transfer_study = root / "results/qwen_probability_transfer_v1"
    result["qwen_transfer"] = None
    if (transfer_study / "predictions_before_validation.json").exists():
        from scripts.verify_qwen_transfer import verify as verify_transfer

        complete = (transfer_study / "evaluation.json").exists()
        result["qwen_transfer"] = verify_transfer(
            transfer_study, frozen_only=not complete, root=root
        )
        result["qwen_transfer"]["measurement_matrix_complete"] = complete
    result["qwen_development"] = {}
    budget_study = root / "results/qwen_final_budget_development_v1"
    if (budget_study / "evaluation.json").exists():
        from scripts.verify_qwen_development import verify_pairs

        result["qwen_development"]["paired_budget"] = verify_pairs(root)
    for name in ["qwen_calibration_development_v1", "qwen_budget_calibration_development_v2"]:
        study = root / "artifacts" / name
        if (study / "summary.json").exists():
            from scripts.verify_qwen_development import verify_calibration

            result["qwen_development"][name] = verify_calibration(study, root)
    from scripts.verify_delivery_training import verify_delivery, verify_training_plan

    for version in [1, 2]:
        study = root / f"results/qwen_code_delivery_development_v{version}"
        if (study / "evaluation.json").exists():
            result["qwen_development"][f"delivery_v{version}"] = verify_delivery(study, root)
    broader = root / "results/broader_qwen_training_v1"
    if (broader / "collection_summary.json").exists():
        from scripts.verify_broader_training import verify_collection

        result["qwen_development"]["broader_training"] = verify_collection(broader, root)
    elif (broader / "audit_manifest.json").exists():
        result["qwen_development"]["broader_training"] = verify_training_plan(broader, root)
    adapters = root / "artifacts/broader_target_adapters_v1"
    if (adapters / "summary.json").exists():
        from scripts.verify_broader_training import verify_adapters

        result["qwen_development"]["broader_adapters"] = verify_adapters(adapters, root)
    for pilot in sorted((root / "results").glob("fixed_cap_*_pilot_v*")):
        if (pilot / "evaluation.json").exists():
            from scripts.run_fixed_cap_pilot import verify as verify_fixed_cap

            result["qwen_development"][pilot.name] = verify_fixed_cap(pilot, root)
    comparison = root / "artifacts/fixed_cap_model_comparison_v1"
    if (comparison / "comparison.json").exists():
        from scripts.compare_fixed_cap_models import verify_comparison

        result["qwen_development"]["fixed_cap_model_comparison"] = verify_comparison(
            comparison, root
        )
    final_assets = root / "artifacts/final_assets_v2"
    replication = root / "results/fixed_cap_qwen4b_replication_v1"
    if (replication / "replication_evaluation.json").exists():
        from scripts.replicate_fixed_cap import verify as verify_replication

        result["qwen_development"]["4b_replication"] = verify_replication(replication, root)
    replication_analysis = root / "artifacts/4b_replication_analysis_v1"
    if (replication_analysis / "summary.json").exists():
        from scripts.analyze_4b_replication import verify as verify_replication_analysis

        result["qwen_development"]["4b_replication_analysis"] = verify_replication_analysis(
            replication_analysis, root
        )
    expanded = root / "results/expanded_fixed_cap_4b_v1"
    if (expanded / "evaluation.json").exists():
        from scripts.collect_expanded_pilot import verify as verify_expanded

        result["qwen_development"]["expanded_4b_development"] = verify_expanded(expanded, root)
    diverse = root / "results/diverse_fixed_cap_4b_v1"
    if (diverse / "evaluation.json").exists():
        from scripts.collect_diverse_4b import verify as verify_diverse

        result["qwen_development"]["diverse_4b_development"] = verify_diverse(diverse, root)
    confirmation = root / "results/confirmation_4b_v1"
    if (confirmation / "evaluation.json").exists():
        from scripts.confirmation_4b import verify as verify_confirmation

        result["qwen_development"]["independent_confirmation"] = verify_confirmation(
            confirmation, root
        )
    from importlib import import_module

    for name, module in [
        ("followup_calibration_v1", "assess_followup_calibration"),
        ("followup_input_diagnostics_v1", "diagnose_followup_inputs"),
        ("followup_kernel_heads_v1", "assess_followup_kernels"),
        ("followup_search_v1", "benchmark_followup_search"),
        ("target_trained_gnn_v1", "train_target_gnn"),
        ("target_regularized_gnn_v1", "regularize_target_gnn"),
        ("diverse_4b_analysis_v1", "diverse_4b_analysis"),
        ("expanded_target_gnn_v1", "expanded_target_gnn"),
        ("confirmation_4b_analysis_v1", "confirmation_analysis"),
    ]:
        directory = root / "artifacts" / name
        if (directory / "manifest.json").exists():
            checker = import_module(f"scripts.{module}")
            result["qwen_development"][name] = checker.verify(directory, root)
    if (final_assets / "manifest.json").exists():
        from scripts.build_final_assets import verify as verify_final_assets

        result["final_assets"] = verify_final_assets(final_assets)
    followup_assets = root / "artifacts/followup_assets_v1"
    if (followup_assets / "manifest.json").exists():
        from scripts.build_followup_assets import verify as verify_followup_assets

        result["followup_assets"] = verify_followup_assets(followup_assets)
    target_assets = root / "artifacts/target_training_assets_v1"
    if (target_assets / "manifest.json").exists():
        from scripts.build_target_training_assets import verify as verify_target_assets

        result["target_training_assets"] = verify_target_assets(target_assets)
    fifteen_assets = root / "artifacts/fifteen_family_assets_v1"
    if (fifteen_assets / "manifest.json").exists():
        from scripts.build_fifteen_family_assets import verify as verify_fifteen_assets

        result["fifteen_family_assets"] = verify_fifteen_assets(fifteen_assets)
    confirmation_assets = root / "artifacts/confirmation_assets_v1"
    if (confirmation_assets / "manifest.json").exists():
        from scripts.build_confirmation_assets import verify as verify_confirmation_assets

        result["confirmation_assets"] = verify_confirmation_assets(confirmation_assets)
    readable_confirmation = root / "artifacts/confirmation_assets_v2"
    if (readable_confirmation / "manifest.json").exists():
        from scripts.build_confirmation_readable_figure import verify as verify_readable_figure

        result["readable_confirmation_figure"] = verify_readable_figure(readable_confirmation)
    workflow_examples = root / "artifacts/workflow_examples_v2"
    if (workflow_examples / "manifest.json").exists():
        from scripts.build_workflow_examples import verify as verify_workflow_examples

        result["workflow_examples"] = verify_workflow_examples(workflow_examples, root)
    layout_overview = root / "artifacts/layout_overview_v1"
    if (layout_overview / "manifest.json").exists():
        from scripts.build_layout_overview import verify as verify_layout_overview

        result["layout_overview"] = verify_layout_overview(layout_overview, root)
    proposal_assets = root / "artifacts/proposal_analysis_v1"
    if (proposal_assets / "manifest.json").exists():
        from scripts.build_proposal_assets import verify as verify_proposal_assets

        result["proposal_analysis"] = verify_proposal_assets(proposal_assets)
    available = (
        result["legacy"]["prediction_studies"]
        + result["legacy"]["objective_workflows"]
        + int(result["controlled"] is not None)
        + len(result["development"])
        + int(result["probability_development"] is not None)
        + int(result["qwen_transfer"] is not None)
        + len(result["qwen_development"])
    )
    if args.require_artifacts:
        require(
            available > 0,
            "No cached experiment evidence. Restore the controlled bundle or local artifacts.",
        )
    if args.check_report:
        import pymupdf

        with pymupdf.open(root / "report/build/main.pdf") as pdf:
            require(7 <= len(pdf) <= 8, "Report length is outside the proposal's 7--8 pages")
            result["report_checked"] = True
            result["report_pages"] = len(pdf)
    result["cached_evidence_available"] = bool(available)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
