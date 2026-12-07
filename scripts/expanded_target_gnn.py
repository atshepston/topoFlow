#!/usr/bin/env python3
"""Frozen fifteen-family extension of nested target training; no outcome filtering."""

import argparse
import copy
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
OUTPUT = "artifacts/expanded_target_gnn_v1"


def freeze(directory, root=ROOT):
    from scripts.collect_diverse_4b import AUDIT, COLLECTION
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import digest, read

    if directory.exists():
        raise ValueError("Preserve existing protocols")
    rules = copy.deepcopy(read(root / "artifacts/target_regularized_gnn_v1/protocol.json"))
    rules.update(
        protocol="fifteen-family-nested-target-development-v1",
        scope="Fifteen-family authored DEVELOPMENT extension, including all older nine and "
        "all six new families irrespective of outcomes. Fixed architecture/losses/seeds and "
        "same training-family nested selection. Shorten the bounded epoch grid to 1/5/20 "
        "following the earlier overfitting result. All hyperparameter choices precede "
        "inspection of new outcomes; preparation may occur while generation is underway. "
        "No independent-public-test claim and no repeated tuning of this assessment.",
        epoch_candidates=[1, 5, 20],
        maximum_inner_fits=2520,
        maximum_outer_fits=180,
    )
    paths = [
        Path(__file__),
        root / "scripts/regularize_target_gnn.py",
        root / "scripts/diverse_4b_analysis.py",
        root / "src/topoflow/predictor/task_conditioned.py",
    ]
    existing = list((root / COLLECTION / "attempts").glob("*.json"))
    directory.mkdir(parents=True)
    write(directory / "protocol.json", rules)
    with zipfile.ZipFile(directory / "executed_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path, str(path.relative_to(root)))
    write(
        directory / "frozen.json",
        dict(
            files={n: digest(directory / n) for n in ["protocol.json", "executed_source.zip"]},
            source_sha256={str(p.relative_to(root)): digest(p) for p in paths},
            new_plan_sha256=digest(root / AUDIT / "cohort_plan.json"),
            completed_attempt_files_at_freeze={
                str(p.relative_to(root)): digest(p) for p in existing
            },
            prior_calibration_manifest_sha256=digest(
                root / "artifacts/followup_calibration_v1/manifest.json"
            ),
        ),
    )
    return dict(
        protocol_frozen=True,
        new_attempt_files_at_freeze=len(existing),
        target_families=15,
        maximum_inner_fits=2520,
    )


def combined_data(root=ROOT):
    from collections import Counter, defaultdict

    from scripts.assess_followup_calibration import prepare
    from scripts.collect_diverse_4b import COLLECTION
    from scripts.diverse_4b_analysis import measurements
    from scripts.verify_qwen_development import digest, read, require

    old = prepare(root)
    by_sha = defaultdict(list)
    for path, sha in old["evidence_sha256"].items():
        by_sha[sha].append(path)
    rows = copy.deepcopy(old["records"])
    for row in rows:
        path = by_sha[row["measurement_sha256"]].pop(0)
        raw = read(root / path)
        row["trial"] = str(Path(path).parent.parent) + f":r{raw['repeat']}"
        row["measurement_path"] = path
    extra = measurements(root)
    for row in extra["records"]:
        repeat = row["trial"].rsplit(":r", 1)[1]
        path = f"{COLLECTION}/attempts/train_{row['task_id']}_{row['design']}_r{repeat}.json"
        row["measurement_path"] = path
        row["measurement_sha256"] = digest(root / path)
    rows.extend(extra["records"])
    counts = Counter(r["input_sha256"] for r in rows)
    for row in rows:
        row["weight"] = 1 / counts[row["input_sha256"]]
    groups = sorted({r["group"] for r in rows})
    require(
        len(groups) == 15 and len(rows) == 96 and len(counts) == 60, "Unexpected expanded coverage"
    )
    return dict(
        records=rows,
        groups=groups,
        evidence_sha256={r["measurement_path"]: r["measurement_sha256"] for r in rows},
    )


def load(directory, root=ROOT, current=False):
    import numpy as np

    from scripts.collect_diverse_4b import AUDIT, COLLECTION
    from scripts.verify_qwen_development import archived_sources, close, digest, read, require
    from topoflow.graph.combined_dataset import _dict_to_graph
    from topoflow.predictor.task_conditioned import target_data

    frozen = read(directory / "frozen.json")
    archived_sources(directory, frozen)
    for name, sha in frozen["files"].items():
        require(digest(directory / name) == sha, "Expanded training protocol changed")
    require(
        digest(root / AUDIT / "cohort_plan.json") == frozen["new_plan_sha256"]
        and digest(root / "artifacts/followup_calibration_v1/manifest.json")
        == frozen["prior_calibration_manifest_sha256"],
        "Expanded parents changed",
    )
    if current:
        for name, sha in frozen["source_sha256"].items():
            require(digest(root / name) == sha, "Do not resume after source mutation")
    data = combined_data(root)
    require(close(read(directory / "data.json"), data), "Expanded data snapshot changed")
    vectors = read(directory / "embeddings.json")
    old = read(root / "artifacts/followup_calibration_v1/embeddings.json")
    new = read(root / COLLECTION / "audit/embeddings.json")
    for text, value in vectors.items():
        require(text in old or text in new, "Unexpected expanded semantic feature")
        require(
            np.allclose(value, new.get(text, old.get(text)), atol=1e-8), "Semantic feature changed"
        )
    features = [target_data(_dict_to_graph(r["graph"]), vectors) for r in data["records"]]
    return data, read(directory / "protocol.json"), features


def prepare_data(directory, root=ROOT):
    from scripts.collect_diverse_4b import COLLECTION
    from scripts.train_target_gnn import write
    from scripts.verify_qwen_development import read

    data = combined_data(root)
    old = read(root / "artifacts/followup_calibration_v1/embeddings.json")
    new = read(root / COLLECTION / "audit/embeddings.json")
    texts = {r["graph"]["metadata"]["task"] for r in data["records"]}
    texts |= {n["content"] for r in data["records"] for n in r["graph"]["nodes"]}
    vectors = {text: new.get(text, old.get(text)) for text in sorted(texts)}
    for name, value in [("data.json", data), ("embeddings.json", vectors)]:
        path = directory / name
        if path.exists():
            if read(path) != value:
                raise ValueError("Expanded training inputs changed")
        else:
            write(path, value)


def search_benchmark(root=ROOT, *, extra_predictions):
    from scripts.diverse_4b_analysis import benchmark_pool
    from scripts.verify_qwen_development import read

    data = read(root / OUTPUT / "data.json")
    return benchmark_pool(data, extra_predictions), data["evidence_sha256"]


def run(directory, root=ROOT):
    from scripts.regularize_target_gnn import run as train

    prepare_data(directory, root)
    train(
        directory,
        root,
        input_loader=load,
        previous_comparison=False,
        search_benchmark=search_benchmark,
    )


def verify(directory, root=ROOT):
    from scripts.regularize_target_gnn import verify as verify_model

    return verify_model(
        directory,
        root,
        input_loader=load,
        previous_comparison=False,
        search_benchmark=search_benchmark,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    directory = ROOT / OUTPUT
    if args.freeze:
        print(json.dumps(freeze(directory), indent=2))
    elif args.run:
        run(directory)
    else:
        print(json.dumps(verify(directory), indent=2))


if __name__ == "__main__":
    main()
