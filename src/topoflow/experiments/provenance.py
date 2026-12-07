"""Read-only checks of frozen experiment evidence and archived source versions."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import zipfile
from copy import deepcopy
from pathlib import Path

from topoflow.experiments.budget import aggregate_repeats, budget_comparison
from topoflow.experiments.collector import accounted_tokens, digest, identity, load_graph
from topoflow.graph.topology import topology_key
from topoflow.predictor.controlled import tie_seed


class SourceArchives:
    """Content-addressed source lookup; historical checks never require today's tree."""

    def __init__(self, archives):
        self.locations = {}
        for path in sorted(archives):
            with zipfile.ZipFile(path) as archive:
                for entry in archive.infolist():
                    if not entry.filename.endswith(".py"):
                        continue
                    checksum = hashlib.sha256(archive.read(entry)).hexdigest()
                    self.locations.setdefault(checksum, f"{path}:{entry.filename}")

    def verify(self, source_hashes):
        missing = [
            path for path, checksum in source_hashes.items() if checksum not in self.locations
        ]
        if missing:
            raise ValueError(f"Missing archived source versions: {', '.join(missing)}")
        return len(source_hashes)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def verify_controlled(directory: Path, archives: SourceArchives):
    """Validate arithmetic, boundaries, costs and frozen bindings without writes/API calls."""
    plan = json.loads((directory / "cohort_plan.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    frozen_path = directory / "frozen_test_rankings.json"
    frozen = json.loads(frozen_path.read_text())
    evaluation = json.loads((directory / "evaluation.json").read_text())
    require(
        frozen["plan_sha256"]
        == hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "Frozen plan hash mismatch",
    )
    groups = [
        {task["task_id"] for task in plan["partitions"][phase]}
        for phase in ["train", "validation", "test"]
    ]
    require(
        not any(groups[i] & groups[j] for i in range(3) for j in range(i)),
        "Task partitions overlap",
    )
    require(
        not set.union(*groups) & set(plan["excluded_task_ids"]), "Cohort includes excluded tasks"
    )
    rows = {}
    counts = {}
    candidates = {
        (part, task["task_id"], c["topology_id"]): c
        for part, tasks in plan["partitions"].items()
        for task in tasks
        for c in task["candidates"]
    }
    scheduled = {identity(row): row for row in plan["schedule"]}
    require(len(scheduled) == len(plan["schedule"]), "Duplicate scheduled measurement")
    for path in sorted((directory / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        key = identity(row)
        require(
            key in scheduled and key == path.stem and key not in rows,
            "Unexpected or duplicate measurement",
        )
        require(
            all(row[field] == value for field, value in scheduled[key].items()),
            "Measurement identity changed",
        )
        require(row["status"] == "ok", f"Unfinished measurement: {path.name}")
        score = row["score"]
        require(
            not isinstance(score, bool)
            and isinstance(score, (int, float))
            and math.isfinite(score)
            and 0 <= score <= 1,
            "Invalid measured score",
        )
        require(
            row["graph"]
            == candidates[row["partition"], row["task_id"], row["topology_id"]]["graph"],
            "Measured candidate changed",
        )
        require(
            close(score, row["evaluation"]["passed"] / row["evaluation"]["total"]),
            "Score disagrees with evaluator",
        )
        require(row["execution"]["total_tokens"] >= 0, "Missing actual usage")
        if row["partition"] == "test":
            require(row["frozen_rankings_sha256"] == digest(frozen_path), "Test rankings changed")
        if "reconciliation" in row:
            original = directory / "generation_failures" / path.name
            require(
                digest(original) == row["reconciliation"]["original_record_sha256"],
                "Original failure changed",
            )
            require(
                row["quality_failure_reason"] == "completion_limit_without_content" and score == 0,
                "Unexpected failure reconciliation",
            )
        rows[key] = row
        counts[row["partition"]] = counts.get(row["partition"], 0) + 1
    require(set(rows) == set(scheduled), "Collection is incomplete")
    bindings = {
        str((directory / "attempts" / f"{key}.json").relative_to(directory)): digest(
            directory / "attempts" / f"{key}.json"
        )
        for key, row in rows.items()
        if row["partition"] != "test"
    }
    require(
        bindings == frozen["development_records_sha256"],
        "Development measurements changed after selection",
    )
    for entry in frozen["predictors"]:
        checkpoint = (directory / entry["checkpoint"]).resolve()
        require(checkpoint.is_relative_to(directory.resolve()), "Checkpoint outside campaign")
        require(digest(checkpoint) == entry["checkpoint_sha256"], "Frozen checkpoint changed")
        require(
            set(entry["predictions"]) == {str(t) for t in groups[2]},
            "Incomplete reserved-task predictions",
        )
    tokens, uncertain = accounted_tokens(directory)
    require(uncertain == 0, "Provider calls remain uncertain")
    require(
        tokens == sum(row["execution"]["total_tokens"] for row in rows.values()),
        "Usage ledger disagrees with measurements",
    )
    require(
        tokens == evaluation["actual_campaign_tokens"] <= manifest["campaign_token_limit"],
        "Campaign usage/cap mismatch",
    )
    for path in (directory / "budget_history").glob("*_change.json"):
        change = json.loads(path.read_text())
        old_path = path.with_name(path.name.replace("_change.json", "_manifest.json"))
        old = json.loads(old_path.read_text())
        require(digest(old_path) == change["previous_manifest_sha256"], "Budget history changed")
        updated = dict(old, campaign_token_limit=change["new_token_limit"])
        serialized = (json.dumps(updated, indent=2, allow_nan=False) + "\n").encode()
        require(
            hashlib.sha256(serialized).hexdigest() == change["updated_manifest_sha256"],
            "Budget extension changed other settings",
        )
    graphs = []
    for row in rows.values():
        if row["partition"] != "test":
            continue
        graph = load_graph(deepcopy(candidates["test", row["task_id"], row["topology_id"]]))
        graph.performance, graph.label = row["score"], int(row["score"] > 0.5)
        graph.metadata["measured_tokens"] = row["execution"]["total_tokens"]
        graphs.append(graph)
    measured = aggregate_repeats(graphs)
    require(
        {t["task_id"] for t in evaluation["tasks"]} == groups[2]
        and len(evaluation["tasks"]) == len(groups[2]),
        "Evaluation task coverage differs",
    )
    require(
        evaluation["frozen_rankings_sha256"] == digest(frozen_path),
        "Evaluation uses different rankings",
    )
    for task in evaluation["tasks"]:
        pool = sorted(
            [g for g in measured if g.metadata["task_id"] == task["task_id"]],
            key=lambda g: g.metadata["topology_name"],
        )
        require([g.performance for g in pool] == task["targets"], "Stored task targets differ")
        predictions = {
            e["name"]: e["predictions"][str(task["task_id"])] for e in frozen["predictors"]
        }
        predictions.update(
            {
                name: estimates[str(task["task_id"])]
                for name, estimates in frozen["static_policies"].items()
            }
        )
        identities = task["topology_ids"]
        require(identities == [topology_key(g) for g in pool], "Stored candidate order differs")
        require(
            set(predictions) == set(task["policies"]) == set(evaluation["policies"]),
            "Policy coverage differs",
        )
        for name, values in predictions.items():
            recalculated = budget_comparison(
                pool, [values[key] for key in identities], [1, 2, 3], tie_seed(task["task_id"])
            )
            require(recalculated == task["policies"][name], f"Policy arithmetic differs: {name}")
    for name, budgets in evaluation["policies"].items():
        for k, result in budgets.items():
            entries = [t["policies"][name]["curves"][k]["gnn"] for t in evaluation["tasks"]]
            require(
                close(
                    result["mean_best_quality"], statistics.mean(e["best_score"] for e in entries)
                ),
                "Mean policy score differs",
            )
            require(
                close(result["mean_regret"], statistics.mean(e["regret"] for e in entries)),
                "Mean policy regret differs",
            )
            require(
                result["selected_measured_tokens"] == sum(e["measured_tokens"] for e in entries),
                "Selected token cost differs",
            )
    example = next(iter(evaluation["policies"]))
    for k, value in evaluation["random_expected_quality"].items():
        expected = statistics.mean(
            t["policies"][example]["curves"][k]["random"]["expected_best_score"]
            for t in evaluation["tasks"]
        )
        require(close(value, expected), "Random reference arithmetic differs")
    for path, checksum in evaluation["test_record_sha256"].items():
        require(digest(directory / path) == checksum, "Test evidence changed after evaluation")
    audit_path = directory / "oracle_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        source = directory / "audit_source/audit_controlled_oracles.py"
        if source.exists():
            require(
                digest(source) == audit["script_sha256"], "Original oracle-audit source changed"
            )
        require(
            audit["all_replay_scores_match"] and len(audit["artifact_replay"]) == counts["test"],
            "Artifact replay incomplete or mismatched",
        )
        for path, checksum in audit["original_evidence_sha256"].items():
            require(digest(directory / path) == checksum, "Oracle audit evidence changed")
    archived = archives.verify(manifest["source_sha256"])
    protocol = json.loads((directory / "models/controlled_v1/protocol.json").read_text())
    archived += archives.verify(protocol["source_sha256"])
    return {
        "workflow_counts": counts,
        "actual_tokens": tokens,
        "archived_source_versions": archived,
        "report_checked": False,
        "provider_calls_made": 0,
    }
