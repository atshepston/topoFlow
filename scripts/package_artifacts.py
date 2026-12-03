"""Package completed traces and redacted source for local review/reproduction."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import yaml

    from topoflow.experiments.pilot import public_config, write_json

    config = yaml.safe_load((ROOT / "config/default.yaml").read_text())
    credential = config["llm"]["api_key"]
    experiments = [
        "published_search_20261203",
        "published_search_adapted_20261203",
        "pilot_20261203_v2",
        "output_budget_2048_20261203",
    ]
    manifest = {"experiments": {}, "files": {}}
    traces = []
    for name in experiments:
        directory = ROOT / "results" / name
        plan_path = directory / (
            "predictions_before_validation.json"
            if name.startswith("published")
            else "manifest.json"
        )
        plan = json.loads(plan_path.read_text())
        records = [
            json.loads(p.read_text()) for p in sorted((directory / "attempts").glob("*.json"))
        ]
        unique = {
            (r["task_id"], r.get("candidate", r.get("topology_id")), r["repeat"]): r
            for r in records
        }
        if len(unique) != len(plan["schedule"]) or any(
            r["status"] != "ok" for r in unique.values()
        ):
            raise ValueError(f"Experiment incomplete: {name}")
        manifest["experiments"][name] = {
            "measurements": len(unique),
            "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        }
        traces.extend(p for p in directory.rglob("*") if p.is_file())
    # Retain the failed judge and original manifest supporting trace recovery.
    traces.extend(p for p in (ROOT / "results/pilot_20261203").rglob("*") if p.is_file())
    traces.extend(ROOT / "results" / name for name in ["debugging_1.json", "system_design_1.json"])

    def add(archive, path):
        data = path.read_bytes()
        if len(credential) > 10 and credential.encode() in data:
            raise ValueError(f"Credential found in artifact candidate: {path.name}")
        archive.writestr(str(path.relative_to(ROOT)), data)
        manifest["files"][str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()

    with zipfile.ZipFile(
        ROOT / "artifacts/experiment_traces.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(set(traces)):
            add(archive, path)
    paths = [
        p
        for directory in ["src/topoflow", "tests", "scripts"]
        for p in (ROOT / directory).rglob("*.py")
    ]
    paths.extend(p for p in (ROOT / "report").rglob("*.tex") if "build" not in p.parts)
    paths.extend(
        ROOT / name
        for name in [
            ".gitignore",
            "README.md",
            "ROADMAP.md",
            "EXPERIMENTS.md",
            "DESIGN.md",
            "pyproject.toml",
            "requirements-lock.txt",
            "reproduce.sh",
            "Dockerfile.evaluator",
        ]
    )
    paths.extend((ROOT / "artifacts").glob("*history.txt"))
    paths.extend(
        p
        for p in (ROOT / "artifacts").rglob("*")
        if p.is_file()
        and p.name != "reproduction_manifest.json"
        and p.suffix in {".json", ".png", ".pdf", ".csv"}
    )
    with zipfile.ZipFile(
        ROOT / "artifacts/source_snapshot.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted(set(paths)):
            add(archive, path)
        archive.writestr("config/default.yaml", yaml.safe_dump(public_config(config)))
    write_json(ROOT / "artifacts/reproduction_manifest.json", manifest)
    print(
        "Packaged",
        sum(e["measurements"] for e in manifest["experiments"].values()),
        "completed measurements and redacted source.",
    )


if __name__ == "__main__":
    main()
