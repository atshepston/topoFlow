#!/usr/bin/env python3
"""Capture installed dependency/license metadata for the report appendix."""

import argparse
import csv
import importlib.metadata as md
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/dependency_inventory_v1")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Preserve existing inventory; choose a new output")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    specs = project["dependencies"] + sum(project["optional-dependencies"].values(), [])
    names = sorted({re.split(r"[<>=~!\[]", spec, maxsplit=1)[0].strip() for spec in specs})
    details = []
    for name in names:
        try:
            data = md.metadata(name)
            details.append(
                dict(
                    package=name,
                    installed_version=md.version(name),
                    license_expression=data.get("License-Expression", ""),
                    license_text=data.get("License", ""),
                    license_classifiers=[
                        v for v in data.get_all("Classifier", []) if v.startswith("License ::")
                    ],
                    project_urls=data.get_all("Project-URL", []),
                    source="Installed distribution metadata; "
                    "upstream/copying review still required",
                )
            )
        except md.PackageNotFoundError:
            details.append(
                dict(
                    package=name,
                    installed_version="not installed",
                    license_expression="",
                    license_text="",
                    license_classifiers=[],
                    project_urls=[],
                    source="Not installed",
                )
            )
    args.output.mkdir(parents=True)
    with (args.output / "packages.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["package", "installed_version", "license_metadata", "status"]
        )
        writer.writeheader()
        for row in details:
            license_value = row["license_expression"] or (
                "Full license text in metadata.json"
                if row["license_text"]
                else "; ".join(row["license_classifiers"]) or "Not declared"
            )
            writer.writerow(
                dict(
                    package=row["package"],
                    installed_version=row["installed_version"],
                    license_metadata=license_value,
                    status="Metadata inventory; verify applicable upstream notices",
                )
            )
    (args.output / "metadata.json").write_text(json.dumps(details, indent=2) + "\n")
    (args.output / "README.txt").write_text(
        "Installed package metadata inventory, not a completed third-party-code audit.\n"
        "Expressions may describe bundled components as well as a project main license.\n"
        "Before submission, identify any copied/adapted code and required notices.\n"
        "Dataset/model/operator-prompt provenance needs separate upstream license review:\n"
        "Coding-AF / FLORA-Bench; MBPP; HumanEval; AFlow operator prompts; "
        "Qwen models; GGUF conversions.\n"
        "Pinned data revisions and URLs are in scripts/download_benchmarks.py.\n"
        "Keep author contribution percentages and course AI-use disclosure separate.\n"
    )
    print(
        json.dumps(
            dict(
                installed_packages=sum(r["installed_version"] != "not installed" for r in details),
                total_packages=len(details),
            )
        )
    )


if __name__ == "__main__":
    main()
