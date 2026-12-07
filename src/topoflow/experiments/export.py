"""Portable local experiment bundles with recursive credential/endpoint checks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.parse import urlsplit


def private_values(root):
    """Read only local service configuration, never include it in a bundle."""
    import yaml

    values = []
    config = root / "config/default.yaml"
    if config.exists():
        data = yaml.safe_load(config.read_text()) or {}
        for section in ["llm", "embeddings"]:
            values.extend(data.get(section, {}).get(key, "") for key in ["api_base", "api_key"])
    values.extend(
        os.environ.get(key, "")
        for key in [
            "TOPOFLOW_LLM_API_BASE",
            "TOPOFLOW_LLM_API_KEY",
            "TOPOFLOW_EMBEDDING_API_BASE",
        ]
    )
    values += [urlsplit(value).hostname or "" for value in values if "://" in value]
    return {value.encode() for value in values if value and len(value) >= 5}


def check_private(data, secrets, label, depth=0):
    if any(secret in data for secret in secrets):
        raise ValueError(f"Private connection value found in bundle candidate: {label}")
    if zipfile.is_zipfile(io.BytesIO(data)):
        if depth >= 5:
            raise ValueError("Nested archive depth exceeds export limit")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                if entry.file_size > 100_000_000:
                    raise ValueError("Archive entry exceeds export inspection limit")
                check_private(archive.read(entry), secrets, f"{label}:{entry.filename}", depth + 1)


def bundle_files(root):
    campaign = root / "results/controlled_cohort"
    selected = set()
    for directory in ["src/topoflow", "scripts", "tests"]:
        selected.update((root / directory).rglob("*.py"))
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
        "config/example.yaml",
        "data/raw/sanitized-mbpp.json",
    ]:
        selected.add(root / name)
    for name in [
        "manifest.json",
        "cohort_plan.json",
        "frozen_test_rankings.json",
        "evaluation.json",
        "oracle_audit.json",
        "reconciliation_policy.json",
        "executed_source.zip",
        "training_supervision_audit.json",
        "ranking_replay_verification.json",
    ]:
        selected.add(campaign / name)
    for directory in [
        "attempts",
        "calls",
        "references",
        "generation_failures",
        "budget_history",
        "evaluations",
        "models/controlled_v1",
        "audit_source",
    ]:
        selected.update(
            p for p in (campaign / directory).rglob("*") if p.is_file() and p.suffix != ".lock"
        )
    for path in selected:
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError(f"Missing or unexpected bundle candidate: {path.name}")
    return sorted(selected)


def export_bundle(root: Path, destination: Path):
    return export_selected_bundle(
        root,
        destination,
        bundle_files(root),
        protocol="controlled-project-bundle-v1",
        scope="Controlled cohort and current source/tests only. Historical transfer "
        "experiments and private local configuration are excluded. No report files.",
    )


def export_selected_bundle(root: Path, destination: Path, paths, *, protocol, scope):
    """Archive explicitly selected in-workspace files after recursive privacy checks."""
    if destination.exists():
        raise ValueError("Bundle already exists; choose a new output path to preserve it")
    secrets = private_values(root)
    paths = sorted(set(paths))
    for path in paths:
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(root.resolve())
            or path.resolve() == destination.resolve()
        ):
            raise ValueError("Unexpected selected bundle path")
    manifest = {"protocol": protocol, "scope": scope, "files": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                data = path.read_bytes()
                name = str(path.relative_to(root))
                check_private(data, secrets, name)
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = (path.stat().st_mode & 0xFFFF) << 16
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, data)
                manifest["files"][name] = hashlib.sha256(data).hexdigest()
            archive.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
        verify_bundle(temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "bundle": str(destination),
        "files": len(paths),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
    }


def verify_bundle(path):
    """Inspect archive integrity without extracting or invoking bundled code."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate bundle entries")
        for name in names:
            candidate = Path(name)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError("Unsafe bundle entry path")
        manifest = json.loads(archive.read("bundle_manifest.json"))
        if set(names) != set(manifest["files"]) | {"bundle_manifest.json"}:
            raise ValueError("Bundle manifest coverage differs")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Bundle entry checksum differs: {name}")
    return len(manifest["files"])
