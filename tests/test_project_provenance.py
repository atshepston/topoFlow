"""Frozen-source validation, bundle privacy, and report-independent reproduction."""

import hashlib
import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from scripts.validate_artifacts import main
from topoflow.experiments.export import check_private, verify_bundle
from topoflow.experiments.provenance import SourceArchives, verify_controlled

ROOT = Path(__file__).resolve().parents[1]


def test_historical_source_checks_use_archived_versions(tmp_path):
    original = b"version = 'frozen'\n"
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("src/example.py", original)
    (tmp_path / "example.py").write_text("version = 'current'\n")
    sources = SourceArchives([path])
    assert sources.verify({"src/example.py": hashlib.sha256(original).hexdigest()}) == 1
    with pytest.raises(ValueError, match="Missing archived"):
        sources.verify({"src/example.py": "wrong checksum"})


def test_private_values_are_detected_inside_compressed_nested_archives():
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("config.json", '{"key": "PRIVATE_CREDENTIAL_VALUE"}')
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("snapshot.zip", inner.getvalue())
    with pytest.raises(ValueError, match="Private connection"):
        check_private(outer.getvalue(), {b"PRIVATE_CREDENTIAL_VALUE"}, "bundle")
    check_private(outer.getvalue(), {b"different secret"}, "bundle")


def test_bundle_manifest_detects_corruption_and_unsafe_paths(tmp_path):
    path = tmp_path / "bundle.zip"
    good = b"original evidence"
    manifest = {"files": {"evidence.json": hashlib.sha256(good).hexdigest()}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("bundle_manifest.json", json.dumps(manifest))
        archive.writestr("evidence.json", b"changed evidence")
    with pytest.raises(ValueError, match="checksum differs"):
        verify_bundle(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../outside", good)
    with pytest.raises(ValueError, match="Unsafe bundle"):
        verify_bundle(path)


def test_export_preserves_executable_file_modes(tmp_path, monkeypatch):
    from topoflow.experiments.export import export_bundle

    script = tmp_path / "reproduce.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    monkeypatch.setattr("topoflow.experiments.export.bundle_files", lambda root: [script])
    destination = tmp_path / "bundle.zip"
    export_bundle(tmp_path, destination)
    with zipfile.ZipFile(destination) as archive:
        assert archive.getinfo("reproduce.sh").external_attr >> 16 & 0o111


def test_default_verification_does_not_require_or_inspect_report(tmp_path, monkeypatch, capsys):
    report = tmp_path / "report/build/main.pdf"
    report.parent.mkdir(parents=True)
    report.write_bytes(b"Deliberately not a PDF")
    monkeypatch.setattr("sys.argv", ["validate_artifacts.py", "--root", str(tmp_path)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert not result["report_checked"] and not result["cached_evidence_available"]
    assert report.read_bytes() == b"Deliberately not a PDF"
    monkeypatch.setattr(
        "sys.argv", ["validate_artifacts.py", "--root", str(tmp_path), "--require-artifacts"]
    )
    with pytest.raises(ValueError, match="No cached experiment evidence"):
        main()


def test_reproduction_rejects_the_old_live_inference_flag():
    result = subprocess.run(
        ["bash", str(ROOT / "reproduce.sh"), "--live"], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr


def test_controlled_verification_rejects_changed_policy_arithmetic(tmp_path):
    original = ROOT / "results/controlled_cohort"
    if not (original / "evaluation.json").exists():
        pytest.skip("Local controlled experiment not available")
    copy = tmp_path / "campaign"
    shutil.copytree(original, copy)
    archives = SourceArchives(copy.rglob("*.zip"))
    assert verify_controlled(copy, archives)["workflow_counts"]["test"] == 48
    path = copy / "evaluation.json"
    value = json.loads(path.read_text())
    value["policies"]["gnn"]["1"]["mean_best_quality"] += 0.1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Mean policy score differs"):
        verify_controlled(copy, archives)
