"""Final handoff must preserve table arithmetic and constrain archive selection."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scripts.build_final_assets import verify
from topoflow.experiments.export import export_selected_bundle

ROOT = Path(__file__).resolve().parents[1]


def test_asset_verification_recomputes_tables_even_if_a_table_checksum_is_changed(tmp_path):
    original = ROOT / "artifacts/final_assets_v2"
    if not (original / "manifest.json").exists():
        pytest.skip("Frozen final assets not installed")
    copied = tmp_path / "assets"
    shutil.copytree(original, copied)
    assert verify(copied)["tables_reconstructed"] == 7
    path = copied / "source_prediction.csv"
    path.write_bytes(path.read_bytes().replace(b"0.16588333636223854", b"0.01"))
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="table arithmetic"):
        verify(copied)


def test_selected_export_rejects_paths_outside_its_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not selected project data")
    destination = root / "handoff.zip"
    with pytest.raises(ValueError, match="Unexpected selected bundle path"):
        export_selected_bundle(root, destination, [outside], protocol="test", scope="test")
    assert not destination.exists()
