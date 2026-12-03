"""Restore missing trace files from the local reproduction archive."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "artifacts/experiment_traces.zip"
    if not path.exists():
        return
    count = 0
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            target = (ROOT / entry.filename).resolve()
            if not target.is_relative_to(ROOT / "results"):
                raise ValueError("Trace archive entry is outside results/")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
                count += 1
    print("Restored", count, "missing trace files")


if __name__ == "__main__":
    main()
