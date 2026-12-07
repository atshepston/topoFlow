#!/usr/bin/env python3
"""Export or inspect the controlled cohort bundle; never modifies original evidence."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.export import export_bundle, verify_bundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/controlled_project_bundle.zip"
    )
    parser.add_argument(
        "--verify", type=Path, help="Inspect an existing archive without extracting it"
    )
    args = parser.parse_args()
    if args.verify:
        print(json.dumps({"verified_files": verify_bundle(args.verify)}))
    else:
        from topoflow.experiments.provenance import SourceArchives, verify_controlled

        campaign = ROOT / "results/controlled_cohort"
        verify_controlled(campaign, SourceArchives(campaign.rglob("*.zip")))
        print(json.dumps(export_bundle(ROOT, args.output), indent=2))


if __name__ == "__main__":
    main()
