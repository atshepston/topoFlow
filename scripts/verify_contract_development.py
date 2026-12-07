#!/usr/bin/env python3
"""Verify repaired development controls without inference or report changes."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from topoflow.experiments.contract_verification import verify_development

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "results/contract_development_v4")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    evaluator = None
    if args.replay:
        from isolated_eval import evaluate_code

        evaluator = evaluate_code
    print(json.dumps(verify_development(args.directory, args.replay, evaluator), indent=2))


if __name__ == "__main__":
    main()
