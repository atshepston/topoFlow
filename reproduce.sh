#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# No provider calls, downloads, new studies, or report generation.
# Frozen fitted-head verification replays recorded fits offline, without writes.
case "${1:---verify}" in
    --verify)
        "$PYTHON_BIN" -m pytest tests/ -q
        "$PYTHON_BIN" scripts/validate_artifacts.py
        ;;
    --analysis|--replay)
        "$PYTHON_BIN" scripts/validate_artifacts.py --require-artifacts
        task_reproduction_dir="${2:-artifacts/reproduced}"
        mkdir -p "$task_reproduction_dir"
        "$PYTHON_BIN" scripts/evaluate_controlled_cohort.py --output "$task_reproduction_dir/evaluation.json"
        if [[ "$1" == "--replay" ]]; then
            "$PYTHON_BIN" scripts/audit_controlled_oracles.py --output "$task_reproduction_dir/oracle_audit.json"
        fi
        ;;
    *)
        echo "Usage: ./reproduce.sh [--verify | --analysis [output-dir] | --replay [output-dir]]" >&2
        exit 2
        ;;
esac
