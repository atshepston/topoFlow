#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" scripts/download_benchmarks.py
"$PYTHON_BIN" scripts/restore_traces.py
"$PYTHON_BIN" -m pytest tests/ -q
"$PYTHON_BIN" scripts/benchmark_predictors.py --sensitivity --combined
"$PYTHON_BIN" scripts/benchmark_predictors.py --seed 7 --output artifacts/predictor_seed7.json
"$PYTHON_BIN" scripts/benchmark_predictors.py --seed 21 --output artifacts/predictor_seed21.json
"$PYTHON_BIN" scripts/strong_baselines.py
"$PYTHON_BIN" scripts/ablate_topology.py
"$PYTHON_BIN" scripts/summarize_predictors.py
"$PYTHON_BIN" scripts/research.py audit --output artifacts/legacy_audit.json
"$PYTHON_BIN" scripts/research.py budget --epochs 20 --output artifacts/legacy_budget_metrics.json
"$PYTHON_BIN" scripts/research.py figures
"$PYTHON_BIN" scripts/report_tables.py
if [[ -f results/published_search_20261203/budget_comparison.json ]]; then
    "$PYTHON_BIN" scripts/analyze_published.py
    "$PYTHON_BIN" scripts/adapt_predictor.py
fi
if [[ -f results/published_search_adapted_20261203/budget_comparison.json ]]; then
    "$PYTHON_BIN" scripts/analyze_published.py --directory results/published_search_adapted_20261203 --output artifacts/published_search_adapted --table-name published_adapted_table.tex
    "$PYTHON_BIN" scripts/analysis_tables.py
fi
# Live execution is explicit, as a repeated pilot can take several hours.
if [[ "${1:-}" == "--live" ]]; then
    "$PYTHON_BIN" scripts/research.py preflight
    "$PYTHON_BIN" scripts/research.py pilot --output results/pilot
    "$PYTHON_BIN" scripts/research.py figures --results-dir results/pilot --output artifacts/pilot_figures
fi
