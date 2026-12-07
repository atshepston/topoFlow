# Reproduction and experiment scope

Run commands from the repository root. The current public checkout contains
source, tests, selected result CSVs, and figures. It does not contain the ignored
`artifacts/`, `results/`, or `data/raw/` trees, model weights, local configuration,
or private service addresses.

## Source checks

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
./reproduce.sh --verify
ruff check src tests scripts
python scripts/check_publication.py --history
```

Source checks run without model services. Tests requiring saved experiment
evidence or the evaluator image can skip. The artifact verifier prints whether
cached evidence is available. A successful source-only check is not a replay
of the paper's numerical results.

`requirements-lock.txt` is an environment snapshot, including optional analysis
tools. Installing from `pyproject.toml` resolves dependencies for the current
platform. The default reproduction command neither builds nor edits `report/`.

## Final experiments

| Stage | Evidence | Assessment |
| --- | --- | --- |
| Source prediction | 5,889 Coding-AF records, 233 task groups; GPT-4o-mini labels | Three task-grouped outer folds with inner selection; previously explored development data |
| Target development | 96 executions, 60 inputs, 15 authored task groups | Outer leave-one-task-group-out; nested selection of epochs and probability blending |
| Confirmation | 48 executions, 24 inputs, six new authored tasks | Frozen fifteen-fold deployment ensembles; no fitting or selection using confirmation outcomes |

The final target predictor is `TaskConditionedPredictor` in
`src/topoflow/predictor/task_conditioned.py`. It uses three layers of width 16,
two-head forward/reverse attention, frozen normalized 1,024-dimensional semantic
vectors, weighted BCE plus a 0.5-weight ranking loss, and seeds 7/21/42.
`scripts/expanded_target_gnn.py` defines the final 1/5/20-epoch selection grid;
the inherited `epochs: 120` field is not the duration used by the final nested
fits. Earlier generic/source predictors and nine-task exploratory studies are
different experiments.

The primary direct-first budget is five planned agent turns: direct execution
plus, if needed, one four-turn alternative. Larger budgets are supplementary.
Success means passing every assertion. Token use is reconstructed from saved
candidate executions, excluding embedding/training/scoring costs. Six authored
confirmation tasks and two repeats per layout limit generalization.

## Curated public outputs

The following copies are byte-identical to their original local assets; the
manifest records source paths and SHA-256 hashes:

- `results/source_prediction.csv`: source probability metrics and recorded-pool
  ranking diagnostics.
- `results/development_prediction.csv`: final held-out development metrics.
- `results/confirmation_prediction.csv`: frozen confirmation probability and
  unrestricted top-one metrics. Its selected-token column is **not** direct-first
  policy cost.
- `results/confirmation_policy.csv`: direct-first policy success and estimated
  costs at 1/5/9/13-turn budgets.
- `figures/`: architecture, candidate layouts, and task-level confirmation.

Paths in this list are relative to `docs/`. The manifest supports integrity
checks of these copies, not independent reconstruction of the complete evidence.

## Full offline evidence verification

If the original evidence directories are supplied separately, preserve their
paths under `artifacts/` and `results/`, then run:

```bash
./reproduce.sh --verify
python scripts/validate_artifacts.py --require-artifacts
python scripts/expanded_target_gnn.py --verify
python scripts/confirmation_analysis.py --verify
```

Do not overwrite frozen directories to rerun changed code. Scripts archive the
sources used for measurements and distinguish archived implementations from the
current checkout. Historical v3/v4 ZIP exports do not contain all later
development and confirmation studies; their manifests state their scope.
No complete final evidence release is currently hosted by this repository.

## New data and executions

`python scripts/download_benchmarks.py` downloads the pinned Coding-AF training
file and sanitized MBPP subset, verifying their checksums. This does not restore
the authored execution logs or embeddings required by the final studies.

Copy `config/example.yaml` to `config/default.yaml` only when configuring your
own model services. Connection settings and credentials stay ignored. Some
generic exploratory commands support hash features; the final semantic studies
require their original full-dimensional vectors and reject hash substitution.
The final collection configuration uses Qwen3-4B-Instruct-2507 Q8_0, temperature
zero, reasoning disabled, and a 2,048-token cap per agent. These settings are
frozen by the study scripts rather than the generic CLI template.

Build the isolated grader with:

```bash
docker build -t topoflow-evaluator:py311 - < Dockerfile.evaluator
```

Collection scripts with `--run` make live model requests. Inspect their frozen
plans and budgets before starting them. The verification commands above do not
make these requests.

## Before publishing changes

`scripts/check_publication.py --history` checks files selected by Git and Git
history for known private service values and common credential formats. It also
rejects selected local configuration, caches, experiment directories, and files
above GitHub's 100 MiB size limit. It never prints matched credential values.
This is a targeted check; review the Git diff as well. Keep raw experiment
archives out of Git because some historical snapshots contain private config.

The former README's detailed development diary is preserved in
[development_history.md](development_history.md). `EXPERIMENTS.md`, `ROADMAP.md`,
and the manuscript scaffold contain historical material; the current README and
curated outputs identify the final reported experiments.
