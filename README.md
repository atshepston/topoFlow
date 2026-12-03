# TopoFlow

Lightweight workflow predictors and budgeted topology search, using **PyTorch
and PyTorch Geometric** for GCN/GAT layers, pooling, batching, and training.
Nodes are agent turns; edges are communication dependencies.

## Current result

The predictor and search pipeline are implemented and evaluated. We have three
seeded 500-graph prediction studies, 84 prospective Qwen workflow runs on six
published MBPP tasks, 24 measured edge removals, and 12 output-budget checks.
Report work is deferred while predictor development continues.

Mean held-out R² is 0.094 for GCN and 0.148 for GAT. A no-edge GCN reaches 0.159,
so richer agent features explain substantial signal without communication edges.
At k=3, GNN selection finds the best measured outcome on all six tasks, but
cost ties also do; greedy k=1 and target-domain adaptation are fragile.
See [EXPERIMENTS.md](EXPERIMENTS.md) for evidence and [ROADMAP.md](ROADMAP.md)
for the next research decisions. The supplementary 18-run judged pilot is complete.

Task-conditioned GCN/GAT variants now feed the public problem statement to nodes
before message passing. They integrate with training, search, and edge analysis.
The first capacity-matched ablations show worse held-out prediction than the
controls without task features, so these variants remain experimental.
Results and checkpoints are separate in `artifacts/task_conditioning/`.

## Task-conditioning experiments

```bash
python scripts/benchmark_conditioning.py --task-mode hash
# Requires the configured embedding endpoint; node features stay hash-based:
python scripts/benchmark_conditioning.py --task-mode semantic
# Uses validation-selected task mode/backbone and existing Qwen measurements:
python scripts/evaluate_conditioned_search.py
```

The benchmarks reuse the three original task-grouped samples/splits, with fixed
50-epoch training and four equally sized models per backbone: task on/off crossed
with edges on/off. Predictions, validation/test metrics, embedding vectors,
checkpoints, and executed source snapshots are saved for audit. These commands
write only `artifacts/task_conditioning/` and make no workflow-generation calls.
The search check leaves each of six measured tasks out of training, removes all
six from the source sample, and uses cached outcomes. It is retrospective.

For inference, instantiate `TaskConditionedPredictor` from a saved checkpoint's
`model_config`, restore its `state_dict`, and use `prepare_model_graph(model, graph)`.
Configure hash node features and the checkpoint's `task_embedding_config` through
a separate `SemanticEmbedder` passed as `task_embedder`. The public problem
statement must be in `graph.metadata["task"]`; task IDs and outcome metadata
are excluded. Original GCN/GAT inputs and checkpoint formats remain compatible.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
cp config/example.yaml config/default.yaml
# Or resolve fresh dependencies: pip install -e '.[dev,analysis]'
# Build the pinned evaluator without sending the workspace as a build context:
docker build -t topoflow-evaluator:py311 - < Dockerfile.evaluator
pytest tests/ -q
ruff check src tests scripts
```

Use a native environment for your OS; the previous Linux environment was
incompatible with macOS. Objective integration tests use the local evaluator
image and skip those container checks if it is unavailable.
Synthetic graphs are restricted to development and unit tests.

## Reproduce without LLM calls

```bash
python scripts/download_benchmarks.py
python scripts/restore_traces.py
./reproduce.sh
python scripts/replay_evaluation.py
python scripts/validate_artifacts.py
```

Download files are pinned and checked against SHA-256 hashes inside `data/raw`.
No personal Hugging Face cache or OS shared-memory access is required.
`artifacts/experiment_traces.zip` restores missing raw traces. The reproduction
script regenerates predictor experiments, analyses, figures, and report tables;
it does not repeat expensive agent executions unless `--live` is supplied.
The standalone replay checks saved programs in the pinned public container,
without network or a project-directory mount, and makes no LLM calls.

The original 84-artifact experiments used the archived runtime with two-second
test limits. Public-image replay uses ten seconds after reference calibration;
all scores match. New live runs record their explicit grader timeout.

## Services and live experiments

Set your served model, OpenAI-compatible endpoint URLs, and API key in
`config/default.yaml`, copied from `config/example.yaml`. The local config is
ignored by Git. Endpoint URLs and credentials have no committed defaults.

Overrides: `TOPOFLOW_LLM_API_BASE`, `TOPOFLOW_LLM_API_KEY`, `TOPOFLOW_LLM_MODEL`,
and `TOPOFLOW_EMBEDDING_API_BASE`. Preflight checks actual authenticated
completion and embedding generation without printing credentials.

```bash
python scripts/research.py preflight
# New prospective published-task run; ranks are frozen before validation:
python scripts/published_search.py --output results/new_published_run
# Supplementary judged complex-task pilot (18 workflows, potentially ~90 minutes):
python scripts/research.py pilot --output results/new_pilot
```

Published-task runs use executable tests, four agents, and no LLM judge.
The supplementary complex-task pilot uses 16 agents plus a judge. Each saves
redacted config, source hashes, schedules, outputs, errors, actual usage, and
protocol details. Frozen experiment scripts are archived with the original runs.
Reusing an output directory with changed source/protocol fails rather than
mixing measurements. Judge-only failures can be recovered with
`scripts/recover_judge.py` while preserving provenance and both judge costs.

Reference collection cost is separate from hypothetical policy validation budgets.
Cached adaptation and replay are labeled separately from prospective experiments.
Hash features work without an embedding service; semantic research runs fail
on service errors instead of silently mixing feature modes.

## Layout

- `src/topoflow/{graph,predictor,search,experiments,analysis}`: core implementation.
- `scripts/`: benchmark collection, analysis, replay, and packaging.
- `artifacts/`: metrics, exported figures, and reproduction bundles.
- `results/`: raw local execution traces (gitignored; packaged for reproduction).
- `report/`: ACM source, generated tables, and compiled PDF.

The source bundle redacts credentials.
Generated artifacts, raw execution results, and local configuration are excluded
from Git because they may contain private service metadata. Existing experiment
bundles remain available locally; a fresh checkout must generate or obtain them
before running cached analyses or building the report.
