# TopoFlow

TopoFlow studies whether a lightweight graph neural network can predict the
success of an LLM workflow and rank communication topologies before execution.
It uses **PyTorch and PyTorch Geometric** for graph prediction, then validates
selected workflows within a fixed agent-turn budget.

**Result:** workflow features predict source-dataset outcomes, but the final
experiments do not establish a reliable advantage from learned ranking or graph
message passing over simpler controls.

## Method

Each node represents an agent invocation and each directed edge forwards an
agent response. The final target predictor combines frozen 1,024-dimensional
Qwen prompt/task embeddings, a task-conditioned directed GAT, and public
workflow features. Training combines binary cross-entropy with same-task ranking
supervision. The direct-first policy tests a single-agent solution, then tries
ranked alternatives if needed and budget permits.

<p align="center">
  <img src="docs/figures/topoflow_architecture.png" alt="Task and workflow encodings feed a GAT that ranks candidates; direct-first validation selects, executes, and checks workflows within a budget." width="360">
</p>

The target experiments compare direct execution with chain, bypass, and fan-in
layouts. See the [layout diagram](docs/figures/workflow_layouts.pdf) and
[reproduction guide](docs/REPRODUCIBILITY.md) for the exact experiment scope.

## Results

Source assessment uses 5,889 Coding-AF records across 233 task groups, with
GPT-4o-mini outcome labels. GAT Brier score is **0.1659**, compared with **0.1971**
for a trained cost/size logistic baseline. No-edge and pooled-node controls
perform almost identically to GAT. This is task-grouped development evidence,
not an untouched public benchmark test.

Target execution uses Qwen3-4B-Instruct-2507, Q8_0, on fifteen authored development
tasks followed by six new authored confirmation tasks. At the primary budget of
five planned agent turns:

| Direct-first selection policy | Development success | Confirmation success |
| --- | ---: | ---: |
| GAT ranking | 66.7% | 50.0% |
| No-edge ranking | 66.7% | 50.0% |
| Pooled-node ranking | 66.7% | 50.0% |
| Fixed fan-in first | 66.7% | 50.0% |
| Exact random ordering | 57.8% | 44.4% |
| Direct alone (one turn) | 40.0% | 33.3% |

Confirmation's GAT-minus-random difference is +5.6 percentage points, with a 95%
paired task-group bootstrap interval of [-16.7, +33.3]. All learned selectors
rank fan-in first on every confirmation task. Token costs are reconstructed
from saved executions; the common agent-turn budget does not equalize tokens.
These small authored cohorts do not establish broad benchmark performance.

Selected [result CSVs](docs/results/) and a [confirmation figure](docs/figures/confirmation_by_family.pdf)
are included. Raw executions, embedding caches, checkpoints, and historical
archives are excluded from Git; full replay requires those separately supplied
artifacts. See [EXPERIMENTS.md](EXPERIMENTS.md) for the experimental record.

## Install and check

Python 3.11 or newer is required. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
./reproduce.sh --verify
ruff check src tests scripts
python scripts/check_publication.py --history
```

The default verification makes no model calls, downloads, or manuscript builds.
A source-only checkout runs the available tests and skips checks that require
local experiment evidence or an evaluator image. The verifier reports whether
cached evidence was found; passing source checks does not reproduce the paper's
measurements. CI exercises this source-only path.

For plotting/PDF tools, install `python -m pip install -e '.[dev,analysis]'`.
`requirements-lock.txt` records the development environment; the editable install
above resolves dependencies for your platform.

A small synthetic training smoke example is available without model services:

```bash
topoflow train --epochs 2 --num-graphs 20
```

This exercises the earlier generic predictor, not the final paper experiment.

## Data and optional model services

Download only the pinned public files used by the benchmark scripts:

```bash
python scripts/download_benchmarks.py
```

For live experiments, copy `config/example.yaml` to the ignored
`config/default.yaml` and configure your own services. Do not commit service
addresses or API keys. The generic CLI configuration is separate from the frozen
final-study protocols. Final semantic studies require the full 1,024-dimensional
embedding cache and do not substitute hash embeddings.

Generated Python is graded in a resource-limited, network-isolated Docker
container. To build the evaluator without sending the workspace as build context:

```bash
docker build -t topoflow-evaluator:py311 - < Dockerfile.evaluator
```

Generation and collection scripts can contact configured services and consume
resources; consult the reproduction guide before running a new collection.

## Repository map

| Path | Contents |
| --- | --- |
| `src/topoflow/` | Graph encoding, predictors, search, execution, and analysis |
| `scripts/` | Frozen study preparation, collection, analysis, verification, and figures |
| `tests/` | Unit tests, information-boundary checks, and optional evidence checks |
| `config/example.yaml` | Generic configuration template without connection details |
| `docs/` | Reproduction guidance, curated results, figures, and archived development notes |
| `EXPERIMENTS.md` | Detailed experiment history and evidence locations |
| `ROADMAP.md`, `DESIGN.md` | Historical planning and design notes |

The manuscript and local report scaffold are excluded from Git.

## Attribution and license status

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for software, dataset, and
model attribution. TopoFlow's original code currently has **no license grant**;
third-party materials retain their respective licenses. This repository is a
research artifact, with AI assistance used during implementation, analysis, and
drafting.
