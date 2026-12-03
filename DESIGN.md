# TopoFlow: GNN Predictors as Surrogates for Agentic Workflow Topology Search

> Initial design proposal retained for context. See README.md, ROADMAP.md, and the report for the implemented system and measured results.

**Project:** Lightweight Graph Learning for Agentic Workflows (CS512)
**Base benchmark:** FLORA-Bench (Zhang et al., arXiv:2503.11301, https://github.com/youngsoul0731/FLORA-Bench)

## 1. Goal

Two deliverables:
1. **Predictor** — a lightweight GNN (GCN/GAT) that predicts agentic-workflow performance (pass/accuracy) from the execution graph, beating non-graph baselines (feature-based MLP, cost/size heuristics).
2. **Topology search** — use the trained predictor as a cheap surrogate objective over edge add/remove candidates; validate only top-k candidates with real LLM runs; report performance gained vs. LLM invocations spent.

Plus: edge-importance analysis (single-edge removal), robustness/sensitivity checks, report + reproducible code.

## 2. Language & stack decision

**Python 3.11** — the only reasonable choice:
- FLORA-Bench's data and reference code are Python/PyTorch.
- GNN ecosystem: PyTorch + `torch_geometric` (GCN/GAT) is the standard.
- Graph manipulation: `networkx` (or raw torch tensors) for candidate generation.
- LLM validation: `openai`/`litellm` API client (top-k runs only, k fixed to bound cost).

**Planned dependencies:**
- `torch`, `torch_geometric` (or `PyG`-free GCN if we want minimal deps — GCN/GAT are ~50 lines each; prefer PyG for robustness)
- `networkx`, `pandas`, `numpy`, `scikit-learn` (baselines, metrics)
- `huggingface_hub` (download FLORA-Bench data)
- `litellm` (LLM validation runs, provider-agnostic)
- `pydantic` (config), `typer` (CLI), `rich` (progress)
- `pytest` (tests), `ruff` (lint)

## 3. Repository layout

```
topoFlow/
├── DESIGN.md              # this file
├── README.md              # quickstart + reproduction steps
├── pyproject.toml         # project metadata, deps, tooling
├── config/
│   ├── default.yaml       # all hyperparams, paths, k, model choices
├── data/
│   ├── download.py        # FLORA-Bench download (HuggingFace)
│   └── raw/               # downloaded benchmark (gitignored)
├── src/topoflow/
│   ├── graph/
│   │   ├── protocol.py    # unified graph format: agent-turn nodes, message edges
│   │   ├── features.py    # node/edge features: content embeddings, turn pos, token cost
│   │   └── build.py       # convert FLORA-Bench raw → our GraphDataset
│   ├── predictor/
│   │   ├── models.py      # GCN / GAT graph-level regressor + classifier
│   │   ├── baselines.py   # feature-only MLP, cost/size heuristic
│   │   ├── train.py       # train/eval loop, cross-validation, metrics
│   │   └── evaluate.py    # comparison tables, cost vs. accuracy analysis
│   ├── search/
│   │   ├── candidates.py  # edge add/remove candidate generation
│   │   ├── score.py       # surrogate scoring with predictor
│   │   └── validate.py    # top-k real LLM validation (litellm)
│   ├── analysis/
│   │   ├── edge_importance.py  # single-edge removal ranking
│   │   └── sensitivity.py      # feature-set ablations, k sweeps
│   └── utils/
│       ├── config.py      # pydantic config loading
│       └── metrics.py
├── tests/
│   ├── test_protocol.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_candidates.py
├── notebooks/
│   └── exploration.ipynb  # data inspection, EDA
└── results/               # outputs, gitignored
    ├── figures/
    └── tables/
```

## 4. Key design decisions

1. **Graph protocol** — nodes = agent-turns, edges = messages/dependencies. Node features: content embedding (precomputed sentence embeddings, e.g. `all-MiniLM-L6-v2`), turn position, token cost. Edge features: message direction, cost, maybe content similarity. This is the "unified graph format" the proposal calls for.

2. **Predictor** — graph-level regression (accuracy) + classification (pass/fail). GCN first (simplest, good baseline), GAT as the "lightweight GNN" upgrade. Baselines: (a) MLP on pooled node features (no graph structure), (b) cost/size heuristic (total tokens, #agents, #edges).

3. **Topology search** — candidate generation: for each workflow graph, enumerate single-edge additions (between non-adjacent agent pairs) and single-edge removals. Score each candidate with the predictor. Take top-k (k fixed, e.g. 5) and validate with real LLM runs. Metric: performance gain vs. number of LLM invocations, compared to (a) default topology, (b) exhaustive search cost.

4. **Edge importance** — single-edge removal: re-run each workflow with one edge removed, rank by outcome change. Verify load-bearing edges rank highest.

5. **Validation budget** — k fixed in advance (proposal: "k fixed in advance to bound API cost"). Default k=5, configurable.

## 5. Milestones (11-week timeline)

| Week | Milestone |
|------|-----------|
| W1–2 | Data pipeline: FLORA-Bench download, graph protocol, feature extraction |
| W3–4 | Predictor: GCN/GAT + baselines trained, evaluation tables |
| W5 | Ablations: feature sets, hyperparameters, model size |
| W6–7 | Topology search: candidate generation, surrogate scoring, top-k validation |
| W8–9 | Edge importance + robustness/sensitivity analysis |
| W10–11 | Report (7–8 pages, ACM template) + code release |

## 6. Open questions

- **FLORA-Bench data format** — need to inspect the HuggingFace dataset to confirm exact schema (node/edge features, labels). `data/download.py` handles this.
- **Embedding model** — precompute sentence embeddings for content features, or use FLORA-Bench's provided embeddings if available?
- **LLM provider for validation** — which model/API for top-k validation runs? (litellm makes this swappable)
- **Scale** — FLORA-Bench has 600k pairs; do we train on all or a subset? (Suggest: start with a subset for dev, full for final.)

## 7. Success criteria (from proposal)

- GNN outperforms non-graph baselines in prediction quality.
- Surrogate-guided search improves over default topology while spending far fewer real LLM evaluations than exhaustive search.
