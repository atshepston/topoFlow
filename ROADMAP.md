# TopoFlow — current roadmap

Updated 2026-12-03. Earlier exploratory notes are preserved in
`artifacts/roadmap_history.txt`; current measurements supersede their claims.

## Completed in this iteration

- Restored native Python 3.11; PyTorch Geometric supplies GCN/GAT layers and batching.
- Fixed task leakage, baseline normalization, inconsistent evaluation sets,
  placeholder labels, sparse node IDs, cyclic candidates, and duplicate topologies.
- Ran 500-graph, task-held-out Coding-AF prediction across three seeded samples/splits.
- Compared hash/semantic embeddings, feature masks, model sizes, stronger summary
  baselines, and controls retaining all node features while removing edges.
- Collected 84 prospective Qwen workflows on six published MBPP tasks, with
  frozen rankings, whole-task holdouts, and executable hidden tests.
- Compared k=1/3/5 GNN, random, cost-tie, base, and exhaustive-reference selection.
- Validated all 24 base-edge removals across the six tasks using real outcomes.
- Ran retrospective Qwen-data adaptation and a separate fresh-task comparison.
- Ran 12 additional baseline workflows with a doubled per-agent completion cap.
- Replayed all 84 program artifacts in a public pinned Python image: scores match.
- Prepared an eight-page ACM report and reproducible source/data/trace artifacts.
- Completed the supplementary 18-run complex-task pilot. Its task-dependent
  outcomes expose identical-input ambiguity in the original GNN inputs for generic
  role-only workflows. See `artifacts/task_conditioning_audit.json`.
- Added experimental task-conditioned GCN/GATs using PyTorch Geometric, integrated
  with training, candidate search, and edge analysis. Tested task/topology
  interactions, batching, missing-task errors, and legacy compatibility.
- Ran 48 fixed-epoch fits on the original three task-grouped splits: two task
  feature modes, two backbones, and task/edge controls with matched parameter
  counts. Task conditioning currently hurts held-out prediction. Results and
  checkpoints are in `artifacts/task_conditioning/{hash,semantic}/`.
- Ran 24 retrospective fits holding out each of six cached Qwen tasks, choosing
  task mode/backbone on source validation only and excluding all six tasks from
  source training. Results are in `artifacts/task_conditioning/search/`.

## What the evidence supports

Prediction is useful, but graph structure is not automatically responsible.
Mean R²: full GCN 0.094, full GAT 0.148, no-edge GCN 0.159.
The richer node-feature control matters more than the initial weak MLP comparison.

On six published tasks, k=3 GNN subsets contain the best measured candidate on
all six tasks, with mean random expectation 0.950. Cost ties also match that
result. Greedy k=1 is fragile, and adding Qwen data helps one fresh task while
hurting another. This supports bounded search capability, not GNN necessity.

Actual exhaustive-reference costs are charged separately from hypothetical
selection-policy budgets. Results are limited to the tested models, tasks,
output contracts, and generation caps. Negative results remain in the report.

## Next engineering steps

1. Investigate the task-conditioned variants' generalization on validation tasks:
   compare task-only and pooled-node predictors, regularization, and feature scaling.
   Keep the current negative results; existing test tasks are no longer fresh.
2. Freeze the selected predictor and protocol before collecting a larger held-out
   task cohort with consistent completion/evaluation budgets. Six cached tasks and
   two repetitions limit generalization and cannot establish prospective benefit.
3. Add explicit model conditioning when multi-model training data becomes available.
   Source-label/Qwen domain shift is still unresolved.
4. Study cost/quality tradeoffs. The current cost/size heuristic is constant within
   fixed-node pools; estimated context cost or edge-count baselines would be stronger.
5. Consider broader models/domains only after these controls; do not tune repeatedly
   on the six tasks already inspected. Report work remains deferred; its files and
   original packaged experiment artifacts are preserved.

## Reproducibility entry points

- `./reproduce.sh`: cached/offline-data analysis without LLM inference.
- `scripts/download_benchmarks.py`: pinned public files, workspace-local cache only.
- `Dockerfile.evaluator`: public pinned evaluation runtime.
- `scripts/replay_evaluation.py`: artifact-only correctness replay, no LLM calls.
- `scripts/package_artifacts.py`: completed traces and credential-redacted source.
- `report/build/main.pdf`: current ACM report.
