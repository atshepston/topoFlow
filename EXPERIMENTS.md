# TopoFlow experiment record

Updated 2026-12-03. Historical exploratory interpretations are archived in
`artifacts/experiment_notes_history.txt`.

## Prediction on published workflow records

500 seeded Coding-AF records; workflow variants stay in the same task partition.
For seed 42: 280 train / 114 validation / 106 test graphs. Validation is reserved,
not used to pick the reported configurations. Seeds 7 and 21 vary sampling,
partitions, and initialization together.

| Predictor | Seed-42 R² | Mean R² over three seeds |
|---|---:|---:|
| GCN | 0.124 | 0.094 |
| GAT | 0.213 | 0.148 |
| FeatureMLP | -0.107 | -0.135 |
| Histogram gradient boosting | 0.149 | 0.048 |
| Ridge | -0.178 | -0.333 |
| GCN, edges removed | 0.208 | 0.159 |
| GAT, edges removed | 0.104 | 0.097 |

The no-edge controls retain all node features and model capacity. They prevent
attributing the entire GNN/summary-MLP difference to communication structure.
Semantic features did not improve seed-42 results with the current 64-dimensional
truncation adapter. See `artifacts/predictor_*.json`, `strong_baselines.json`,
and `topology_ablation.json`.

## Prospective objective search

The first three tasks are MBPP 74, 223, and 129, selected by reference AST size
before observing Qwen outcomes. Each uses seven DAG candidates and two repetitions.
The next three tasks, 67, 123, and 71, independently test a source-only model and
one augmented with 21 measured first-phase candidate means. All evaluation task
IDs are excluded from predictor training. Predictions precede new labels.

The primary score is hidden-test fraction passed by the fixed output node's
first Python code artifact. Tests execute without a network or project mount.
Reference implementations are checked first. Infrastructure errors are not labels.

| Task | Base | Source GNN k=1 | Adapted GNN k=1 | Random expected k=1 |
|---|---:|---:|---:|---:|
| 74 | 0.833 | 1.000 | — | 0.976 |
| 223 | 1.000 | 1.000 | — | 0.839 |
| 129 | 0.000 | 0.000 | — | 0.714 |
| 67 | 1.000 | 1.000 | 0.000 | 0.643 |
| 123 | 0.000 | 0.000 | 1.000 | 0.286 |
| 71 | 1.000 | 1.000 | 1.000 | 0.786 |

At k=3, every GNN subset contains an oracle-best candidate, but cost ties do too.
Random selection's mean expectation across the six tasks is 0.950. At k=1,
rankings are fragile. Retrospective adaptation helped task 129, but that did not
become a consistent gain on fresh tasks.

The 84 reference workflows consumed 336 agent calls and 317,948 tokens.
A three-candidate policy would use 24 rather than 56 calls per task with this
repetition protocol; this is a selection-budget comparison, not calls saved
during the exhaustive-reference experiment.

## Edge and generation-budget sensitivity

All 24 base edges have real removal outcomes. On MBPP/223, removing 1→2 drops
mean test fraction from 1 to 0, while the surrogate ranks a different edge higher.
Base executions are shared across edge comparisons, so effects are dependent;
no edge-level significance claim is made. CSV/JSON files retain all outcomes.

Nineteen of 84 final artifacts are invalid; twenty outputs stop at the token cap.
Doubling the per-agent cap from 1,024 to 2,048 in 12 additional base workflows
raises mean base quality from 0.639 to 0.917, but reduces one task's quality.
This is an exploratory sensitivity check using the original evaluator.

## Judge pilot and portability

The supplementary 16-agent, three-topology, three-repeat pilot uses broad
LLM-as-judge scores, not executable artifact tests. All 18 measurements are complete; raw repeats are in
`results/pilot_20261203_v2`. Debugging chain mean is 0.733 versus 0.900 for
star/layered; system-design means are 0.900 chain, 0.867 star, 0.833 layered.
The two tasks have identical current GNN inputs for shared topologies because
task metadata is absent from generic role-only node features. A conditioning
change is necessary before more data can teach this task-specific distinction.
A six-fixture sanity check distinguishes correct code, incorrect code, and
refusals, but does not establish fine-grained judge validity on complex designs.

The initial judge-only failure was re-scored from preserved agent outputs;
its original response, provenance, and both judge costs remain recorded.

All 84 program artifacts were replayed successfully in the public Python image
from `Dockerfile.evaluator`. The replay uses a separately documented ten-second
allowance because the reference for task 123 exceeds two seconds in that runtime.
All scores match; the original experiment's grading conditions remain recorded.
