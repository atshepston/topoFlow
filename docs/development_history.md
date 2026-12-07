> Archived development notes from the former README. Some status statements
> describe earlier stages and are superseded by the [current README](../README.md).
> Commands assume the repository root. Local writing notes and artifacts are not
> included in a source-only checkout.

# TopoFlow

Lightweight workflow predictors and budgeted topology search, using **PyTorch
and PyTorch Geometric** for GCN/GAT layers, pooling, batching, and training.
Nodes are agent turns; edges are communication dependencies.

## Final handoff

The project has moved to deadline stabilization. Report-ready tables and three
PDF/PNG figures are in `artifacts/final_assets_v2/`; the writing guide is
`REPORT_WRITING_GUIDE.md` (local authoring notes, excluded from Git). Main conclusions: useful
source predictions, comparable no-edge/pooled controls, and target workflow
differences without a demonstrated advantage over direct execution. No further
live experiments or report generation are required for this handoff.

```bash
python scripts/build_final_assets.py --verify
python scripts/export_final_bundle.py --verify
```

`artifacts/final_handoff_v3.zip` contains source/tests, pinned source data, full
probability-study and matched-pilot evidence, frozen supplementary summaries,
and the final figures/tables. It excludes private config, logs, manuscript,
and older private source/exposure files. Its manifest describes this limited
replay scope. Existing raw supplementary studies remain local and unchanged.
The package/version inventory is in `artifacts/dependency_inventory_v1/`;
upstream notice and copied-code review remains an author task.

The original proposal's edge-edit results are now reconstructed separately in
`artifacts/proposal_analysis_v1/`: six CSV tables, search-budget and edge-removal
PDF/PNG figures, a public evidence projection, and 84 original attempts in the
v3 handoff. The new subset-token totals use raw executions and explicitly list
24 differing cached-summary cells; original measurements and summaries remain
unchanged. This cohort is separate from the newer target-transfer experiments.

```bash
python scripts/build_proposal_assets.py --verify
python scripts/replay_proposal_assets.py
# Regenerate into a new directory using the privacy-checked public snapshot:
python scripts/build_proposal_assets.py --evidence artifacts/proposal_analysis_v1/evidence.json --output artifacts/new_proposal_assets
```

## Final confirmation complete

All 48 new workflows and isolated program replays are complete. At a maximum
five planned agent turns, GAT, no-edge, pooled and fixed fan-in-first policies all
reach 50.0% success, versus random expectation 44.4% and direct-only 33.3%. The
GAT-minus-random 95% paired family-bootstrap interval is [-16.7,+33.3] points;
no reliable learned-ranking or message-passing advantage is established.
Estimated GAT tokens (9,491/task/run) exceed random (7,839) and match fixed fan-in.
These are six authored confirmation families and counterfactual measured-pool costs.

The project is ready for report writing with mixed/negative conclusions.
No additional experiments are required. Final tables and two PDF/PNG figure pairs
are in `artifacts/confirmation_assets_v1/`; completed development assets are in
`artifacts/fifteen_family_assets_v1/`. Both are local supplements beyond v4.
See `REPORT_WRITING_GUIDE.md` (local authoring notes, excluded from Git) for the final evidence map.
The manuscript remains user-owned; reserved tasks and earlier studies are untouched.

```bash
python scripts/confirmation_analysis.py --verify
python scripts/build_confirmation_assets.py --verify
```

## Target-trained neural predictors

The literature-informed comparison now trains the GNN itself on Qwen outcomes,
with task-conditioned message passing and same-task ranking supervision. Whole
families (all designs/repeats) stay out of training. Fixed-epoch models overfit;
nested training-family selection mostly chooses the simple prior instead.
Regularization reduces primary Brier error from 0.5085 to 0.2730, but does not
beat prevalence (0.2708) or establish a GNN selection benefit. Both results are
preserved. This is post-hoc development on nine families, not a fresh test.
Tables and PDF/PNG figures: `artifacts/target_training_assets_v1/`.

```bash
python scripts/train_target_gnn.py --verify
python scripts/regularize_target_gnn.py --verify
python scripts/build_target_training_assets.py --verify
python scripts/export_research_bundle.py --verify
```

The v4 research export includes the original core, public 4B follow-ups and
both target-training studies. The previous v3 ZIP remains unchanged.

## Completed 4B follow-up

The original 4B repeat agrees on all 12 binary grades. Six new audited development
families provide 24 more workflows: direct passes 3/6, while alternatives rescue
all three failures. Both grouped predictor assessments fail their screens.
Direct-first search helps, but GNN ordering does not beat random ordering.
See [ROADMAP.md](../ROADMAP.md) for exact budgets and caveats and
`artifacts/followup_assets_v1/` for supplementary tables and PDF/PNG figures.
The original v3 ZIP remains unchanged; the v4 research export includes this supplement.
All four reserved MBPP tasks remain unopened. Report files remain user-owned.

## Current result

The predictor and search pipeline are implemented and evaluated. We have three
seeded 500-graph prediction studies, 84 prospective Qwen workflow runs on six
published MBPP tasks, 24 measured edge removals, and 12 output-budget checks.
The report is authored separately; project verification does not build or edit it.
The additional 144-workflow controlled cohort is complete. All policies tie at
0.625 published-test agreement on eight held-out tasks, and the oracle audit
documents contract/reference defects in the three failed tasks.

Mean held-out R² is 0.094 for GCN and 0.148 for GAT. A no-edge GCN reaches 0.159,
so richer agent features explain substantial signal without communication edges.
At k=3, GNN selection finds the best measured outcome on all six tasks, but
cost ties also do; greedy k=1 and target-domain adaptation are fragile.
See [EXPERIMENTS.md](../EXPERIMENTS.md) for evidence and [ROADMAP.md](../ROADMAP.md)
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

## Validation diagnostics and controlled data

```bash
# Requires the original split artifacts and frozen semantic task-vector cache:
python scripts/diagnose_conditioning.py
python scripts/check_selected_edges.py
python scripts/audit_topology_supervision.py
# Freeze fresh tasks and fixed-node topology comparisons; makes no model calls:
python scripts/plan_controlled_cohort.py
```

Diagnostics compare task-only, pooled-node, GCN, and GAT predictors across task
features, train-fitted log/standard scaling, and two weight-decay settings.
Selection uses average task-macro validation MSE across three existing splits;
test graphs are excluded. Output directories are preserved on reruns: use
`--output` for a new diagnostic run, and `--input` for its selected-edge check.

Across 156 fits, the best scaled/regularized GAT without task context reaches
validation MSE 0.143, versus 0.152 for the best raw GAT and 0.156 for its matched
no-edge control. These are development results after model selection. The
task-aware models still overfit. The training-data audit finds zero pairs in
each sample that hold task/node features fixed while changing the edges.

The new controlled plan reserves 12 training, 4 validation, and 8 test tasks,
excluding tasks used by prior prediction samples and published-workflow runs.
Every task uses identical agent prompts across chain, fanout, and dense DAGs,
with two repeats. The plan has 144 workflow runs and at most 576 agent calls.
Training/validation collection precedes model selection and
frozen test rankings. Reference checks, service identity, actual token budgets,
and isolated evaluation must be recorded when executing the plan.

The resumable collector executes one phase at a time:

```bash
python scripts/collect_controlled_cohort.py --references-only
# Repeating this command continues with the next unfinished training workflows:
python scripts/collect_controlled_cohort.py --phase train --max-workflows 6
# Requires the entire training phase to have succeeded:
python scripts/collect_controlled_cohort.py --phase validation
```

Agent responses are saved individually before evaluation. An evaluator outage
can be retried using the saved generation; completed workflows are skipped.
Uncertain provider calls stop collection and retain a conservative token charge
instead of being repeated automatically. Provider-reported usage is authoritative;
byte-based reservations limit new calls within the campaign token allowance.
The default campaign allowance comes from the local `llm.total_budget` setting.
Generation settings, evaluator image, plan, and execution source are bound to the
campaign manifest; changing them requires a separate output directory.

Test collection additionally requires `--freeze` with checkpoint hashes, complete
test-candidate predictions for GNN, no-edge GNN, pooled-node, and task-only
controls, the cohort plan hash, and hashes of all training/validation records.
The collector saves those rankings before test execution and rejects subsequent
changes. The checkpoint/ranking exporter binds the development measurements to
the models.

For this campaign, the user authorized extending collection first to 750,000 and
then to 850,000 tokens. The completed campaign used 757,431 measured tokens.
The original manifest and allowance change are preserved in `budget_history/`.
Continue using the frozen execution implementation with:

```bash
python scripts/run_controlled_collection.py --phase train --token-limit 850000
python scripts/run_controlled_collection.py --phase validation --token-limit 850000
# Requires complete training/validation measurements; freezes all test rankings:
python scripts/fit_controlled_predictors.py
# Requires those frozen checkpoints/rankings:
python scripts/run_controlled_collection.py --phase test --token-limit 850000
python scripts/evaluate_controlled_cohort.py
python scripts/audit_controlled_oracles.py
```

The continuation wrapper preserves known completion-limit failures as zero-quality
workflows under the existing fail-fast execution contract. It only reconciles a
saved provider response ending at its completion limit with empty content and
fully reported usage. Original error records remain in `generation_failures/`;
uncertain requests and infrastructure errors remain unresolved and are never
converted to quality labels. Generation settings and response caches are unchanged.

Controlled predictor selection uses only target-model training outcomes, averages
the two repeats per topology, and ensembles seeds 7/21/42. The fixed 26-recipe grid
uses 200 epochs; validation top-1 workflow quality is the primary selection metric,
with task-macro MSE breaking ties. GNNs are checked against both an exactly matched
and independently selected no-edge control. Static quality and cost controls are
also frozen before test execution. Training refuses reselection once any reserved
test generation starts. Task vectors and all checkpoints support offline replay.

The controlled cohort is complete: 72 training, 24 validation, and 48 held-out
test workflows. All policies obtain 0.625 mean published-test pass rate on the
eight held-out tasks. Every test task has the same mean outcome across chain,
fanout, and dense graphs, so this cohort cannot establish a topology-selection
advantage. At k=1, the frozen GAT ensemble's selected workflows consumed 92,276
measured tokens, versus 74,020 for the chain control (19.8% fewer). These are
retrospective subset costs across two repeats; the entire campaign cost remains
757,431 tokens. See `results/controlled_cohort/evaluation.json`.

The post-hoc oracle audit found issues in all three failed test tasks: task 295
asks for all divisors but tests proper divisors; task 396 does not specify the
required `"Valid"`/`"Invalid"` return strings; task 438's reference repeats one
comparison instead of checking both tuple coordinates. Therefore the score
measures agreement with published tests, with limitations as a correctness metric.
All 48 saved artifacts replay with identical benchmark scores. Diagnostic
counterexamples are recorded separately in `oracle_audit.json`; original prompts,
labels, rankings, and benchmark scores remain unchanged. The next data collection
needs explicit public contracts and audited oracles before model execution.

## Audited development controls

The next development stage uses explicitly repaired versions of previously seen
MBPP tasks 295/396/438, with clear return types, boundaries, Unicode handling,
and duplicate/index-pair rules. All 106 oracle assertions pass, and six known-bad
implementations are rejected before inference is allowed. These are new task
contracts, not replacement labels for the completed benchmark.

The first two routing pilots failed their predeclared gate: agents sometimes
discarded the contract or echoed the generic interface instead. Valid JSON alone
was insufficient. `VerifiedRequirementRunner` now supplies authoritative per-node
payloads and checks exact relay contents before downstream execution. Removed
edges cannot deliver their fields. A malformed relay stops the run as a protocol
failure, with no quality label or automatic reissue of its charged call.

The nine-workflow v4 smoke test passed every assertion with complete routing.
Removing the contract-carrying edge reduced string checking from 1.0 to 0.0 and
tuple counting from 1.0 to 0.727; divisor summation was the unchanged negative
control. Reachability plus static prompt cost also selects passing workflows,
so this is a transport/edge-effect control, not evidence of GNN superiority.
It has one repeat and is explicitly **not ready for a fresh evaluation cohort**.
All three development tasks remain excluded from future holdouts. Total measured
usage across the three versions is 67,351 tokens, within the 75,000-token allowance.

```bash
# Inspect or replay existing frozen development evidence; no inference:
python scripts/verify_contract_development.py --replay
python scripts/verify_contract_development.py --directory results/contract_development_v2
# Audit a NEW, separately named smoke experiment without model calls:
python scripts/contract_development.py --relay-format verified_json --output results/new_development
# Explicitly collect it after all oracle/mutation checks pass:
python scripts/contract_development.py --relay-format verified_json --output results/new_development --run
```

Existing output directories are bound to their original source and protocol;
use the verifier for historical runs and a new directory for changed code.
Main project verification includes all completed development runs. The exported
controlled-project bundle covers the earlier 144-workflow cohort, not these newer
development studies. Replication and independently audited tasks are required
before a new held-out study; the old and repaired-contract scores are not comparable.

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
./reproduce.sh --verify
python scripts/validate_artifacts.py --require-artifacts
# Recalculate policies into a separate directory, preserving frozen evidence:
./reproduce.sh --analysis artifacts/reproduced
# Additionally replay all 48 controlled artifacts and oracle diagnostics in Docker:
./reproduce.sh --replay artifacts/reproduced
```

Verification uses archived source versions and cached outcomes rather than
requiring today's editable source or report to match historical snapshots.
It checks arithmetic, task separation, frozen checkpoint/data hashes, complete
measurements, and token accounting. With no experiment caches it reports that
explicitly; `--require-artifacts` makes absent evidence an error. Optional
`--check-report` only reads a local PDF when explicitly requested.

These commands never perform LLM inference, download data, refit models, or
generate report files. The old `--live` reproduction flag is rejected. Explicit
`scripts/download_benchmarks.py` downloads pinned public files into `data/raw`;
no personal Hugging Face cache is needed. `scripts/restore_traces.py` can restore
missing historical files from the private local legacy archive. Docker replay
uses the pinned evaluator with no network or project-directory mount.

To export or inspect the controlled experiment and current source/tests:

```bash
python scripts/export_project_bundle.py
python scripts/export_project_bundle.py --verify artifacts/controlled_project_bundle.zip
```

The bundle includes the complete controlled traces, checkpoints, frozen source
versions, public MBPP fixtures, and source/tests. A checksum manifest covers
every entry. Configured credentials/endpoints are checked recursively inside
nested archives. Private configuration, Git metadata, reports, and historical
archives containing service metadata are excluded. Existing bundles are never
overwritten; choose another `--output` path for a new version. Nothing is published.
Extract into a separate directory, install dependencies, and run
`python scripts/validate_artifacts.py --require-artifacts` there to verify it.

The original 84-artifact experiments used the archived runtime with two-second
test limits. Public-image replay uses ten seconds after reference calibration;
all scores match. New live runs record their explicit grader timeout.

## Probability surrogate development

The newer experimental predictor uses a residual directed GAT, full semantic
prompt vectors, and binary log loss to output bounded success probabilities.
The full-source nested task-grouped development study covers 5,889 workflows
across 233 previously exposed tasks. Selected GAT R² is 0.260; Brier error is
0.166 versus 0.197 for a cost/size classifier. No-edge and pooled-node controls
perform almost identically. These source-model labels do not establish Qwen
calibration or a graph-structure advantage. See `EXPERIMENTS.md` for scope.

```bash
# New directory required; requests public-text embeddings, then trains locally:
python scripts/benchmark_probabilities.py --output artifacts/new_probability_study
# Verify the existing frozen development study; replay is entirely offline:
python scripts/verify_probabilities.py --replay
```

`load_probability_surrogate(Path("artifacts/probability_development_v1"))`, from
`topoflow.predictor.probability_surrogate`, loads the three selected models for
the existing search interface. Cached public texts work offline. Unseen text
requires an explicitly supplied strict 1024-dimensional `SemanticEmbedder`;
hash fallback is rejected. The deployed ensemble differs from the single-fold
models assessed in cross-validation. Use frozen per-fold predictions for those
metrics, rather than rescoring source rows with an ensemble trained on them.
No live workflow generation or report writing occurs in these commands.

## Frozen Qwen transfer evaluation

`results/qwen_probability_transfer_v1/` contains the completed prospective study:
six previously unused project task IDs, four workflow designs, and two repeats
(48 workflows, 192 agent calls). All 231 independent oracle
assertions pass their references, and 12 incorrect implementations are rejected.
The public contracts explicitly extend the original tasks; their scores are
separate from original MBPP benchmark scores. This is a curated stress cohort.

GAT, no-edge GAT, pooled-node, task-only, and cost-model probabilities are frozen
before inference. Whole-test success is the binary probability target; partial
test agreement is secondary. The initial token cap is 220,000. Additional
allowance requires explicit authorization and an audit record; frozen plans,
checkpoints, rankings, and generation settings remain unchanged.

All 48 measurements completed using 250,214 tokens under the user-approved
350,000-token extension. Frozen GAT top-1 quality is 0.833 versus 1.0 for direct
execution and 0.875 for random selection. No-edge and pooled models match GAT's
top-1 result. All six failures are final responses that reach the completion
limit without parseable code. This does not establish a useful Qwen selection
advantage; see `EXPERIMENTS.md` for probability metrics and limitations.

```bash
# Audit references and freeze predictions; no workflow generation:
python scripts/qwen_transfer.py
# Run/resume the original frozen schedule within its initial allowance:
python scripts/qwen_transfer.py --run
# Verify frozen predictions during collection, entirely offline:
python scripts/verify_qwen_transfer.py --frozen-only
# After all planned measurements finish, verify and replay saved code:
python scripts/verify_qwen_transfer.py --replay
```

`scripts/analyze_qwen_transfer.py` adds separate exploratory calibration and
task-level uncertainty diagnostics after completion. Default artifact validation
includes completed probability and Qwen transfer studies automatically. During
collection it checks the frozen Qwen inputs and explicitly flags the measurement
matrix as incomplete.

`scripts/prepare_qwen_development.py` prepares a separate, provenance-bound
dataset of 48 binary trials and 24 repeated-input means for future development.
It fits no model and preserves the frozen evaluation. All six inspected task IDs
must stay out of future fresh holdouts. Failure diagnostics are outcomes and
must never be used as pre-execution predictor features.

## Target calibration and budget development

The inspected Qwen cohort now has nested task-grouped calibration studies in
`artifacts/qwen_calibration_development_v1/` and
`artifacts/qwen_budget_calibration_development_v2/`. Every assessment task is
excluded from both fitting and inner hyperparameter selection. Pre-execution
features include public prompt sizes, graph structure, configured completion
caps, and estimated context pressure; generated outputs and actual usage are
excluded. No-edge/pooled, runner-only, target prevalence, and workflow-prior
controls are included. Full-development fits are separate from assessment fits.

`results/qwen_final_budget_development_v1/` holds 24 matched final-agent calls at
2,048 tokens, conditioned on the original upstream responses. Success improves
from 21/24 to 22/24, using 39,446 new-call tokens. The original 48-run evaluation
is unchanged. These are development interventions, not independent new tasks.

On the paired-cap data, GNN plus runner calibration reduces Brier error from
0.134 to 0.107, but the target prevalence prior does better (0.099), and GNN log
loss worsens. This is not a validated deployment improvement or graph advantage.

```bash
# Offline development fits; each output directory must be new:
python scripts/benchmark_qwen_calibration.py --output artifacts/new_calibration
python scripts/benchmark_qwen_calibration.py --paired-budget --output artifacts/new_budget_calibration
# Verify nested fits, frozen inputs, and all paired program artifacts offline:
python scripts/verify_qwen_development.py --replay
```

Only the recorded model/runner and final caps are supported. Two caps do not
establish an arbitrary budget-response curve. Existing tasks remain excluded
from future fresh tests, and fitted models are experimental development artifacts.

## Reliable delivery and broader target training

A versioned final-output study fixed the observed delivery failures. Requiring
raw Python failed its strict grammar on all 24 cached contexts because Qwen
returned fences. Requiring exactly one Python code block then passed format
and executable assertions on 24/24, versus 21/24 under the original prompt.
These are conditional final-call comparisons on inspected development tasks;
all original outputs and failed protocol results remain preserved. The two
studies used 63,674 new tokens combined.

A separate audited cohort contains 12 previously unused tasks, with 303
assertions and 24 rejected mutants. Task groups were fixed as six training,
two validation, and four reserved evaluation tasks. Across four workflow designs,
normal-cap execution passed 32/32; paired final calls at cap 128 passed 5/32.
This collection used 126,187 tokens and made no reserved-task calls. Low-cap
conditions share baseline prefixes and measure constrained delivery.

Target adapters use 72 training conditions from 12 task groups (including six
previously inspected auxiliary groups) and 16 validation conditions from two
other groups. Source GNN weights remain frozen. On validation, adding runner
features and target calibration reduces the selected GNN's Brier error from
0.292 to 0.059; a cap-only prior is still better at 0.057. Task-semantic and
no-edge controls do not establish a graph advantage. The predeclared readiness
gate failed, so the four reserved tasks remain unmeasured. These validation
results were used for model selection and are not independent test evidence.

```bash
# Read-only checks, fit reconstruction, and optional isolated artifact replay:
python scripts/verify_delivery_training.py --replay
python scripts/verify_broader_training.py --replay
```

New collectors and fitters require separate output directories and preserve
executed source archives, request fingerprints, actual token ledgers, task
partitions, strict delivery grades, and portable adapter parameters. Default
`./reproduce.sh --verify` includes the completed studies without live inference.

## Fixed-cap development pilot

Three project-authored algorithm families (constrained routes, precedence
scheduling, exact cover) passed an independent oracle audit: 125 assertions,
nine rejected mutants. Qwen then passed all 12 direct/chain/bypass/fan-in runs
at fixed cap 2048, with no format failures or final length limits. The 39 calls
used 67,493 tokens. No task shows workflow-quality variation, so the predeclared
continuation gate fails; no GNN advantage or fresh-test claim follows.

The matched Qwen3-4B-Instruct-2507 Q8 comparison is complete: 3/12 successes,
12 valid final artifacts, no final length limits, and 85,242 actual tokens.
Two task families show binary workflow variation, including one among designs
with identical nodes/prompts/edge counts. Its development continuation gate
passes. Direct execution still ties the best measured binary quality on each
task (2/3 succeed), so no selection improvement or GNN advantage is established.
Six intermediate responses hit the cap; none did in the 27B reference run.
The size comparison also changes architecture/training and quantization.

```bash
python scripts/run_fixed_cap_pilot.py --replay
python scripts/run_fixed_cap_pilot.py --directory results/fixed_cap_qwen4b_pilot_v1 --replay
python scripts/compare_fixed_cap_models.py --verify
# For a separate future model, with private connection config ready:
python scripts/run_fixed_cap_pilot.py --run --model SERVED_MODEL_ID --directory results/new_model_pilot
```

The optional `--config` selects a private local config file; connection details
and keys are excluded from study manifests. Preserve the original study.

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
