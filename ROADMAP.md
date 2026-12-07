# TopoFlow — current roadmap

Updated 2026-12-05. Earlier exploratory notes are preserved in
`artifacts/roadmap_history.txt`; current measurements supersede their claims.

## Independent selector confirmation — complete; freeze for writing

The six-family confirmation completed all 48 workflows / 156 calls, using
364,782 actual tokens. All 48 artifacts replayed and all frozen predictions,
request fingerprints and policy tables verified. No uncertain calls remain and
no confirmation outcomes entered training. The predeclared five-agent-turn result:
GAT, no-edge, pooled and fixed fan-in-first policies each reach 50.0% success;
exact random averages 44.4%; direct alone reaches 33.3% using one turn.

GAT minus random is +5.56 points, with paired family-bootstrap 95% interval
[-16.67,+33.33]. Estimated policy tokens are 9,491.33 for GAT/fixed/no-edge versus
7,839.33 for random (+1,652; interval [+643.78,+2,655.33]). Confirmation screens
fail: no reliable learned-ranking or graph-message-passing benefit is established.
Results are six authored families, not a representative public benchmark. The
measured pool gives counterfactual policy costs, not actual savings. Valid finals:
48/48, no final cap/context truncations; 44 intermediate cap stops remain relevant.

Report assets are `artifacts/confirmation_assets_v1/` (four CSVs, two PDF/PNG
figure pairs); full analysis is `artifacts/confirmation_4b_analysis_v1/`.
The completion status is `artifacts/confirmation_completion_v1.json`; no tasks
remain running for this campaign. Keep development and confirmation distinct.

The report can now be completed using the frozen evidence. No more inference,
architecture tuning or task expansion is required. Remaining work is manuscript
assembly, interpretation, references/notices and author contributions. Manuscript,
reserved MBPP tasks and earlier ZIPs remain untouched; v4 excludes later supplements.

## Broader matched-Qwen data — completed

The next bounded campaign adds six authored algorithm families: affine-gap
alignment, footprint-constrained matrix chains, Steiner connection, signed
XOR-switch selection, position-constrained topological orders, and wildcard
segmentation. Independent enumeration oracles and alternative references passed
267 assertions and rejected all 12 mutants in the isolated evaluator.

All four unchanged layouts are collected twice: 48 complete workflows, at most
156 agent calls and a 600,000-token allowance. Keep all families regardless of
success, difficulty or topology variation. Generation uses the existing 4B model,
cap2048, temperature0 and delivery contract. Existing source/target predictors'
24 candidate predictions were frozen before any workflow generation; semantic
features use six new authenticated embeddings from the original embedding model.
No reserved MBPP task is used. Collection is durable in
`results/diverse_fixed_cap_4b_v1/`; audit and predictions are in
`results/diverse_fixed_cap_audit_v1/`.

The completion process replayed all 48 programs, evaluated the frozen rankings
against exact random and all fixed orders, and completed the frozen fifteen-family
nested target assessment. That assessment
retains all 96 trials / 60 distinct inputs, holds every design and repeat of a
family together, and bounds training durations to 1/5/20 epochs with the existing
prior-shrinkage choices. Maximum inner/outer fits are 2,520/180. The training plan
was frozen during collection with one attempt file already present, before its
outcome was inspected; it is not a precollection preregistration. Both this
assessment and the authored tasks remain development evidence, not a fresh
public-benchmark test. No architecture sweep is planned after these outcomes.

All 48 workflows completed (156 calls, 367,598 tokens), replayed, and the
fifteen-family assessment verified. At five planned turns GAT and no-edge reach
66.7%, exact random 57.8%, direct 40%; fixed fan-in first also reaches 66.7%.
Selection improves over random, but the graph-specific probability screen fails.
Tables and two PDF/PNG figure pairs are in `artifacts/fifteen_family_assets_v1/`.
The v4 handoff remains unchanged and excludes this later campaign. Status is available via
`python scripts/finish_diverse_campaign.py --status`. If collection pauses on an
uncertain call, the completion process stops; it never retries such calls.

## Literature-informed target training — completed

Two separate post-hoc development studies now test target-model training:

- `artifacts/target_trained_gnn_v1/`: 108 fits (four recipes, three fixed seeds,
  nine complete family holdouts), training neural weights directly on Qwen
  outcomes. Task conditioning enters before/during three message-passing layers;
  the declared final-node representation joins mean/max pooling. Every recipe
  receives the same public runner summaries, including topology summaries.
  Fixed-120-epoch GAT with ranking loss overfits: Brier 0.50848, log loss 2.94107,
  top-one success 2/9. No-edge/pooled controls also fail. Full seed results remain.
- `artifacts/target_regularized_gnn_v1/`: unchanged architectures/optimizer/seeds,
  with duration (5/20/60 epochs) and prior shrinkage selected using nested
  training-family holdouts. All 864 inner fits are represented in saved traces;
  only 9 outer models are needed because fallback skips neural fitting.
  Primary GAT chooses prevalence-only in 8/9 outer folds and five epochs with
  25% neural weight in one. Brier improves to 0.27301, log loss 0.73934, but
  prevalence is still better (0.27076 / 0.73482). Top-one success is 3/9,
  versus direct 5/9. Both studies fail their declared screens.

At five planned agent turns the nested direct-first policy matches random at
7/9 success. At nine it reaches 8/9 versus random expectation 23/27; this small
retrospective difference is mostly seeded tie ordering under prior fallback,
not evidence that message passing learned reliable topology preferences.
At thirteen both reach 8/9. No additional provider calls were used.
These are adaptations inspired by FLORA, G-Designer and GLOW, not reproductions.
The fixed-epoch result motivated the explicitly post-hoc nested safeguard;
no outer-family labels choose epochs, shrinkage, or seeds within that study.

Three tables and two PDF/PNG figures are in `artifacts/target_training_assets_v1/`.
The updated v4 export includes these studies and the preceding public 4B
follow-ups; v3 stays unchanged. The next research bottleneck is more independent
matched Qwen execution families and repeated outcomes, not another architecture
sweep on these nine cases. Reserved tasks and the manuscript remain untouched.

## Four-day focused follow-up — completed development assessment

The v3 handoff remains an immutable fallback. The bounded follow-up is complete:

- The original 4B repeat agrees on 12/12 binary grades and 11/12 partial grades;
  36/39 agent outputs match. Route ordering is retained. All 12 artifacts replay.
- Six new authored families passed 279 oracle assertions and rejected 12 mutants.
  All 24 workflows completed: five variable families, four with differences among
  fixed-node designs, and three where a multi-agent design rescues direct execution.
  All final deliveries are valid and uncapped; 18 intermediate responses hit the cap.
  All 24 programs replay. Direct passes 3/6; the measured-pool oracle passes 6/6.
- Across nine development families, grouped frozen-score calibration fails its
  screen: GAT Brier 0.2884 versus prevalence 0.2708, top-one success 3/9 versus
  direct 5/9. A post-hoc nested kernel-head comparison also fails; semantic and
  no-edge controls remain competitive. Source GNN weights stay frozen.
- Direct-first retrospective search reaches 7/9 success at five planned agent
  turns, matching exact random ordering. At nine turns GAT remains 7/9 versus
  random expectation 23/27; at thirteen both reach the pool oracle 8/9.
  This supports validating alternatives, with no demonstrated GNN ranking benefit.
  It uses saved outcomes and test feedback, not prospective savings.

New collection cost: 117 agent calls and 251,424 tokens (repeat plus new families).
No decoder calls were needed for the subsequent assessments. Old three families
have two trials; new six have one. These are curated development cases, not an
untouched test. Calibration choices were fixed after six new outcomes were visible;
the richer head and search analyses are explicitly post-hoc. Four reserved MBPP
tasks remain unopened. No further architecture sweep is planned.

Use `artifacts/followup_assets_v1/` for three CSV tables and two PDF/PNG figures.
The detailed frozen analyses are `followup_calibration_v1`,
`followup_kernel_heads_v1`, `followup_search_v1`, and `4b_replication_analysis_v1`
under `artifacts/`. The v3 bundle predates and excludes this local supplement.
Remaining work is report interpretation, references/notices, and author review;
report files remain user-owned.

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
- Completed 156 validation-only diagnostic fits with task-only, pooled-node,
  GCN/GAT controls, train-fitted scaling, and regularization. A scaled GAT without
  task context achieves task-macro validation MSE 0.143; its matched no-edge
  control scores 0.156. These are model-selection results, not fresh test evidence.
- Audited supervision: all three training samples contain zero fixed-task,
  fixed-node pairs with different topologies. Prompt variation confounds attempts
  to isolate edge effects. See `artifacts/conditioning_supervision.json`.
- Prepared an unmeasured controlled cohort: 12 train / 4 validation / 8 test
  tasks, three topologies, two repeats, identical node prompts within each task.
  Prior sampled/trained/evaluated MBPP task IDs are excluded. The frozen plan is
  `artifacts/controlled_cohort_plan.json`, frozen before any new workflow calls.
- Implemented the controlled collector with per-agent response caching, atomic
  records, conservative campaign token reservations, isolated artifact evaluation,
  exclusive campaign locking, and source/configuration-bound resume. Validation
  requires complete training data; test execution requires frozen checkpoints,
  full candidate rankings, and hashes of all development measurements.
- All 12 training reference programs pass in the pinned evaluator. The first six
  real training workflows are saved in `results/controlled_cohort/`: five score
  1.0 and one scores 0.0, using 24 agent calls and 33,539 provider-reported tokens.
  A replay of a completed workflow uses zero provider calls and preserves its
  saved responses. Validation and reserved test workflows remain unexecuted.
- Extended the campaign allowance to 750,000 tokens with explicit user approval,
  retaining the original manifest and an allowance-change audit. Continued the
  frozen collector through a wrapper that records known empty, completion-limited
  responses as zero-quality fail-fast workflows without repeating their calls.
- Implemented the controlled training/validation pipeline and test-ranking export:
  three-seed ensembles, validation top-1 quality selection, matched and tuned
  no-edge controls, pooled/task-only models, and frozen static cost/quality priors.
  No reserved-test results are used for fitting or selection.
- Completed all 72 controlled training workflows (388,517 measured tokens).
  All 12 tasks have fixed-node topology comparisons; two tasks have differing
  topology-mean outcomes, yielding four informative comparisons among 36 pairs.
  Four known empty completion-limit failures remain zero-quality measurements
  with their original errors preserved. All four validation references pass;
  validation collection is underway.
- Completed all 24 controlled validation workflows; training plus validation used
  505,145 measured tokens. Validation has no topology-dependent outcomes, so all
  candidate models tie on top-1 quality and the predeclared MSE tie-breaker applies.
- Finished 78 fits (26 recipes, three seeds) and froze five predictor entries plus
  four simple controls for all eight test tasks. All 24 reference programs pass.
  Reserved-test collection is underway; predictor reselection is blocked.
- Reached 44 of 48 reserved-test workflows and 745,693 measured campaign tokens.
  The next call could not fit the 750,000-token allowance. The user then approved
  extending it to 850,000. All 120 frozen predictor/candidate scores replay without
  provider calls; checkpoint and development-record hashes remain unchanged.
- Completed the entire 144-workflow controlled cohort using 757,431 measured
  tokens. All frozen policies score 0.625 mean published-test agreement on the
  eight held-out tasks; every task is flat across the three topologies. The chain
  control's k=1 subsets cost 74,020 tokens versus the GAT's 92,276, with equal scores.
- Replayed all 48 held-out programs: benchmark scores match exactly. A separate
  post-hoc audit found prompt/oracle issues in all three failing test tasks:
  all versus proper divisors (295), unspecified return strings (396), and a faulty
  tuple-pair reference condition (438). Frozen labels and rankings are preserved;
  these diagnostics are not substituted into the benchmark metric.
- Project maintenance now separates manuscripts from executable verification.
  Default reproduction runs tests and read-only checks; historical source hashes
  are checked against saved versions, not the editable checkout. Controlled-policy
  recomputation writes separate outputs, and the old live-inference flag is rejected.
  A checksummed, privacy-checked controlled-data/source bundle excludes reports
  and private connection details. All 190 tests pass.
- Added three explicit repaired development contracts, 106 passing oracle
  assertions, and six rejected mutant implementations. Original benchmark
  outcomes are unchanged. No references or hidden test assertions enter prompts.
- Ran free-text (18 workflows, 32,518 tokens) and JSON-only (18 workflows, 23,264
  tokens) routing controls; both failed their predeclared reliability gate.
  Traces showed dropped requirements and copied interface text despite valid JSON.
- Added verified per-node payload transport with exact relay checks, edge-based
  visibility, fail-closed protocol errors, and cache-safe replay. Its nine-workflow
  smoke used 11,569 tokens, with 27/27 valid relays and 18/18 verbatim holder fields.
  Complete routing scores 1.0 on all three development tasks. Contract-edge removal
  causes drops of 1.0 and 0.273 on two tasks; the negative control remains unchanged.
  Reachability matches the passing policy. This is not a GNN advantage or a fresh
  test result. The single-repeat smoke is explicitly not ready for cohort freezing.
- Read-only project checks now verify all three development versions, their oracle
  gates, archived source, token ledgers, edge effects, and readiness flags. Replays
  match all 45 saved artifacts across the versions. All 197 tests pass; measured
  development usage is 67,351 tokens, within the 75,000-token allowance. The original
  experiment evidence and report files are unchanged.
- Replicated the verified-routing control in a separate response cache: another
  nine workflows, 36 calls, and 11,569 tokens reproduce the original scores.
  The combined development evidence is bound in `artifacts/routing_replication.json`.
  These deterministic repetitions are not independent task samples or GNN evidence.
- Trained 42 probabilistic residual directed GAT/pooled/task-only models on the
  full 5,889-row Coding-AF file, using full 1024-dimensional semantic text vectors,
  task-balanced binary log loss, training-only scalar normalization, and nested
  task-grouped selection. All 233 groups have historical exposure: this is
  development evidence, despite excluding each assessment task from its model.
- Selected GAT development R² is 0.260 and Brier error is 0.166, versus 0.197
  for a trained cost/size baseline and 0.224 for training prevalence. The no-edge
  and pooled controls also score approximately 0.166; task context is rejected
  by inner selection in every fold. This is not a matched improvement estimate
  over the old 500-row experiments, which use different data and partitions.
- Added bounded-probability search integration and offline checkpoint verification.
  All 58,890 saved neural predictions replay. Full-source auditing finds only
  17 fixed-task/fixed-prompt topology contrasts, six with different outcomes.
  GAT and cost each get five of those six directions right; this is exploratory.
  Tests also cover numerical ranking ties and fail-closed unseen-text embedding.
- Prepared and froze a prospective six-task source-to-Qwen stress cohort with
  48 workflows and four designs, excluding all source and earlier project IDs.
  All 231 independent assertions pass references and 12 mutants are rejected.
  All 120 frozen GAT/no-edge/pooled/task-only/cost probabilities replay offline.
  After user approval of a separately audited 350,000-token allowance, all 48
  workflows completed using 250,214 tokens. All 48 artifacts and 120 frozen
  probabilities replay. No usage is uncertain, and original inputs remain frozen.
- The fresh cohort has candidate-dependent outcomes on three of six tasks.
  GAT/no-edge/pooled top-1 quality is 0.833 versus random expectation 0.875 and
  direct/fewest-agent quality 1.0. Top-2 quality is 1.0 for both GAT and random.
  GAT Brier error is 0.151 versus no-edge 0.150 and pooled 0.136. These results
  do not establish useful zero-shot Qwen selection or graph-structure benefit.
- All six failures are completion-limited final responses without parseable code,
  rather than executable implementations failing assertions. This cohort measures
  artifact delivery under the frozen cap as well as correctness. The fixed-prompt
  review chain succeeds where bypass fails on digit permutations, but the sample
  is too small to generalize. Original scores and failure traces are retained.
- Prepared a separate target-development dataset: 48 binary trials and 24 repeated
  input means, with evidence hashes and all six IDs excluded from future fresh
  holdouts. No adaptation has been fitted. Future targets distinguish all-assertion
  success from partial test agreement; split by task, never by repeat or workflow.
- Completed nested task-grouped target calibration with frozen GNN, no-edge,
  pooled, runner-only, and smoothed-prior controls. At the original cap, GNN plus
  runner features reduces development Brier error from 0.151 to 0.134, but the
  target prevalence prior scores 0.116 and log loss does not improve. These are
  development experiments on the six inspected tasks, not new test results.
- Ran a paired final-output-cap intervention on every repeat-zero workflow input:
  24 final calls at 2,048 tokens, retaining original prompts and upstream responses.
  New calls used 39,446 tokens under a 100,000-token cap. Success rises from 21/24
  to 22/24: the sequence-counting ensemble is rescued; fence and permutation
  failures still lack parseable code. No passing input regresses. This is
  conditional development evidence on cached prefixes, not 24 new full workflows.
- Repeated nested calibration with both final caps, excluding all caps/variants of
  each assessment task from fitting and inner selection. GNN plus runner features
  scores Brier 0.107 versus its frozen score 0.134 on the same paired inputs.
  Runner-only scores 0.110, pooled plus runner 0.107, and a target prevalence prior
  0.099. GNN log loss worsens (0.448 to 0.483); no robust overall or graph-specific
  advantage is established. All paired artifacts and saved calibration fits replay.

- Completed separate delivery-contract studies: raw Python v1 failed strict
  parsing (Qwen emitted fences); single-block v2 passed 24/24 format and all
  assertions versus 21/24 original successes, with no regressions. Combined
  new usage was 63,674 tokens. Both use inspected tasks and cached prefixes.
- Audited 12 new task contracts with 303 assertions and 24 rejected mutants.
  Fixed six training, two validation, four reserved task groups before inference.
  Collected 32 full workflows and 32 paired low-cap finals: 32/32 successes at
  cap 1024 versus 5/32 at cap 128, costing 126,187 tokens. Reserved tests unopened.
- Fitted target adapters on 72 training conditions across 12 task groups, selected
  regularization using 16 validation conditions across two other groups. Frozen
  source GNN plus runner adapter improves validation Brier from 0.292 to 0.059;
  the cap-only prior scores 0.057. The predeclared GNN-task-semantic readiness
  gate fails. No GNN weight fine-tuning or independent fresh-test claim.
- Added read-only reconstruction of all new request fingerprints, costs, labels,
  training-only task PCA, 35 fitting trials, validation selection, and gate
  arithmetic, with optional isolated program replay. Reports remain untouched.

- Prepared the next fixed-cap development pilot without model inference: three
  project-authored algorithm families (fuel/coupon route cost, precedence-weighted
  tardiness, minimum-cost exact cover), 125 independently enumerated assertions,
  and nine rejected mutants. The frozen plan compares direct execution with
  three identical-node/prompt/edge-count routing designs at cap 2048. Stop gates
  require workflow variation on at least two families and low format/truncation
  failure rates before expansion. These are development families, not fresh tests.

- Completed the fixed-cap Qwen pilot: all 12 workflows pass, including three
  direct baselines, with 12 valid artifacts and no final length limits or context
  truncation. Actual usage: 67,493 tokens across 39 calls. There is no within-task
  quality variation, so the continuation gate fails and expansion on this model
  stops. A smaller-model comparison is now motivated as a separate development
  screen; only the 27B Qwen model is currently listed by the configured endpoint.

- Completed the matched local Qwen3-4B-Instruct-2507 Q8 pilot: 3/12 successes
  versus 27B's 12/12, with two task families showing binary variation and one
  showing variation among fixed-node designs. All 12 final artifacts are valid;
  zero final length limits/context truncations; six intermediate length limits.
  Actual usage 85,242 tokens across 39 completed calls, no uncertain calls.
  The original continuation gate passes, but direct execution still ties the
  best measured binary quality per task (2/3), so graph-guided selection has no
  demonstrated advantage. Replicate and seek direct-rescuing cases before
  expanding training or fitting target GNNs on these three small families.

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

The controlled cohort supplies no held-out ranking signal: all topologies tie
within each test task. It supports no GNN advantage on this cohort. Oracle and
contract defects also limit interpreting test agreement as true correctness.
The expanded source study supplies useful success-probability predictions and
within-task workflow rankings, but no established benefit from message passing.
Its fresh Qwen assessment does not establish useful target-model workflow selection:
simple direct execution wins on this small cohort. Budget-limited code delivery
accounts for all observed failures, so these are not pure algorithm-quality labels.
Further edge-optimization claims require better evaluation contracts and tasks
that expose communication-dependent outcomes.

## Deadline stabilization and remaining work

The current report scope is frozen around completed studies. The separate follow-up above is complete; no additional
model training, task expansion, or inference is needed to finish the report.
The reserved tasks remain unopened. Full source prediction and the matched
model pilot are the main evidence; calibration is supplementary development.

- Final assets: seven CSV tables and three standalone PDF/PNG figures in
  `artifacts/final_assets_v2/`, with frozen input summaries, generator source,
  checksums, and read-only table reconstruction.
- Core handoff: `artifacts/final_handoff_v3.zip`, excluding private local configs,
  manuscript, logs, and older private source/exposure snapshots. Replayable scope includes the source probability study, matched fixed-cap
  pilots, and public search/edge measurements. Private parent-plan audits remain
  excluded; other studies contribute summaries rather than full raw inputs.
- Appendix support: installed dependency versions/license declarations are in
  `artifacts/dependency_inventory_v1/`; author contributions and upstream
  code/data/model notice review need the author's confirmation.
- Future research: improve target transfer only with broader independent families
  and prospective evaluation. The completed nine-family development follow-up
  does not establish a GNN advantage.

Keep all historical studies intact. v2 supersedes the initial asset layout;
no experiment was rerun or relabeled for the deadline. The user's report files
remain untouched.

The proposal alignment follow-up is complete: original edge-edit search budgets
and all 24 single-edge removals reconstruct from 84 saved attempts. Six new CSV
tables and two PDF/PNG figures are in `artifacts/proposal_analysis_v1/`. The
subset-cost audit corrects 24 old cached-summary cells using raw costs; no grade,
selection, reference total, or original artifact is overwritten. A regression
test prevents shared repeat metadata from corrupting future collection costs.
The v3 handoff includes the public analysis and original attempt files; private
parent plans remain local. All 84 artifacts replay in the public evaluator.

## Reproducibility entry points

- `./reproduce.sh --verify`: unit tests and read-only frozen-evidence verification.
- `./reproduce.sh --analysis`: recompute controlled policies into separate outputs.
- `./reproduce.sh --replay`: isolated controlled-artifact replay without inference.
- `scripts/download_benchmarks.py`: pinned public files, workspace-local cache only.
- `Dockerfile.evaluator`: public pinned evaluation runtime.
- `scripts/replay_evaluation.py`: artifact-only correctness replay, no LLM calls.
- `scripts/export_project_bundle.py`: checksummed controlled data/source bundle,
  recursively checked for configured credentials/endpoints; excludes reports.
- `scripts/package_artifacts.py`: compatibility alias for that safe export.
- Report files are user-owned and excluded from the default maintenance workflow.
