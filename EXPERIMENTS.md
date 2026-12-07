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

## Controlled target-model cohort

The completed cohort uses 12 training / 4 validation / 8 test tasks, excluding
previous project task IDs. Each task has chain, fanout, and dense four-node DAGs
with identical node prompts, two repeats, and a 2,000-token per-agent completion
limit. There are 72 training, 24 validation, and 48 test workflows. The campaign
used 572 provider calls and 757,431 measured tokens. Four training workflows
produced no artifact under the fail-fast completion-limit contract; their
original errors and known usage are preserved. Uncertain calls and infrastructure
failures were never turned into quality labels.

Only two training tasks have different topology-mean outcomes; validation has
none. A fixed 26-recipe grid uses 200 epochs and ensembles seeds 7/21/42.
Selection maximizes validation top-1 test agreement, then breaks ties by
task-macro MSE. Five learned-policy entries (including matched and independently
selected no-edge controls) and four simple controls were frozen before test calls.
All 120 learned candidate predictions replay exactly from the saved checkpoints.

At k=1, all policies obtain mean published-test agreement 0.625. Every held-out
task is flat across its three topologies, so random selection and the full pool
also obtain 0.625. This cohort supplies no evidence that a GNN improves selection.

| Frozen policy | Mean test agreement | Selected measured tokens |
|---|---:|---:|
| Task-conditioned GAT ensemble | 0.625 | 92,276 |
| Matched no-edge ensemble | 0.625 | 79,824 |
| Task-only ensemble | 0.625 | 79,824 |
| Chain / edge-count control | 0.625 | 74,020 |
| Training topology prior | 0.625 | 95,560 |

The chain subset uses 19.8% fewer tokens than the GNN subset. These are
retrospective subset costs across two repeats, not a reduction in the actual
757,431-token exhaustive collection. Eight held-out tasks and two repeats limit
generalization; task holdouts concern this project, not LLM pretraining.

All 48 saved test programs replay with identical scores. Post-hoc audit of the
three failed tasks found: task 295 asks for all divisors but tests proper divisors;
task 396 leaves the required `Valid`/`Invalid` return strings unspecified; task
438's reference checks the same tuple-coordinate equality twice. Separate
counterexamples document these problems without repairing prompts, relabeling
outcomes, or selecting new models after the test run. Reported scores measure
published-test agreement rather than an unambiguous correctness oracle.

Evidence: `results/controlled_cohort/{evaluation,oracle_audit,cohort_plan}.json`,
`models/controlled_v1/`, response-level `calls/`, and `attempts/`. Use
`scripts/validate_artifacts.py --require-artifacts` for read-only verification;
use the controlled project bundle for portable reproduction without private
connection details. The manuscript is maintained separately by the user.

## Repaired-contract development and routing controls

Tasks 295/396/438 were explicitly versioned as development-only repairs: all
positive divisors including the number itself; exact `Valid`/`Invalid` strings
with empty/Unicode behavior; and reversed pairs of distinct indices with duplicate
multiplicity. Independent factor/counter formulations check the reference logic.
All 106 isolated oracle assertions pass, and six mutant implementations are
rejected. These scores must not replace or be directly compared with original
MBPP benchmark scores.

The development conditions are a full-contract broadcast chain, complete routing
of separate behavior/contract requirements, and removal of edge 1→2 carrying the
contract. Within each routed edge intervention, task text and node prompts stay
fixed. Broadcast versus routed execution intentionally changes information
visibility and is not a pure topology comparison.

| Protocol | Workflows | Tokens | Complete-routing mean | Gate |
|---|---:|---:|---:|---|
| v2 free-text handoff | 18 | 32,518 | 0.667 | Failed |
| v3 JSON instructions | 18 | 23,264 | 0.799 | Failed |
| v4 verified-payload smoke | 9 | 11,569 | 1.000 | Numerical checks pass; replication required |

Both failed versions are retained. In v3 all 54 relay objects were parseable, but
only 8 of 36 holder fields preserved their authoritative text. Some agents echoed
the generic interface instead. V4 makes the owned payload explicit in the user
request and validates exact contents before downstream execution. It does not
silently repair generated messages. Malformed transport stops collection without
creating a quality label or repeating a known charged call.

All nine v4 artifacts replay with identical scores. Its 27 relays are valid and
all 18 holder fields are verbatim. The broadcast and complete-routing conditions
each pass every test on all three tasks. After contract-edge removal, scores are
1.0 (divisors), 0.0 (string format), and 0.727 (tuple pairs). A requirement-reachability
policy with prompt-cost tie-breaking selects complete routing and matches the
passing baseline; fewest-edges selection averages 0.576. This is a by-design
information-flow control, not evidence that GNNs beat simple policies or improve
ordinary broadcast workflows. V4 has one repeat and is not a frozen fresh study.

The three versions consumed 67,351 tokens in total. Data, oracle checks, source
snapshots, and raw responses are in `results/contract_development_v{2,3,4}/`.
`scripts/verify_contract_development.py` verifies them without inference; optional
`--replay` uses only the isolated evaluator. Future holdouts must exclude all
three task IDs and all earlier project training/evaluation tasks.

## Verified-routing replication

A separate run in `results/contract_development_v4_replication/` makes another
36 recorded provider calls for nine workflows (11,569 tokens). It reproduces all
nine scores. `scripts/summarize_routing_replication.py` binds both input manifests,
plans, measurements, and calls, requiring identical generation settings and
runtime sources. The combined evidence is `artifacts/routing_replication.json`.
Complete routing and broadcast both score 1.0; contract-edge drops remain 0,
1.0, and 0.273. The original single-repeat readiness flags remain unchanged.
These are deterministic temperature-zero repeats on three development tasks,
not independent fresh tasks or proof that a GNN is necessary.

## Full-source probability approximation (development)

`artifacts/probability_development_v1/` preserves 42 fits, checkpoints, full text
embeddings, executed source, splits, selections, and row-level outer predictions.
The dataset is the pinned 5,889-row Coding-AF file (233 task groups; all labels
from `gpt-4o-mini`). Every group has appeared in earlier project work. The three
outer assessment partitions are task-disjoint from their respective fitting and
inner-validation partitions, but are not a new untouched test set. Folds also
share training data, so their results are correlated.

The separate model uses two residual directional GAT layers, mean/max pooling,
full 1024-dimensional semantic public task/node-prompt vectors, late task fusion,
and bounded probabilities. Log-scaled turn/cost normalization is fitted only
on training inputs and saved in each checkpoint. Training minimizes task-balanced
binary log loss, with no auxiliary classification loss. Inner task-macro log loss
chooses early stopping, weight decay, and task inclusion before outer prediction.
There are seven model recipes, two weight decays, and three folds. Controls include
identical-capacity no-edge GATs, pooled-node and task-only networks, train-fitted
cost/size logistic regression, and training prevalence. Both GAT selection and
pooled selection reject task context in all three folds.

| Inner-selected policy | Outer Brier error | Outer R² | Within-task concordance | Recorded-pool top-1 quality |
|---|---:|---:|---:|---:|
| Directed residual GAT | 0.1659 | 0.260 | 0.772 | 0.902 |
| No-edge GAT | 0.1659 | 0.260 | 0.770 | 0.898 |
| Pooled nodes | 0.1658 | 0.260 | 0.772 | 0.898 |
| Cost/size logistic | 0.1971 | 0.121 | 0.623 | 0.848 |
| Training prevalence | 0.2244 | -0.001 | 0.500 | 0.632 |

Brier/R² are row-weighted, with each row assessed exactly once by an excluded-task
model. Task-macro Brier gain for GAT versus cost is 0.0317, with exploratory
task-bootstrap interval [0.0264, 0.0367]. Against no-edge GAT the gain is -0.00008,
interval [-0.00056, 0.00039]. This does not establish message-passing benefit.
The old 500-row results use different samples/splits; these numbers do not isolate
the effects of data volume, embeddings, objective, or architecture individually.

There are 4,236 distinct exact workflow inputs and 139 with conflicting binary
outcomes. Recorded-pool selection collapses duplicate inputs, averages their trial
labels, and averages tied choices. Quality is mean empirical label, not the true
success probability of a newly executed candidate. Ranking concordance excludes
equal observed-quality pairs. A separate post-hoc diagnostic uses 1e-6 probability
ties so machine-precision differences cannot give task-only models spurious
within-task rankings. Primary losses, selections, and original summaries remain
unchanged; see `artifacts/probability_ranking_diagnostics_v1.json`.

Only 17 groups hold task text and node prompts fixed while changing edges; six
have different observed outcomes. Both GAT and cost order five of those six
correctly. GAT's mean absolute probability change across the 17 comparisons is
0.0028, versus 0.1605 for cost. These sparse, post-hoc observations do not establish
causal edge effects or deployment usefulness.

`scripts/verify_probabilities.py --replay` checks archived source, data/cache hashes,
task partitions, selected checkpoints, metric arithmetic, train-only normalization,
and all 58,890 saved neural predictions offline. The search adapter loads selected
fold models as an ensemble; no cross-validation metric is claimed for that
ensemble on rows some members trained on. Fresh Qwen calibration and ranking
evaluation are still required before claiming target-model approximation.

## Prospective source-to-Qwen transfer cohort (complete)

The frozen next study is `results/qwen_probability_transfer_v1/`. It excludes
every MBPP task ID in the entire source file and every earlier project cohort.
Six unused IDs (239, 245, 291, 407, 408, 463) were selected for a curated,
boundary-focused stress cohort before observing Qwen outcomes. The versioned
contracts specify constrained sequence counts, strict bitonic subsequence sums,
fence color counts, next digit permutations, deterministic smallest-pair ordering,
and contiguous maximum products. Empty inputs, duplicates, signs, exact return
types, and input mutation rules are public where applicable. These explicitly
extended contracts are not the original MBPP evaluation definitions.

Expected values come from exhaustive combinations, subsequences, assignments,
digit permutations, contiguous products, or an independent heap enumeration.
Executable references use separate dynamic programming or sorting algorithms.
All 231 assertions pass references; all 12 mutants fail. References, assertions,
and expected values stay out of agent prompts. The pinned isolated Docker grader
and fail-closed infrastructure handling are retained.

The four candidates are a two-node direct workflow, a four-node review chain,
a four-node review bypass, and a six-node proposal/vote/refinement workflow.
The chain/bypass pair keeps node prompts and public task text identical while
replacing the last incoming edge. The broader candidate pool changes size and
prompts; it does not isolate topology. Source operator templates run through
our generic message runner, with execution feedback explicitly unavailable.
This does not reproduce the AFlow tool-execution runtime. Every node receives
the full public task, unlike the earlier distributed-information control.

Each candidate is scheduled twice at temperature zero, with a 1,024-token
per-agent completion cap and reasoning disabled: 48 workflows, at most 192 calls.
The initial campaign cap is 220,000 tokens. Any authorized increase is recorded
separately without rewriting the original plan, models, rankings, or settings.
Unknown provider/evaluator failures pause collection; fully accounted empty
length-limited completions preserve their originals and receive zero quality.

All source-fold GAT, no-edge, pooled, task-only, and cost ensembles are frozen
before the first workflow call. Checkpoints, full semantic vectors, 120 candidate
probabilities, source provenance, and execution source are saved. All 120
probabilities replay offline. No calibration, fitting, or reselection uses
prospective labels. The primary target is binary all-assertions success, with
Brier/log loss and top-1/top-2 measured candidate selection. Partial test fraction
is secondary. Candidate-count comparisons have different actual token costs;
policy subset usage is reported separately from the whole collection charge.

The original collection paused at 37 complete workflows and 214,447 tokens.
The user approved the requested 350,000-token allowance on 2026-12-04. A separate
allowance record and archived resume source preserve the original 220,000-token
plan, source, generation settings, checkpoints, and rankings. The partly generated
workflow resumed from saved responses; no charged call was repeated. All 48
workflows completed using 192 calls and 250,214 measured tokens, with no uncertain
usage. All 48 artifact evaluations and 120 frozen probabilities replay exactly.
The old partial verification remains archived as historical evidence.

| Frozen policy | Binary Brier error | Binary log loss | Top-1 quality | Top-1 subset tokens |
|---|---:|---:|---:|---:|
| Directed residual GAT | 0.1510 | 0.4943 | 0.833 | 45,342 |
| No-edge GAT | 0.1495 | 0.4943 | 0.833 | 45,342 |
| Pooled nodes | 0.1358 | 0.4744 | 0.833 | 45,342 |
| Task-only | 0.1633 | 0.5102 | 1.000 | 71,462 |
| Source-fit cost logistic | 0.6108 | 1.9649 | 0.667 | 114,440 |
| Direct / fewest agents | — | — | 1.000 | 23,010 |

Top-1 quality averages binary pass rates over the two measured repeats per task.
The task-only model ties within every task; its top-1 result comes from the
predeclared seeded tie order, not learned workflow discrimination. Exact random
top-1 expectation is 0.875. Top-2 best measured quality is 1.0 for GAT, all other
policies, and exact random selection: top-2 success supplies no GNN advantage.
Direct subsets cost 49.3% fewer measured tokens than GAT subsets and have higher
quality; these are retrospective subsets, while the full 250,214-token collection
charge remains actual. All comparison data and predictions were frozen before
outcomes; no target calibration or adaptation was fitted.

Three tasks have candidate-dependent outcomes. The ensemble fails both repeats
for sequence counting (239) and fence coloring (291); review bypass fails both
repeats for digit permutations (407), where the matched review chain passes.
There is no repeat disagreement. All six failed final responses finish at their
1,024-token completion limit without a parseable Python artifact: they spend the
available output on prose analysis. The 42 submitted implementations pass every
assertion. These are artifact-delivery failures under the fixed workflow/cap,
not observed algorithmic errors in executable submissions. The original scores
are preserved, and no higher-cap retry replaces them.

GAT orders four of nine unequal-quality candidate pairs correctly (0.444
concordance), compared with no-edge/pooled 0.389 and task-only ties 0.5. Its Brier
error is only slightly below the frozen source prevalence baseline (0.1552),
while pooled nodes score better. Always predicting success has Brier error 0.125
on this cohort but worse clipped log loss (2.015), so it is not a uniformly
superior probability forecast. These results do not establish a good zero-shot
Qwen surrogate or a benefit from graph structure. Source-to-target shift includes
model, contracts, runner semantics, and completion limits; the experiment cannot
separate those causes. Only six task clusters are available, so exploratory
bootstrap intervals are unstable and do not justify population claims.

`artifacts/qwen_transfer_diagnostics_v1.json` contains calibration bins, paired
task diagnostics, exact random references, and the fixed-prompt edge comparison.
`artifacts/qwen_transfer_development_v1.json` separately preserves 48 binary trials,
24 repeated-input means, outcome failure diagnostics, and input/evaluation hashes.
This prepares inspected data for future development without fitting or rewriting
the zero-shot assessment. Future splitting must keep whole tasks together;
these six IDs are permanently excluded from a new fresh holdout. Partial test
agreement is not a binary success label, and outcome diagnostics must never enter
pre-execution predictor features. Runner/budget-aware target development and a
new frozen evaluation are needed before another deployment claim.

## Target calibration and paired output budgets (development only)

The six inspected tasks are now used only for development. The original frozen
zero-shot predictions and scores are unchanged. Calibrators use frozen source
probabilities plus ten pre-execution features: graph/prompt sizes, final indegree
and ancestor coverage, estimated context pressure relative to the configured cap,
and public reflection/code-delivery directives. No output, finish reason, actual
usage, label, task ID, or failure-audit field is a model feature. Model and runner
identity define applicability; their effects cannot be learned from one identity.

The first study uses all 24 workflow inputs, weighting their identical two trial
outcomes by two. Outer leave-one-task-out assessment holds out every workflow and
repeat for a task. Inner leave-one-task-out selection on the five remaining tasks
chooses regularization by task-macro log loss; scaling fits training rows only.
Ten fixed recipes compare target prevalence, size/topology priors, runner-only
logistic models, intercept calibration, and GNN/no-edge/pooled plus runner models.
At 1,024 tokens, GNN plus runner features reduces Brier error from 0.1510 to 0.1340,
but increases log loss from 0.4943 to 0.5444. The target prevalence prior scores
0.1162 Brier and 0.4047 log loss. Original-cap calibration does not pass the strong
baseline comparison. Artifacts: `artifacts/qwen_calibration_development_v1/`.

Because that dataset contains only one cap, it cannot identify a budget effect.
A separate intervention freezes every repeat-zero final-agent request from the
original cohort, then changes only its completion cap from 1,024 to 2,048. All
24 inputs are included, not only failures. Every original request fingerprint is
reconstructed before new calls; node prompts and original upstream messages are
identical, the evaluator/model/generation settings are retained, and the larger
cap does not trigger context truncation. The initial plan bounds new actual usage
at 100,000 tokens; baseline prompt usage plus maximum new completions is 75,155
tokens if prompt tokenization is unchanged. Actual new usage is 39,446 tokens.

The sequence-counting ensemble changes from failure to success. Fence-coloring
ensemble and digit-permutation review bypass still exhaust the larger cap without
a parseable artifact. All 21 previously passing inputs remain passing: 21/24 to
22/24 success, one improvement and no regressions. These results condition on
cached prefixes; they are not new independent full workflow executions. Original
prefix cost plus new final cost is explicitly counterfactual full-execution cost,
distinct from the actual charge for 24 new final calls. The original failures are
not overwritten. Artifacts: `results/qwen_final_budget_development_v1/`.

The second calibration study uses one matched repeat-zero observation per input
and cap, giving 48 equally weighted conditions across the same six task groups.
Both caps for an assessment task are excluded from training and inner selection.
Two additional size/cap and topology/cap priors strengthen the controls. Selection
metrics compare workflows within each fixed cap, then average across caps; the
two budgets are never collapsed into duplicate candidate IDs.

| Model on the same paired-cap assessment inputs | Brier error | Log loss | Mean top-1 quality |
|---|---:|---:|---:|
| Frozen source GNN | 0.1343 | 0.4484 | 0.833 |
| GNN + runner calibration | 0.1074 | 0.4831 | 0.833 |
| No-edge GNN + runner | 0.1076 | 0.7627 | 0.833 |
| Pooled + runner | 0.1069 | 0.4770 | 1.000 |
| Runner only | 0.1097 | 0.4636 | 1.000 |
| Target prevalence prior | 0.0989 | 0.3609 | 1.000 |

GNN plus runner has lower squared prediction error than the frozen source GNN
on these development folds, but worse log loss and unchanged top-1 selection.
Its Brier gain over runner-only is 0.0022, with an exploratory task-bootstrap
interval [-0.0028, 0.0095]. Only six correlated task clusters are available;
this does not establish a reliable GNN contribution. The constant target prior
has no within-task ranking information; its top-1 result comes from the fixed
seeded tie order, not learned discrimination. Public reflection-feature hypotheses
also follow inspected failures, so task exclusion does not remove researcher
exposure. No fresh-task generalization or overall deployment improvement is claimed.

Artifacts preserve every fold's inner selection, training-only normalization,
calibrator parameters, excluded-task predictions, source archive, and input hashes.
Full-development fits use all six groups and are saved separately; they must
never be substituted into assessment metrics. `scripts/verify_qwen_development.py`
replays all inner selections, fits, probability predictions, and metrics without
provider calls; `--replay` additionally executes all 24 paired artifacts in Docker.
Only the recorded model/runner and observed caps are represented. Default project
verification includes both completed studies and the paired budget ledger.


## Delivery-contract and broader target-training development

The strict raw-Python contract (`qwen_code_delivery_development_v1`) produced
0/24 valid raw sources: all responses used code fences. This is a protocol
failure, not a claim that all programs were algorithmically wrong. The separate
single-Python-block v2 contract produced 24/24 valid and fully passing artifacts,
versus 21/24 original successes, rescuing three failures without regression.
Only the final system prompt changed; the original 24 repeat-zero user contexts,
upstream outputs, model, cap 1024, temperature, and reasoning settings stayed
fixed. Final-only usage was 32,386 tokens (v1) and 31,288 (v2), within the
combined 80,000-token limit. The grammar choice follows inspected development
outputs; it is not a fresh evaluation. Historical grades and outputs are intact.

`broader_qwen_training_v1` fixed 12 task contracts, all excluded from the full
source and earlier cohorts. Independent references passed 303 assertions and
all 24 mutants failed at least one assertion in the pinned isolated evaluator.
These extended contracts are explicitly defined here rather than silently
substituted for original MBPP scoring. Fixed task IDs:

| Partition | Task IDs | Measured workflow/cap conditions |
|---|---|---:|
| Training | 283, 297, 300, 306, 395, 468 | 48 |
| Validation | 304, 415 | 16 |
| Reserved evaluation | 286, 296, 453, 473 | 0 |

The normal-cap run uses single-block v2 with four designs per task (direct,
review chain, review bypass, ensemble), all agent caps 1024. All 32 train and
validation workflows pass every assertion. Paired final-only calls at cap 128
pass 5/32; their original intermediate outputs are held fixed. These are
resource-constrained delivery outcomes and correlated prefix comparisons,
not independent algorithm-quality samples. The 160 completed calls used
126,187 tokens within the 400,000-token stage limit, with no uncertain calls.

`broader_qwen_training_data_v1.json` adds 24 inspected v2 delivery conditions to
48 new training conditions, giving 72 training rows in 12 task groups. Validation
has 16 rows in two different groups. No reserved-task labels or embeddings were
loaded into fitting. `broader_target_adapters_v1` uses frozen three-fold source
ensembles, ten public pre-execution runner features, and optionally four task
embedding PCA components fitted on unique training tasks only. Logistic
regularization is selected from five strengths by validation log loss per
recipe. Outcomes, actual usage, and provenance hashes are never input features.
Source GNN weights are not fine-tuned.

| Model on the 16 validation conditions | Brier error | Log loss |
|---|---:|---:|
| Frozen selected source GNN | 0.29194 | 0.85002 |
| GNN + runner target adapter | 0.05908 | 0.20971 |
| Runner target adapter | 0.05981 | 0.21301 |
| Cap-only prior | 0.05715 | 0.20658 |
| Topology/cap prior | 0.06505 | 0.24956 |
| Runner + task PCA | 0.07790 | 0.29184 |
| Task-enabled GNN + runner + task PCA | 0.07492 | 0.27522 |
| No-edge + runner + task PCA | 0.07488 | 0.27523 |
| Pooled + runner + task PCA | 0.07464 | 0.27474 |

The predeclared gate requires the task-enabled GNN/runner/semantic adapter to
beat cap, topology/cap, and runner/semantic controls on both losses. It fails.
The cap prior also beats the strongest GNN/runner adapter. Validation was used
for selection and has only two task clusters: neither its large improvement
over raw source predictions nor the tiny differences between adapters establish
fresh generalization or GNN necessity. The four reserved tasks remain unmeasured.
Future work needs audited training labels with meaningful workflow variation
at practical fixed caps before more architecture tuning or a fresh test.

`verify_delivery_training.py --replay` checks all delivery requests and executes
the 48 saved artifacts. `verify_broader_training.py --replay` reconstructs all
160 collection requests, 64 grades and costs, replays the saved programs, and
reconstructs task PCA, all 35 adapter fits, validation selection, predictions,
and the failed readiness gate. Both verify frozen executed-source archives;
current maintenance changes do not rewrite historical snapshots. Default
project verification includes read-only checks and fitting replay, with no
provider requests or report generation.


## Fixed-cap workflow-discrimination pilot — prepared, not measured

`results/fixed_cap_pilot_plan_v1/` freezes three project-authored development
contracts: fuel/coupon-constrained route cost, precedence-constrained weighted
job tardiness, and minimum-cost exact cover. Expected outputs use exhaustive
walk/order/option enumeration; references use dynamic programs. All 125
assertions pass and all nine semantic mutants are rejected in the pinned Docker
evaluator. No provider calls or outcome labels have been collected for this plan.

Each complete public task is available to every node. References, hidden tests,
and mutant code never enter agent prompts. The planned chain, bypass, and fan-in
workflows hold four nodes, their prompts/roles, and three edges fixed. A separate
single-final-node design supplies the direct baseline. Fixed cap 2048 reduces
short-output pressure but cannot rule out truncation: format validity and final
length limits will be reported separately. Planned collection is 12 workflows,
39 calls, with a 150,000-token ceiling; no collection is run by the preparation
script. Predeclared continuation requires binary workflow variation in at least
two of three families, at least 90% format-valid outputs, and at most 10% final
length-limited outputs. Failure means stop expansion, not tune against reserved
MBPP tasks. Three families cannot support independent train/test claims.

Source snapshots, fixtures, oracle checks, and the plan are preserved separately.
Use `scripts/prepare_fixed_cap_pilot.py --output results/new_fixed_cap_plan` to
audit and prepare a separate plan without live inference. Two unit tests cover
binding constraints and unchanged prompts/nodes in the edge comparisons.


### Fixed-cap Qwen pilot — complete

`results/fixed_cap_qwen_pilot_v1/` executed the frozen three-family plan on the
configured 27B Qwen model. All 12 artifacts pass every assertion; all are valid
single Python blocks, and none hits the final output cap or context limit.
Direct, chain, bypass, and fan-in tie on all three families. Thus zero families
have binary workflow variation (including zero among the fixed-node designs),
and the predeclared continuation gate fails. All 39 calls completed, consuming
67,493 actual tokens within the 150,000-token limit; none is uncertain. The three
direct calls used 2,535 tokens in total. These are development measurements,
not a new test or a GNN ranking result. The four reserved MBPP tasks remain unused.

This screen does not justify expanding training labels on the current model.
A smaller model may avoid ceiling performance, but could also produce universal
failure or formatting/truncation noise. Compare it using the same frozen tasks,
workflows, cap, temperature, and grading in a separate directory. Useful workflow
variation is a prerequisite for later predictor comparisons, not proof of GNN
benefit. Three families alone are insufficient for robust train/test evaluation.

`run_fixed_cap_pilot.py --replay` validates source archives, audited fixtures,
all 39 request/response fingerprints, costs, continuation arithmetic, and the
12 saved artifacts using isolated execution. The collector accepts a separate
private `--config` and served `--model` for comparisons, and refuses a model
override into the original study directory. Actual executed source remains
archived even when the maintenance verifier is improved. Default artifact
verification includes the completed pilot without provider calls.


### Matched local 4B pilot — complete

`results/fixed_cap_qwen4b_pilot_v1/` repeats the same frozen plan with
Qwen3-4B-Instruct-2507 Q8. It uses the unchanged tasks, graphs, system prompts,
cap 2048, temperature zero, reasoning setting, fixtures, and isolated grading.
The model was served locally through an OpenAI-compatible endpoint, with private
connection configuration kept separate from the original model and Git.

| Algorithm family | Direct | Chain | Bypass | Fan-in |
|---|---:|---:|---:|---:|
| Constrained route (41 assertions) | 41/41 | 30/41 | 30/41 | 41/41 |
| Weighted tardiness (42 assertions) | 31/42 | 2/42 | 33/42 | 33/42 |
| Minimum-cost exact cover (42 assertions) | 42/42 | 4/42 | 29/42 | 15/42 |

The reference 27B model passed every assertion on all 12 matched conditions.
The 4B model has 3/12 all-assertions successes, with two task families exhibiting
binary workflow variation, including one among fixed-node/prompt/edge-count
designs. All 12 final outputs are valid, none hits its completion cap, and no
context is truncated. Six intermediate outputs hit the completion cap (versus
zero for 27B), so intermediate generation budgets remain a limitation. A complete
final response does not establish independence from upstream budget effects.

All 39 calls completed, consuming 85,242 actual tokens within the 150,000-token
ceiling; no uncertain usage or reserved-task calls occurred. Direct calls cost
2,329 tokens combined. The unchanged continuation gate passes: two variable task
families, 100% valid final artifacts, zero final length-limit rate. This is a
**task-development screen**, separate from the still-failed earlier 27B target
adapter-readiness gate. It authorizes further task design/replication, not a
claim of reliable generalization, readiness for a fresh test, or GNN benefit.

Direct execution still ties the best observed binary quality on every task,
with 2/3 task successes; no measured alternative rescues its scheduling failure.
Graph-specific quality differences are now observable on the route task, but
one execution per design and three curated families cannot establish robust
routing effects. No GNN was fitted or evaluated on these outcomes. Future work
needs replication and additional audited families with communication that can
improve on direct execution. The model comparison also changes architecture,
training, and quantization; it does not isolate a causal parameter-count effect.

`artifacts/fixed_cap_model_comparison_v1/` binds both studies' plans, manifests,
and outcomes, preserves executed analysis source, and includes per-condition
binary/partial quality, tokens, and final/intermediate delivery diagnostics.
`compare_fixed_cap_models.py --verify` recomputes this matched comparison;
`run_fixed_cap_pilot.py --directory results/fixed_cap_qwen4b_pilot_v1 --replay`
independently reconstructs all requests, checks costs, and re-executes the 12
programs. Default read-only project verification includes both completed pilots
and the comparison. Report files remain user-owned and untouched.


## Deadline evidence freeze

No additional model outcomes are collected for the deadline handoff. The
completed studies retain their original targets, labels, source snapshots, and
scope. Four reserved target task groups remain unmeasured. Replication and new
target training are future work, not pending results required for this report.

`artifacts/final_assets_v2/` contains seven machine-readable tables, three
PDF/PNG figures, copies of the exact public summary inputs, their original file
hashes, and the executed asset-generator source. `build_final_assets.py --verify`
checks hashes and independently reconstructs all table values from the frozen
summaries. These figures add no confidence intervals or significance claims;
calibration plots explicitly identify the two validation task groups used for
selection. The model-comparison heatmap shows partial assertion fractions;
the main continuation criterion remains binary all-assertions success.

The cost table lists original transfer, paired-cap calls, both delivery studies,
broader training collection, and both fixed-cap model pilots exactly once each.
It is not a full-project token total, a latency benchmark, or realized savings.
Source model computation/training and other historical campaigns are separate.

`artifacts/final_handoff_v2.zip` packages the current source/tests, source data,
full probability study and fixed-cap pilot evidence, and the derived handoff.
Frozen supplementary summaries permit table reconstruction but not independent
replay of every historical audit or fit. Older source/exposure snapshots that
contain private defaults remain local and are excluded; original hashes are
not rewritten to conceal this limit. Package metadata and versions are provided
separately for author review of code/data/model licensing and notices. No report
files are generated, edited, or included in this bundle.


## Proposal alignment: original edge-edit search and removal analysis

`artifacts/proposal_analysis_v1/` independently reconstructs the original 84
workflow measurements across six MBPP tasks and their frozen source-only GCN
rankings. The phase-2 adapted predictor is kept separate. This is not the newer
six-task probability-transfer cohort. Each task has seven candidates and two
four-agent repeats; k values 1, 3, 5 were recorded in the original plans.

At k=3, source GCN and the entirely tied cost prior each include an oracle-best
measured candidate on all six tasks; uniform-random expected quality averages
0.950. At k=1, mean best measured quality is 0.667 (source GCN), 0.750 (cost tie
order), and 0.707 (uniform random). These small curated tasks do not establish
GNN necessity. The policy budget at k=3 is 24 agent calls per task, versus 56
for exhaustive collection. Actual reference collection used 336 calls and
317,948 tokens. Subset budgets are counterfactual accounting on measured pools;
they are not realized savings or fresh deployment quality estimates.

All 24 unique base-edge removals are measured. Positive drop means removing an
edge hurts; negative drop means removal improves the measured outcome. Task 223
has a 1.0 quality drop when edge 1→2 is removed, but source GCN ranks that edge
second, behind an edge with zero observed drop. Base executions are shared by
four removals per task; no independence or significance claim is made. The
historical timing table concerns the original hash-feature GCN and pool feature
construction, not the newer semantic GAT or embedding-service latency.

The reconstruction identified 24 differing token-cost cells in the old cached
search reports. Shared mutable metadata in in-memory repeat aggregation could
replace a repeat's cost with another repeat's cost. The new helper deep-copies
each record before assigning cost, and a regression test checks two distinct
repeat costs remain distinct. An example cached top-1 subset listed 6,284 tokens;
its preserved executions cost 3,142 and 3,693, totaling 6,835. New CSVs use raw
per-execution sums and explicitly record old/new cells. Original summaries,
reference totals, rankings, quality, and call budgets are preserved; original
private source snapshots are not rewritten.

The public projection includes graphs, frozen predictions, raw attempts, and
original file hashes, excluding private parent-plan connection settings. The
v3 handoff adds all 84 original attempt files and cached budget reports.
`build_proposal_assets.py --verify` reconstructs all six new tables; optional
public-snapshot regeneration creates new outputs. `replay_proposal_assets.py`
checks original attempt hashes and re-executes all artifacts in the public
Python evaluator with a ten-second test allowance. All 84 grades match. This
replay is separate from the original historical provider/runtime and does not
recreate training or hidden/private provenance. No new inference or report
editing is performed.


## Completed nine-family 4B development follow-up (2026-12-05)

The original three-family 4B pilot was repeated in a new directory. All 12 binary
outcomes agree; 11 partial grades and 36/39 agent outputs match. The frozen
stability screen passes, and all 12 programs replay. The repeat consumed 39 calls
and 85,295 tokens. It is within-family consistency evidence, not a fresh test.

Six additional authored algorithm families were frozen before collection:
exact-k matching, budgeted intervals, cyclic coloring, rooted directed trees,
weighted feedback removal, and toll-constrained bottleneck paths. Independent
exhaustive oracles passed 279 assertions; all 12 faulty mutants were rejected.
All 24 planned workflows completed with 78 calls and 166,129 tokens. Five families
vary by design; four vary among the same nodes/prompts with different edges.
Direct succeeds on 3/6; the candidate pool contains a success on 6/6. All final
outputs are valid and uncapped, with no context truncation. Eighteen intermediate
responses hit their cap. All 24 final programs replay in the isolated evaluator.
The frozen direct-rescue collection screen passes. These are authored development
cases with one trial per design, not representative independent benchmark results.

Frozen-score logistic calibration uses nine whole-family-held-out folds, fixed
C=0.1 and training-only normalization. Repeats/designs stay in the same fold;
old repeated inputs split their weight. Forty-eight trial rows represent 36
unique inputs. Public task/node embeddings use the original authenticated
1024-dimensional model; generated outputs and measured usage are not features.
Source weights remain frozen. The protocol was frozen during collection, after
six outcomes were already visible; it is not a precollection preregistration.
Primary GAT Brier/log loss are 0.288400/0.771654 versus training prevalence
0.270761/0.734818. Top-one GAT succeeds on 3/9 versus direct 5/9. The screen fails.

One post-hoc assessment concatenates the three frozen encoders' hidden head
representations, with semantic/runner blocks and equally treated no-edge/pooled
controls. RBF kernel ridge alpha/gamma are selected within training families by
nested family holdouts. GAT Brier/log loss are 0.270826/0.734950 versus semantic
runner 0.270760/0.734816. GAT top-one remains 3/9 versus direct 5/9. Its exploratory
screen fails. No further architecture search was performed. Input-collision
statistics are empirical in-sample diagnostics, not held-out model performance.

The post-hoc direct-first policy validates direct, then alternatives until success
or a maximum budget of 1/5/9/13 planned agent turns. Each alternative uses four
turns. The GAT calibration excludes the assessment family. Random expectations
average all six alternative permutations; all six fixed orders are also reported.
Trials are averaged within family before nine-family aggregation. At five turns,
GAT and random both reach 7/9 success. At nine turns GAT remains 7/9 versus random
23/27. At thirteen both reach the pool oracle 8/9; mean estimated tokens are
9,199.78 for GAT versus 8,331.67 for random. These are counterfactual measured-pool
costs, not actual savings. Saved outcomes are assumed valid under the simulated
order, and executable test feedback is required. The reusable controller enforces
budget reservation, duplicate suppression, direct-first order, and success stopping.

Artifacts: `results/fixed_cap_qwen4b_replication_v1/`,
`results/expanded_fixed_cap_4b_v1/`, `artifacts/followup_calibration_v1/`,
`artifacts/followup_kernel_heads_v1/`, `artifacts/followup_search_v1/`, and
`artifacts/followup_assets_v1/`. Original studies and the v3 ZIP are unchanged;
the new supplement is local and not included in that ZIP. The four reserved MBPP
tasks remain unopened. No report files are modified.


## Literature-informed target neural training (post-hoc development)

`artifacts/target_trained_gnn_v1/` freezes four recipes before fitting:
task-conditioned GAT with BCE; the same GAT with a 0.5-weight same-task pairwise
softplus loss; matched no-edge GAT; pooled-node control. Controls use the same
ranking loss and public inputs, including ten runner summaries that carry
structural information. Node/task vectors remain the original cached 1024-D
semantic features. No output text, measured usage, or labels enter features.
Task conditioning is present before and during three residual directed GAT
layers, followed by mean/max/declared-final-node pooling. Hidden width is 16,
dropout 0.1; AdamW uses learning rate 0.003 and weight decay 0.01 for 120 epochs.
The models start from scratch rather than frozen GPT-4o-mini weights.

Nine outer family holdouts and three fixed seeds (7/21/42) yield 108 fits.
Each repeated input gets one total vote; ranking pairs collapse repeats and
weight variable families equally. Ranking supervision uses binary outcomes,
not partial scores. No assessment checkpoint selection or best-seed selection
occurs. Ensemble GAT-ranking Brier/log loss are 0.50848/2.94107, with top-one
success 2/9. The BCE GAT has Brier 0.53599; no-edge 0.54224; pooled 0.47780.
These networks overfit their training groups. The screen fails. At five planned
agent turns GAT-ranking search succeeds on 6/9 versus random expectation 7/9.

A separate, explicitly post-hoc `artifacts/target_regularized_gnn_v1/` keeps
architecture, losses, optimizer and seeds unchanged. Within each outer training
set, eight inner family holdouts select duration (5/20/60 epochs) and neural
probability weight (0.25/0.5/1), alongside a zero-epoch prevalence-only fallback.
The criterion is family-macro inner log loss of the three-seed ensemble; ties
prefer less neural weight and fewer epochs. Each inner scaler and prevalence
uses only that inner training partition. All 864 inner training trajectories
are represented by saved predictions; selected outer models are refitted on
all eight outer training families, without the outer assessment labels.

Primary GAT selects fallback in eight folds and five epochs with 25% neural
weight in one. Its Brier/log loss are 0.27301/0.73934 versus prevalence
0.27076/0.73482; top-one quality is 3/9 versus direct 5/9. No-edge is
0.27605/0.74549; pooled always falls back and equals prevalence. Both declared
screens fail. At five planned turns nested GAT matches random 7/9 success;
at nine it reaches 8/9 versus random expectation 23/27. At thirteen both reach
8/9. Most decisions are seeded ties under fallback; this small retrospective
budget-nine difference does not establish a neural ranking advantage. Full
fixed-order controls and counterfactual token costs remain in the CSVs.

This responds to the literature's model-specific supervision, task conditioning
and same-task representation/ranking ideas. It does not reproduce FLORA's
512-wide reference architecture, G-Designer's topology-policy optimization, or
GLOW's instruction-tuned language encoder and contrastive framework. Sources:
https://arxiv.org/html/2503.11301v1,
https://arxiv.org/html/2410.11782v1,
https://arxiv.org/html/2512.15751v2.

Both studies reuse the same nine authored development families (48 trials,
36 distinct inputs). They follow previously inspected outcomes and supply no
new untouched-test evidence. No provider calls, embedding downloads, reserved
MBPP use, report edits or historical changes occur. Checkpoints, training traces,
source archives and manifests are retained; verification replays predictions,
fold exclusions, nested selection and derived tables without retraining all
trajectories. Assets are in `artifacts/target_training_assets_v1/`.


## Active diverse two-repeat 4B extension

The six 930001–930006 families cover affine-gap sequence alignment, local-footprint
matrix-chain optimization, undirected Steiner connection, signed-cost XOR subset
selection, position-constrained topological-order counting, and wildcard exact-k
segmentation. All are project-authored development tasks with exhaustive oracle
labels and separately implemented references. The isolated audit passed 267
assertions and rejected 12 mutants. All families remain included, with no
outcome-dependent difficulty or topology-effect filter.

Four unchanged layouts and two full repetitions give 48 workflows / at most 156
calls, capped at 600,000 actual tokens. Existing 4B model, cap2048, temperature0,
and output contract are retained. All source and target model predictions are
frozen before new generations; six new task vectors use the original authenticated
semantic service. Fixed target policies average all previously fitted fold/seed
models, all trained only on older families. Regularized policies average their
previously selected fold-specific prior/neural mixtures. No new outcomes fit or
select these predictors. Analyze all policies, all budgets and all fixed orders;
random-order expectations enumerate all six permutations. Pair saved outcomes
within each repetition, then average repetitions within family. Estimated policy
costs are counterfactual; actual collection costs are charged separately.

A fifteen-family nested target assessment is frozen during collection, with one
attempt file already present before inspecting its outcome. It retains all older
and new cases: 96 trials / 60 distinct inputs, with duplicates sharing one total
weight. Architecture, losses, optimizer and three seeds remain unchanged; the
bounded duration grid is 1/5/20 epochs following the older overfitting result.
Inner training-family validation chooses duration and prior shrinkage, including
prevalence-only fallback. Maximum fits are 2,520 inner / 180 outer. All layouts
and repeats of the held-out family stay excluded together. This remains
post-hoc authored development, not an untouched public benchmark. The primary
screens and complete controls must be assessed before claiming improvement.

Collection and its completion process run independently of chat updates. The
completion process waits for this specific campaign, replays its 48 programs,
reconstructs frozen-policy comparisons, runs the fixed expanded assessment and
verifies it. It has an eight-hour waiting deadline and stops on a recorded
collection pause; it never retries uncertain provider calls. Status is in
`artifacts/diverse_campaign_completion_v1.json`. Current source checks and earlier
evidence are verified separately while new generation remains incomplete. No
report files or reserved MBPP tasks are used, and the v4 ZIP remains unchanged.


## Completed fifteen-family results and independent confirmation

The diverse development campaign completed all 48 workflows / 156 calls,
367,598 tokens, and isolated program replay. The fifteen-family nested model
assessment verified. At five planned turns, primary GAT-ranking search reaches
0.666667 versus exact random 0.577778 and direct 0.4. The no-edge selector and
fixed fan-in-first policy both also reach 0.666667. The fixed comparator is
selected on development quality, token cost and lexicographic ties, before the
new confirmation. Consequently the random-only gain does not establish an
advantage over fixed topology choice. Primary GAT Brier/log loss are
0.243322/0.680619; no-edge is 0.240407/0.674560. Both probability controls and
the graph-specific overall screen remain unmet. Completed tables/figures are
in `artifacts/fifteen_family_assets_v1/`.

The next confirmation cohort is six newly authored algorithm families,
940001–940006, with 269 independent oracle assertions and 12 rejected mutants.
All four unchanged layouts are executed twice using the same 4B model,
temperature0, cap2048 and delivery contract; maximum 156 calls / 600,000 tokens.
All families are retained regardless of outcomes. Legacy train partition naming
is transport storage only: these outcomes never fit/select a neural model.

Checkpoint-bound current selectors deploy equal-weight averages of all fifteen
previously fitted fold mixtures, with all three seeds within each neural mixture.
This deployment ensemble is distinct from per-family out-of-fold development
predictions. A workflow-prior control is fitted only on older fifteen-family
outcomes. All predictions, the fan-in-first control and analysis plan are frozen
before new workflow generation. The primary budget is five planned agent turns;
other budgets are descriptive. Exact random controls enumerate all six orders.
Repeated outcomes are paired within run, then averaged within family. Paired
95% percentile bootstrap intervals use 20,000 resamples of six whole families,
with fixed seed 20261218. They have limited resolution with six curated families.

Point confirmation requires better success than both random and the frozen fixed
policy; stronger support requires positive lower family-bootstrap bounds for both.
A GNN-specific interpretation additionally requires a better no-edge comparison.
Report tokens and uncertainty for every main comparator; equal agent-turn ceilings
are not equal token budgets. Costs are estimates from an exhaustively measured
pool, not realized prospective-policy savings. The six families supply independent
new execution outcomes but are not a representative public benchmark. Reserved
MBPP tasks and manuscript remain untouched. The completion process only replays
and analyzes, never trains. Status: `python scripts/confirmation_analysis.py --status`.


## Final six-family independent confirmation results

The confirmation completed all 48 workflows / 156 calls for 364,782 actual tokens,
with zero uncertain calls. All 48 programs replayed, and frozen predictions and
pre-execution analysis bindings verified. No confirmation outcome fit or selected
a model. All 48 final deliveries were valid, with no final generation caps or
context truncations. Forty-four intermediate outputs reached their cap.

At the primary five-agent-turn ceiling, GAT ranking, no-edge, pooled and the
frozen development-selected fan-in-first policy all reach 0.5 success. Exact
random-order expectation is 0.444444; direct alone reaches 0.333333 using one turn.
GAT minus random is +0.055556, paired family-bootstrap 95% interval
[-0.166667,+0.333333]. GAT minus fixed/no-edge/pooled is exactly zero on each
measured family. The point-estimate, uncertainty and graph-specific screens fail.
Primary Brier/log loss are 0.235618/0.664174; workflow prior is better at
0.231690/0.656165. No reliable learned selector or message-passing gain is shown.

Mean estimated policy tokens per task/run are 9,491.33 for GAT/no-edge/pooled/fixed
and 7,839.33 for random, versus 1,111.50 for direct. GAT-minus-random cost is
+1,652 tokens, family-bootstrap interval [+643.78,+2,655.33]. The same agent-turn
ceiling does not equalize tokens; these policy costs are counterfactual estimates
from all measured layouts, not realized savings. Actual reference collection
costs are charged separately. Six authored families and two runs/layout do not
supply a representative public benchmark or high-power population inference.

The final analysis is `artifacts/confirmation_4b_analysis_v1/`; four CSVs and two
PDF/PNG figure pairs are in `artifacts/confirmation_assets_v1/`. Development and
confirmation remain separate, and all prior evidence and ZIPs are unchanged.
The experiment scope is now complete for writing the report; no more inference
or tuning is required. References/notices and author contributions remain author
tasks, and no manuscript file is edited by project maintenance.
