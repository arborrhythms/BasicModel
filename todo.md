# TODO

> **Keeping this file useful (Alec, 2026-09-19).** This file lists what is
> left; it is not a log. A landed item is one line with its commit hash under
> "Done"; its evidence and narrative live in the document the line links to
> ([Testing](doc/Testing.md) for receipts, the topic doc for the design). An
> item leaves the list when its exit criterion is met, not when work on it
> starts. When a spec or plan leaves residue, that residue is a line here or
> it is lost. Reconcile this file at every landing, before the commit.

> **Open bugs and test hygiene (Alec, 2026-12-20).** All open bugs, test
> regressions, untriaged failures, intermittent defects, legacy test migrations,
> and dangling branches from Items 1.0 and 0.5 have been moved to
> [FutureWork — Deferred Bugs and Test Hygiene (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

## Delegated Work Queue (2026-12-20)

Current countdown milestone: **Item 1.0** (engineering, speed, local-learning graduation & device control). Items **1.4, 1.35, 1.3, 1.25, 1.2, and 1.15** are landed on `main`.

### Host & Branch Coordination Rules

- **Baseline & branching:** Branch every task directly off `origin/main` (one task per branch).
- **Compute split:** Codex runs CPU-only sweeps (`BASICMODEL_DEVICE=cpu`, local Mac, respecting [Testing](doc/Testing.md) worker and memory caps). Antigravity owns GPU / MPS Inductor (`MODEL_COMPILE=inductor`, `bf16`) and native MLX runs on `ArborStudio.local`.
- **Delegation (Alec, 2026-12-20):** Codex owns active implementation and Item 1.0 engineering; Claude is reserved for testing, assessment, and deferred test hygiene (with Claude's in-flight `claude/attention-stage-a` regression fixes tracked until resolved).
- **Standing constraints:** No fixed random seeds, no skipped or `xfail` tests, no loosened tolerances, zero new `_concept_row_of(` calls outside `CONCEPTUAL` ([test_item135_symbol_access.py](test/test_item135_symbol_access.py)), and **never stage or delete** untracked iCloud duplicate `* 2.*` files (`bin/Spaces 2.py`, `doc/Glossary 2.md`, `test/test_item135_sigma_lanes 2.py`).

### Stage 5 — learn to reduce the forest before binding

The [paired run and bind intervention](doc/Testing.md#item-10-attachment-forest-credit-and-resident-replay-4548e0376b)
restored held-out grammar attempts in all four arms. All still scored 0/52.
Bind was legal after 132/132 pilot pushes and never chosen. Replaying four
legal binds retained four nodes and four pool reservations but produced
zero journal requests. Connect the selected identity to its kept transaction
and leaf, then teach the realized reference outcome without charging a
successful bind as an idle phase. Require nonzero resolution and correct
counts by family under voluntary choices, shared brick weights and both
pump settings. Keep twoWayPump opt-in.

### Assigned to Codex (Finish Item 1.0)

**Item 1.0 sign-off** · [Local-only training and ArborStudio verification](doc/Testing.md#item-10-local-only-training-and-resident-replay).
Local learning is the default. Keep twoWayPump opt-in. The CPU Stage 5 binding
arm resolved 0/52 held-out cases with inherited bias and normalization.
Require a passing paired comparison before changing the pump default.
Keep parallel WFF and dynamic refill opt-in until the following checks pass.
The [M2 comparison](doc/Testing.md#m2-metal-measurement) and [ArborStudio re-verification (`0c49f5c242`)](doc/Testing.md#arborstudio-re-verification-0c49f5c242) eliminated the
101-element `what.W` mismatch (Brick 1 peak dropped from `0.2586` to `4.30e-4`).
Trace the remaining B0/B1 reconstruction and stroke differences before accepting
parity. `4_speed_fuse8` measured `190.34 w/s` steady on ArborStudio (vs `196.25 w/s`
on `da4f19eef9`, `0` warm rebuilds), and
`1_packed_wff` needs Metal confirmation of explicit attachment tables.
CPU bf16 staged replay now matches both bricks exactly. Check the Metal
centroid products, warm admission, trust projection and driver peak.

- [ ] Run the graduation command and the [MLX flag matrix](test/sweep_mlx_flags.py) on ArborStudio. Require >200 steady words/s at B=48 S=4 and no replay rebuilds, including the first measured brick. Compare resident execution and publication at 128, 1024 and 0 MiB. Require exact place parity and review all numerical deltas.
- [ ] Confirm both dynamic drain policies preserve occurrence selection, support, credit and publication. Check sample 5 lane 1 on the historical trial, then compare idle work, throughput and WFF completions on matched streams.
- [ ] Pass four packed Inductor bricks at 0.35 without retention auditing, fewer than 44 cold graphs, zero warm graphs and bounded live storage.
- [ ] Confirm Stage 5 held-out scores, fresh age 1.00 reload, hub stress, placement, combined stages and the eight supported learning cells. Keep the historical autograd comparison separate. Resolve any failed gate before moving this checklist to Done.

### Assigned to Claude (Testing, Assessment & Deferred Test Hygiene)

- [x] **Attention on Cognitive State (Stage A landed on `main` at `56e070eeeb`, 2026-12-21):** [Spec](doc/plans/2026-12-20-attention-on-cognitive-state.md) — unified with Codex's rational co-origination blend (`b = 1.0, alpha = 0.0` default, `O = (1, 1)` open awareness, paired Mental Error / World Error), restored `Temporal.illuminate`, dropped the stale `proposal.percepts` clear. Verified **`342/342` CPU**, **`verify_opt_in_stages` `three-b4` cleared crash**, fresh MPS `bf16` **`age 1.00` `55.87 s` (`echo 19/19`, `Felix 10/11`)**, and `twoWayPump` **`age 1.00` `56.39 s` (`echo 19/19`, `Felix 10/11`)**. Stage B sparse $\Sigma/\Pi$ subgraph remains deferred. See [ArborStudio 56e070eeeb gate](doc/Testing.md#codex-native-scan-bounds--claude-attention-stage-a-integration--arborstudio-gate-56e070eeeb).
- [x] **Pipelined schedule removed (Alec, 2026-12-21).** `pipelinedRounds`, `laggedRounds`, `synchronousRounds`, the registered round, the round checkpoint and the `serial_loop` fixture are gone ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Dead branches removed.** `single_pump` and `synchronous_rounds` are gone from `bin/` and `test/` (1655 lines; [receipt](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21)).
- [x] **The 74 tests that used `serial_loop` are deleted** (41 passed only under the removed loop, 33 under neither; [names](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Does the pump read each word once? Answered.** No letter is read twice; a word is pushed once when read whole and once for each letter when read letter by letter, by the draw (`0a0ed5424f`). `test_38a_the_pump_reads_every_unit_whole_or_letter_by_letter` states it ([receipt](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21)).
- [ ] **Clean `make test`: not green.** 204 real failures at `bd09012195`, 75 in the complete sweep of `bba6feacea`, 73 after two more repairs. [The receipt](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21) lists each; most wait on the rulings in [FutureWork](doc/FutureWork.md#0-state-after-the-clean-make-test-round-claudeclean-make-test-2026-12-21).
- [ ] **Question: should the single pump skip unused projections?** `projectOnDemand` selected this only under the removed pipelined schedule and now selects nothing; every pump runs its whole ascent, so pumps that take no look might save work. Not timed. Flagged `QUESTION` in `bin/Models.py`.
- [x] **Debug hooks (Alec, 2026-12-21).** `architecture.debugTrace` names one file; [bin/DebugTrace.py](bin/DebugTrace.py) writes what the model did and leaves nothing in a `torch.compile`, `torch.export` or MLX capture graph (0 graph breaks, 0 captured operations). The `=XQZ=`, `=XQZ-fb=` and `=XCHUNK2=` prints are hooks now. Tests read the file ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [ ] **Move more tests onto the debug file.** `test_38a` reads the file now. About 25 tests still wrap `Attends.run` to see a reading; most keep the whole path object, which the file does not hold.
- [x] **Older fused Sigma/Pi removed (Alec, 2026-12-21).** `SigmaPiStack`, `Legacy.SigmaPiLayer`, `sigmaPiVersion` and direct construction of `SparsePiLDU` and `SelectedSigma` in `bin/` ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Removed `ExtendPrototype`, `Layers.MeronymicFoldAdapter` and the old layers they held (Alec, 2026-12-21: both obsolete).** `extend()` is in the model and edge mass replaced the fold adapter; with them go `Legacy.PiLayer2`, `SigmaLayer2`, `PiLayer3`, `SigmaLayer3` and their tests.
- [ ] **Open issue: delete the `sparseGraph` and `inverseSigmaPi` options (Alec, 2026-12-21).** Keep the (true, true) path only: remove both settings, every branch that tests either false, and the six tests that still set `inverseSigmaPi` false ([names](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21)).
- [ ] **Open issue: `MeaningAction` and its solver against the spec (Alec, 2026-12-21).** Flagged for [Gemini's review](#for-gemini-to-review-and-report-to-alec-2026-12-21); the PCG test stays as it is until resolved.
- [ ] **Open issue: explicit predictors beside the graph (Alec, 2026-12-21).** Sixteen failing tests train these modules directly; what becomes of them waits on [Gemini's review](#for-gemini-to-review-and-report-to-alec-2026-12-21).
- [x] **CLI XOR crispness.** [Measured per-input errors](doc/Testing.md#xor-exact-cli-numeric-error) with normalized local updates. Mean output MSE 1.78e-15, reconstruction MSE 0.
- [x] **Item 0.5 blockers.** `test_where_two_place.py` and `test_teacher_gate.py` pass; the `wordSurfaceCapacity 64` error is refused on the host as `SentenceTooLong` (CPU verified, MPS not rerun) ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- All open bugs, test regressions, untriaged failures, intermittent defects, legacy test migrations, device quirks, fixed-seed cleanup (`313` calls), and the `19` dangling `origin/codex/*` branches are moved to [FutureWork — Deferred Bugs and Test Hygiene (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

### For Gemini to review and report to Alec (2026-12-21)

- [ ] **Expectation: reconstruction, not prediction.** Alec: there is no network that predicts an unknown future; expectation is conditioned by the present input, so it is the reconstruction of a partial presentation, and every such module should be Sigma/Pi. Claude read each module's inputs, target and lag (2026-12-21, code reading only, nothing run); the code agrees for some and not for others:
  - *Reconstruction of the present, as Alec describes:* `ConceptExpectation` (`bin/LookForecast.py` `stage_costs`: input is this sentence's observations outside the look's extent, target is the reading inside it; no delayed tensor enters). `LookNetwork` partly: its request is formed before the look and trained on what the look returns, but its input already holds this sentence's wide-open opening.
  - *Forecast from delayed state only, nothing of the present given:* `SymbolExpectation` (`bin/SymbolField.py` `opening_transition_loss` and `replay_transitions`: input is the previous opening or the earlier end of a stored link, target is the present one) and `PerceptExpectation` (`bin/Models.py`: `forecast_percept` runs before the word's percept is computed, from earlier arrivals and an earlier opening's concepts).
  - *Neither: choosers trained by cost, with no observed target:* the Attention chooser (`bin/AttentionNetwork.py`), `MLPTransformChooser` and `OperationSelectionLayer` (`bin/Language.py`: they score grammar acts and pick the rule at the end of STM).
  - *Neither: supervised output:* the motor reader, trained against the supplied answer.
  - *Not Sigma/Pi whatever the flag:* the motor reader `SparseMotor` is a hand-built product-sum, not a Sigma/Pi stack; each `ActivationPredictor` keeps a two-value `base_rate` and a fixed cosine read; Attention keeps linear `idle_head`, `pending_gain`, `progress_menu` and the `local_cost` table; Look keeps two bias vectors; the two `Language.py` choosers keep plain parameter tables.
  - *Not settled by the reading:* whether the percept forecast runs under the default grammar; whether the opening-to-opening pair can span unrelated sentences; `SymbolField.anticipate` and `arrive` appear to have no caller.
  Review whether the two forecasts should become completions of a partial present, and what the cost-trained choosers are in this account. Alec's direction of 2026-12-21 (tie the three to edge mass, make them probabilistic, balance any AR(1) with an anticausal predictor and flag it) and Claude's thoughts are in [FutureWork](doc/FutureWork.md#expectation-as-present-reconstruction-alec-2026-12-21-for-geminis-feedback); feedback is asked there, with Alec's replies (edge mass as the expectation, habituation as a decay apart from learning, built into Sigma/Pi everywhere).
- [ ] **Ask Alec about "the Spiritual Problems of modern AI".** He has a list, including a mind that creates the future it predicts, that he wants documented.
- [ ] **`MeaningAction` against the spec.** Alec: there should be no solver; a verb turns the object at T-1 into the object at T0, so it is a relation over delayed and present nodes, trained like any Sigma/Pi over concepts and higher-order concepts. The code builds a `MeaningAction` (`bin/MeaningKernels.py`, with a Householder PCG solve for its way back) for every `change` and `modifier` operator of an embedding model (`bin/Layers.py`), and `Language.py`, `Generative.py`, `DerivationReconstruction.py`, `ChunkJournal.py` and `GrammarCheckpoint.py` read it. Resolve what the spec requires and what replaces it.
- [ ] **Second two held-back test decisions.** (1) `test_item14_tree_read.py::test_the_loops_round_gives_the_chooser_the_tree` fails because a pump reading never calls `TreeRead.node_rows`, yet `AttentionNetwork._pending` still has that read. Claude kept the test: is the tree read still meant to reach the chooser under the pump (a defect), or is it removed (delete the test and `_pending`)? (2) `test_graph_idea_homomorphism.py` asserts that the absolute difference between the code of "bicycle and airplane" and the intersection of their parts falls after placement trials; it rises (0.084 to 0.099) since the Pi request was bounded at 1 (`87574bc9d5`), while the cosine assertions pass. Alec: the conjunction is temporary, and co-activation pulls the two word-concepts together slightly. Is the absolute-difference assertion still part of the contract?
- [ ] **Where should the temporaries of a reading live?** Alec: STM is all pointers to active nodes in the graph, activated bottom-up by reading. It feels forced to create temporaries in the graph when STM already has storage for each node. Consider whether temporaries belong in STM instead and whether STM can be integrated into the graph more naturally; report the relative merits to Alec.

### Retained by Antigravity (`ArborStudio.local`, MPS Inductor & MLX)

- GPU/MPS Inductor `bf16` fullgraph gates (`B=48 S=4`, `conflicts=0`, `0` OOM, `words/s` tracking), native MLX `mlx-native` / 3-stage brick benchmarks, Sleep/WikiOracle consolidation checks on MPS, and `Teacher`/`Assessment` end-to-end training runs on MPS.

## Countdown to the full training session

Items count **down**: the next item to do has the highest number and **item 0 is the full training
session**. An item may be taken early when it does not depend on a higher-numbered one. "Done" lines
keep the numbers their items had when they landed. **Items 1.15 and above are complete and integrated
(2026-12-10); work is now at Item 1.0.** Earlier history and trimmed item details live in
[DevelopmentHistory](doc/DevelopmentHistory.md#work-recorded-in-todomd-until-2026-11-26) and
[Testing](doc/Testing.md). What is decided in direction or deferred (including bugs assigned to Claude) is in
[FutureWork](doc/FutureWork.md).

Standing rules:

- **Who builds, who reviews.** Codex builds; Claude writes the specs and reviews each landing (Alec,
  2026-09-21). Exception (Alec, 2026-11-09): Codex builds item 0.5 while Claude builds item 1.
- **Canonical STM/cognition loop (`look`, `enqueue`, `dequeue`, `apply`, `visualize`, `act` → `MotorCortex`, `remember`).**
  `look` fills the attended sensory buffer and advances `.when` with `1/8` STM recency decay; `enqueue`
  pushes it onto the decaying STM tree; `dequeue` transfers the STM root back into `CognitiveState`;
  `apply` presents STM to cognition; `visualize` projects cognition/STM top-down to sensory percepts;
  `act` reads live symbols (`CognitiveState`) via `MotorNetwork` into `MotorCortex` strokes;
  `remember` stores the STM root idea directly in `LTM` (`Ideas`) ([ModelLoop](doc/ModelLoop.md), [OperatorCatalogue](doc/OperatorCatalogue.md)).
- **C(O) is charged on the answer's length (Alec, 2026-12-07).** `minimalWFF` = `k` (0 = no length charge);
  no training run with `k > 0` has been made yet.
- **Access by symbol or percept (Alec, 2026-12-07).** `test/test_item135_symbol_access.py` ratchets down remaining accesses file by file.
- **Bounded test runs.** Default sweep runs under the 28 GiB ceiling without raising caps or omitting cases ([Testing](doc/Testing.md)).
- **Publish rule (Alec, 2026-10-11).** Repair, regression per defect, scoped measurement, commit & review, full sweep at landing, push `BasicModel` then `WikiOracle` bump with co-author trailer; every linked file exists before the sweep.
- **Claims.** No fixed random seed to pass a test; mechanism probes do not satisfy learning gates; poor wording/parse/generation results are recorded rather than tuned away.
- **Data ownership and state (Alec, 2026-12-02).** Keep data inside canonical owners as preallocated PyTorch tensors accessed via `SubSpace` views ([Componentization](doc/Componentization.md#data-ownership-and-preallocated-tensor-contract)).

### Active Items

- **1.0.** [Graduation checklist](#assigned-to-codex-finish-item-10). Move to Done after CPU and ArborStudio sign-off.
  - Latest status (`0c49f5c242`, [ArborStudio receipt](doc/Testing.md#arborstudio-re-verification-0c49f5c242)): `0_mps_metal_gates` **PASS** (`12/12`), `2_mlx_brick_128` **PASS** (`exit=0`, warm `109.36/95.33/91.41/86.48 w/s`, `drv=9,076.9–9,258.1 MiB`), `4_speed_fuse8` **`190.34 w/s` steady** (down `5.91 w/s` from `196.25` on `da4f19eef9`, `0` warm rebuilds, `reh=104.10 s`), `3_parity_brick` eliminated all 101 `what.W` diffs (remaining fp32 peak `8.77e-6` B0 / `4.30e-4` B1 in `orders.0.candidate_against`), and `1_packed_wff` still hits Dynamo guard `name '_type_table_*' is not defined` at `GraphTree.py:72`. [CPU follow-up](doc/Testing.md#item-10-attachment-forest-credit-and-resident-replay-4548e0376b) restored grammar choices but leaves Stage 5 binding open.
  - *Resolved on `1ab7a00d71`:* `native_observer` multi-sentence overwrite ([identity_measurement.py](test/identity_measurement.py)) and `compose.silence` zero-word loophole ([Models.py](bin/Models.py)). *Resolved on `3ce2ea52e1`:* `twoWayPump` delayed reconstruction error (`ReturnPath.request`), `world_weight(beta)` gating, `focus_idea` amplitude preservation, row-level `WorldReceipts` masking (keep `twoWayPump=false` opt-in until paired Stage 5 at `--batch-size 4` passes).
  - Pre-`close-item10` MLX/Metal facts kept in scope: `BASICMODEL_MLX_CACHE_LIMIT_MIB` (`128` vs `1024` vs `0`), `BASICMODEL_MLX_WIRED_LIMIT_MIB` (re-test standalone without `KEEP_CACHES=1`), `BASICMODEL_MPS_KEEP_CACHE=1 BASICMODEL_MLX_KEEP_CACHE=0` default (`4adbb3fdb3`), `SUPERSTEP=4, EVAL_EVERY=16, LAYOUT_CAPACITY=64` defaults (`96df00d439`), `profile.log` host callers (`WhereRegistry.py:155:point_band`, `WordSurfaces.py:107:spelling_sources`, `BasicPercepts.py:2087:_codes_for`, `BasicPercepts.py:2036:subspace_bounds`, `_spelling_geometry`, `QueryWork.__init__`), and ExecuTorch 1.6.0 `mlx` delegate check ([evidence](doc/Testing.md#executorch-160-mlx-delegate-interpretation-not-mxcompile)).
  - Open bugs & test hygiene moved to [FutureWork (Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

- **0.9. [Intension/Extension Duality, Explicit `project()` (`k:k`) & Imagination](doc/plans/2026-12-21-intension-extension-duality-and-imagination.md)** *(next item after Item 1.0 closes)*:
  - [ ] Align word-tree and object-tree orders (`k:k` above flat lexical leaves) across `interpret()` / `symbolize()`; unify serial and parallel evaluation on canonical `STMChunks[IDEA]` / `STMChunks[READY]`.
  - [ ] Add explicit unary **`project()`** (`1 → 1`, `orders="k:k"`) with per-lane `(for, against)` von Neumann neighbor projection (top-`m`, no `WorldReceipts` writes, zero work on seated concepts, enabling `symbolize(project(x))` and `imagine(project(x))`).
  - [ ] Wire two-tick static-shape separate-operand descent for `graph_intersection` / `graph_union` and mereological extensions (`part`, `whole`, `overlap`, `underlap`, `complement`, `connected`, identities), plus empty-extension **Project → Imagine → Examine** with waking `alpha = 0` isolation and predicate-override conflict handling.
  - [ ] **[Online Critic, Zero `CostTape` & Full-Bandwidth Chooser](doc/plans/2026-12-21-online-critic-zero-tape-and-full-bandwidth.md):** retire `CostTape` via online 1-step $\text{TD}(0)$ (optional parameter-shaped $\text{TD}(\lambda)$ if needed), carry `lag` slots for online `network.downward` `dx` (`input_role='control'`), and remove the frozen `AttentionNetwork.encoder` trunk while preserving full `SharedEncoding` bandwidth.

- **0.5. [Teach and certify childhood](doc/plans/2026-12-21-item-05-developmental-aging.md) (`0.70 → 5.00`):**
  - [ ] **One exit gate for teaching and development.** Use the same Teacher and independent Assessment throughout each of two fresh students’ progressions. Demonstrate cumulative retention through Sleep, interruption and fresh reload. Prepare the packed runner and same-student age-6 XOR assessment for Item 0.1.
  - *Scope:* purely test/assessment development, corpora, and model aging. All bug fixes (reading regression, echo, `test_corpus_checkpoint.py`, `test_assessment.py::test_probe_restores_...`, order transfer) live in [FutureWork (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).
  - **Assessment & test development:**
    - [x] Extended mental-age chart ([age-chart.json](data/lessons/age-chart.json), `44` rows `0.7–22.0`) & 31-stage multimodal battery ([AssessmentStages.py](bin/AssessmentStages.py), `Assessment.py --list-stages | --stages | --band | --stage | --modality | --split | --mnist | --mirror`) covering Piaget (`0.75–10.0`), simple analogical reasoning (`11.0`), visual PoC (local MNIST `data/MNIST/raw`, synthetic `8×8` digits/letters, Visual Blocksworld), two-stage embodied mirror self-recognition (`2.0`: digit `1` moved by familiar `act()` channels + mirror half expressing unseen motor channels), kindness/compassion (`14.5`), SSAT (`12.0–14.0`), SAT (`15.5–18.0`), and GRE (`19.5–22.0`) — see [ModelAge](doc/ModelAge.md) and [CorpusSurvey](doc/CorpusSurvey.md).
    - [x] **Multi-step reasoning & simple proofs in `SyntheticMath.py`** (`7520288f2a`): added `'number properties'`, `'multi-step reasoning'`, and `'simple proofs'` with disjoint `train`/`validation`/`test` splits and multimodal tile/collection scenes (separate from simple `A:B::C:?` analogies in `AssessmentStages.py`).
    - [ ] **Visual, embodied, kindness & exam corpora progression ([CorpusSurvey](doc/CorpusSurvey.md)):**
      - [ ] **Phase 1 — Digits & Letters (local, zero download):** `stage_training_examples`, `bounded_corpus_qa_examples`, and `Teacher.teach_assessment_stages` / `--teach-stages` wired (`7520288f2a`, strict `validation` mastery gating, `20%` spiral review, periodic checkpointing). First fresh MPS `bf16` run completed cleanly (`92.18 s`, `4.14 w/s` eager, `0` unavailable, `0/20` test baseline before mastery/packed `B=48` training); continue aging on local **MNIST** (`data/MNIST/raw`, `mnist_digits`) plus `8×8` **digits (`0–9`)** and **letters (`A–Z`)** (`digit_recognition`, `letter_recognition`).
      - [ ] **Phase 2 — Blocksworld & embodied selfhood:** Stage-1-only embodied digit-`1` training (`mirror_stage1_training_examples`, zero mirror/mark leakage, world half `x < W//2`) wired (`7520288f2a`); baseline held-out `test` recorded `0/7` on **Visual Blocksworld** + **Mirror Stage 2** (`2_phase12_local_train`, `ArborStudio.local`). Continue training and then **IPC / PlanBench Blocksworld** and **BabyAI / MiniGrid** (Apache-2.0).
      - [ ] **Phase 3 — Small-footprint visual / ImageNet-like loaders:** **dSprites** (27 MB, `.what`/`.where` factors), **Omniglot** (18 MiB, few-shot characters), **EMNIST** (535 MB compressed, digits + letters), **Shapes3D** (255 MB), **CIFAR-10** (162 MB), and **Tiny ImageNet** (248 MB, 200 classes).
      - [ ] **Phase 4 — Exams, kindness & developmental text:** **SSAT / SAT / GRE** parametric stages, **ProsocialDialog / Moral Stories / ETHICS / Social Chemistry 101** kindness & compassion corpora, **BabyLM** (10M/100M), **CogLM / CoreCognition**, **GSM8K** (MIT), and **AGIEval** (SAT). (**TIMIT** explicitly ruled out as phonological, heavyweight, and LDC-restricted.)
  - **Childhood milestones:**
    - [ ] Age `BasicModel` via `Teacher.py` / `Assessment.py` / `SyntheticMath.py` through [age-chart.json](data/lessons/age-chart.json): `1.00` echo (`EXIT=0`, MPS `bf16` `bd09012195` passed `8/8, 8/8, 19/19` and certified `1.00` after reload; stalled `10/11` on `Felix`, returning `""` × 6) → `1.50` Felix & reciprocal naming → `1.75–2.00` object permanence, 2-word sentences, noun-verb/property-object, mirror self-recognition → `2.25–5.00` properties, relations, counting, reference and longer sentences.
    - [ ] **[Grounded `context → Sleep → question` and sensory prompts](doc/plans/2026-12-21-item-05-developmental-aging.md#grounded-presentation-sensory-prompts-and-sleep-consolidation-alec-2026-12-21)** (Alec, 2026-12-21): pair `"This is Felix."` / `"What is this?"` with a real intensity object (no disembodied `"this"`), run `Sleep` / consolidation in `Teacher.py` between context and question, feed questions into `InputSpace` instead of hidden `WhatQuestion.prompt`, and calibrate `age-chart.json` against developmental psychology norms.
    - [ ] First-sight motor spelling across the full number set, longer forms, and mixed image/text banks; frozen math/staged corpus harness for model aging.

- **0.1. 12-Hour Multimodal Synthetic-Math College Run (`200 words/s`):**
  - [ ] Execute the [12-hour `200 words/s` multimodal synthetic-math curriculum](doc/plans/2026-12-21-item-01-multimodal-math-curriculum.md) (`sceneShape = 8×8×1`, pure local learning `noBackprop + sigmaPiCostCritic + NormalizePercepts + normalizationUnexplainedMass`, packed `B=48` `mlx-native` `Teacher` loop, strict `validation` mastery gating on every stage before advancing, multimodal synthetic math + developmental language/kindness + basic QA over a known bounded corpus).
  - [ ] From a fresh start, demonstrate retained progress through childhood, XOR, Piaget, analogies, kindness and the SSAT/SAT/GRE bands toward age 22.00. Preserve certified checkpoints for [personality development](doc/Personalities.md) once the older Basic mind is established.

- **0. Full Training Session:** FineWeb long run once Items 1.0, 0.5, and 0.1 exit, including the first run with `minimalWFF > 0` ([DevelopmentHistory](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd)).

### Done

- **Host boundary, first landing** (`540a9dee84`, `1647e481e3`, `24aa5b6c23`). `Environment`, look and act networks in their spaces, the break packet, and device tables for MTM and LTM relations ([receipts](doc/Testing.md#host-boundary-step-d--cold-adapter-caller-cleanup-2026-12-16)). The rest is under Item 1.0.
- **Indexed placement** (`37b7f24e41`). [CPU scaling through 8,192 rows](doc/Testing.md#placement-after-indexing).
- **Order 0–2 paired lifting & motor repeat-band overlap** (`8191978774` clean slice, `ef10a77bd3`). [Order 0–2 contrast](doc/Testing.md#order-02-paired-contrast-probe_word_objectpy); `PRELEXICAL` excluded. Explicit lessons now use seated definitions and the native motor inverse.
- **Opt-in independent sentence slots and three compose policies** (`d444ecbfb5`). [CPU receipts and remaining limits](doc/Testing.md#sentence-slots-and-registered-compose-stages-2026-12-14).
- **Compose runtime and progress feedback** (`1332356e49`). [CPU checks and profiles](doc/Testing.md#compose-runtime-and-voluntary-reading-2026-12-14) cover Sigma cache invalidation, marker and variant parity, round tensor reuse, paired field pooling and voluntary reading. Compiled variant gradients passed native fp32 checks.
- **SigmaPi exploration and compose dispatch** (`89a39755d5`, `8145aaa05a`). [CPU receipts](doc/Testing.md#sigmapi-exploration-review-and-operator-cost-2026-12-14) cover push-gated credit, certainty updates, selected-rule dispatch, grouped marker stacks and empty Pi route reuse.
- **Intension Attention, Equal L1 Budgets, Two-Channel Non-Negative Σ, `[0, 1]^d` EM Mereology & `AutocastMPS` HOP Fix** (2026-12-13; `7a23c593db`..`b9ec2c6d30`): Activation-only basic Π + `simultaneous` before `OrderFieldPi`; intension-only `LookNetwork` (`ask`/`ask_against`, retired `where`/`where_end`/`when` heads, `bias=True`); `Salience.event_band_asked` + contractive lane-swap inverse; equal Euclidean L1-ball `CandidateBudget.l1_ball` on full & indexed rows; strictly non-negative `(w⁺, w⁻)` Σ (`collapseEveryOrder=no`, `0.5 / nInput` candidate init, `damping=1e-3` CGLS); monotone `colocate` across zero; `[0, 1]^d` codes with order-preserving `em_placement_step` + Option A `CodeMereology.cross_order_codes` (`test_reading_pretraining.py`, `test_item17_look_network.py`, `probe_concept_monotonicity.py` `0` violations); PyTorch `2.15.0` `DispatchKey.AutocastMPS` HOP fallthrough (`BasicModel_dev4096.xml` `B=4` `bf16` MPS Inductor cleared all 6 bricks with `0` OOM, `conflicts=0`, `1.796 sent/s` steady).
- **Item 1.15 & Graph/Idea Split (`STM cognition interface, decaying chunks, binding-symbol MTM, extend/intend, homomorphism`)** (2026-12-10; `c31e2b2fef`, `84b37233cc`, `89424aef10`, `5daedbba12`, `6356e45e95`, `8c75637c1e`): Canonical `Ideas`/`Relations` with any-order `Ideas.order`; `DecayingSTM` ([STMWorkspace.py](bin/STMWorkspace.py)); unified refcounted `BindSymbolLinks`/`TemporaryConceptLinks` temporary concepts + pass-through symbols ([TemporaryPools.py](bin/TemporaryPools.py)) for `bind()` and novel `apply()`/`dequeue()`; live-symbol `act()` → `MotorNetwork` → `MotorCortex`; `.state`-tagged `remember()` direct to `LTM` ideas with reconstruction loss ([ValueOps.py](bin/ValueOps.py)); `WordLexicon` moved onto `ConceptualSpace` ([WordIdentity.py](bin/WordIdentity.py)) and `ReferenceLedger` extracted to [ReferenceLedger.py](bin/ReferenceLedger.py) (`MediumTermMemory` ratchet `(0, 0)`); retired `STM0`, `STM1`, `MTM0`, `MTM1`, `StagedIdeas`, `MTMPairRows`, `MTMLinks`, `CandidateGrowth`, `mtm._cache` views, `MTMRememberedBuffer`, `ObjectStore`, `AttentionNetwork.mtm_*`, temporary `Pi` compile pool, `think`, `imagine`, `next`, `pending()`; split idea-level `conjunction`/`disjunction` from graph-level `intersection`/`union` + added `extend`, `intend`, `graph_overlap`, and pre/post-placement mereology–codebook homomorphism test ([2026-12-10-graph-vs-idea-operators-and-homomorphism.md](doc/plans/2026-12-10-graph-vs-idea-operators-and-homomorphism.md), [test_graph_idea_homomorphism.py](test/test_graph_idea_homomorphism.py); `104 passed, 1 CPU-fixture failed` across 6 MPS suites and `B=8` `bf16` MPS Inductor `conflicts=0`, `0` OOM, steady `1.543 sent/s`; receipts in [Testing](doc/Testing.md)).
- **Items 1.3, 1.25 & 1.2** (2026-12-09; `5827cf4965`, `bbf948ea69`, `3fdd8670b1`): First-class `IntensionProcess` (`apply`/`process`/`unapply`/`unprocess`, `Sigma4`/`Pi4` pivot-free two-pass `.reverse()`, `SelectedSigma` piles), Order-0 single-`.when` delay isolation, `.state` wordline + serial explore/exploit, single-MLP `AttentionNetwork` + `CognitiveState`, chooser factoring (`-59.5%` params), layer-resident `candidates`, `bf16` + `max-autotune` defaults, single-loop `MotorField` answer cutover (`act.thought`/`answer_pyramid_cost` retired), and `B=8` `bf16` MPS Inductor (`0` steady breaks, `conflicts=0`, `0` OOM, steady `1.659 sent/s`; [Testing](doc/Testing.md)).
- **Item 1.35 (`Admission by consolidation, Sigma4/Pi4 & 1.4a/1.4b`)** (2026-12-09; `0cebf05b6d`, `f2c8b10a4b`, `1856d91245`, `e10ce762c3`): Retired `OrderZeroWiring`/`WiringSpace`/floating symbols/pivotless `SelectedSigma`, landed `SparsePositiveSVDLayer`/`SparsePositivePi`/`Consolidation.run_on_space`, two-contraries `Not()` reduction, and standing-order symbol access (`124 passed, 0 failed` across all 19 `test_item135_*.py` suites on `ArborStudio.local`; [Testing](doc/Testing.md)).
- **Item 1.4 (`Verbs in the field of concepts`)** (2026-12-09; `bd766c1596`, `4664cd0563`, `ab7adc88c9`): Single-loop `look`/`enqueue`/tree/`act` pipeline with compiled staged lexical vocabulary ([SentenceAttends.py](bin/SentenceAttends.py)), `<useGrammar>` removal ([Language.py](bin/Language.py)), `<requestReadStart>-5</requestReadStart>` ([model.xml](data/model.xml)), MTM+STM [Attention](doc/Attention.md), [ModelLoop](doc/ModelLoop.md), [OperatorCatalogue](doc/OperatorCatalogue.md) (`316 passed, 1 xfailed` + `38 passed`; [Testing](doc/Testing.md)).
- Items 1.6 and above are done and integrated (Alec, 2026-11-26). Their entries, and the full text of what this file held before it was trimmed, are in [DevelopmentHistory](doc/DevelopmentHistory.md#work-recorded-in-todomd-until-2026-11-26).
