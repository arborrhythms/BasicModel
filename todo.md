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

The [prefix bisection](doc/Testing.md#stage-5-prefix-bisection) exposed
an unavailable bind at 92 documents despite a winning score. Direct
pump shifts with the binding critic now keep trial addresses at every
order. An explicit antecedent survives publication. A mention's own
handle still earns no coreference credit.

The [full comparison](doc/Testing.md#full-epoch-with-trial-addresses)
recovered voluntary binds in both arms. With the pump on, 26/52 resolved
and 11 were correct, including 6/32 resolved and 3 correct pronouns.
Conflict was 0/4 correct. With the pump off, none of the 79 requested
mints survived writing. Require nonzero resolution and correct answers
in each family against the cost-only control before graduating.

### Assigned to Codex (Finish Item 1.0)

**Item 1.0 sign-off** · [Local-only training and ArborStudio verification](doc/Testing.md#item-10-local-only-training-and-resident-replay).
Local learning is the default. Keep twoWayPump opt-in. The CPU Stage 5 comparison
still fails with inherited bias and normalization.
Require a passing paired comparison before changing the pump default.
Keep parallel WFF and dynamic refill opt-in until the following checks pass.
The [ArborStudio re-verification (`8ad2e4223e`)](doc/Testing.md#arborstudio-re-verification-8ad2e4223e) cleared
`Salience.py:348` `float64` in `1_packed_wff` (now hitting `KeyError: torch.float64`
inside `Models.py:22595` `charge_reading`), dropped `2_mlx_brick_128` warm driver
memory ~1 GiB (`8,053.4–8,210.2 MiB`), cleared `aten.norm.ScalarOpt_dim` in
`FIRST_DIFF` (next op: 1-ULP `aten.sin.default`, `7.45e-9`), and traced `3_parity_brick`
via `--audit-frames` to `precommit.frame.0.x` (`0.00773` in Brick 0 → `0.1116`
in Brick 1 → `13.86` proposed → `0.1160` decoded). `0_mps_metal_gates` was
`19/21` (`x.double()` on MPS at `test_metal_gates.py:444` and `3/224` at `1.455e-11`
in `test_motor_journal_*`); `4_speed_fuse8` passed at `189.79 w/s` steady (`0` warm rebuilds).

- [ ] Run the graduation command and the [MLX flag matrix](test/sweep_mlx_flags.py) on ArborStudio. Require zero replay rebuilds, including the first measured brick (fixed `200 w/s` gate dropped by Alec, 2026-12-22; `192.16 w/s` steady accepted with throughput still tracked). Compare resident execution and publication at 128, 1024 and 0 MiB. Require exact place parity and verify the [ordered placement reduction](doc/Testing.md#dynamic-descent-and-opening-placement) on Metal. Use the frame audit to locate any surviving Brick 1 amplification. The first norm difference alone did not reproduce it on CPU.
- [ ] Confirm both dynamic drain policies preserve occurrence selection, support, credit and publication. Check sample 5 lane 1 on the historical trial, then compare idle work, throughput and WFF completions on matched streams.
- [ ] Pass four packed Inductor bricks at 0.35 without retention auditing, fewer than 44 cold graphs, zero warm graphs and bounded live storage (verify the local log floor on MPS after the CPU dynamic capture passed).
- [ ] Close the remaining Stage 5 publication and antecedent errors above, then confirm Stage 5 held-out scores, fresh age 1.00 reload, hub stress, placement, combined stages and the eight supported learning cells. Keep the historical autograd comparison separate. Resolve any failed gate before moving this checklist to Done.

### Assigned to Claude (Testing, Assessment & Deferred Test Hygiene)

- [x] **Attention on Cognitive State (Stage A landed on `main` at `56e070eeeb`, 2026-12-21):** [Spec](doc/plans/2026-12-20-attention-on-cognitive-state.md) — unified with Codex's rational co-origination blend (`b = 1.0, alpha = 0.0` default, `O = (1, 1)` open awareness, paired Mental Error / World Error), restored `Temporal.illuminate`, dropped the stale `proposal.percepts` clear. Verified **`342/342` CPU**, **`verify_opt_in_stages` `three-b4` cleared crash**, fresh MPS `bf16` **`age 1.00` `55.87 s` (`echo 19/19`, `Felix 10/11`)**, and `twoWayPump` **`age 1.00` `56.39 s` (`echo 19/19`, `Felix 10/11`)**. Stage B sparse $\Sigma/\Pi$ subgraph remains deferred. See [ArborStudio 56e070eeeb gate](doc/Testing.md#codex-native-scan-bounds--claude-attention-stage-a-integration--arborstudio-gate-56e070eeeb).
- [x] **Pipelined schedule removed (Alec, 2026-12-21).** `pipelinedRounds`, `laggedRounds`, `synchronousRounds`, the registered round, the round checkpoint and the `serial_loop` fixture are gone ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Dead branches removed.** `single_pump` and `synchronous_rounds` are gone from `bin/` and `test/` (1655 lines; [receipt](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21)).
- [x] **The 74 tests that used `serial_loop` are deleted** (41 passed only under the removed loop, 33 under neither; [names](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Does the pump read each word once? Answered.** No letter is read twice; a word is pushed once when read whole and once for each letter when read letter by letter, by the draw (`0a0ed5424f`). `test_38a_the_pump_reads_every_unit_whole_or_letter_by_letter` states it ([receipt](doc/Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21)).
- [x] **`Teacher` educated-student fixture for capability regressions (Alec, 2026-12-22).** `educated_student(age)` ([test/educated_student.py](test/educated_student.py)) runs `Teacher`'s course to an age of [age-chart.json](data/lessons/age-chart.json) once per source key, restores the certified checkpoint, and fails the test first with the stalled row and its score when the course falls short. The one-word echo, the two-word echo and the reading-memory head test are on it ([receipt](doc/Testing.md#educated-students-and-concrete-bugs-from-ce5b609607-claudeeducated-student-and-bugs-2026-12-22)).
- [ ] **`Teacher` stalls at age 1.50, row `Felix`, 10 of 11 *(scoped to Item 0.5)*.** A fresh CPU student reaches 1.00 in 46 s. `This is Felix.` with `What is this?` returns the empty string in every reading and four practice rounds do not move it, because the sentence leaves no sentence state for the question to read ([receipt](doc/Testing.md#educated-students-and-concrete-bugs-from-ce5b609607-claudeeducated-student-and-bugs-2026-12-22)). Deferred to Item `0.5` model aging (Alec, 2026-12-22: solve through proper teaching rather than further architectural changes).
- [ ] **Move the other capability regressions onto the fixture.** Candidates: the strict word-reading tests that fail by the draw on an untaught model (`test_looks_extend_one_head_and_commit_it_once`, `test_native_training_keeps_one_topology_until_sentence_close`), and the kept-verbal-output motor test, which needs the echo lesson's protocol and not only the student. `Teacher` has no student for a model with no grammar, and `test_reference_description` has no model at all.
- [ ] **Clean `make test`: not green.** About 275 real failures on main at `a6fb041ea0`, 102 at `996732cd89` after the cleanup rounds, 93 at `93d90eb41c` ([receipt](doc/Testing.md#educated-students-and-concrete-bugs-from-ce5b609607-claudeeducated-student-and-bugs-2026-12-22)). Open from this round: `test_81` (averaging over witnessed rows is not the fix: the base rate moves and the hidden word does not separate); the opening-transition predictor and the linear `ActivationPredictor` have no local learner; an untaught model's forced `act` paints nothing, so the kept-verbal-output test has no stroke to learn from. Two fail every time on main since its newer commits and are not investigated: `test_item14_meta_concept::test_b_alternation…` and `test_item14_unmuxed_read::test_4_a_look_slot…`. Earlier rulings in [FutureWork](doc/FutureWork.md#0-state-after-the-clean-make-test-round-claudeclean-make-test-2026-12-21).
- [x] **Seven product-to-unity questions resolved (Alec, 2026-12-22).** Updated [FormalSpec](doc/FormalSpec.md#multiplicative-product-to-unity-and-saturation-bounds): enforce a **per-product L1 exponent budget (`<= 1`)** on $\Pi$ rows with continuous `[0, 1]` activations (no discontinuous `0 → 0.1` jump or `tanh` clamp).
- [ ] **Implement `Pi4` per-product L1 exponent budget (`<= 1`) + `Articulation` ergodic init & empty-paint error (Alec, 2026-12-22).** Enforce $\sum_j \|w_{ij}\| \le 1$ on free `Pi4` (verifying Group A `9/9`, 2-stage XOR, and dense $\Sigma/\Pi$ suites). Give `Articulation` ergodic initial variance (instead of dead-zero `0.0` scores) and charge a large error for painting nothing so untaught `act` attempts are trainable.
- [x] **Deleted dead `projectOnDemand` XML flag (Alec, 2026-12-21).** Removed the unused `architecture.projectOnDemand` setting (Item `0.9`'s chooser-selected unary `project()` operator is unaffected).
- [x] **Debug hooks (Alec, 2026-12-21).** `architecture.debugTrace` names one file; [bin/DebugTrace.py](bin/DebugTrace.py) writes what the model did and leaves nothing in a `torch.compile`, `torch.export` or MLX capture graph (0 graph breaks, 0 captured operations). The `=XQZ=`, `=XQZ-fb=` and `=XCHUNK2=` prints are hooks now. Tests read the file ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [ ] **Move more tests onto the debug file.** `test_38a` reads the file now. About 25 tests still wrap `Attends.run` to see a reading; most keep the whole path object, which the file does not hold.
- [x] **Older fused Sigma/Pi removed (Alec, 2026-12-21).** `SigmaPiStack`, `Legacy.SigmaPiLayer`, `sigmaPiVersion` and direct construction of `SparsePiLDU` and `SelectedSigma` in `bin/` ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- [x] **Removed `ExtendPrototype`, `Layers.MeronymicFoldAdapter` and the old layers they held (Alec, 2026-12-21: both obsolete).** `extend()` is in the model and edge mass replaced the fold adapter; with them go `Legacy.PiLayer2`, `SigmaLayer2`, `PiLayer3`, `SigmaLayer3` and their tests.
- [x] **Deleted `sparseGraph` and `inverseSigmaPi` options (Alec, 2026-12-21).** Kept the `(true, true)` path only and removed the six legacy tests that set `inverseSigmaPi=false` (`2af206c7c6`).
- [ ] **Keep the 18 word-reading tests strict; letters-before-whole test added (`b4fac1c143`).** Do not weaken the 18 word-reading tests to accept letter-by-letter draws; new test requires letter reading to precede word reading.
- [x] **Moved uncalled legacy items into [bin/Legacy.py](bin/Legacy.py) (Alec, 2026-12-21).** `motorLayers`, `Attends._act`, `MotorNetwork.propose`/`stroke`/`project_concepts`, `Spaces.registration_loss`, and `ContractiveInvertibleLinearLayer` moved to `bin/Legacy.py` (`a56c161a9c`).
- [x] **Retired `AttentionNetwork._pending` + `test_the_loops_round_gives_the_chooser_the_tree`; kept directional contract in `test_graph_idea_homomorphism.py` (Alec, 2026-12-21).** Dropped raw unnormalized `conjunction_l1` assertion (`625ebe69db`).
- [ ] **Open issue: `MeaningAction` and its solver against the spec (Alec, 2026-12-21).** Scheduled for Item `0.9`; the PCG test stays as it is until replaced.
- [ ] **Open issue: explicit predictors beside the graph / $\Sigma/\Pi$ learner audit.** [Audit completed](doc/Testing.md#sigmapi-learner-audit-against-the-product-to-unity-spec) (`816f1e3fb8`): energy-normalized $\Sigma$ steps are already in both learners; Group A (`9/9`) passes with product-to-unity + 1-per-product exponent budget; 7 spec ambiguities flagged before changing `Pi4`.
- [x] **CLI XOR crispness.** [Measured per-input errors](doc/Testing.md#xor-exact-cli-numeric-error) with normalized local updates. Mean output MSE 1.78e-15, reconstruction MSE 0.
- [x] **Item 0.5 blockers.** `test_where_two_place.py` and `test_teacher_gate.py` pass; the `wordSurfaceCapacity 64` error is refused on the host as `SentenceTooLong` (CPU verified, MPS not rerun) ([receipts](doc/Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).
- All open bugs, test regressions, untriaged failures, intermittent defects, legacy test migrations, device quirks, fixed-seed cleanup (`313` calls), and the `19` dangling `origin/codex/*` branches are moved to [FutureWork — Deferred Bugs and Test Hygiene (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

### For Gemini to review and report to Alec (2026-12-21)

- [x] **Expectation: reconstruction, not prediction.** Documented in [FormalSpec](doc/FormalSpec.md#expectation-edge-mass-bias-and-habituation): expectation is partial-present reconstruction tied to bidirectional edge mass and the reversible reference/bias neuron, with fast habituation decay separate from learning and **disabled on sensory and motor interfaces** (Alec, 2026-12-21).
- [x] **Document "the Spiritual Problems of modern AI".** Recorded all six items in [SpiritualProblems.md](doc/SpiritualProblems.md) (Alec, 2026-12-21).
- [x] **`MeaningAction` against the spec.** Scheduled for **Item 0.9** (Alec, 2026-12-21): replace `MeaningAction` and its Householder PCG solver with a delayed-to-present $\Sigma/\Pi$ verb relation over $T-1 \to T_0$.
- [x] **Second two held-back test decisions.** (1) Approved retiring `AttentionNetwork._pending` and `test_item14_tree_read.py::test_the_loops_round_gives_the_chooser_the_tree`; (2) keep the directional cosine/separation contract in `test_graph_idea_homomorphism.py` (Alec, 2026-12-21).
- [x] **Where should the temporaries of a reading live?** Direction (Alec, 2026-12-21): STM is a small per-lane managed tree of 8 roots **outside the graph**, and MTM is the cache on LTM. Follow-up: verify `query()` operates over the MTM cache, train networks to recall LTM rather than relying only on weights, and verify [binding after full lessons](doc/Testing.md#stage-5-transaction-and-learning-checks).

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
  - Latest status (`8ad2e4223e`, [ArborStudio receipt](doc/Testing.md#arborstudio-re-verification-8ad2e4223e)): `1_packed_wff` **cleared** `Salience.py:348` `float64` (now `Models.py:22595` `charge_reading`), `2_mlx_brick_128` **PASS** (`warm_drv=8,053.4–8,210.2 MiB`, `peak_mib_max=7,328.1 MiB`, `0` warm rebuilds), `4_speed_fuse8` **PASS** (`189.79 w/s` steady, `0` warm rebuilds), `0_mps_metal_gates` `19/21` (`x.double()` on MPS + `3/224` at `1.455e-11`), `3_parity_brick` traced to `precommit.frame.0.x` (`0.00773` B0 → `0.1116` B1 → `13.86` proposed → `0.1160` decoded; `FIRST_DIFF` moved past `norm` to 1-ULP `sin` `7.45e-9`). Stage 5 full epoch (`032cd3c695`, [receipt](doc/Testing.md#full-epoch-with-trial-addresses)) hit **`26/52` resolved / `11/52` correct** on `twoWayPump=on` (including `6/3` pronouns, `0/4` conflict) vs `0/0` one-way.
  - *Resolved on `1ab7a00d71`:* `native_observer` multi-sentence overwrite ([identity_measurement.py](test/identity_measurement.py)) and `compose.silence` zero-word loophole ([Models.py](bin/Models.py)). *Resolved on `3ce2ea52e1`:* `twoWayPump` delayed reconstruction error (`ReturnPath.request`), `world_weight(beta)` gating, `focus_idea` amplitude preservation, row-level `WorldReceipts` masking (keep `twoWayPump=false` opt-in until paired Stage 5 at `--batch-size 4` passes).
  - Pre-`close-item10` MLX/Metal facts kept in scope: `BASICMODEL_MLX_CACHE_LIMIT_MIB` (`128` vs `1024` vs `0`), `BASICMODEL_MLX_WIRED_LIMIT_MIB` (re-test standalone without `KEEP_CACHES=1`), `BASICMODEL_MPS_KEEP_CACHE=1 BASICMODEL_MLX_KEEP_CACHE=0` default (`4adbb3fdb3`), `SUPERSTEP=4, EVAL_EVERY=16, LAYOUT_CAPACITY=64` defaults (`96df00d439`), `profile.log` host callers (`WhereRegistry.py:155:point_band`, `WordSurfaces.py:107:spelling_sources`, `BasicPercepts.py:2087:_codes_for`, `BasicPercepts.py:2036:subspace_bounds`, `_spelling_geometry`, `QueryWork.__init__`), and ExecuTorch 1.6.0 `mlx` delegate check ([evidence](doc/Testing.md#executorch-160-mlx-delegate-interpretation-not-mxcompile)).
  - Open bugs & test hygiene moved to [FutureWork (Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

- **0.9. [Intension/Extension Duality, Explicit `project()` (`k:k`) & Imagination](doc/plans/2026-12-21-intension-extension-duality-and-imagination.md)** *(next item after Item 1.0 closes)*:
  - [ ] Align word-tree and object-tree orders (`k:k` above flat lexical leaves) across `interpret()` / `symbolize()`; unify serial and parallel evaluation on canonical `STMChunks[IDEA]` / `STMChunks[READY]`.
  - [ ] Add explicit unary **`project()`** (`1 → 1`, `orders="k:k"`) with per-lane `(for, against)` von Neumann neighbor projection (top-`m`, no `WorldReceipts` writes, zero work on seated concepts, enabling `symbolize(project(x))` and `imagine(project(x))`).
  - [ ] Wire two-tick static-shape separate-operand descent for `graph_intersection` / `graph_union` and mereological extensions (`part`, `whole`, `overlap`, `underlap`, `complement`, `connected`, identities), plus empty-extension **Project → Imagine → Examine** with waking `alpha = 0` isolation and predicate-override conflict handling.
  - [ ] **[Online Critic, Zero `CostTape` & Full-Bandwidth Chooser](doc/plans/2026-12-21-online-critic-zero-tape-and-full-bandwidth.md):** retire `CostTape` via online 1-step $\text{TD}(0)$ (optional parameter-shaped $\text{TD}(\lambda)$ if needed), carry `lag` slots for online `network.downward` `dx` (`input_role='control'`), and remove the frozen `AttentionNetwork.encoder` trunk while preserving full `SharedEncoding` bandwidth.
  - [ ] **[MTM Identity Superposition, Summit Co-Activation, Online Type-Raising & LTM Triangulation](doc/plans/2026-12-21-mtm-identity-superposition-and-triangulation.md):** STM as per-lane 8-root tree outside the graph; MTM ($S_0$/$S_1$ cache on LTM) running at summit with Markov + $\Pi$ soft superposition, immediate online type-raising (`Alec`/`Greg` → `he`), and multi-call `query()` with next-brick LTM delivery + use-count triangulation. Also land the coupled two-timescale expectation/habituation option (on `OperatorCritic`, off on sensory/motor) and `0.1×–10×` reversible product-to-unity saturation ([FormalSpec](doc/FormalSpec.md#multiplicative-product-to-unity-and-saturation-bounds)).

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

- **0.1. 12-Hour Multimodal Synthetic-Math College Run:**
  - [ ] Execute the [12-hour multimodal synthetic-math curriculum](doc/plans/2026-12-21-item-01-multimodal-math-curriculum.md) (`sceneShape = 8×8×1`, pure local learning `noBackprop + sigmaPiCostCritic + NormalizePercepts + normalizationUnexplainedMass`, packed `B=48` `mlx-native` `Teacher` loop at current steady throughput — fixed `200 w/s` gate dropped by Alec, 2026-12-22 — strict `validation` mastery gating on every stage before advancing, multimodal synthetic math + developmental language/kindness + basic QA over a known bounded corpus).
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
