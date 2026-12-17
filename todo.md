# TODO

> **Keeping this file useful (Alec, 2026-09-19).** This file lists what is
> left; it is not a log. A landed item is one line with its commit hash under
> "Done"; its evidence and narrative live in the document the line links to
> ([Testing](doc/Testing.md) for receipts, the topic doc for the design). An
> item leaves the list when its exit criterion is met, not when work on it
> starts. When a spec or plan leaves residue, that residue is a line here or
> it is lost. Reconcile this file at every landing, before the commit.

> **Known bugs go under "Open issues" (Alec, 2026-12-07).** Every known bug is added there when
> it is found, by whoever finds it, and its line is removed when the bug is eradicated.

## Delegated Work Queue (2026-12-10)

Current countdown milestone: **Item 1.0** (the Item 1.1 curriculum work is now part of Item 0.5; Items **1.4, 1.35, 1.3, 1.25, 1.2, and 1.15** and Codex **X5** are landed on `main` through `11f95316e8`).

### Host & Branch Coordination Rules

- **Baseline & branching:** Branch every task directly off `origin/main` (one task per branch).
- **Compute split:** Codex runs CPU-only sweeps (`BASICMODEL_DEVICE=cpu`, local Mac, respecting [Testing](doc/Testing.md) worker and memory caps). Antigravity owns GPU / MPS Inductor (`MODEL_COMPILE=inductor`, `bf16`) runs on `ArborStudio.local`.
- **Standing constraints:** No fixed random seeds, no skipped or `xfail` tests, no loosened tolerances, zero new `_concept_row_of(` calls outside `CONCEPTUAL` ([test_item135_symbol_access.py](test/test_item135_symbol_access.py)), and **never stage or delete** untracked iCloud duplicate `* 2.*` files (`bin/Spaces 2.py`, `doc/Glossary 2.md`, `test/test_item135_sigma_lanes 2.py`).

### Assigned to Codex (Priority Queue: Item 1.0 Speed + Item 0.5 Curriculum)

1. **Item 1.0 Speed & Compiler Optimization (target: ≥ 10 sent/s on MPS `B=8` `bf16`):**
   - [ ] **[One Sigma/Pi architecture](doc/plans/2026-12-17-unified-sigma-pi.md).** Share factor learning and reverse across cognition and predictors. Specialize narrow and candidate rows by storage. Remove the remaining percept CGLS calls and CPU Pi cache rebuild.
   - [ ] **Tentative — [Local Sigma/Pi learning and one-step Bellman credit](doc/plans/2026-12-17-local-learning.md).** Retire backpropagation and the Optimizer only after verifying learning quality and reproducible end-to-end speedups.
   - **December 17 single-pump follow-up.** [Packed ascent and batched inverse learning](doc/Testing.md#packed-ascent-and-batched-inverse-learning) raised eager dispatch from 1.75 to 2.26 sentences/s at B=8. The 52 rounds took 2.345 s and the rest of the brick took 1.189 s. Both need to shrink. The [current device schedule](doc/Testing.md#device-only-choice-dispatch) supersedes eager host dispatch.
   - **Static-shape / zero-recompile Inductor regions:** Eliminate data-dependent `shape` / guard recompiles across warmup → steady bricks (including dynamic-allocation/layout guards and `LookForecast` `CheckpointError` at `B>4` plus `cprofile` late-objective gradient leak).
     - **CPU host reads, 2026-12-14.** Cached role flags survive sentence close. Tree typing and reachability use bounded tensor propagation, and paired inversion selects its solution on device. Grammar variants use masks. CPU eager still schedules nonempty work queues by shape. See [measurements and remaining reads](doc/Testing.md#item-10-host-reads-and-native-word-identities).
     - **Brick memory, December 14.** [CPU measurements](doc/Testing.md#item-10-brick-memory-and-item-11-reading-checks) show no saved tensors surviving the first two training bricks. Rematerializing Pi products lowered B=8 peak RSS through brick 1 from 8559 to 6842 MiB in separate draws. Verify MPS Inductor again. Query evidence now batches winners. Total B=8 reads and throughput still vary with the work performed.
   - **Retire in-sentence explicit promotions (closed on `main` through Part 3, 2026-12-14):**
     - **Part 1 (`8945332045`):** Whole sightings accumulate until the intersentence flush (`BasicPercepts`, `RadixLayer`, `PartSpace`); sensory Pi has no candidate rows; LTM reads and sentence close no longer mint permanent concepts; `sleep()` replays `S0` (unreinforced) and `S1` into `concept_expectation`. See [Promotion retirement part 1](doc/Testing.md#promotion-retirement-part-1).
     - **Part 2 (`cfc87d9069`):** MTM reuses its fixed symbol tail for penultimate-order `bind()` roots and top-order STM sentence presentations; seated Pi/Sigma specialize continuously via `cross_weight_gate`; `sleep()` presents LTM `S0`/`S1` through the conceptual ladder; form witnesses transfer at close; bounded `field()` pooling (`basicmodel::pool_field`) + `bf16` priority writes ([Promotion retirement part 2](doc/Testing.md#promotion-retirement-part-2)).
     - **Part 3 (residual implicit closure):** Bounded `Layer.cross_weight_gate` denominator for `fp32`/`bf16` numerical stability across uniform/zero rows, enforced `CandidateBudget.project` across Pi + Sigma after `sleep()` replay, guarded `admit_pending()` relation drain by `_open_sentence_slot is None`, and aligned `BindSymbolLinks.bind`/`allocate_concept` `forest_order` defaults. Remaining open item: ArborStudio MPS `B=4`/`B=8` verification.
   - **Monotonic codebook mereology replacing graph walks:** `6cca2861bb` landed production graded Pi/Sigma membership code reads ([CodeProjection.py](bin/CodeProjection.py), [ReferentCodes.py](bin/ReferentCodes.py), [StructureRead.py](bin/StructureRead.py), [FieldProjection.py](bin/FieldProjection.py), [Extension.py](bin/Extension.py)). [Inclusion and update measurements](doc/Testing.md#mixed-root-execution-and-inclusion-audit-2026-12-15) found lost native inclusions and invented reverse inclusions after decoding. Retain structural coordinates.
   - **Parallel STM & LTM tree execution in cognition.** [Mixed-bank CPU parity and timing](doc/Testing.md#working-and-recalled-roots) passed with ordered parameter reductions. Keep unrestricted learned-kernel batching opt-in. Verify captured-menu cost and accelerator parity before widening the default.
   - **STM root migration complete (2026-12-14).** Production and tests use the root array directly. The inverse position index is retired.
2. **Item 0.5 Curriculum & Mental Age (`0.70 → 2.00`, formerly Item 1.1) + Open Gates:**
   - **December 15 reciprocal naming branch.** [CPU measurements](doc/Testing.md#reciprocal-naming-and-saved-candidate-state-2026-12-15) on `item11-reciprocal-naming` show positive Order-0 margins and exact candidate reloads in all four cells. Upper-order contrast, voluntary answers and age 1.50 remain open.
   - **December 14 CPU checks.** Paired placement, image reconstruction, word storage and sleep replay pass. Both reciprocal naming widths, conditional speech and the intensity alternation case passed the [chooser recheck](doc/Testing.md#developmental-chooser-and-metal-recheck-2026-12-14). Check generalization beyond admitted lexical identities.
   - **Reciprocal naming.** Explicit scalar definitions and lexical review scored 11/11 both ways after reload, 0/4 on both novel controls and no novel admissions. Check transfer to new readers and the separate Felix chart row.
   - **Voluntary speech at age 1.00.** Verify the full lesson sequence on `SyntheticMath.py --through 'number names'` and `test_item135_parthood_loop.py` under `learnedLegality=true`. Branch `item11-age100-echo-and-forms` certifies `age 1.00` (`MM_early.xml`, `one word 8/8`, `recognise a form 8/8`, `test_echo_a_word_with_its_own_look 19/19`) with genuine `[look, enqueue, act, done]` traces and MPS fp32 reload parity ([Testing](doc/Testing.md#2026-12-15-item-11-age-100-voluntary-echo--form-recognition-no-reading-bypass)); integrated at `e7cd682eaa`.
   - **Piagetian curriculum via `Teacher.py` / `Assessment.py` / `SyntheticMath.py`:** Advance `BasicModel` through `age-chart.json` rungs from `0.70` toward `2.00` (`1.00` echo → `1.50` object naming & 2-word sequences → `1.75` object permanence/2-word sentences → `2.00` noun-verb / property-object / reciprocal naming) using multimodal scenes before scaling to FineWeb.

### Assigned to Claude (Testing, Verification & Small Targeted Fixes)

- **Review** (landed at `b5c18dd9cc`) [the reciprocal naming handoff](doc/plans/handoff/2026-12-15-item11-for-claude.md), including the sleep budget, upper Sigma checkpoint fields and event-band snapshot.

- **Next, in order** (Alec, 2026-12-16):
  1. **Done (integrated onto `main`):** `claude/mtm-cache-and-split-commit` + `codex/brick-device-boundary` (`ed6629f077`, `e943ce1368`).
  2. Claude runs a complete CPU `make test` on the new `main` and repairs every failure found, not only those of that branch. Start with the open points in its [receipt](doc/Testing.md#mtm-as-the-resident-cache-of-ltm-ideas-experimental-2026-12-16) and the four failures it lists on `5b1d7dce73`.

1. **Bounded CPU verification sweeps:** Run default `BASICMODEL_DEVICE=cpu make test` on integrated commits (respecting [Testing](doc/Testing.md) memory caps) and track remaining failure counts against [Testing](doc/Testing.md). (The 5 open clusters from `f91e47f95a` — XOR stopping gate under `collapseEveryOrder=no`, `Salience.above` non-finite gradient, missing sentence programs, 11 `chunk_fixtures` failures, and intension-only look failures — are resolved on `main`; see [Testing](doc/Testing.md#claude-cpu-sweep-root-cause-fixes-2026-12-14).)
2. **Host boundary:** See unified [Item 1.0 Host boundary](#active-items) and `test/probe_brick_host_boundary.py` exit gate ([CPU audit](doc/Testing.md#device-boundary-and-focused-thought-2026-12-16)).

### Retained by Antigravity (`ArborStudio.local`, MPS Inductor)

- GPU/MPS Inductor `bf16` fullgraph gates (`B=8`, `conflicts=0`, `0` OOM, `sent/s` tracking), Sleep/WikiOracle trust-set consolidation verification on MPS, and `Teacher`/`Assessment` end-to-end training runs on MPS.

### For Gemini review (2026-12-16)

**Decision (Antigravity, 2026-12-16): Keep the single brick-break packet (`0 / 1 / 0`); do NOT add a separate pre-backward sentence-break transfer.** `ViterbiCredit.py` computes per-segment and parse-tree credit purely from device tensors without Python clause objects. Keep `(positions, actions, targets, columns)`, `parse_roots`, and `(active, sound, silent)` masks on device through loss, backward, and durable memory commit; treat `_program_entries` Python clause decoding as a cold adapter materialized only at break/eval/inspection. Keep gradient, finiteness, and overflow checks before the optimizer step inside `BreakPacket`.

See [Open issues](#open-issues) and the [CPU evidence](doc/Testing.md#item-2-device-work-and-sentence-break-2026-12-16).

### For Gemini review (2026-12-14)

Training makes the compose loop stop after one operator
([measurement](doc/Testing.md#does-training-raise-sustained-speed-2026-12-14)).
After 1,545 lesson cases on `data/BasicModel_dev4096.xml`, sustained speed
rose from 1.48 to 3.58 sentences/s on CPU, compose rounds a sentence fell
from 12.0 to 1.0, no chart row improved and `recognise a form` fell from 4
of 8 to 0 of 8. The speed is bought by stopping, at the cost of the output.

Questions, with what the code says and what is not measured:

1. **Does the output error outweigh the per-round cost?** By design, yes:
   a round pays `operatorCost / attentionBudget` (`Language.round_cost`),
   the answer's error is scaled by MAX_N, above the most a path's operators
   can be charged (`SentencePath.answer_part`), and a path that takes
   nothing but `done` pays MAX_N (`SentencePath.not_trying`). One operator
   and then `done` is exactly the cheapest path that escapes `not_trying`.
   Suspected, not shown: the answer's error reaches a round's credit only
   through an answer that `act` painted (`Attends._clause_returns`), so
   while no answer is right the error is the same whatever the loop does
   and the round cost is the only term a choice can lower.
2. **Are we exploring enough?** `composeTemperature` is 1: training draws
   from the policy itself. **Flagged: no entropy or exploration term was
   found in the chooser's credit** (the files searched are listed under
   [Open issues](#open-issues)). Once the policy puts its weight on `done`, its own
   draws rarely try a longer path. Not measured: the entropy of the first
   rounds during training, and which operator the one round takes.
3. **Control, read:** an untrained model with `done` and `act` raised still
   takes 12.0 rounds a sentence and reads 1.30 sentences/s. Raising `done`
   does not shorten the loop; training does.
4. **The GPU agrees.** On MPS Inductor (max-autotune, AMP off), eight epochs
   and 4,056 cases: 1.22 to 2.89 sentences/s, 12.0 rounds to 1.0, no chart
   row gained.

**Opening experiment (2026-12-14):** Reproduced `[act, done]` collapse on `data/BasicModel_dev4096.xml` after 24 early/echo cases and addressed four credit problems on `main`: (1) retired `Attends.emission_loss`'s `single`-word `done`-forcing cross-entropy and round-0 blind `act` push on text inputs, replacing it with `Attends.silent_emission_loss` scoped strictly to pre-stroke ready rounds (`(before == 0) & ((idx > 0) | ~has_words | done)`) and turning off once `before > 0`; (2) normalized untouched `MotorCortex` noise in `Models._output_target_cost` to `2.5` L1 per byte instead of raw `torch.rand(..., 256)` (`~35×` / `4,486` REINFORCE cliff); (3) penalized silent-`done` episodes by residual `charge` and capped `length == 0` spelling non-`act` baselines at emitted silence (`scale`) in `Attends._answer_returns` so filler rules stop stealing stroke rewards; and (4) added NaN-safe Shannon entropy regularization (`SentenceCredit.chooser_entropy`, default `architecture.chooserEntropyWeight = 0.02` in `data/model.xsd` / `Language.configured_chooser_entropy_weight`).

The [full-curriculum recheck](doc/Testing.md#developmental-chooser-and-metal-recheck-2026-12-14) reproduced collapse after 515 presentations on `4fe3308b34`. Track rounds, form recognition and delayed recall alongside speed.

**Follow-up (2026-12-14, post-`5492c633ed`):** Raised `<composeTemperature>2</composeTemperature>` (`max_ratio=2.0`), limited `normalize_answer` `2 / not_trying_cost` scaling to answer `delta` alone (`illegal_operator_cost` stays `0.25`), replaced uniform `alternatives` with `log(1 - p(act))` in `silent_emission_loss`, exited outer `autocast` in `_sentence_train_step`, and merged `origin/codex/item10-operator-loop-and-stalls` (`00cce5fc3f`). A 515-case CPU diagnostic held `rounds/sent=2.000`, `failed/sent=0.000` (`[look, act, done]`, no `[act, done]` collapse or illegal-op thrashing; ad-hoc `motorTemperature` removed afterward in favor of optional `architecture.ergodic`).

## Open issues

Defects not yet closed on `main` (remove each line when its regression passes on `main`):

- **Item 1.0 receptive fields.** [Device factors and receptive fields](doc/Testing.md#device-factors-and-receptive-fields)
  reached 1.73 sentences/s at B=8 and 2.34 at S=4 B=16 on ArborStudio.
  Measure held-out learning, promotion frequency and conditioning over
  long runs before changing defaults. Each order reserves up to eight
  destinations. Design growth once these fill. The paired inverse still
  keeps a dense inverse over connected seats. Test larger promoted
  populations and Inductor capture. Named symbol and filtered percept
  reads keep their specialized paths.
- **Item 1.0 idle work.** [Packed draining](doc/Testing.md#draining-a-packed-brick-on-arborstudio)
  closes admission at the first target and lets every current sentence
  finish. MPS eager still schedules 15 idle rounds at B=4 S=4 and S=10.
  Implement device-side termination of the differentiable round and test
  gradients and the native read census. PyTorch 2.15 MPS while-loop
  predicates synchronise with the host. The 10 sentences/s B=8 goal remains open.
- **Item 2 follow-up.** `S=2 B=8` reached `0 / 1 / 0` (exit `0`, parity `0.5381516218185425`) at `acd1b77703`, and [Packed training](doc/Testing.md#item-2-packed-training-and-metal-profile-2026-12-16) on `5cc3e39ae6` retains the chosen parse on device and publishes unbound points for mixed lanes across `S=1 B=8`, `S=2 B=4`, and `S=2 B=8` (`0 / 1 / 0` on both CPU and direct MPS `bf16`). Verify typed relation and reference publication, supervised thought episodes, `test_order0_unions_alternative_percept_conjunctions` signed-lane regression, and sustained B=8 Metal training separately. The 10 sent/s target remains open (`B=8` `1.746 sent/s`, `S=4 B=16` `2.069 sent/s` with `singlePump + GraphTree + log-chart Pi`).
- **Retire per-sentence `think` and the `ask` operator** (Alec's ruling, 2026-12-17). Sentences reach LTM only through `remember()`; STM holds the last 8 sentences. Thinking is the thought loop continuing to run: the loop runs in sentences, and may generate sentences from internal state instead of returning output at once or advancing the read pointer on the input. There is no per-sentence `think` over a kept reading (`SentencePath.think` already returns early without one, `9c9ec6de75`), and a training close writes no sentence to LTM unless `remember` runs. `ask` is probably not an operator: it marks input that needs a response about the region of conceptual space the input describes. Still to design and remove: `AskLayer` in the grammar (`Language.py`), the `ask` signature and executor descriptor (`Queries.py`), its open-context handling (`Extension.py`), `BasicModel.ask`, the answer evidence keyed on `query_signature='ask'` (`Models.py`), and the per-sentence `think` path in `SentencePath`. Tests of the old loop were moved onto `remember()`/STM/recall or deleted on `claude/swap-operand-counts`. Enabling `remember` keeps the full ordered close (the tensor-only gate in `Models._sentence_observation`), and that close still runs `SentencePath.think` and the `ltmConsolidation` write (`_append_observed_meaning`); about 1 run in 5 its untaught draws replace the understanding with a zero meaning. Until both are gone, `test_sentence_compose.py::test_real_sentence_bricks_train_and_carry_context` stubs `ThoughtStream.resolve_fields`.
- **Exact Σ way back** (Alec's ruling, 2026-12-17: the way back is exact). `SparseSigma4._complete_inverse` (`nonneg_both_lanes`) solves with damping `1e-7`, so `test_output_synthesis.py::test_numeric_field_inverse_scores_identity_and_a_changed_target` scores `3.6e-15`, not `0`. Four exact versions made that test exact with no `linalg` solve: a direct solve, the exact value with the damped gradient, one float64 refinement step, and an undamped solve under the same column scaling. Each also failed 4 to 12 XOR certificates (`numeric_xor.fit`, bar `1e-6`; the error rose to `2e-6`–`5e-6`) that pass without the change. The likely cause is that the solve's targets are `atanh` of float32 evidence, and an exact fit carries their rounding back through the smallest singular value. Patches: `exact_sigma_refine.patch`, `exact_sigma_equilibrated.patch` (not committed). The way down through the concept store has the same gap: since `2f53a19268` (dense candidates in ordinary layers) and `7a23c593db` (pivot-free four-route Σ), `Salience.above` has no pivots to invert and takes a Σ with candidates down by `back_lanes`, a normalized transpose, so an imagined entry returns fields up to `1e5` (`test_item14_parthood_imagine.py`, all 5 cases read these fields). The 12 `test_one_backward_standing.py` cases are a different defect: the inverse recovers the XOR inputs to `1e-7`, but the trained Σ gives the intensity row zero weight, so `NumericPercepts.reverse` reads its value from that row and returns zeros. The intensity row is lit in the forward but redundant with the places for XOR, so the answer's loss never moves its candidate weights from their start (`0.5 / nInput`, `5d76b3614a`), and the `_lane_mass` gate (`Layers.cross_weight_gate`) then cuts it from both the forward and the inverse. Letting gradient pass the gate did not move it; removing the gate kept the intensity but the fit missed its `1e-6` bar. Needs a ruling: keep the Σ from dropping an input it reads, or reconstruct the value from the lit places.
- **Remaining failures after `claude/sweep-tail-and-sigma` (2026-12-17, on `9f7abe3b89`).** Fixed there: the reserved-tail test, zero local credit, the run-batch reconstruct test and four symbols certificates. `test_order0_unions_alternative_percept_conjunctions` and `test_sentence_end_state.py::test_one_native_sentence_owns_only_its_end_state_after_the_boundary` passed 20 of 20 and 30 of 30 on CPU. Still open:
  - `test_item14_parthood_imagine.py`, 5 cases: see **Exact Σ way back** (the store's way down).
  - `test_one_backward_standing.py`, 12 cases: see **Exact Σ way back** (the intensity column).
  - `test_item17_echo.py`, 4 cases: an untrained `MotorNetwork` picks each stroke's word (`test_one_look_says_only_the_word_it_read` looked at `' '` and said `'This'`); waits for the attention-to-motor branch (Item 1.0, motor word choice).
  - `test_item17_looks.py::test_32a_untaught_a_request_for_a_short_word_lights_the_longer_run`: a request for `is` returns `-inf` at `This`. Bisected to the merge `abcc6cdce8` (codex/x11-nonloop-regressions), with both parents passing; its `bin/` diff touches no look path, so the cause is an interaction not yet found.
  - `test_item17_code.py::test_48_the_lessons_concepts_told_apart`: 11 of 13 concepts read their own form highest; fails 5 of 5 at the head. Passes at `d0bc14ee95`; the bisect was not reliable (a docs-only commit failed and the next passed), so the order-zero read varies between draws in that range.
  - `test_reading_pretraining.py::test_checkpoint_certifies_sampled_and_evaluation_reading`: the learned look policy reads 2 of 122 sentences in order. Not bisected (a full training run each step).
  - Intermittent at `9f7abe3b89` as well: `test_item10_sensory_surface.py::test_model_retains_both_sources_after_on_demand_look_and_imagination` and `test_output_path_supervised.py::test_native_answer_uses_owned_ideas_without_dense_symbol_state[True-development]`. The [sweep receipt](doc/Testing.md#sweep-fixes-on-claudesweep-tail-and-sigma-2026-12-17) lists the other base failures (321 of 327 in the CPU sweep).
  - MPS: numeric input does not run on MPS (`test_understanding_reconstruct.py`, 4 cases; the same 4 fail at `9f7abe3b89`). `BasicPercepts` keeps its alphabet and place-cone buffers on the host while `NumericPercepts.read` builds the bank on the device: `intensity_what`, the bank's `values` and `Places._meet_tensor` each mix `mps:0` and `cpu`. Decide whether the alphabet moves with the model or the bank is built on the host.
- **Sentence throughput experiment** (`d444ecbfb5`). Replace folded independent slots with physical row turnover and per-lane clocks before enabling multi-sentence training. Measure saved tensors, padding normalization, memory and whole-loop recompiles on dependent documents. [CPU measurements](doc/Testing.md#sentence-slots-and-registered-compose-stages-2026-12-14).
- **Stage policy** (`d444ecbfb5`). The 121-case probe pushed on 60/60 greedy paths but spent all 720 rounds without a stroke. Recover voluntary act and stop and check the compiled full loop before enabling the switch.
- **Ergodic zero initialization**. An unseeded run of `test_parameter_draw_escapes_zero_symmetry_and_learns_clean_target[False]` had zero initial Pi gradient with exploration enabled. The same check passed in the final suite.

- **Opening learning.** [Voluntary reading](doc/Testing.md#compose-runtime-and-voluntary-reading-2026-12-14) reached look, enqueue, act and done on 60/60 evaluation paths with both settings after 121 and 515 cases. Diagnose the single-push response on multiword cues, delayed recall and form recognition (both 0/8). Echo reached 5/19 once with exploration on.
- **Accelerator follow-up.** Recheck [round costs and engine boundaries](doc/Testing.md#cpu-round-profile) on ArborStudio. Verify paired saturation, peak memory and device transfers under bf16 Inductor. CPU evidence does not establish MPS parity.
- **ArborStudio follow-up.** The [Metal recheck](doc/Testing.md#developmental-chooser-and-metal-recheck-2026-12-14) completed the two previously failing lessons in bf16 and AMP-off. Run the complete multi-epoch GPU assessment after the CPU chooser work.
- **Chart age 1.50 remains open.** The chart requires the Felix contextual question. [Explicit naming and Sleep](doc/Testing.md#independent-percept-gates-parthood-and-grounded-number-names-2026-12-15) preserved age 1.00 before and after reload on CPU. Replicate with independent readers and on MPS.
- **Item 1.0 speed and remaining host reads** — [December 14 CPU checks](doc/Testing.md#2026-12-14--item-10-cpu-batch-and-compiler-checks) on `codex/item10-b8-compiler` from `8fede29ed7`: 65 passed. B=8 bf16 CPU Inductor completed both steady bricks with zero new graphs at 0.113 sent/s. Eager B=4 and B=8 measured 1.048 and 0.633 sent/s. B=8 eager host reads fell from 3,681 to 1,941. On `claude/item10-graph-breaks-and-host-reads`, both whole-sentence captures have [no graph breaks](doc/Testing.md#2026-12-15-whole-sentence-graph-breaks-host-reads--tensor-dispatches-cpu), reachability has no per-level predicate, and a seeded B=8 brick makes 1,486 reads, at most about 350 of them on an accelerator. On `claude/item10-tiny-ops-and-stalls` the same brick issues [1,047,961 operations instead of 1,235,886](doc/Testing.md#2026-12-15-order-propagation-shared-tensor-work--batched-reads-cpu) and about 310 reads can reach an accelerator. Next: share the Sigma read layout between streams, run the thought decisions of several streams in step, and profile MPS stalls. Accelerator checks of the closure, checkpoint replay, multi-brick reset and the ≥10 sent/s target remain.
- **Full CPU sweep at `87e0dac096` (2026-12-15):** `8,363 passed, 249 failed, 347 skipped, 7 xfailed, 3 xpassed` of 8,969 ([Testing](doc/Testing.md#item-11-full-checkout-cpu-sweeps), [failures and causes](doc/plans/2026-12-15-cpu-sweep-87e0dac096.md)); `57aad672db` had 268 failed. `claude/post-integration-sweep` (merged at `918d3e069c`) repairs 85; 164 are open or intermittent. **[December 15 rulings implemented](doc/Testing.md#independent-percept-gates-parthood-and-grounded-number-names-2026-12-15)** in `0b27071b7` and `f6bfa2b64`. Order-0 look gates independently, imagination and upper orders negate. Direct parthood support is bounded by geometry while testimony remains accessible. (`Attends._act` `CognitiveState` guard, `test_7` request gradient, and `test_c2_one_not` single opening Order-0 read are resolved on `main`.) Rerun the affected suites together after fixes.
- **Host-stall cleanup.** [Checklist](doc/plans/2026-12-15-host-stall-cleanup.md) updated for device-backed Sigma placement, feature reads and transient allocation. Audit remaining explicit inspection and supervised adapters before extending the packed gate to other curricula.

- **Undiagnosed failures on integrated `main`** (`claude/integrated-main-test-pass`, 2026-12-16). Cause not yet found:
  - `test_output_percept_pyramid.py::test_returned_words_pay_for_a_transposition_with_the_same_byte_counts`: waits for the attention-to-motor branch (Item 1.0, motor word choice).
- **Dangling Codex branches** (audited against `e943ce1368`, 2026-12-16). Nineteen `origin/codex/*` branches are not merged. The percentage is the share of a branch's added code lines found in the same files on `main`. It does not show that the behavior landed. Codex to merge, or retire with a reason:
  - **Reviewed against `e91a1a6828` on 2026-12-16.** Retire these five merge candidates. The refs remain for provenance.
    - `codex/host-boundary-steps-bcd` (`2f142e2e4a`). Keep the device reservations, tagged pair lookup, resident-node selection, address and capped-seat tests in `test/test_device_brick.py`. The newer ledger and packet from `ed6629f077` and its predecessors own the transaction. The old counts describe an earlier schedule.
    - `codex/item11-independent-readers` (`6d2576d708`). The lexical drive changes placed-echo supervision and reader policy. Its independent reader stopped at 4/8 forms. Keep the experiment separate from default training.
    - `codex/item11-age150-and-indexed-placement` (`22ea0aadca`). Take the atomic spelling association and regression from `1d556714c5`, adapting scalar records to their percept addresses. Omit PRELEXICAL, the partner heuristic and the optional review rotation.
    - `codex/item10-salience-look` (`b7f2eb8284`). Keep the landed `0300bb51d9` work. The `df0bdd5c23` residual path and its tests require the older product plan and `returns_all_columns` contract. Four source patches conflict with the current FieldPi descent, occupied products and inverse-learning receipts. Test compact descent against current field semantics.
    - `codex/item11-age2-curriculum` (`0f96e7ca63`). Its MotorReference source and silence learner predates the shared sparse motor trunk. Importing its lesson and assertions would restore a second motor owner.
  - **Older, mostly not on `main`; may be superseded:** `sentence-stall-optimization` (`ca048867c0`, 23%), `suite-cleanup-and-sweep` (`b432fad1b1`, 28%), `operator-inverses` (`7c4fbeb906`, 68%), `bf16-requestread-oom` (`5aa87a4770`, 0%), `sequence-and-imagine-tests` (`24e9a8bb63`, 2%).
  - **Appear landed; confirm and delete:** `item10-stage1-conceptual-selection`, `item10-stage2-sensory-field`, `item10-stage3-pipelined-execution`, `item10-concurrent-roots-and-mereology`, `item11-ergodic-and-enqueue`, `item125-personality-eval`, `reverse-wording-probe` (95% or more), `attention-sync-beta-act` (94%), `item1-3-review-fixes` (82%, only test lines missing).

## Countdown to the full training session

Items count **down**: the next item to do has the highest number and **item 0 is the full training
session**. An item may be taken early when it does not depend on a higher-numbered one. "Done" lines
keep the numbers their items had when they landed. **Items 1.15 and above are complete and integrated
(2026-12-10); work is now at Item 1.0.** Earlier history and trimmed item details live in
[DevelopmentHistory](doc/DevelopmentHistory.md#work-recorded-in-todomd-until-2026-11-26) and
[Testing](doc/Testing.md). What is decided in direction but not on this path is in
[FutureWork](doc/FutureWork.md).

Standing rules:

- **Who builds, who reviews.** Codex builds; Claude writes the specs and reviews each landing (Alec,
  2026-09-21). Exception (Alec, 2026-11-09): Codex builds item 0.5 while Claude builds item 1.
- **Canonical STM/cognition loop (`look`, `enqueue`, `dequeue`, `apply`, `visualize`, `act` → `MotorCortex`, `remember`).**
  `look` fills the attended sensory buffer and advances `.when` with `1/8` STM recency decay; `enqueue`
  pushes it onto the decaying STM tree; `dequeue` transfers the STM root back into `CognitiveState` (allocating
  a temporary refcounted concept + pass-through symbol for novel roots without soft-quantizing onto base
  concepts); `apply` presents STM to cognition; `visualize` projects cognition/STM top-down to sensory
  percepts; `act` reads live symbols (`CognitiveState`) via `MotorNetwork` into `MotorCortex` strokes;
  `remember` stores the STM root idea as it stands directly in `LTM` (`Ideas`) — neither writing nor
  stripping `.state` — charged its open-attention conceptual-field reconstruction loss
  ([ModelLoop](doc/ModelLoop.md), [OperatorCatalogue](doc/OperatorCatalogue.md)).
- **C(O) is charged on the answer's length (Alec, 2026-12-07).** `minimalWFF` = `k` (0 = no length charge);
  an answer of `n` units in output buffer `N` pays `operatorCost * (e^(kn/N) - 1) / (e^k - 1)`
  (`Language.answer_length_cost`), zero when `act` painted nothing (`test_done_without_act_leaves_motor_output_empty`),
  and an illegal operator pays `0.25 * operatorCost`. No training run with `k > 0` has been made yet.
- **Access by symbol or percept (Alec, 2026-12-07).** What is outside conceptual space reaches a concept
  by its symbol or percept, never directly by concept ID
  ([Architecture](doc/Architecture.md#decided-in-direction-members-are-admitted-by-consolidation-alec-2026-12-07)).
  `test/test_item135_symbol_access.py` ratchets down remaining accesses file by file.
- **Tests until the long run (Alec, 2026-11-18).** Targeted tests during point builds, one complete
  default sweep per item before its push round, and `RUN_SLOW` only after architecture settles
  ([Testing](doc/Testing.md#which-tier-runs-when-until-the-long-run-alec-2026-11-18)).
- **Bounded test runs.** Default sweep runs under the 28 GiB ceiling without raising caps or omitting cases
  ([Testing](doc/Testing.md)).
- **Publish rule (Alec, 2026-10-11).** Repair, regression per defect, scoped measurement, commit & review,
  full sweep at landing, push `BasicModel` then `WikiOracle` bump with co-author trailer; every linked file
  exists before the sweep. `nanochat` carries no changes of ours (Alec, 2026-11-03).
- **Claims.** No fixed random seed to pass a test; mechanism probes do not satisfy learning gates;
  poor wording/parse/generation results are recorded rather than tuned away.
- **Code.** No legacy paths; verify legacy before deleting; powers of two for hand-set constants.
- **Data ownership and state (Alec, 2026-12-02).** Keep data inside canonical owners (`STM`, `MTM`, `LTM`,
  `PerceptualSpace`, `ConceptualSpace`, `SymbolSpace`, `BasicModel`) as preallocated PyTorch tensors accessed
  via `SubSpace` views ([Componentization](doc/Componentization.md#data-ownership-and-preallocated-tensor-contract)).

### Active Items

- **1.0. Compiler, Speed & Concurrent Roots (target `≥ 10 sent/s` MPS `B=8` `bf16`):**
  - [ ] **[Unify Sigma/Pi and verify zero solves](doc/plans/2026-12-17-unified-sigma-pi.md).** Audit the complete training batch through admission and consolidation, alongside the host-read gate.
  - [ ] **Tentative — [Local Sigma/Pi learning and one-step Bellman credit](doc/plans/2026-12-17-local-learning.md).** Retire backpropagation and the Optimizer only after verifying learning quality and reproducible end-to-end speedups.
  - [ ] **Device-side control.** Retire the separate close-time thought loop first. [Focused Attention](doc/ModelLoop.md#thought-within-focused-attention) chooses grammar and thought operations from one masked menu over resident STM nodes, sharing one round budget. Keep the old executor for parity checks until decisions, witnesses, credit and work agree. Never execute a completed field again at close.
    - Make stable graph addresses authoritative for STM, MTM and LTM, including shared operands and reference resolution. Represent concept sets by activation over a fixed inventory. Reserve scratch seats for novelty. Defer durable admission and layout changes to the brick break. Mask failed streams out of commits and report overflow, errors and metrics in one `BreakPacket`.
    - Express the [synchronous round](doc/plans/2026-12-15-attention-and-cognition.md) as a functional tensor transition. Attention writes the next focus while one operator, `look()` and `act()` read the same committed field. Then `cognize()` integrates once using the current focus and publishes the next field. Capture the whole loop without Python decisions between rounds.
  - [ ] **Device-side sparse execution.** Bound work as well as storage. Batch active nodes and routes in fixed-capacity tables with masked writes. Avoid evaluating every operator or every inventory row just to discard inactive results. Measure the contribution of Item 0.5’s Pi/Sigma work separately.
    - [ArborStudio seven-switch measurements](doc/Testing.md#sparse-brick-and-seven-switches-on-arborstudio-2026-12-16) cover bounded Pi and Sigma reads and occupancy-aware symbol matching. At S=1 B=8 only 62/416 lane-turns issued commands with all switches on. Bound the remaining forecast and operator work while retaining failure credit and RNG progression.
    - **Integration gates.** At B=4 and B=8 compare decisions, gradients and input reconstruction against the reference. Require zero in-brick accelerator host reads, at most one packet transfer at the break and zero new graphs after warmup. Report active versus evaluated work, peak memory, queue stalls and sent/s alongside the [boundary census](doc/Testing.md#device-boundary-and-focused-thought-2026-12-16). A lower read count alone cannot establish a speedup.
  - [ ] **Stage 1 — Conceptual selection and on-demand projection.** Integrated `09330122aa` on `e2036e2011`. Keep `projectOnDemand=false` pending [B=4/8 Metal measurements](doc/Testing.md#integrating-synchronous-selection-and-the-sensory-field-2026-12-15) of dispatch stalls, traversal counts and throughput. Whole-loop capture retains masked execution.
  - [ ] **Stage 2 — Model sensory field and blink.** Integrated `2dfad2ca19` with independent Order-0 look gates and imagined absence. Keep `sensoryField=false` and waking permeability 0.1 pending combined bf16 Inductor checks of fixed pages, lane isolation, memory and graph reuse.
  - [ ] **[One perceptual state, several orders of understanding](doc/plans/2026-12-15-state-and-attention.md).** Test how attention isolates a story from superposition, preserve the perceptual stamp through all orders, and compare local reconstruction with OA credit.
  - [ ] **[Synchronous Attention](doc/plans/2026-12-15-attention-and-cognition.md)** — keep `synchronousRounds=false` until Antigravity verifies bf16 Inductor. [Shared imagination CPU receipts](doc/Testing.md#shared-imagination-and-synchronous-motor-follow-up-2026-12-16) cover the batched descent, 64 proprioceptive outputs, sparse motor reader, 8/8 forms and 19/19 echo. B=8 fits at 5680 MiB. Measure accelerator overlap and multiword placement. Track further gradient and throughput work under the inverse Sigma/Pi trial below.
  - [ ] **Motor word choice after the attention-to-motor branch (Alec, 2026-12-17).** Attention sets motor cortex activation in proprioception. Once the branch that changes this logic is integrated, revisit `test_output_percept_pyramid.py::test_returned_words_pay_for_a_transposition_with_the_same_byte_counts`: since `ca2af516e3` the untrained `MotorNetwork` picks each stroke's word (`motor.selection` starts at zero, so `Articulation.activity` passes every percept), and the transposition paints `ThisThis`, `ThatThis` or `ThatThat`. The four `test_item17_echo.py` failures have the same cause.
  - [ ] **Stage 3 — Hardware verification.** [Integrated CPU checks](doc/Testing.md#registered-rounds-and-documentation-review-2026-12-15) cover three-way execution and optional registered issue. Keep both off by default. Compare B=4 and B=8 Metal traces, credit, throughput, memory and graph reuse. Prefer three-way unless measured four-way overlap justifies the extra ticks.
  - [x] **[One graph pump per unit of cognition](doc/plans/2026-12-16-single-pump-cognition.md).** Opt in with `architecture.singlePump`. The focused loop chooses after ascent, pushes the strongest concept directly onto STM and shares a descent across field operations and motor output. See [hardware and CPU checks](doc/Testing.md#single-pump-cognition).
    - [x] **Retire `LiveConstituents` and add opt-in `architecture.branchOnChoice` (`7952fdcbe0`):** Infer constituents directly from final STM; one batched `.tolist()` sync after Attention skips `apply_rule`, `_enqueue`, `_step_round`, unused tree ops, and idle tail rounds, and switches `RootExecutor.automatic` / `TreeEvaluation.evaluate` to sparse paths (`S=1, B=4` M2 MPS `bf16` eager `0.585 → 1.440 sent/s`; `S=1, B=8` `accelerator_rules` `1.136 → 2.410 sent/s`).
    - [x] **Bypass `SymbolField.anticipate` / `SymbolField.read` / `SymbolField.arrive` under `singlePump` (`327ed75d25`):** Concept graph propagation handles symbol expectation directly when `singlePump=true` (legacy `SymbolField` path untouched when `singlePump=false`). (Next: retire `SymbolField` once `singlePump` becomes default.)
    - [x] **Replace `apply_rule` (`stage_cs_lang` / `compose_word` + `field.remember`) with graph-native tree execution (`GraphTree`, `e0e498163e`):** Attach grammar choices in STM without legacy compose and evaluate on the next ascent. (Also fix un-bypassed `SymbolField` replay and profile remaining `runBatch` outer cost / `≥ 10 sent/s` gap.)
    - [x] **Simplify `propagate` in `RootExecutor.automatic` (`327ed75d25`, Python choice branch later retired in `f2d1369887`):** `skip_propagate` originally skipped multi-pass convergence under `branchOnChoice`; `f2d1369887` retired host choice branching so `singlePump` keeps decisions on device (`S=4 B=16` reached `2.752 sent/s` with eager dispatch and `2.766 sent/s` at `0 / 1 / 0` with `draining` + `sparseGraph`).
  - [ ] Audit per-order work, mixed-stream completion and learning against a single-stream reference. Separate failed command attempts from padded work. Diagnose repeated failures without discarding their credit, compact idle turns and verify held-out skills before replacing the default forecast and motor paths.
  - [ ] **Stage 4 — Expectation audit.** [Documentation reconciliation](doc/Testing.md#registered-rounds-and-documentation-review-2026-12-15) covers the seven required documents. Keep [all six mechanisms](doc/ExpectationRetention.md#which-expectation-is-being-tested) until separate parity checks cover gradients, omission, delayed relations and Sleep replay. Planning, dreaming and Shankar’s Golden Rule experiment remain proposed research.
  - **Eliminate Inductor recompiles (`graphs → 0` after warmup) & optimize hot paths:** Replace dynamic-shape guards causing 93% compile overhead in `B=4`. The geometry audit rules out retiring structural coordinates. Measure captured tile cost and the remaining quadratic relation masks before widening the code bank.
  - **Retire in-sentence explicit promotions (closed on CPU; MPS `B=4`/`B=8` verification pending):** Parts 1–3 moved LTM/percept/form consolidation intersentence or to `sleep()` (`S0`/`S1` cognition + expectation replay), reused fixed high-order MTM symbol tails (`forest_order - 1` for `bind()`, `forest_order` for STM sentences), and replaced forced candidate loops with bounded `cross_weight_gate` + `CandidateBudget.project`.
  - **STM as an array of roots.** [Direct tree read](doc/Testing.md#direct-tree-read-on-arborstudio) puts node metadata on cognition and removes the learned slot embedding. [Serial and concurrent CPU receipts](doc/Testing.md#working-and-recalled-roots) cover shared working and recalled operands. Retain explicit scheduling and the serial reference pending device verification. The inverse position index remains retired.
  - [x] [Conceptual Pi in log coordinates](doc/Testing.md#conceptual-pi-and-viterbi-on-arborstudio). Initial exponent mass 0.25, matched inverse updates and one coordinate product evaluation per source order per ascent. Descent still updates the field between orders.
  - [ ] **Inverse Sigma/Pi trial.** Inverse Sigma/Pi and the local boundary cut now default to true. Measure learning quality against the ordinary optimizer on the same curriculum. [Active updates from opening reconstruction](doc/Testing.md#active-sigma-and-pi-during-opening-reconstruction-2026-12-16) replaced live full-inventory replay. Verify per-bank learning on richer lessons, optimizer resume and MPS commit stalls. Retention matched on CPU, but fresh-reader learning and a speed advantage over ordinary training remain open.
  - [ ] **Biological-plausibility round — predictor Pi/Sigma coverage & full autograd retirement:** Under `sigmaPiPredictors=true, viterbiCredit=true`, all predictor MLPs/linears are converted (`94.62%` Pi/Sigma on `BasicModel_dev4096.xml`; remaining `5.38%` are structural primitives `LaneKernel`, Codebooks/Embeddings, `PlaceEntries`, `FieldReadout`, and small scalar biases). Next: evaluate full non-autograd training quality vs. Adam across live curriculum lessons before retiring the hybrid backward request.
    - [x] **Cut upstream autograd graphs with local Hebbian updates at each trained boundary (`localBoundaryCut=true` by default):** Entry `_LocalBridge` stages return `dx = None` when `localBoundaryCut=true` while internal stack stages continue receiving local inverse-remainder credit (`antigravity/hebbian-boundary-and-unified-flags`, `159 passed`, combined 7-flag MPS `bf16` eager `B=4` clean at `conflicts=0`). The entry edge is now detached before the bridge. Curriculum convergence remains unmeasured. See [the ArborStudio comparison](doc/Testing.md#single-pump-graph-tree-execution).
  - [ ] **Host boundary, what is left.** Steps A to D landed in part (`ed6629f077` moved reference seat writes and masked tree replay onto device; on `5b1d7dce73` the seeded B=8 CPU brick makes 646 host reads before its break, 432 after Step A; on `e943ce1368` ordinary-schedule reads before/at/after the packet are 576 / 1 / 96).
    - [x] Review the five outstanding Codex branches (see Open issues).
    - Growth: finish moving MTM pending rows/sweeps, vocabulary, chunk, concept, relation rows and layout growth to brick breaks (`Environment` owns the break packet; keep memory commit before the optimizer step masked by packet soundness).
    - **Experimental:** [MTM as the resident cache of LTM ideas](doc/Testing.md#mtm-as-the-resident-cache-of-ltm-ideas-experimental-2026-12-16) (`claude/mtm-cache-and-split-commit`) moves LTM idea reads and writes to the break. Explain one intermittent failure, then run the complete suite and MPS.
    - Tables: key lookup in `ReferenceLedger`, Python payload/timeline/reference-request/capacity/extension migration, and LTM pair reads still return to Python, and a full ledger table doubles in place instead of flagging the packet. The Space catalogs remain Python.
    - Thought: focused selection masks stale operands and settles identical repeated existence reads. The serial adapter still decodes actions and publishes typed results. Preserve witnesses, work and child returns, and never reopen a concluded field.
    - [x] Mask automatic root publication and test shared-node gradients. Reject ambiguous resident timestamps, compact request archives at break and defer slab exhaustion to the packet. See [Item 2 measurements](doc/Testing.md#item-2-accelerator-boundary-follow-up-2026-12-16).
    - [ ] Extend device selection to explicit typed thought and supervised page consumers. Packed training retains the action program and numerical closing points through backward. Interactive answers still require typed interpretation.
    - [x] **Packed math_chain host boundary closed.** S=1 B=8 and S=2 B=4/B=8 passed 0 / 1 / 0 with accelerator rules. [Receipts and grammar change](doc/Testing.md#item-2-packed-training-and-metal-profile-2026-12-16). Keep the historical reconstruction comparison separate from the device-read gate.
- **Word index retirement complete (2026-12-14).** [WordIdentity](bin/WordIdentity.py) derives name and seat indices from definitions. The legacy checkpoint reader discards pending reservations.
- **0.5. Test & Corpus Harness, and Curriculum:** Frozen math/staged corpora, byte-exact checkpoint resume (`test/test_corpus_checkpoint.py`), bounded test memory/worker compliance, and joint exit with Item 1.
  - [ ] **Synthetic multimodal math corpus & `Teacher()`/`Assessment()` (`0.70 → 2.00`):** Build staged curriculum from single words / intensities / pixels to sentences with delimiters ([brief](doc/plans/2026-11-28-item1-1-math-corpus.md), [age-chart.json](data/lessons/age-chart.json)); close voluntary `act()` echo (`age 1.00`), reciprocal naming (`age 1.50`), and parthood discovery ([Teacher.py](bin/Teacher.py), [Assessment.py](bin/Assessment.py), [SyntheticMath.py](bin/SyntheticMath.py)). See the [CPU consolidation and luminosity checks](doc/plans/2026-12-13-item1-residual-closure.md).
- **0. Full Training Session:** FineWeb long run once Items 1.0 and 0.5 exit ([DevelopmentHistory](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd)).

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
- Items 1.6 and above are done and integrated (Alec, 2026-11-26). Their entries, and the full text of
  what this file held before it was trimmed, are in
  [DevelopmentHistory](doc/DevelopmentHistory.md#work-recorded-in-todomd-until-2026-11-26).
