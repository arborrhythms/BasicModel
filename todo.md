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
- **Standing constraints:** No fixed random seeds, no skipped or `xfail` tests, no loosened tolerances, zero new `_concept_row_of(` calls outside `CONCEPTUAL` ([test_item135_symbol_access.py](test/test_item135_symbol_access.py)), and **never stage or delete** untracked iCloud duplicate `* 2.*` files (`bin/Spaces 2.py`, `doc/Glossary 2.md`, `test/test_item135_sigma_lanes 2.py`).

### Assigned to Codex (Finish Item 1.0)

[CPU dispatch, paired drains and factorial results](doc/Testing.md#item-1-cpu-dispatch-packing-and-learning-checks) on the 835befc535 base. The admission experiment is opt-in. Keep the VM until native Metal parity passes.

1. **Whole-brick native MLX & Inductor speed (`words/s` at `B=48 S=4`, `bf16`):**
   - [ ] **Resident 3-stage native MLX brick (`open` / `round` / `commit`)** — `mlx-native` cleared `logit` + Metal `wff_tail` (`2_dyn_metal` numeric `parameters` only: `sigma.0.x` `0.0556`, `wff_composer.weight` `6.96e-6`) and ran `158.99` "steady" (`181.92 → 170.62 → 164.25 → 144.53`, `rebuilt=False × 4`, `100.0%` word units, `1,262.0 MiB` MLX). **Remaining:** (a) explain/fix B3 **`+0.66 s` host/commit jump** (`2.25 → 2.91 s` as active rows hit `8124/8140`) with an 8–10 brick steady-state benchmark + commit profile; (b) fix `mlx-brick` Metal ring parity (`identity.basic.pi.raw_values` `1.0`, `what.W` `0.2586`) and cut `saved_mib`/`scan_ms`; (c) push `mlx-native` steady past `200 words/s`. See [ArborStudio gate receipts](doc/Testing.md#codex-two-way-pump-landing--arborstudio-mpsmlx-gate-b6e0a38fef--held-claude-stage-a-trial).
   - [ ] **Inductor Pi & round dispatch** — `activation_products` (Pi) reached **`1.233 ms/round`** (below the `1.28 ms` reference); `inductor-round` cleared the `bitwise_and` Metal crash (numeric `parameters` only: `2.5e-4` order 0 → `2.8e-10` order 3); `verify_opt_in_stages` cleared `base`/`project`/`sensory`/`combined` (`7/9` green) and `four-b4` `bf16` matmul mismatch. Profile remaining long poles (`_read_percept_rows` `3.922 ms`, `sparse_window` `3.801 ms`, `imagine` `3.691 ms`, `enqueue` `3.330 ms`, `append` `3.278 ms`, `run` `6.470 ms`) at `B=48 S=4` via `make bench_graph`.
   - [x] [Native bias and direct scan admission](doc/Testing.md#native-bias-and-direct-scan-admission). Bind recurrent ports without warm FX wrapper construction and preserve the two bias channels. Hardware reuse remains open.
   - [ ] **Retire TorchScript `PumpPrograms.py`** (currently causing `ROUND_MISS` `slice 368→372 / 459→464` on `ind_ring_pack` even though Inductor itself hits `graphs=0` on B1–B3) once native brick / Inductor paths pass parity.
2. **Ragged-sentence packing & Parallel WFF graduation:**
   - [ ] **[Option 1 per-lane ring (`roundsPerCommit`)](doc/plans/2026-12-18-per-lane-sentence-ring.md)** — Brick-1 Inductor recompile is cleared (`graphs=0` on B1–B3 at `104.61 / 99.30 / 111.03 words/s`, `100.0%` word units); clear TorchScript `ROUND_MISS` and push steady past `115 words/s`.
   - [x] [Frontier and turnover checks](doc/Testing.md#frontier-and-turnover-checks). Paired token addresses and two-brick B=1 cutoff/dynamic parity, native lexical bindings, independent temporal gates, cached motor input and separate `Assessment.py --wff` diagnostics. Assess spontaneous WFFs developmentally around age five, without forcing completion or speech.
   - [ ] **[Dynamic device refill (`dynamicRefill=false`)](doc/Testing.md#device-admission-for-independent-sentence-streams)** — verify prefix/update parity, close the `54/90` vs. `99/128` WFF gap, and trim masked tail work before enabling by default.
   - [ ] **[Parallel WFF (`parallelWff=false`)](doc/plans/2026-12-19-closed-wff-understanding.md)** — fix `ind_dyn_wff_pack` MPS OOM at `0.35` watermark (`8.46 + 1.54 > 9.83 GiB` in `BreakPacket._fold`); close the `17.7%` throughput gap and `5/8` publication rate; eliminate idle final-drain pumps (`594/882`) and compact mid-brick idle turns (`288`); extend native Metal frontier to general binding; score `act`/`enqueue` independently in `Temporal.menu` and allow `act` to speak cached ideas.
3. **Local / no-backprop learning graduation (`noBackprop`, `sigmaPiCostCritic`, `bindTargetCritic`, `NormalizeConcepts`):**
   - [x] **[Reversible bias-neuron normalization & unexplained mass](doc/plans/2026-12-20-reversible-bias-normalization.md)** — unit-reference `DividingNeuron` is on `main` (`ca23c7b3b3`), and `architecture.normalizationUnexplainedMass=true` is now the default on `main` after passing all MPS `bf16` checks (`47/47` mechanisms, fresh `age 1.00` `56.31 s` vs. `59.00 s` unit, `0/0/0` reads/solves/decomps, Inductor `109.94` vs. `109.29`, `mlx-native` `rebuilt=False × 4` `153.78` vs. `156.18 words/s`, `support_flips: 0`, `sigma.1.x ≤ 8.11e-06`).
   - [ ] Run the MPS `bf16` held-out learning gate (anaphora, determiner, recall, Stage 5 assessment, fresh `age 1.00`, sustained document traffic at bounded hub capacity) and factorial ablation for the `0.33544 → 0.74418` `input_reconstruction` shift before flipping defaults and retiring autograd/`Optimizer`.
   - [x] [Stage five held-out checks](doc/Testing.md#stage-five-held-out-checks). Paired unit and inherited mass age gates passed on CPU. Both use the same Stage 5 held-out documents. CPU parity covers 48-lane STM reset without closure.
   - [ ] Confirm `NormalizeConcepts=true` preserves fresh `age 1.00` and parthood geometry.
   - [ ] Repeat [B=48 S=4 `activationPlacement` attribution](doc/Testing.md#placement-replay-and-order-transfer) on ArborStudio and check folding STM row clearing into the producer.
4. **Host boundary, receptive-field growth & opt-in stages:**
   - [ ] Finish moving remaining growth/table ops to brick breaks (`MTM` pending rows/sweeps, vocab/chunk/concept/relation growth, `ReferenceLedger` lookup/doubling, LTM pair reads, `Space` catalogs); stabilize experimental [MTM-as-LTM-cache](doc/Testing.md#mtm-as-the-resident-cache-of-ltm-ideas-experimental-2026-12-16); extend device selection to typed interactive thought.
   - [x] [Admission pages and boundary checks](doc/Testing.md#admission-pages-and-boundary-checks). Page-based RF growth, deferred local MTM closes, opt-in matrix and fail-closed schedule checks.
   - [x] Reserve extra established Pi destinations in eight-row pages before training. The default remains one page.
   - [ ] Combined MPS `bf16` verification & graduation of opt-in stages: Stage 1 (`projectOnDemand`), Stage 2 (`sensoryField`), `synchronousRounds`, Stage 3 (3-way vs. 4-way pipelined rounds), Stage 4 expectation audit (all 6 mechanisms), and multi-order perceptual state isolation.
5. **Concurrent two-way pump, rational co-origination blend & isolated STM roots (v1.0 spec, 2026-12-20):**
   - [x] [Stage 1](doc/plans/2026-12-20-two-way-pump-and-stm-roots.md) (`b6e0a38fef`) rebalanced step and terminal budgets, split critic fitting from writer control, tested STM isolation, and passed fresh MPS `bf16` **`age 1.00` in `59.75 s`** (`echo 19/19`, `Felix 10/11`, `EXIT=0`).
   - [ ] Stage 2 (`architecture.twoWayPump=false`): update `SensoryField.combine_top_down` / `GraphPump` / `SentenceAttends` from legacy `'multiplicative'` (`alpha = 1 - beta`) to the finalized **normalized rational** blend $z = (bI + OI + \alpha O)/(b + 1 + \alpha)$ (`b = 1.0, alpha = 0.0` default, wide-open awareness `O = (1, 1)` exact identity, mirror-symmetric `e_mind = z - O` / `e_world = z - I`, keeping `'multiplicative'`/`'quadratic'`/`'linear'` swappable). Resolve the one-ULP paired Brick-1 reconstruction difference and verify real overlap, episode parity, and speed at low B and 8–10 brick `B=48 S=4` before flipping the default. See [CPU receipts](doc/Testing.md#two-way-pump-and-item-10-cpu-checks-from-e63d0bcda6) and [ArborStudio gate](doc/Testing.md#codex-two-way-pump-landing--arborstudio-mpsmlx-gate-b6e0a38fef--held-claude-stage-a-trial).

### Assigned to Claude (Attention Stage A Fixes, Deferred Bugs & Test Hygiene)

- **Attention on Cognitive State (Stage A, both regressions fixed on `claude/attention-stage-a`, 2026-12-20, not merged):** [Spec](doc/plans/2026-12-20-attention-on-cognitive-state.md) — merged with `main` (`204433af55`). The stale `proposal.percepts` read is removed. The echo regression was the removal of `Temporal.illuminate`; with it restored the fresh CPU gate reaches `age 1.00`, echo `19/19`, Felix `10/11`. `combine_top_down` defaults to the rational blend (`b = 1.0, alpha = 0.0`) with `'multiplicative'`, `'quadratic'` and `'linear'` registered and `top_down_errors` for the paired errors. Receipt in [Testing](doc/Testing.md#attention-stage-a-on-204433af55-rational-blend-and-the-echo-regression-2026-12-20). Still open: MPS `bf16` gate and `verify_opt_in_stages` on ArborStudio; whether `Temporal.illuminate` stays; whether `expectationBeta` moves to 0.5 (`b = 1`); the read side of Attention is not budgeted; an own row fades unless its concept stays lit; `reading_two` stands at age 2.5 in the age chart. Stage B remains deferred.
- All open bugs, test regressions, untriaged failures, intermittent defects, legacy test migrations, device quirks, fixed-seed cleanup (`313` calls), and the `19` dangling `origin/codex/*` branches are moved to [FutureWork — Deferred Bugs and Test Hygiene (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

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

- **1.0. Compiler, Speed, Local Learning & Concurrent Roots:**
  - [x] Hardened [activation placement and replay](doc/Testing.md#placement-replay-and-order-transfer) (`62c8fb29f`, `190ec3276`).
  - [x] [Attention downward pass](doc/plans/2026-12-19-attention-downward-pass.md), sparse Pi/Sigma (`directSparsePi`/`sparseGraph`/`singlePump`/`attentionDownward=false` retired), `NormalizePercepts=true` by default, and [native MLX scan](doc/Testing.md#native-mlx-and-single-pump-reconstruction) (`134.28 words/s` steady on `ArborStudio.local`).
  - [x] [Order-boundary normalization](doc/plans/2026-12-19-order-boundary-normalization.md), [per-operator Attention cost critic](doc/plans/2026-12-18-attention-sigma-pi-critic.md) (opt-in), [minimalistic grammar retirement](doc/plans/2026-12-18-minimalistic-grammar-retirement.md), [warm start/round/end replay](doc/Testing.md#direct-sparse-pi-scan-delegation-and-replay-on-arborstudio), and [packed `math_chain` host boundary `0/1/0`](doc/Testing.md#item-2-packed-training-and-metal-profile-2026-12-16).
  - [x] [One graph pump per unit of cognition](doc/plans/2026-12-16-single-pump-cognition.md) and **Word index retirement** (`bin/WordIdentity.py`).
  - [x] [Resident dispatch and divisive normalization](doc/Testing.md#resident-dispatch-and-divisive-normalization) (`ca23c7b3b3`): 3-stage resident MLX, cached recurrent round programs across compatible outer layouts, bounded member-scan FX, and unit-reference `DividingNeuron` (`normalizationBias=true`, `NormalizeConcepts=true`, fresh CPU `age 1.00` reload in `45.07s`).
  - [ ] Finish remaining Codex Item 1.0 deliverables listed above (3-stage resident MLX brick MPS/MLX warm verification, Pi `<1.28 ms/round`, TorchScript `PumpPrograms.py` retirement, `roundsPerCommit` ring `>115 w/s`, `dynamicRefill`, `parallelWff`, `noBackprop`/`sigmaPiCostCritic`/`bindTargetCritic` graduation, `activationPlacement` attribution, remaining host-boundary break moves, receptive-field growth `>8`, opt-in Stage 1–4 MPS verification, and [concurrent two-way pump / STM roots](doc/plans/2026-12-20-two-way-pump-and-stm-roots.md)).
  - [ ] Bug fixes & test hygiene moved to [FutureWork (Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).

- **0.5. Test Development & Model Aging (`0.7 → 22.0`):**
  - *Scope:* purely test/assessment development, corpora, and model aging. All bug fixes (reading regression, echo, `test_corpus_checkpoint.py`, `test_assessment.py::test_probe_restores_...`, order transfer) live in [FutureWork (assigned to Claude)](doc/FutureWork.md#deferred-bugs-and-test-hygiene-from-items-10-and-05-assigned-to-claude-2026-12-20).
  - **Assessment & test development:**
    - [x] Extended mental-age chart ([age-chart.json](data/lessons/age-chart.json), `44` rows `0.7–22.0`) & 31-stage multimodal battery ([AssessmentStages.py](bin/AssessmentStages.py), `Assessment.py --list-stages | --stages | --band | --stage | --modality | --split | --mnist | --mirror`) covering Piaget (`0.75–10.0`), simple analogical reasoning (`11.0`), visual PoC (local MNIST `data/MNIST/raw`, synthetic `8×8` digits/letters, Visual Blocksworld), two-stage embodied mirror self-recognition (`2.0`: digit `1` moved by familiar `act()` channels + mirror half expressing unseen motor channels), kindness/compassion (`14.5`), SSAT (`12.0–14.0`), SAT (`15.5–18.0`), and GRE (`19.5–22.0`) — see [ModelAge](doc/ModelAge.md) and [CorpusSurvey](doc/CorpusSurvey.md).
    - [ ] **Multi-step reasoning & simple proofs in `SyntheticMath.py`:** generalize over numbers, properties, and simple proofs (kept separate from simple `A:B::C:?` analogies in `AssessmentStages.py`).
    - [ ] **Visual, embodied, kindness & exam corpora progression ([CorpusSurvey](doc/CorpusSurvey.md)):**
      - [ ] **Phase 1 — Digits & Letters (local, zero download):** train and age-assess on local **MNIST** (`data/MNIST/raw`, `--mnist` / `mnist_digits`, downsampled to `sceneShape` e.g. `8×8` and dense `28×28`) plus built-in `8×8` **digits (`0–9`)** and **letters (`A–Z`)** (`digit_recognition`, `letter_recognition`).
      - [ ] **Phase 2 — Blocksworld & embodied selfhood:** train and age-assess on built-in SHRDLU-style **Visual Blocksworld** (`blocksworld`: stacks, top/height/above, 1-step moves) and the **two-stage embodied mirror test** (`--mirror`: digit `1` moved by familiar `act()` motor channels + mirror half expressing unseen motor channels), then **IPC / PlanBench Blocksworld** and **BabyAI / MiniGrid** (Apache-2.0).
      - [ ] **Phase 3 — Small-footprint visual / ImageNet-like loaders:** **dSprites** (27 MB, `.what`/`.where` factors), **Omniglot** (18 MiB, few-shot characters), **EMNIST** (535 MB compressed, digits + letters), **Shapes3D** (255 MB), **CIFAR-10** (162 MB), and **Tiny ImageNet** (248 MB, 200 classes).
      - [ ] **Phase 4 — Exams, kindness & developmental text:** **SSAT / SAT / GRE** parametric stages, **ProsocialDialog / Moral Stories / ETHICS / Social Chemistry 101** kindness & compassion corpora, **BabyLM** (10M/100M), **CogLM / CoreCognition**, **GSM8K** (MIT), and **AGIEval** (SAT). (**TIMIT** explicitly ruled out as phonological, heavyweight, and LDC-restricted.)
  - **Model aging (`0.70 → 22.0`):**
    - [ ] Age `BasicModel` via `Teacher.py` / `Assessment.py` / `SyntheticMath.py` through [age-chart.json](data/lessons/age-chart.json): `1.00` echo → `1.50` Felix & reciprocal naming → `1.75–2.00` object permanence, 2-word sentences, noun-verb/property-object, mirror self-recognition → `6.5–12.0` Piaget concrete & formal operational + analogical reasoning → `13–14` SSAT + `14.5` kindness/reciprocity → `16–18` SAT → `20–22` GRE.
    - [ ] First-sight motor spelling across the full number set, longer forms, and mixed image/text banks; frozen math/staged corpus harness for model aging.

- **0. Full Training Session:** FineWeb long run once Items 1.0 and 0.5 exit, including the first run with `minimalWFF > 0` ([DevelopmentHistory](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd)).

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
