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

Current countdown milestone: **Item 1.1** (Items **1.4, 1.35, 1.3, 1.25, 1.2, and 1.15** and Codex **X5** are landed on `main` through `11f95316e8`).

### Host & Branch Coordination Rules

- **Baseline & branching:** Branch every task below directly off `origin/main` (including the reconciled Item 1.1 docs commit). One task per branch.
- **Compute split:** Codex runs CPU-only sweeps (`BASICMODEL_DEVICE=cpu`, local Mac, respecting [Testing](doc/Testing.md) worker and memory caps). Antigravity owns GPU / MPS Inductor (`MODEL_COMPILE=inductor`, `B=8` default `bf16`) runs on `ArborStudio.local`.
- **Standing constraints:** No fixed random seeds, no skipped or `xfail` tests, no loosened tolerances, zero new `_concept_row_of(` calls outside `CONCEPTUAL` ([test_item135_symbol_access.py](test/test_item135_symbol_access.py)), and **never stage or delete** untracked iCloud duplicate `* 2.*` files (`bin/Spaces 2.py`, `doc/Glossary 2.md`, `test/test_item135_sigma_lanes 2.py`).

### Integrated on `main` (2026-12-12)

- **Claude C1–C2 (`6c5260f505`..`59de59f249`):** `Salience` unclamped mean admission (`occ_state.mean(-1)`) + magnitude way-back + dead-helper removal (**R2**); `Proprioception.CarriedState` (`stm.proprioception`) + dynamic `AttentionNetwork.own` (**R1**) + unified `SharedEncoding` for Attention/`look`/`act` (**R3**) + Check 10 (**R4**); trial leftovers retired + `RequestRead` → `LookNetwork` + Check 16 + compiled-run WFF persistence; pushed-delimiter unit reading & tests (**R5**); `LookNetwork._TiledCentroid` backward fix; `Layers._pile_layout` built before compiling.
- **Codex branches integrated onto `59de59f249`:**
  - `codex/item11-teacher-and-cloud-lessons` (`e7b66404a7`): Cloud multi-question scene lessons + live-symbol `act()` Teacher/Assessment echo & delayed recall.
  - `codex/sleep-consolidation-and-implicit-raising` (`b0b97f59c5`, includes **X14** `13f2a47b50` + **C3** `1ae52e44d7`): field-form Π in production graph + Sleep both-lanes LTM consolidation + explicit raising retired.
  - `codex/s0-s1-grammar` (`cb6b4adb93`): S0/S1 grammar operation signatures, IDEA/REL separation from order, thought within focused attention, and STM memory eligibility docs.
  - `codex/x11-nonloop-regressions` (`abcc6cdce8`) + non-retired **X12** fixes from `codex/suite-cleanup-and-sweep` (`b974e096ab`): X11 non-loop regressions, stale fixtures, order-lowering cleanup, and lexical occupation replay.
  - Targeted CPU smoke verification on integrated `main`: **464 passed, 2 skipped, 0 failed** across 20 suites (`test_doc_links.py`, `test_attention_look_act.py`, `test_item11_field_pi.py`, `test_item135_consolidation.py`, `test_familiar_tier.py`, `test_layer_implicit_candidates.py`, `test_sleep_implicit_raising.py`, `test_operation_signatures.py`, `test_grammar_schema.py`, `test_grammar_sections.py`, `test_clause_grammar.py`, `test_item11_state_and_wff.py`, `test_item17_reading_memory.py`, `test_layout_removal.py`, `test_parts_of_speech.py`, `test_orders_learned.py`, `test_assessment.py` [after `Assessment.named_tree` delimiter-leaf fallback], `test_pretrain_to_age.py`, `test_synthetic_math.py`, `test_graded_lessons.py`).

### Assigned to Codex (next actions & repairs on integrated `main`, `BASICMODEL_DEVICE=cpu`)

- **Integration review** — X15 checkpoint, profiling and delimiter fixes (`a38d739e7`), X16 working roots (`eb7d47ad8`) and X17 voluntary motor credit (`88f5498a0`) are combined for testing. See [ModelLoop](doc/ModelLoop.md) and [learning measurements](doc/Testing.md#x17-learning-gates-on-cpu-2026-12-12).

- **Item 1.1 CPU sweep at `e541a15dc1`**, 2026-12-12 on ArborStudio. Run `20261212-170158-eede1c` used `env -u RUN_TRAINED -u RUN_SLOW BASICMODEL_DEVICE=cpu make test`. All 8,622 selected cases completed in 2684.425 seconds. The final counts were **8,270 passed, 2 failed, 340 skipped, 6 xfailed and 4 xpassed**. Peak aggregate memory was **11,372,869,240 bytes**. Exit 1. The [learning experiments](doc/Testing.md#item-11-full-checkout-cpu-sweeps) still leave Item 1.1 open.
- **Item 1.1 intermediate CPU sweep on ArborStudio, 2026-12-12.** Run `20261212-160716-74cd0e` at `7d8c2cdf40` used `env -u RUN_TRAINED -u RUN_SLOW BASICMODEL_DEVICE=cpu make test`. All 8,618 cases completed in 2,624.953 seconds. The runner recorded 8,262 passed, 6 failed, 340 skipped, 6 xfailed and 4 xpassed. Peak aggregate memory was 11,485,722,640 bytes. Exit 1. [Six remaining cases](doc/Testing.md#item-11-full-checkout-cpu-sweeps).
- **Item 1.1 intermediate CPU sweep** on ArborStudio, 2026-12-12. Run `20261212-142929-9cf3a4` at `9f18481e77` used `env -u RUN_TRAINED -u RUN_SLOW BASICMODEL_DEVICE=cpu make test`. All 8,609 selected cases completed in 2,659.575 seconds with 8,235 passed, [24 failed](doc/plans/2026-12-12-cpu-sweep-9f18481e77.md), 340 skipped, 6 xfailed and 4 xpassed. Peak aggregate memory was 12,103,285,232 bytes. The runner retried 49 cases after stale compiler headers. Exit 1. Repairs after this commit require a new receipt.
- **Item 1.1 CPU repairs in progress**, 2026-12-12. The [focused results](doc/Testing.md#follow-up-checks-before-the-next-full-sweep) include two 122/122 reader checks and a passing omitted-word rerun. Conditional speech, reliable marked echo, transfer, delayed recall and the held-out clause and parthood exams remain open. A clean default sweep is still required.
- **Item 1.1 full-checkout baseline** at `4d6648fec9` on CPU, 2026-12-12. [All 8,597 cases completed](doc/plans/2026-12-12-cpu-sweep-4d6648fec9.md) with 8,117 passed, 129 failed, 340 skipped, 7 xfailed and 4 xpassed. Peak aggregate memory was 9,726,978,176 bytes. All 49 archive errors cleared, with two distinct numerical failures in the layer comparisons.
- **X18 — Results of T1 on `a19bdf1653` / `a38d739e76` (Claude, 2026-12-12): MPS memory, recompiles and CPU sweep failures:**
  - [Integrated CPU checks and measurements](doc/Testing.md#x18-integrated-cpu-checks). The training boundary now releases completed graphs, prepared reads avoid several changing guards, and seat scoring uses bounded tiles.
  - **Outstanding MPS verification**. At `a38d739e76`, B=8 ran out of memory during seat scoring in the second measured batch (16.28 of 16.85 GiB). Rerun at the original 0.60 watermark. Check whether first-round allocation returns to 5.9 GiB from 11.3–11.5 GiB, count new graphs against the old 7, 5, 3, 2, 1 sequence and measure steady throughput. Trace the remaining variable-width guard in `Layers.Error.pyramid_match`. The earlier 0.064 sentences/s included compilation at a diagnostic 0.90 watermark.
  - **CPU sweep at `a19bdf1653`** (`test/test_report.py`, 3 workers, 48 minutes, peak `11.0` GiB): `7976` passed, `222` failed, `347` skipped, `7` xfailed, `4` xpassed. Every failing id grouped by first error line: [summary](doc/plans/2026-12-12-cpu-sweep-a19bdf1653.md); the tracebacks by test id: `doc/plans/2026-12-12-cpu-sweep-a19bdf1653-failures.json`.
    - `49` are artifacts of running on a `git archive` export: `test/test_attention_host_work.py` (40) and `test/test_item17_layers.py` (6) read old commits with `git show`; three `test/test_doc_links.py` cases follow `../../doc/Ethics.md` into the superproject. Claude reruns these in a full clone.
    - *Fixed by Claude:* the three loads that failed on `'ShortTermMemory' object has no attribute 'proprioception'` (`test/clock_fixtures.py` now builds the carried state with the clock's owner), and `test/test_grammar_object_leaves.py` (3), restated for a delimiter deposited as a leaf after the words.
    - **Passing in targeted reruns**. All 21 XOR cases, the ten stand-in failures, four scene range failures and the generation occupancy, unary arity, Heraclitus and positive evidence cases.
    - **Intermittent motor output**. Both tests in `test/test_output_percept_pyramid.py` passed on rerun after failures on the first integrated run. Investigate the missing period in `Felix.` and the repeated stroke `ThatThat` for `This That` before closing X15.
    - **Open**. Recheck the six `test/test_item17_echo.py` cases including the retired `walk emitted` key. Triage the remaining groups in the linked report and rerun the sweep in a full checkout to establish the new count.

- **X16 — Item 1.0: STM as an Array of Roots in Cognition (`branch: codex/item10-stm-roots-impl`, [spec](doc/plans/2026-12-11-stm-roots-in-cognition.md)):**
  - Follow the [direct recall and concurrent tree plan](doc/plans/2026-12-12-item10-recalled-trees.md) for higher-order S0 storage, direct LTM-to-STM access and parallel execution.
  - **Open Item 1.0 task.** [Compute parthood directly on conceptual codes](doc/plans/2026-12-12-item10-recalled-trees.md#5-compute-parthood-directly-on-conceptual-codes). Mirror the graph's directed structure within each Sigma space. Verify all operators against the graph, then run them without graph traversal on new and recalled roots.
  - Review the [first milestone](doc/STM.md#item-10-working-roots) and [root tests](test/test_item10_stm_roots.py). Remaining work includes retiring the inverse position index after migrating its readers and comparing parallel execution of recalled trees with serial execution.

- **X17 — Item 1.1 Learning Gates & Voluntary `act()` Convergence (`branch: codex/item11-learning-gates`):**
  - Drive single-word echo, `What.past` delayed recall, and `test/test_item135_parthood_loop.py` forward on the integrated tree (`Salience` mean, `Proprioception`, live-symbol `act()`, field-form Π, Sleep LTM consolidation) and clear remaining `test_item17_echo.py` / `test_item17_word_said_back.py` failures.

### Assigned to Claude (testing & verification on integrated `main`)

- **T1 — Full Post-Integration CPU Sweep & MPS `B=8` `bf16` Inductor Re-check:**
  - Run the bounded default CPU `make test` sweep on integrated `main` (respecting [Testing](doc/Testing.md) worker and memory caps) and report exact failing test IDs, counts, and tracebacks for Codex **X15**.
  - Once Codex **X15** lands, re-run `MODEL_COMPILE=inductor BASICMODEL_DEVICE=mps .venv/bin/python bin/bench_sentence_speed.py --batch-size 8 --mode all --warmup-bricks 1 --measure-bricks 2 --output output/bench_wff.json` on `ArborStudio.local` (`total_breaks == 0`, `0` OOM, `cprofile` pass clean).

### Retained by Antigravity (`ArborStudio.local`, MPS Inductor)

- **Item 1.1 & Architecture Next (`ArborStudio.local`):** [Teacher.py](bin/Teacher.py) / [Assessment.py](bin/Assessment.py) staged education + multimodal synthetic math corpus (`SyntheticMath.py`, voluntary `act()` discovery and curriculum progression); `Sleep()` & trust-bounded LTM consolidation (WikiOracle / Wikipedia trust-set learning); mereological reasoning and luminous conceptual space / luminosity measure; guarded by `B=8` default `bf16` MPS Inductor fullgraph (`0` breaks / `conflicts=0` / `0` OOM) checks.
- **MPS `B=8` `bf16` Inductor at `9f9e496fd3` (Claude, 2026-12-12): no graph-break count yet; three failures, all present at `f8b1e88ce6`.** Command: `MODEL_COMPILE=inductor BASICMODEL_DEVICE=mps .venv/bin/python bin/bench_sentence_speed.py --batch-size 8 --mode all --warmup-bricks 1 --measure-bricks 2 --output output/bench_wff.json`. Alec, 2026-12-12: record them here and finish C2 without the confirmation ("they may shift with integration").
  - *Fixed:* `LookNetwork._TiledCentroid` pinned the codebook `[127110, 1040]` for its backward while the codebook is written in place during the sentence (`modified by an inplace operation ... version 37; expected version 25`). It now reads the codebook as it stands at the backward, as `_CodebookNormalizedLinear` does.
  - *Open:* `torch.utils.checkpoint.CheckpointError` (recomputed tensors differ from the forward's) from the checkpoint in `bin/LookForecast.py` around `reverse(owner, focused, bank_rows)`, used when the batch is over four. Confirmed as the failing checkpoint: with `_checkpoint_occurrence_credit = False` on the owner the warm-up and both measured bricks train (16 sentences); with only `model._checkpoint_narrow = False` it still fails. A checkpoint's recomputation on MPS does run under the forward's bf16 autocast (tested directly). Suspected, not shown: the function reads the live Sigma, and the Sigma changes between the forward and the backward of the sentence.
  - *Open:* with that checkpoint off, the benchmark's `cprofile` pass (`bench_sentence_speed.py`, the `runEpoch(..., max_batches=1)` after the steady pass) raises `a trained sentence left late objectives outside its single backward: []` (`bin/Models.py`, `_run_batch_once`): the total loss carries a gradient that no registered trained objective owns. Not investigated.

### Strategic Direction & Sequencing (Alec, 2026-12-08)

1. **`apply()`/`process()` & `unapply()`/`unprocess()` landed; keep explore/exploit serial:** `IntensionProcess` (`apply`/`process`/`unapply`/`unprocess`, `extend`/`intend`, graph `intersection`/`union`) is live, and explore/exploit remains **serial** on the shared cognition graph.
2. **`Teacher()` & `Assessment()` + multimodal synthetic math playground (Item 1.1):** Fix [Teacher.py](bin/Teacher.py) and [Assessment.py](bin/Assessment.py) so staged education builds reliably on prior learned levels, using the multimodal synthetic math playground for demos and assessment up to a curriculum tier.
3. **`Sleep()` & trust-bounded LTM consolidation (WikiOracle integration):** Prioritize `Sleep()` and LTM consolidation over trusted corpora to deliver WikiOracle's user trust-set engine, with explicit learning from Wikipedia as a target test.
4. **Reasoning via mereology & luminous conceptual space:** Advance the mereological methods incrementally (`extend`/`intend`/graph `intersection`/`union`/homomorphism) and implement reading conceptual space as luminous with an associated luminosity measure (connecting to `TruthLayer.luminosity` / `TruthLayer.consistency` noted in [FutureWork](doc/FutureWork.md)).
5. **Postpone further optimization; guard fullgraph invariants:** Defer pure-speed optimization until the architecture is settled, while guarding against `torch.compile` fullgraph regressions (`B=8` `bf16` MPS Inductor sanity check remains a regression gate).
   - *Possible optimization — one operator loop over multiple states:* Once the architecture settles, measure how often concurrent `.state` readings choose the same expensive operator at the same step and benchmark batched execution with per-state chooser independence and STM scoping.

## Open issues

### Code review of `6a84898ab0` — 2026-12-12

- **High — inference fails on a populated chooser.** `AttentionNetwork._pending`
  reads `_version` on STM fields and the argument table for its eager cache key.
  Reproduced on CPU by constructing `STMChunks.empty` under `torch.inference_mode()`
  and entering the prefix branch. Inference tensors have no version counter.
  Recompute prefix rows when the inputs lack version tracking. Test two successive
  reads with a changed tree and keep the compiled path free of host cache checks.
- **High — inconsistent LTM order.** `Memory.Ideas.order_of_row` follows a
  referent, but `recall_intension` filters by the stored byte and
  `MemoryConsolidation` prefers that byte. A referenced idea written without an
  explicit order gets -1 and can be excluded even when its concept is seated.
  Use one live order lookup in recall, observations and consolidation. Check
  reseating, compaction and loading a checkpoint with stale order bytes.
- **C3 dependency — preserve the order of unseated results.** `STMChunks`
  writes a composed node with row -1. `SentenceAttends` passes its order to
  `BindSymbolLinks.allocate_in_carry` and snapshots it for `remember`.
  Reading row zero for a missing seat would silently lower such a result.
  Derive seated orders from inventory blocks and test unseated composition,
  WFF round trips and the unchanged width of Attention's STM embedding.
- **Integration follow-up.** Fixed the inference cache and unified the three
  LTM readers on `order_of_row`. The stale-checkpoint regression in
  `test/test_ideas_and_relations.py` exercises strict loading, compaction,
  filtered recall and promotion. The WFF writer also used to remove the time
  band and ignore expression order when sharing operands. It now compares the
  whole intension and the order of the unseated expression.
- **CPU comparison with untouched `6a84898ab0`.** Six failures reproduced on
  both trees. The content swap searches only vine roots (`STMChunks.binary_roots`)
  while `test_item14_stm_tree` requests an interior node. Three assertions in
  `test_item11_state_and_wff` concern salience, the open-state table and the
  avoided-lane gradient. `test_item20_round7_episodes` expects populated episodic
  slots after a native close. `test_retire_mode` fails in the grammar lesson
  because the captured leaves and supplied positions differ. Recheck these in
  X15. The stale delimiter link in the operator catalogue now points to the
  positional checkpoint test.

Defects found and not solved, for any branch that can (Alec, 2026-12-07). A line leaves when its regression test passes on `main`.

- **Post-Item-1.15 CPU sweep on `6356e45e9` with the local checkpoint-test fix (`d2d64ad32a`, 2026-12-10):**
  - All 8,592 selected cases have outcomes across five bounded receipts: **8,027 passed, 199 failed, 355 skipped, 8 expected failures, 3 unexpected passes, 0 stopped on memory**.
  - Of the 199 failures, 140 also failed in the `ab7adc88c9` baseline and 59 were newly reported (including 6 each in `test_unified_thought_controller.py` and `test_item17_symbols.py`, and 4 each in `test_thought_intuition.py` and `test_explore_prefix_skip.py`); 46 previous failures now pass. Local comparison and receipt list: `output/tests/post-item115-6356-summary.json`.
  - *Memory-cap resolution in `d2d64ad32a`:* The ownership (`test_cognitive_state_and_attention_network.py::test_basic_model_xml_ownership_and_legacy_checkpoint_with_attention_network`) and stage-2c hierarchy (`test_stage2c_attention.py`) tests now reuse checkpoint tensor storage when editing legacy keys and passed under the 8 GiB cap (worker peaks 6.80 and 6.77 GiB; `output/tests/20261210-110912-1af81a/result.json`). During continuation, the admitted-object case in `test_relation_closing.py` reached 8.03 GiB in a shared worker and passed in a fresh worker at 3.91 GiB under the same cap; no case remained stopped on memory.

- **Learning & voluntary `act()` convergence gates (Item 1.1 / Teacher & Assessment):**
  - [X17 measurements](doc/Testing.md#x17-learning-gates-on-cpu-2026-12-12) show voluntary single-word echo on practiced words. Verify transfer, marked and two-word output, conditional speech and one-look timing. Resolve the collapse to “What” after delayed-recall practice and the absence of `part` during evaluation.
  - Untaught/ordinary chooser learning to invoke `act()` rather than spinning on inapplicable ops under `learnedLegality=true`: `test/test_item14_meta_concept.py::test_b_alternation_makes_the_word_and_the_intensity_read_each_other`, `test/test_item13_reciprocal_naming.py::test_two_names_survive_stream_reset_and_replay` (2), `test/test_item17_word_said_back.py`, `SyntheticMath.py --seed 0 --facts 1 --rounds 1 --through 'number names'` (single-word echo `0/19`, answers empty; word boundaries `57/57`), `test/test_assessment.py::test_probe_restores_memory_clocks_parameters_and_random_streams`, `test/test_form_subspaces.py::test_native_lesson_certificate`, and the two held tests on `origin/codex/sequence-and-imagine-tests` (`24e9a8bb63`: `test_ordinary_chooser_answers_held_out_parthood_through_act` across three `imagine` arms and untaught `sequence_exchange`).
  - Grammar-free reconstruction & `OrderZero` floor: `test/test_item17_echo.py` (`read_whole` at `ROUNDS=64`: bare `18/19` -> `13/19`, `.`-marked `10/19` -> `0/19`), and `test/test_item17_looks.py::test_32b` (`xfail(strict=False)` pre-consolidation `OrderZero` weight floor).
  - Parthood without `isPart`: pure projection + graph/idea split + homomorphism test (`extend`, `intend`, graph `intersection`/`union`, idea `conjunction`/`disjunction`, `graph_overlap`, pre/post-placement homomorphism certificate) landed in `8c75637c1e` ([spec](doc/plans/2026-12-10-graph-vs-idea-operators-and-homomorphism.md), [test_graph_idea_homomorphism.py](test/test_graph_idea_homomorphism.py)); Codex #4 (`1fe8fc753a`) restated the legacy Group A `isPart` test references onto `part` / `IntensionProcess` / `TruthGroundedReasoner`; unscripted chooser discovery in `test/test_item135_parthood_loop.py` remains open.

- **Remaining code defects & architectural residue:**
  - *Complex WFFs, open after the review of `95c9d23a2b`* ([list](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#after-the-review-of-95c9d23a2b-2026-12-11)): whether a compiled run persists a WFF; the trial's index written onto STM before selection; ordinary `query` over a WFF untested; the `.when` stamped on `Ideas` rows and its readers; delimiters not yet returned as percepts; `Ideas.write_wff` two-lane evidence second-row unlinked (`row + 1`); supplied non-drawn choice credit fallback in `Models.py` (`clause_credit`); and default `trust=1.` on `store.write_wff(clauses)`. Also: LTM forgets only in Sleep (`test/test_item18_trust.py::test_55` fails after removing `Forgetting.serving_pass`), and no training or serving loop calls Sleep yet. Also: a proprioception modality for the subjective state (attention state, the now, the model's carried state), from which ages are read.
  - *Review defects surfaced on `6a84898ab0` (see **C1–C2** above):* `Proprioception.OWN` (`bin/Proprioception.py:39`) is read at module import time; `Salience.salience` (`bin/Salience.py:431`) uses `amax(-1)` instead of the settled unclamped mean `occ_state.mean(-1)` while `rows_asked_lanes` (`bin/Salience.py:266`) calls `sigma.back_rows` with `silent` on `against`; `SharedEncoding` packs `percepts` (`PERCEPT_SEATS=256`, silently truncating past 256) which only `RequestRead` reads (`AttentionNetwork` ignores `encoded.percepts`, `MotorNetwork` ignores `encoded.percepts`/`fields`/`tail`); `test_attention_look_act.py` Check 10 will conflict once `last_where` joins proprioception; `BaseModel._stage_mixing_grammar_leaf_mask` pushes native byte delimiters onto STM (confirmed, four old tests need updating); `Layers._pile_layout` fails Dynamo (`GuardOnDataDependentSymNode` in `test_sentence_fullgraph_regions.py::test_whole_sentence_forward_fullgraph_no_breaks`); and only spot checks ran after `9284faaf9e`.
  - *Residual into Attention* (Alec, 2026-12-11; closes when item 1.1 is complete): after a `remember` the round's cognitive state is given the residual as its open field (`Attends._choose_round`; [as built](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#step-1-as-built)). The [Attention specification](doc/plans/2026-12-10-attention-look-act.md) removes the open field from that network's inputs.
  - *Negative evidence at order zero* (Alec, 2026-12-11; to investigate): a request of `[1, 0]` on every concept and one of `[1, 1]` carried the same thing down to the percepts. Measured on a model that had read three sentences: all six entries of the order-zero Σ were at or above zero, its `contrary` parameter was all zeros, and every route was the diagonal `[[w, 0], [0, w]]`, so `SelectedSigma.back_presence_lanes` (`bin/Layers.py`), which gives a row its avoided openness through the for-to-against routes alone, returned `[1, 0]` on every row. Open: whether `contrary` leaves zero in training (check a trained checkpoint); whether a concept's avoided lane should reach a percept row through the against-to-against route; and the two descriptions of order zero (`ConceptualSpace.install_order_zero`: every weight at or above zero; `order_zero_field`: the sign of a coefficient counts presence for or against).
  - *Salience is not the inverse of the way up* (Alec, 2026-12-11: "salience should just be running the inverse"; to investigate): measured on the unit-delay lesson model at three open looks. On the way up one percept row reads every occurrence of the sentence at 0.92 to 1.0 (`PerceptField.events`). On the way back `Salience.rows_read` gives the same row 2.50 to 3.0 at those occurrences, a different scale; `through_the_reading` then keeps only the occurrences at the greatest value of their reading (2 of 23, 2 of 11, 2 of 18), and `salience` sums an occurrence's share over rows and lanes (`events = occ_lanes.sum(0).sum(-1)`), so a row asked at 1 gives a share of 3.0 before the look bounds it by the occurrence's own activity.
  - *Intrusive-logic audit residue* ([2026-12-08-intrusive-logic-audit.md](doc/plans/2026-12-08-intrusive-logic-audit.md)): explicit order-lowering for S clauses (`denoted_order` in `bin/ReferenceContext.py`, `Spaces._concept_source_order`, `bin/ChunkJournal.py`), code-created `PartsOfSpeech.py` slot classes, forced `mandatory` `symbolize`/`interpret`, and `conceptMintCount` admission (`PartsOfSpeech.flow_mask`, `ThoughtAnswer.py`, `ThoughtClosing.py`, `TreeRead.py`, and `data/complete.grammar` shortcuts removed in `1fe8fc753a`).
  - *Root `swap` bug:* `ParseForest` swaps children without recomputing node values (`test/test_item55_mechanisms.py::test_surface_inverses`).
  - *In-place autograd & `while_loop` aliasing:* `test/test_sentence_path.py` (`GradientProjection.py:109` / `similarity_codebook.lookup_rows`) and `test/test_peer_pipeline.py::test_functional_stm_state_is_fullgraph_while_loop_safe` (`STMChunks.deposit` aliasing).
  - *Hidden-word reading spin:* `SourceOrder` lists words dropped by `Omission.draw`, causing 64-round empty-close failure on Brick 2 in `test/test_item12_optimization.py::test_step4_cross_brick_memory_carries_across_successive_bricks`.
  - *Cleanup residue:* inline `.forward` grammar syntax in `data/model.xml` / `data/XOR_grammar.xml` / `MM_*.xml`, `LOOP_CONTEXT_DIM` 7→6 older checkpoint incompatibility, and CPU-weight `ModifierLayer` in `test/test_operator_catalogue.py::test_modifier_is_a_repeatable_gain_with_an_exact_witness_inverse` under `BASICMODEL_DEVICE=mps` (`test_intension_process.py::test_unprocess_and_replay_gradients_train_sigma_and_wording` under MPS as well).

- **Stale fixtures & untraced / flaky tests (to reconcile after Codex X5):**
  - *Stale shared fixtures:* `data/games/inventory.json` (`measure`, `test_game_corpus.py`), `test/fixtures/when-readers-round4a0.json` (`test_operators_round4a0.py`), `test/test_thought_model_fixture.py:44` (codebook sigmoid floor), `test/comprehension_replay.py` (`allocator.layer`, `test_item18_tree_first.py`), and `test/tetralemma_audit.py` (`IdeaRows`, `test_tetralemma_leaf.py`).
  - **X11 non-loop follow-up on `f8b1e88ce6` (2026-12-12, branch `codex/x11-nonloop-regressions`).**
    - S application preserves subject order in the reader and chunk journal. Explicit determiners retain their own order rules.
    - The game's inventory, tracked trust fixture, comprehension replay and tetralemma audit already use the current interfaces here. Updated the time-reader inventory. The model, XOR and MM XML files already use the current grammar syntax. The grounded XOR fixture still generated the old syntax and now declares both compose tiers.
    - CPU verification on `8e3925246` passed 289 targeted cases, including the interior swap, episodic slots, grammar lesson, prepared answers, unpromoted XOR, graph lifetime, and symbol access checks. This is a focused run, not the X15 sweep.
    - **Open reading-order qualification** (`test_reading_pretraining.py::test_checkpoint_certifies_sampled_and_evaluation_reading`). Excluding separator leaves from expected word positions fixed the tokenizer error. The ten-pass XOR lesson filled 1,024 LTM slots during validation. With 8,192 slots it reached save with 1,714 entries. Epoch 10 scored 9/58 sampled and 0/58 evaluation. Reload initialized four absent keys and scored 16/122 sampled and 0/122 evaluation, below the unchanged 99% gate. In a separate CPU probe of “red red”, evaluation repeatedly selected position 1 and accepted no words. Trace the choice of look versus enqueue and occurrence credit with the Attention work. The failure precedes reload.
    - Recheck after integration with implicit raising. This base still has the two-witness raising policy. Keep the subject-order assertions when replacing the explicit raising tests.
  - **X11 CPU baseline on `8169936876` (2026-12-11).** Bounded `make test` completed 6,229 cases before an 8 GiB worker limit. A fresh single-worker run completed the remaining 2,391, including the interrupted relation-closing case. All 8,620 selected IDs are accounted for exactly once. Results were 8,126 passed, 129 failed, 354 skipped, 7 xfailed and 4 xpassed. Local comparison in `output/tests/x11-8169936876-summary.json` against `post-item115-6356-summary.json`.
    - Of 199 previous failures, 92 passed and 98 still failed. Nine IDs were absent from collection. Another 31 previously passing cases failed. Largest groups were `test_item17_echo.py` and `test_orders_learned.py` (6 each), then `test_prepared_answer_boundary.py` and `test_word_admission.py` (4 each).
    - Closed for this baseline after all cases passed in `test_epoch_history.py` (6), `test_item16_values.py` (11) and `test_item135_look_history.py` (9).
  - *Pre-X5 suites still failing in X11* include `test_item17_reading_memory.py` (2), `test_item17_symbols.py` (3), `test_reading_pretraining.py` (2), `test_concept_output.py` (3), `test_item18_finish.py` (3), `test_no_graph_at_sentence_end.py` (1) and `test_sentence_compose.py::test_real_sentence_bricks_train_and_carry_context[False]`.

## Countdown to the full training session

Items count **down**: the next item to do has the highest number and **item 0 is the full training
session**. An item may be taken early when it does not depend on a higher-numbered one. "Done" lines
keep the numbers their items had when they landed. **Items 1.15 and above are complete and integrated
(2026-12-10); work is now at Item 1.1.** Earlier history and trimmed item details live in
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

- **1.1. More work on the synthetic and multimodal math corpus** (Alec, 2026-11-28;
   [brief](doc/plans/2026-11-28-item1-1-math-corpus.md)). Builds on
   what item 1.6 landed ([the item 1.6 plan](doc/plans/2026-11-18-item1-6-felt-math-world.md)) and on
   the staged corpus of item 0.5. From item 1.4: the cut of text into units is learned from nothing
   given, so the corpus must carry what the cut is to learn — single words first, then rows of two
   words, then sentences with delimiters (Alec: "lets just have a good training corpus"). From item 1.3:
   the question sets written for the personalities' comparisons ([Personalities](doc/Personalities.md))
   are taken into the corpus. Also pair with `Teacher()`/`Assessment()` repairs to reach assessment tiers
   on the simplified multimodal math playground.
   - **Reciprocal number naming remains open** (2026-12-13, `bbd42cf089`).
     After three practice rounds, two unseeded CPU runs scored 1/11 and 2/11
     intensity to word and 0/11 word to intensity in both. Reload reproduced
     all 22 answers per run and mental ages of 0.00 and 0.70 respectively.
     All 11 pairs coincided in time. Changing the intensity changed the joined
     symbol response, but matching pairs showed no consistent advantage over
     mismatches. Investigate where the model loses the association between
     each word and its intensity. Recheck both directions and prior age rungs
     after reload. See the [CPU results and probe measurements](doc/Testing.md#concept-formation-with-native-percept-and-scalar-symbol-products).
     - **Full receptive fields in ordinary Sigma and Pi rows** (2026-12-13).
       The Teacher now updates shared placement from post-attention activations
       at every order, with stable identities across practice and reload.
       Two runs from one fresh checkpoint scored 0/11 in each direction
       after three rounds with review and again after reload. All eleven
       intervals coincided in both runs. The corrected second run's Pi
       similarity gap was 0.031251 before lane subtraction. Isolate
       training state from cue order. Repeated fresh loads of the first
       checkpoint reproduced 22/22 outputs on identical cues, although
       the pre-save and restored responses differed. Recheck earlier rungs
       with the expanded inventory. See the [CPU measurements](doc/Testing.md#full-receptive-fields-in-ordinary-sigma-and-pi-rows).
     - **SharedEncoding now separates Sigma orders.** Two fresh students
       scored 2/11 and 0/11 intensity to word after reload, both 0/11 in
       reverse and age 0.00. The first gave only “five” or “three”.
       Check why paired practice fails to give a consistent matched-pair
       advantage at Pi. Measure both lanes before subtracting them and
       separate bias from input when comparing Sigma responses. Look and
       motor queries still share coordinates across orders. See the
       [corrected measurements](doc/Testing.md#sharedencoding-by-sigma-order).
     - **[Gemini handoff for reciprocal naming](doc/plans/handoff/2026-12-13-item11-for-gemini.md).**
       Test activation-only basic Pi with spatial attention for simultaneous
       stimuli. Isolate normalization across full and indexed rows from
       conceptual collection and symbolic dispersion.
     - **Placement and order remain open.** The [movement and monotonicity audit](doc/Testing.md#sigma-placement-and-monotonicity-audit)
       found implicit inhibition at every Sigma order and a change of
       factors at zero in temporal Pi. Verify directed inclusion separately
       during placement and on the forward read. Centering alone preserved
       separation without improving the nearest word–intensity matches.
     - **[Graded membership experiment](doc/Testing.md#does-graded-membership-prevent-collapse).**
       Unit L1 per full Sigma row alone still collapsed the population.
       [Sigma attraction and Pi dispersion](doc/Testing.md#sigma-attraction-and-pi-dispersion-without-sampling)
       kept positions separated over five rounds in two students. Both
       still scored 1/11 each way after reload.
       [Equal row budgets](doc/Testing.md#equal-row-budgets-with-sigma-attraction-and-pi-dispersion)
       concentrated individual weights. Pi simplex projection kept every
       row active, yet 60/64 order-two heads preferred the same input in
       each student. [Separate controls](doc/Testing.md#separating-candidate-budgets-from-concept-placement)
       exposed an empty scene timestamp. [Sharing the opening interval](doc/Testing.md#one-opening-interval-for-words-and-pixels)
       restored all eleven distinct pixel responses through order two.
       Check whether the small surviving differences predict the taught
       word after practice. Reciprocal association is still open.
       Keep the weight budget opt-in until the small-model reconstruction
       gradient is reliable. Recheck reciprocal naming after reload.
   - **Item 1.1 architecture & integration complete through `2026-12-12` (`59de59f249`..`b974e096ab`):** Landed Claude **C1–C2** (`Salience` unclamped mean, `Proprioception.CarriedState`, unified `SharedEncoding`, `RequestRead` → `LookNetwork`, pushed delimiters, trial retirement) and Codex **X11–X14**, **C3** (field-form Π + Sleep LTM consolidation + explicit raising retired), **S0/S1 grammar**, **Teacher/Cloud lessons**, and **X11 non-loop / X12 cleanup**. Remaining work is queued in **X15–X17** (Codex) and **T1** (Claude test sweeps) above.
   - **Precise `.state` & State attention (`architecture.openStateAttention`, on by default; [ModelLoop](doc/ModelLoop.md#state), [State attention spec](doc/plans/2026-12-10-open-state-attention.md)):** **integrated (`6c5260f505`).** `.state` is the two evidence lanes `(sought, avoided)` written at `look()`; salience uses the Sigma inverse per lane by magnitude and admits occurrences by the unclamped lane mean (`occ_state.mean(-1)`); dead `back_presence_lanes`/`through_the_reading`/`where_share` removed.
   - **One loop, single-tree `remember()`, & explore/exploit tear-out ([ModelLoop](doc/ModelLoop.md#one-loop-and-complex-wffs), [Complex WFFs and fork retirement](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md)):** **integrated (`8b6a9d36e9`..`9f9e496fd3`).** LTM joins nothing (`rem_cap = 1`, one tree per sentence); all explore/exploit and trial machinery (`SentenceFork`, `WalkTrials`, `trial_overlay`, deleted-trial tests) retired; compiled-run WFF persistence verified.
   - **Attention, `look` and `act` ([spec](doc/plans/2026-12-10-attention-look-act.md)):** **integrated (`6277bc299a`..`59de59f249`).** `AttentionNetwork` trunk + `LookNetwork` + `MotorNetwork` share `Encoded` and read `Proprioception.CarriedState`; delimiters are perceived and pushed as STM leaves; 3 remaining C2 items + 2 MPS Inductor issues move to **X15**.
   - **Time, proprioception and implicit raising ([spec](doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md)):** **integrated (`b1543c9236`..`b0b97f59c5`).** All Steps 1–8 landed: opaque `.when` / `4D` expectation input, `Proprioception.CarriedState`, live pointer orders (**X11**), `recall` (**X12**), candidates in graph (**X13**), field-form Π (**X14**), Sleep both-lanes LTM consolidation & explicit-raising retirement (**C3**).
   - **S0/S1 grammar signatures & STM memory eligibility (`cb6b4adb93`):** unified grammar operation signatures, IDEA/REL separation from order, thought within focused attention, and STM eligibility documentation landed.
- **1.0. Compiler work.** Built by Claude, side by side with item 0.5 on Codex (Alec, 2026-11-09).
   - **STM as an array of roots in cognition** ([spec](doc/plans/2026-12-11-stm-roots-in-cognition.md)).
     Both trees live in cognition. Verbal nodes, typically around Order 1, form the parsing
     scratchpad for constructing the object tree. STM holds ordered references to active roots.
     MTM manages their temporary nodes using the same machinery as `bind()`. First verify one
     remembered tree per sentence (`memoriesPerSentence` defaults to `1`). Then test parallel
     execution of multiple roots, preserving operand order and shared subtrees.
   Detail of each line: [the block as it stood](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd).
   - Exit: sentences/s and peak memory at the run's batch and brick size against the July baseline,
     retaken on `99207a3`, with a thought episode's step and the per-sentence time at the math corpus.
   - Compiled and eager runs of the generated math corpus (item 0.5's rows) under `RUN_SLOW` agree
     in actions, probabilities, costs and updates.
   - Four runtime failure groups from item 3.0 (2026-10-26): the weekly native-objective probe (deleted with the trials, 2026-12-12) at the
     28 GiB guard; `test/test_testpoint.py` (GPU placement at 120 s, three server queries at 30 s); three
     tests at their 45-minute caps.
   - Slowdowns to explain: the open read of 6.8-1 (2.6×); rising per-presentation runtime in the 6.1
     curriculum; slow reconstruction-cache probe compose-gradient assertion.
   - Throughput levers ([FutureWork](doc/FutureWork.md#throughput-levers-for-the-serial-loop)) and eager hot
     spots (`cs_read_memberships`, `_compose_order0`, `_reverse_field`, `refine_over_collected`,
     `_prepare_part_learning`, `FamiliarTier.observe_field`, saved-tensor hook).
   - Carried from item 1.5 (unconfirmed residue): wiring steps B, D, E
     ([zero-data-movement](doc/plans/2026-11-17-item1-6-zero-data-movement.md)); device percept lookup
     by form parts and the five profile steps / item 1.8 capture breaks ([item 1.5 plan](doc/plans/2026-11-14-item1-5.md));
     item 1.75 test speed with the second modality; gates (`fullgraph` compile, parity, before/after timing,
     no resize); open handoff surfaces ([handoff](doc/plans/2026-11-24-item1-5-handoff.md),
     [gates](doc/plans/2026-11-25-item1-5-claude-completion.md)).
   - Carried from item 2.0 (2026-11-11): thought-store growth outside compiled regions vs. accepted
     recompilation; nested-admission timing; exercising the three `torch._assert_async` sites once on MPS.
- **Item 0 binding evidence:** `test_live_pending_premise_closes_in_both_orders` keeps its strict
  arrival assertions, with `open_names=('x',)` and no named closure forcing; its
  `pending_premise_learning` artifact is unregistered. Measure live closure at the trained checkpoint
  ([as it stood](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd)).
- **0.5. Test development pass** (Alec, 2026-11-09; built by Codex, side by side with item 1;
   [spec](doc/plans/2026-11-09-item0-5-test-development.md)). On the day item 0 starts, every measurement
   it reads has a harness that has run once on a small model, and the training corpus is frozen under one
   manifest.
   - **Procedural Teacher and Assessment:** Teacher generates lessons from number names through quadratic
     equations; Assessment scores bare echo, feeling-to-word, word-to-feeling, and spoken instructions
     separately ([Course and assessment](doc/plans/2026-12-04-new-proposal-for-language.md#procedural-math-teacher)).
     On `data/Basic.xml` (`84401bf7d`, CPU), held-out word boundaries rose `0/57 -> 57/57`, while single-word
     echo scored `0/19` (`Teacher` returned `learning` at `single-word echo`; trace `dequeue`/`act` on the
     practiced forms and recheck transfer before advancing).
   - Scope (spec §5 to §10): test and harness work from items 2, 1 and 0; transformation games; frozen
     math/staged corpora; registered artifacts (built items in spec §20).
   - Exit (spec §12): byte-exact checkpoint/update restoration; missing historical whole-pullback capture;
     runtime control definitions and lesson/study bars; joint default/weekly exit with item 1.
   - Game learning stopped at its two signal nulls; bounded-test batching/fixture reuse, D5 snapshots,
     `RUN_SLOW` deferred marks, `make test_all` green once on one hash, resume certificate
     (`test/test_corpus_checkpoint.py`), and carried fixture items (`WordIdentity.refresh_property_fills`
     certificate; `test/test_sparse_concept_e2e.py::test_interpreted_object_keeps_the_native_features_in_one_row`).
- **0. The full training session**: the long FineWeb run, only with items 11–1.1 done and item 1 measured.
   Every record is kept in [the block as it stood](doc/DevelopmentHistory.md#live-items-15-to-0-as-they-stood-in-todomd).

- **Cloud persona by guided attention** (Alec, 2026-12-11): Cloud looks at one scene in several different ways, so that attention to different things in it embeds some story lines in `.state` and not others. A sentence has one path, so this replaces the removed explore paths. Cloud learns this by being asked different questions about the same scene; `Cloud.xml` needs nothing Cloud-specific. To do: lessons that ask several questions of one scene. See [Personalities.md](doc/Personalities.md).

### Done

- **Item 1.15 & Graph/Idea Split (`STM cognition interface, decaying chunks, binding-symbol MTM, extend/intend, homomorphism`)** (2026-12-10; `c31e2b2fef`, `84b37233cc`, `89424aef10`, `5daedbba12`, `6356e45e95`, `8c75637c1e`): Canonical `Ideas`/`Relations` with any-order `Ideas.order`; `DecayingSTM` ([STMWorkspace.py](bin/STMWorkspace.py)); unified refcounted `BindSymbolLinks`/`TemporaryConceptLinks` temporary concepts + pass-through symbols ([TemporaryPools.py](bin/TemporaryPools.py)) for `bind()` and novel `apply()`/`dequeue()`; live-symbol `act()` → `MotorNetwork` → `MotorCortex`; `.state`-tagged `remember()` direct to `LTM` ideas with reconstruction loss ([ValueOps.py](bin/ValueOps.py)); `WordLexicon` moved onto `ConceptualSpace` ([WordConceptPool.py](bin/WordConceptPool.py)) and `ReferenceLedger` extracted to [ReferenceLedger.py](bin/ReferenceLedger.py) (`MediumTermMemory` ratchet `(0, 0)`); retired `STM0`, `STM1`, `MTM0`, `MTM1`, `StagedIdeas`, `MTMPairRows`, `MTMLinks`, `CandidateGrowth`, `mtm._cache` views, `MTMRememberedBuffer`, `ObjectStore`, `AttentionNetwork.mtm_*`, temporary `Pi` compile pool, `think`, `imagine`, `next`, `pending()`; split idea-level `conjunction`/`disjunction` from graph-level `intersection`/`union` + added `extend`, `intend`, `graph_overlap`, and pre/post-placement mereology–codebook homomorphism test ([2026-12-10-graph-vs-idea-operators-and-homomorphism.md](doc/plans/2026-12-10-graph-vs-idea-operators-and-homomorphism.md), [test_graph_idea_homomorphism.py](test/test_graph_idea_homomorphism.py); `104 passed, 1 CPU-fixture failed` across 6 MPS suites and `B=8` `bf16` MPS Inductor `conflicts=0`, `0` OOM, steady `1.543 sent/s`; receipts in [Testing](doc/Testing.md)).
- **Items 1.3, 1.25 & 1.2** (2026-12-09; `5827cf4965`, `bbf948ea69`, `3fdd8670b1`): First-class `IntensionProcess` (`apply`/`process`/`unapply`/`unprocess`, `Sigma4`/`Pi4` pivot-free two-pass `.reverse()`, `SelectedSigma` piles), Order-0 single-`.when` delay isolation, `.state` wordline + serial explore/exploit, single-MLP `AttentionNetwork` + `CognitiveState`, chooser factoring (`-59.5%` params), layer-resident `candidates`, `bf16` + `max-autotune` defaults, single-loop `MotorField` answer cutover (`act.thought`/`answer_pyramid_cost` retired), and `B=8` `bf16` MPS Inductor (`0` steady breaks, `conflicts=0`, `0` OOM, steady `1.659 sent/s`; [Testing](doc/Testing.md)).
- **Item 1.35 (`Admission by consolidation, Sigma4/Pi4 & 1.4a/1.4b`)** (2026-12-09; `0cebf05b6d`, `f2c8b10a4b`, `1856d91245`, `e10ce762c3`): Retired `OrderZeroWiring`/`WiringSpace`/floating symbols/pivotless `SelectedSigma`, landed `SparsePositiveSVDLayer`/`SparsePositivePi`/`Consolidation.run_on_space`, two-contraries `Not()` reduction, and standing-order symbol access (`124 passed, 0 failed` across all 19 `test_item135_*.py` suites on `ArborStudio.local`; [Testing](doc/Testing.md)).
- **Item 1.4 (`Verbs in the field of concepts`)** (2026-12-09; `bd766c1596`, `4664cd0563`, `ab7adc88c9`): Single-loop `look`/`enqueue`/tree/`act` pipeline with compiled staged lexical vocabulary ([SentenceAttends.py](bin/SentenceAttends.py)), `<useGrammar>` removal ([Language.py](bin/Language.py)), `<requestReadStart>-5</requestReadStart>` ([model.xml](data/model.xml)), MTM+STM [Attention](doc/Attention.md), [ModelLoop](doc/ModelLoop.md), [OperatorCatalogue](doc/OperatorCatalogue.md) (`316 passed, 1 xfailed` + `38 passed`; [Testing](doc/Testing.md)).
- Items 1.6 and above are done and integrated (Alec, 2026-11-26). Their entries, and the full text of
  what this file held before it was trimmed, are in
  [DevelopmentHistory](doc/DevelopmentHistory.md#work-recorded-in-todomd-until-2026-11-26).
