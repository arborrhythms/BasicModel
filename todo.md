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

### Assigned to Codex (this local Mac, CPU — independent of `.state` / `ModelLoop`)

- **X6 — Post-Item-1.15 Regression Triage (`branch: codex/post-item115-regressions`):**
  - Triage and fix (or update tests asserting retired pre-1.15 interfaces for) the **59 newly reported failures** in `output/tests/post-item115-6356-summary.json`, starting with the top four clusters (`test_unified_thought_controller.py` [6], `test_item17_symbols.py` [6], `test_thought_intuition.py` [4], `test_explore_prefix_skip.py` [4]) and the remaining 39 newly failing cases. Do not change `.state` or `remember()` semantics.
- **X7 — Non-`.state` Operator & Stale Fixture Fixes (`branch: codex/operator-and-fixture-fixes`):**
  - Fix `ParseForest` root `swap` node-value recomputation & legality check mismatch (`test/test_item55_mechanisms.py::test_surface_inverses`; [OperatorCatalogue](doc/OperatorCatalogue.md) #10), `has-a` permutation asymmetry (#7), `not` omission from the loop compose menu (#1), and the five stale shared fixtures (`data/games/inventory.json`, `test/fixtures/when-readers-round4a0.json`, `test/test_thought_model_fixture.py:44`, `test/comprehension_replay.py`, `test/tetralemma_audit.py`).
- **X8 — Autograd / `while_loop` Aliasing & `SourceOrder` Hidden-Word Spin (`branch: codex/autograd-aliasing-and-sourceorder`):**
  - Fix in-place autograd violation in `GradientProjection.py:109` (`test/test_sentence_path.py`), `STMChunks.deposit` aliasing (`test/test_peer_pipeline.py::test_functional_stm_state_is_fullgraph_while_loop_safe`), and `SourceOrder` listing words dropped by `Omission.draw` (`test/test_item12_optimization.py::test_step4_cross_brick_memory_carries_across_successive_bricks`).
- **X9 — Finish stages 2 and 3 of the Gemini review task (handed over by Claude, 2026-12-12; on `main`):**
  - *Where it stands.* Built: one path per sentence (`SentencePath`, `ThoughtSnapshot`); `separateChooser` removed; proprioception with a range in `WhereRegistry`, the now on its record, Attention's sixteen percepts carried with their gradient, and an input for each row on the order-zero Σ (Alec, 2026-12-12: right, if the rows are discrete values and not a surface); the store stamps nothing and the age readers are migrated; `attend` is `look`; Attention's own trunk with `look` and `act` ([spec](doc/plans/2026-12-10-attention-look-act.md); steps 4 and 5 built 2026-12-12, acceptance checks 1, 2, 5, 6, 8 to 12 in `test/test_attention_look_act.py`); salience is the inverse of the way up (`Salience.salience`, `rows_asked_lanes`). **Alec asked for the fixes first and the tests afterwards: since `9284faaf9e` only spot checks were run.**
  - *Stage 2, to build.* (a) The state carried on the model joins proprioception: the last place attended and the look history of `Memory.ModelState` ([spec](doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md), ruling 9 and the table under it). (b) After the salience change remove what it left unused, with their tests: `Layers.SelectedSigma.back_presence_lanes`, `Salience.through_the_reading` (`test/test_item17_looks.py:107`), `BasicPercepts.where_share` (`test/test_item17_looks_round2.py`, `test/looks_round2.py`, `test/looks_where_trial.py`), and the line on `where_share` in the docstring at the head of `bin/Salience.py`; then rewrite the look, `imagine` and `visualize` tests that pinned the old shares. Measured before the change, on the unit-delay lesson model at an open look: the opening's own field carried down lit 2 of 23 occurrences; after it, 23 of 23 at the way up's own values. (c) Anything of the Attention spec's "What goes" table or acceptance checks the code does not yet meet.
  - *Left by the Attention split, to settle.* With the delimiter suppression removed a delimiter is pushed into STM as a unit like any word, and `BaseModel._stage_mixing_grammar_leaf_mask` (native byte branch) now counts a delimiter as a leaf, a step beyond the spec's rows that wants review. Tests that still assume a delimiter is not pushed and fail: `test_grammar_separator.py::test_mixing_delimiter_is_perceived_not_pushed_and_said_again` (it tests the removed exclusion; delete or rewrite on Alec's word), `test_item55_mechanisms.py::test_surface_inverses`, `test_output_percept_pyramid.py::test_returned_words_pay_for_a_transposition_with_the_same_byte_counts`, `test_native_attention_field.py::test_native_reads_one_supported_word_and_charges_only_kept_trial`; not investigated: `test_sentence_path.py::test_numeric_grammar_replays_reverse_word_arrivals` and `::test_hidden_word_changes_only_loss_targets_through_the_close`. Expectations changed because delimiters are units, worth a reviewer's eye: `test_loop_of_looks.py`, `test_item14_tree_operators.py`, `test_item17_looks.py` (30, 41), `test_item17_fragments.py` (50c to 50e), `test_native_attention_field.py`. Not done: `RequestRead` is not renamed `LookNetwork` (the spec's Names table); the checkpoint migration for `request_read.*` keys in `bin/Models.py` remains; `OperationSelectionLayer.tree_read` and its projections stay because the thought phase calls them; acceptance check 16 has no test; nothing was run under Inductor, MPS or bf16, and `test_sentence_fullgraph_regions.py::test_whole_sentence_forward_fullgraph_no_breaks` failed before the split (`GuardOnDataDependentSymNode` in `Layers._pile_layout`). Never rerun after their last edit: `test_item115_stm_cognition_bind.py`, `test_graph_idea_homomorphism.py`, `test_item17_reading_memory.py`, `test_operators_round1.py`, `test_request_read_projection.py`, `test_reduction_pressure.py`. The salience change fails `test_item11_state_and_wff.py` (lines 65, 741, 933) and `test_ltm_consolidation.py` (`test_provisioned_rows_are_real_encodings`, `test_user_rows_land_alongside_provisioned`), which pinned the old way back.
  - *Stage 3, to build.* (a) Credit leftovers of the removed trials: `_exploration_trial`, `_last_output_comparison`, `_last_thought_comparison`, the `exploration_trial` argument of `_run_batch_once`, the MTM explore/exploit overlay (`bin/Memory.py`, `trial_overlay`) and the matching docstring in `bin/TemporaryPools.py`. (b) Tests of the removed design: `test_operators_final_b.py::test_both_training_trials_share_bootstrap_snapshot`, `test_constituent_lesson.py::test_training_trajectory_selects_the_kept_trial_and_excludes_unreachable_ce`, `test_stm_mtm_identity_split.py::test_stm_parse_table_and_mtm_trial_overlay_isolation`, `test_item115_stm_cognition_bind.py::test_check4_ambiguous_antecedent_isolated_across_explore_rounds`, `test_compose_pair_driver.py::test_evaluation_repeats_the_same_program_without_an_explore_trial`, `test_review14_contracts.py::test_review17_measurement_wiring_on_one_ordinary_batch` (it runs the deleted `observer_probe.py`); `test/constituent_trajectory.py` and `test/np_trajectory.py` (two lesson calls a row and a `wins` tensor); `test/slow_weekly.py:22` and `test/fixtures/2026-10-07-operators-final/operators_gate_observer.py:40` (they name deleted scripts); some twenty tests that test present behaviour under names with `trial` or `departure`. (c) Verify that a compiled run persists a WFF. (d) The B=8 bf16 MPS Inductor run with no graph break on the final tree (Antigravity's machine by the compute split): `MODEL_COMPILE=inductor BASICMODEL_DEVICE=mps .venv/bin/python bin/bench_sentence_speed.py --batch-size 8 --mode all --warmup-bricks 1 --measure-bricks 2 --output output/bench_wff.json`, then `"total_breaks": 0` in `output/bench_wff.json/summary.json`. It last passed at `0d3cfe39e8`; the carry lost a slot, gained proprioception's rows with a gradient, and the loop's networks changed since.
  - *Tests, after the fixes.* The whole suite on the final tree. Look first at: six failures the stamp removal left unrerun (`test_item18_reduction.py` two `test_43_*`, `test_layout_removal.py::test_resolved_sentence_compresses_to_one_idea_without_composing_edges`, and what follows them in its report) and the files naming `RowTime` readers that were never run; `test_parts_of_speech.py:387`, which asserts 44 updates where `test/np_experiment.py` now budgets 22 (one of the two is wrong); `test_item13_opening_transitions.py::test_word_and_intensity_predict_their_partners_observed_fields`, which failed once on a margin at `b1543c9236`; a checkpoint saved with the operator named `attend` (its availability flag falls to the default). The Attention spec's step 6 (the rate of failed choices and the item 1.1 gates against the run before the split) is run then (Alec: "I'm ok if we test afterwards").
  - *To investigate (Alec: "codex can look into it").* Negative evidence at order zero and salience's sum, both under "Remaining code defects" below: whether `contrary` leaves zero on a trained checkpoint, and whether a concept's avoided lane should reach a percept row through the against-to-against route.
  - *Waiting on Alec, with what he needs to decide.* The expectation predictor lost its four time inputs with the stamp (`bin/Expectation.py`, `bin/Layers.py`, `bin/SymbolField.py`; first layer `4D+4` to `4D`, old checkpoints trimmed on load). Alec: "I don't have enough information to make that decision." Wanted: sequence-learning results (`test_item13_sequence_learning.py`, `test_item13_reciprocal_naming.py`) with the trimmed input against the inputs kept and fed zeros, and against the clock's code fed there, which made two of those tests fail because the present differs between training and evaluation.

### Retained by Antigravity (`ArborStudio.local`, MPS Inductor)

- **Item 1.1 & Architecture Next (`ArborStudio.local`):** [Teacher.py](bin/Teacher.py) / [Assessment.py](bin/Assessment.py) staged education + multimodal synthetic math corpus (`SyntheticMath.py`, voluntary `act()` discovery and curriculum progression); `Sleep()` & trust-bounded LTM consolidation (WikiOracle / Wikipedia trust-set learning); mereological reasoning and luminous conceptual space / luminosity measure; guarded by `B=8` default `bf16` MPS Inductor fullgraph (`0` breaks / `conflicts=0` / `0` OOM) checks.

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

Defects found and not solved, for any branch that can (Alec, 2026-12-07). A line leaves when its regression test passes on `main`.

- **Post-Item-1.15 CPU sweep on `6356e45e9` with the local checkpoint-test fix (`d2d64ad32a`, 2026-12-10):**
  - All 8,592 selected cases have outcomes across five bounded receipts: **8,027 passed, 199 failed, 355 skipped, 8 expected failures, 3 unexpected passes, 0 stopped on memory**.
  - Of the 199 failures, 140 also failed in the `ab7adc88c9` baseline and 59 were newly reported (including 6 each in `test_unified_thought_controller.py` and `test_item17_symbols.py`, and 4 each in `test_thought_intuition.py` and `test_explore_prefix_skip.py`); 46 previous failures now pass. Local comparison and receipt list: `output/tests/post-item115-6356-summary.json`.
  - *Memory-cap resolution in `d2d64ad32a`:* The ownership (`test_cognitive_state_and_attention_network.py::test_basic_model_xml_ownership_and_legacy_checkpoint_with_attention_network`) and stage-2c hierarchy (`test_stage2c_attention.py`) tests now reuse checkpoint tensor storage when editing legacy keys and passed under the 8 GiB cap (worker peaks 6.80 and 6.77 GiB; `output/tests/20261210-110912-1af81a/result.json`). During continuation, the admitted-object case in `test_relation_closing.py` reached 8.03 GiB in a shared worker and passed in a fresh worker at 3.91 GiB under the same cap; no case remained stopped on memory.

- **Learning & voluntary `act()` convergence gates (Item 1.1 / Teacher & Assessment):**
  - Untaught/ordinary chooser learning to invoke `act()` rather than spinning on inapplicable ops under `learnedLegality=true`: `test/test_item14_meta_concept.py::test_b_alternation_makes_the_word_and_the_intensity_read_each_other`, `test/test_item13_reciprocal_naming.py::test_two_names_survive_stream_reset_and_replay` (2), `test/test_item17_word_said_back.py`, `SyntheticMath.py --seed 0 --facts 1 --rounds 1 --through 'number names'` (single-word echo `0/19`, answers empty; word boundaries `57/57`), `test/test_assessment.py::test_probe_restores_memory_clocks_parameters_and_random_streams`, `test/test_form_subspaces.py::test_native_lesson_certificate`, and the two held tests on `origin/codex/sequence-and-imagine-tests` (`24e9a8bb63`: `test_ordinary_chooser_answers_held_out_parthood_through_act` across three `imagine` arms and untaught `sequence_exchange`).
  - Grammar-free reconstruction & `OrderZero` floor: `test/test_item17_echo.py` (`read_whole` at `ROUNDS=64`: bare `18/19` -> `13/19`, `.`-marked `10/19` -> `0/19`; with-grammar cells also still assert retired `walk emitted`), and `test/test_item17_looks.py::test_32b` (`xfail(strict=False)` pre-consolidation `OrderZero` weight floor).
  - Parthood without `isPart`: pure projection + graph/idea split + homomorphism test (`extend`, `intend`, graph `intersection`/`union`, idea `conjunction`/`disjunction`, `graph_overlap`, pre/post-placement homomorphism certificate) landed in `8c75637c1e` ([spec](doc/plans/2026-12-10-graph-vs-idea-operators-and-homomorphism.md), [test_graph_idea_homomorphism.py](test/test_graph_idea_homomorphism.py)); Codex #4 (`1fe8fc753a`) restated the legacy Group A `isPart` test references onto `part` / `IntensionProcess` / `TruthGroundedReasoner`; unscripted chooser discovery in `test/test_item135_parthood_loop.py` remains open.

- **Remaining code defects & architectural residue:**
  - *Complex WFFs, open after the review of `95c9d23a2b`* ([list](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#after-the-review-of-95c9d23a2b-2026-12-11)): whether a compiled run persists a WFF; the trial's index written onto STM before selection; ordinary `query` over a WFF untested; the `.when` stamped on `Ideas` rows and its readers; delimiters not yet returned as percepts; `Ideas.write_wff` two-lane evidence second-row unlinked (`row + 1`); supplied non-drawn choice credit fallback in `Models.py` (`clause_credit`); and default `trust=1.` on `store.write_wff(clauses)`. Also: LTM forgets only in Sleep (`test/test_item18_trust.py::test_55` fails after removing `Forgetting.serving_pass`), and no training or serving loop calls Sleep yet. Also: a proprioception modality for the subjective state (attention state, the now, the model's carried state), from which ages are read.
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
   - **Codex X6–X10 and follow-up branches merged into `main` (2026-12-10 / 2026-12-11):** Merged X6–X8 (`608cdbac37`, `46af40c138`, `bba63b5438`), **X9** (`865eb5b0bd`), **X10** (`e751205a20`), and follow-up fixes (`codex/scene-field-gradient` `36cb296341`, `codex/operator-device-placement` `263448fdf5`, `codex/nonloop-regressions` `fc2839826f`, `codex/grammar-thought-residue` `1fe8fc753a`). The **X11** baseline on `8169936876` is recorded above.
   - **`What.past` single-sentence training & `ModelLoop` `.state` integration:** Explicit `What.past` questions now drive single-sentence `SentencePath.output` training (`BasicModel._has_answer_supervision()` in `bin/Models.py` and `bin/SentencePath.py`), two-lane `(sought, avoided)` admission and `.state` stamping at `look()` are landed; align the runtime loop and operators with [ModelLoop](doc/ModelLoop.md#one-loop-and-complex-wffs), [STM spec](doc/plans/2026-12-09-stm-cognition-and-bind.md#where-the-code-differs-now), [Item 1.1 §11](doc/plans/2026-11-28-item1-1-math-corpus.md#11-post-item-115-reconciliation-2026-12-10), and the landed doc spec (`bfff82cbc6` / `11f95316e8`).
   - **Precise `.state` definition** (Alec, 2026-12-10; [ModelLoop](doc/ModelLoop.md#state)): `.state` is the two evidence lanes, sought and avoided, that attention writes on a percept at `look()`. A percept is admitted to the sensory cortex by the sum of the lanes, and the pair is what is written on it. It is muxed into concepts from there, so `remember()` neither writes it nor strips it and stores the idea as it stands. No label names a reading.
   - **State attention** (Alec, 2026-12-10; [State attention spec](doc/plans/2026-12-10-open-state-attention.md), [brief §11.6](doc/plans/2026-11-28-item1-1-math-corpus.md#11-post-item-115-reconciliation-2026-12-10)): built under `architecture.openStateAttention` (`true` by default): equal `RequestRead` lane starts, same-lane relative-strength max way back, two `.state` wires on `BasicPercepts`, `_percept_pair_*` delayed pair storage, and `min(s, x)` filter on order-zero Σ (`[1, 1]` matches the open pass bit-for-bit). ModelLoop and the STM spec updated.
   - **One loop and complex WFFs** ([ModelLoop](doc/ModelLoop.md#one-loop-and-complex-wffs), [Complex WFFs and fork retirement](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md)): Built (2026-12-11; [step 1](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#step-1-as-built), [steps 2 and 3](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#steps-2-and-3-as-built)): `remember` leaves STM untouched, tree-structured clause records are written at sentence close to `Ideas`/`Relations` with one row for the WFF, the charge is the `max` cover once for each row with the residual fed back, and `state_code` is removed. Each row is read once: the reading is credited by clause pairs, and `SentenceFork` and `architecture.singlePassExplore` are deleted.
   - **Explore/exploit tear-out & single-pass cleanup** (Alec, 2026-12-11; [Complex WFFs and fork retirement](doc/plans/2026-12-10-complex-wff-and-fork-retirement.md#retiring-sentencefork)): once the single complex-WFF loop replaces separate explore/exploit passes, tear out all remaining explore/exploit machinery (`SentenceFork.py`, `architecture.singlePassExplore`, `masked_action` departure-only sampling and the `composeTemperature=0` / `explorationTemperature` two-regime split in `Language.select_logits` and `data/model.xml`, cross-pass `SentenceCredit` selection/weighting helpers `costs_and_winner`/`path_comparison`/`reader_weights`/`reader_costs`/`expectation_costs`/`credit_schedule`, and cross-pass `ThoughtSnapshot`/`explorePaths` once output runs inside the loop). Switch single-pass training to direct per-round sampling (with gentler temperature / small uniform floor suited to multi-clause length and `1/q(a)` correction when `q ≠ p`, keeping `eval` greedy), and extend segment credit to score parts of the complex sentence (for example leave-one-clause-out `cover_{-k}` vs. `cover_K` against the open-attention field `F`, plus a baseline for empty-WFF rows) to replicate the explore counterfactual gradient within one sentence.
   - **Attention, `look` and `act`** (Alec, 2026-12-10; [spec](doc/plans/2026-12-10-attention-look-act.md), [brief §11.7](doc/plans/2026-11-28-item1-1-math-corpus.md#11-post-item-115-reconciliation-2026-12-10)): **not built; after Complex WFFs and fork retirement is complete.** The round's chooser is named Attention and `attend()` is named `look`. Attention reads only the cognitive state (symbols and delayed symbols) and STM. It produces the choice, and writes the values of a few neurons of its own each round as order-zero percepts (`architecture.attentionPercepts`). These are proprioception, the one thing added to the conceptual state from subjective experience: the graph uses them as it will, and `look` and `act` read them. The loop's record of the last round (which operator was chosen, whether it ran, and three rows for the state of the loop) is proprioception of the same kind. `look` and `act` each have a network of their own that reads cognition and STM; every other operator is a function of the choice. The open look becomes a `look` with the full request, through the same code as every other look. Attention's hidden layer gets a width of its own (`architecture.attentionWidth`). Removes the tree key, loop context, the Place input, the open field as an input, the open look's own path, the delimiter context, delimiter look suppression (fixing the defect where a delimiter look leaves the field unchanged: delimiters must return percepts and update the field just like any other look), and `architecture.separateChooser`; delimiters are to be learned as percepts, which will take longer to train. No question is open in the spec.
   - **Time, proprioception and implicit raising** (Alec, 2026-12-11; [spec](doc/plans/2026-12-11-time-proprioception-and-implicit-raising.md)): **mostly not built; in conjunction with Attention, sequence open.** No concept is sliced or stamped after its observation, so the store's `.when` stamp and the thought state's go; ages are read from the now on a proprioception modality that also holds Attention's percepts and the state carried on the model; LTM forgets only in Sleep, a remembered sentence at a time (built); raising an order is implicit, over a Π by place and over a Σ by time, learned by candidates that take part in the graph as concepts and symbols; the Π reads the field of activity-weighted concept vectors; the explicit raising (`PartClosing.observe_members`, `FamiliarTier` promotion, `maybe_raise_order`) is removed after that; `query` is renamed `recall`.
   - **No stored `order` on symbol or concept pointers** (Alec, 2026-12-11): remove any `order` field stored alongside a symbol or concept pointer (for example `STMChunks` `orders`/`grammar_orders`, `LTM0`/`Ideas` stored order columns, `ReferenceContext` cached order tables, and `ChunkJournal`). Every concept is addressed by its index into the concept array, so its order is read directly from that index (`order_slice` / `_row_order`).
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
