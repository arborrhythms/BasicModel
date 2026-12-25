# Item 0.8 implementation and verification

Implemented on `main` over `a18adb87ba`, following the [Item 0.8 plan](2026-12-25-item-08-stm-intensions-graph-extensions.md).

## Producer changes

- `NotLayer` complements the bounded intension (`1-v`) independently of exchanging the positive/negative meaning halves. Both operations are involutions; no signed form value enters evidence lanes.
- STM node state is `(t_perc, f_perc, t_attn, f_attn)`. The previous two-coordinate wordline state is retained separately as `phase`. Attention updates preserve OA. Cognitive, sensory, flat STM and immutable extension views expose the same distinction. Legacy 26-column runtime STM tuples migrate their phase and initialize FA neutrally; this is not a migration of old trained projection weights.
- Explicit `is`, `is_not`, `measure_rel` (K3), `measure_lp` (LP) and `collapse` grammar operators retain their source nodes and syntactic rules. Quadratic OA/FA alignment is shared by three paired readout lanes, and speaker alignment names the two results `tau_pos` and `tau_neg`. No normalization silently removes Both/Both mass from the requested quadratic formula.
- Boolean tie preference is oriented. Negating a phrase reverses beta as well as its lanes; otherwise negation and a deterministic Boolean tie decision cannot commute. Positive beta chooses true; negative beta chooses false. Zero chooses true by convention.
- `symbolize`, `interpret`, `modifier`, `surface` and `bind` consume IDEA operands. `sign`, `project`, the eleven graph relations and the five new state relations require NODE operands. Attachment checks defined resident rows or preallocated temporary identities. Fixed-seat interpretation and unary binding now obey the same category checks as ordinary type propagation.
- Thought-level measurement and within-wordline measurement use exact K3 subtraction too. The separate long-term evidence chart helper retains its existing storage semantics.

## Fixture ports

No assertions were skipped and no tolerances or random seeds changed.

- Catalogue measurement: old normalized result `(0.8-0.5)/(1-0.8*0.5) = 0.5`; new requested K3 result `0.8-0.5 = 0.3`.
- Exit-experiment wordlines: old normalized differences `(0.65-0.15)/(1-0.65*0.15)` and `(0.80-0.05)/(1-0.80*0.05)` become the exact differences. Negative evidence `(0.75,1)` leaves `0.25`, previously `1`. These are numerically smaller because the specified measurement changed, not because the test accepts less accuracy. Wordline selection and retention assertions remain.
- Order propagation: an inner `part` relation under IDEA-only `bind`/`modifier` becomes an inner `surface` IDEA. Both parent results are IDEA. Separate new tests explicitly reject REL operands and undefined graph nodes. The pre-existing user edit to the longest-chain fixture is preserved.
- State/personality fixtures: old `STATE=21`, width 2, 26 columns become `PHASE=21`, width 2, and `STATE=26`, width 4, 28 columns. The original quadrature reconstruction assertions remain on phase.

## Verification

- Before implementation: requested indexical, catalogue and tier files: **46 passed, 0 failed**.
- Added state/grammar/compile coverage with order contracts, STM chunks, parallel WFF, personalities and Metal gates: **99 passed, 0 failed**.
- Thought measurement, exit experiment, thought catalogue, Item 0.8 and requested gates: **99 passed, 0 failed**.
- Final graph-extension coverage plus requested gates: **60 passed, 0 failed**.
- Initial speed gate: **300.05389260557735 words/s**, 9 scored steady bricks, 0 graphs, 0 program rebuilds, 0 MLX rebuilds. The MLX recorder rejects host scalar reads during page construction.

Final-source speed and full default sweep results are recorded below when complete. The speed command retains the standard MPS/MLX-native configuration, threshold 290.98, warmup, and workload. Commands use `make -o .venv/.installed-bin` to avoid reinstalling the already prepared environment; this does not modify the gate recipes.

Final-source speed gate: **299.5290185931664 words/s**, 8,859 words in 29.576433167007053 seconds across 9 scored bricks; **0 graphs, 0 program rebuilds, 0 MLX rebuilds**. Exit status 0. No page-construction host-read exception. The unscored first brick is excluded by the existing gate recipe; the ten-brick aggregate is 288.601 words/s. Log: `/private/tmp/item08-speed-final.log`.

## Full default sweep and repairs

The required full default sweep completed **9,750/9,750** cases in 2,150.77 seconds: **9,326 passed, 88 failed, 326 skipped, 6 xfailed, 4 xpassed**. No skip or xfail was added by this change. Both stop gates passed: numeric XOR convergence and the current shared-class denotation test (`test_a_previously_named_shared_concept_keeps_its_denotation`). Receipt: `output/tests/20261225-074213-2b488b/result.json`; complete failure messages: `/private/tmp/item08-full-tracebacks.txt`.

The sweep exposed two additional producer defects in the state migration:

- The legacy shared encoder's proposed leaf still supplied a two-coordinate phase where its four-coordinate node state was required. It now supplies OA from the leaf evidence and neutral FA.
- The graph attachment path updated stored FA even when the attachment was rejected or absent. It now commits that update only on a successful attachment. The existing remember/no-op preservation assertions remain unchanged.

Negation's declared footprint now includes `form`, matching its implementation.

Additional exact fixture ports from the sweep:

- Clause signatures now expect NODE operands and explicitly reject lifting/lowering a REL; the IDEA lift/lower check remains.
- The pinned grammar contains the five new rules, their predicate identities, reverse syntax records, and tightened operand categories. The feasibility audit lists 47 upward operations (previously 42), including the five new readouts.
- Concept, meaning-layout, tetralemma and dispatcher tests expect `1-v` on the form and the same independent pole swap. The exact full-code involution probe now uses dyadic values in the declared `[0,1]` domain, retaining zero tolerances and checking derivative `-1`; no random stream is selected.
- Remaining measurement expectations use `.5-.25` instead of `2/7`, `.8-.5` instead of `.5`, and `.7333333333-.2` instead of `.625`.
- Single-pump and superposition fixtures retain their quadrature checks on PHASE. Newly occupied nodes explicitly expect neutral FA rather than all-zero state.

An isolated archive of unmodified HEAD reproduced the attention-hook failure and both reference-description failures (3 failed). The transparent-wrapper event test passed there (1 passed): its difference must be accounted for by the new negation contract, not labelled pre-existing.


## Final correctness status

The post-sweep checks verify **35 of the 88 original failures repaired**, leaving **53 unresolved broader-suite failures**. This is targeted verification, not a second full sweep: the repository instructs rerunning repaired files rather than repeating the default sweep. No claim is made that all 53 are pre-existing. Three were independently confirmed on unmodified HEAD; others include learning certificates, old gradient assumptions, numeric target shapes, and Inductor replay parity. Their complete original tracebacks are in `/private/tmp/item08-remaining-failures.txt`; the resolution mapping is `/private/tmp/item08-failure-accounting.json`.

- Grammar/phase/operator ports: 466 passed, 1 grammar-fixture failure; that fixture was subsequently corrected.
- Legacy attention, compiled persistence, operator and requested gates: 470 passed, 3 failures (two fixture omissions subsequently corrected; the Inductor replay-parity case remains unresolved).
- Final identity/operator/requested/documentation files: 385 passed, 1 self-inverse syntax-name fixture failure; that entry was corrected.
- Final complete grammar-schema file: **96 passed, 0 failed** (`output/tests/20261225-083112-c8b28f/result.json`).
- The requested indexical prerequisites, operator catalogue and operator tiers all pass, together with all 14 new Item 0.8 cases (**60/60** in that selection).

The transparent-wrapper event fixture now distinguishes the complemented clause form from the retained event content. It still requires exactly one event, at the explicit event-occurrence address, and exact storage count (four rows instead of three). Operator-write equivalence supplies the same declared truth-action metadata as the actual operator path. No preservation assertion was removed.

### Unresolved cases from the full sweep

- `test/test_attention_look_act.py::test_6_attention_decides_on_the_rounds_encoding_alone_and_the_pump_asks_no_look`
- `test/test_candidate_budget.py::test_fresh_model_and_real_optimizer_enforce_both_budgets`
- `test/test_grounded_xor.py::test_native_unseeded_xor[0-4]`
- `test/test_grounded_xor.py::test_native_unseeded_xor[0-8]`
- `test/test_grounded_xor.py::test_native_unseeded_xor[1-4]`
- `test/test_grounded_xor.py::test_native_unseeded_xor[1-8]`
- `test/test_grounded_xor.py::test_native_unseeded_xor[2-4]`
- `test/test_grounded_xor.py::test_native_unseeded_xor[2-8]`
- `test/test_item10_operator_loop.py::test_replay_scores_both_variants_like_full_legal_menu`
- `test/test_item135_assessed_operators.py::test_assessed_operators_open_at_their_earned_age`
- `test/test_item13_opening_transitions.py::test_word_and_intensity_predict_their_partners_observed_fields[linear]`
- `test/test_item13_opening_transitions.py::test_word_and_intensity_predict_their_partners_observed_fields[sigma_pi]`
- `test/test_item14_full_matrices.py::test_3_the_xor_lesson_is_learned_with_the_setting_on`
- `test/test_item14_not_trying.py::test_e_the_gradient_reaches_the_compose_chooser_and_lowers_done`
- `test/test_item17_echo.py::test_echo_a_word_with_its_own_look`
- `test/test_item16_alphabet.py::test_a5_xor`
- `test/test_item16_values.py::test_v5_xor_from_input_to_output`
- `test/test_item17_code.py::test_48_the_lessons_concepts_told_apart`
- `test/test_item17_code.py::test_49_the_numeric_certificate_keeps_its_bar`
- `test/test_item17_echo.py::test_echo_a_word_and_its_mark_read_whole_by_a_model_that_reads`
- `test/test_item17_echo.py::test_echo_a_sentence_of_two_words`
- `test/test_item17_one_reconstruction.py::test_text_model_with_no_grammar_one_reconstruction_is_the_open_fields_inverse`
- `test/test_item17_reading_memory.py::test_the_stm_head_names_the_operators_and_their_operands`
- `test/test_item17_word_from_concept.py::test_the_leaf_filled_by_its_concepts_inverse`
- `test/test_item17_word_said_back.py::test_the_answer_depends_on_the_spoken_request`
- `test/test_item18_expect.py::test_81_expectation_restores_the_omitted_native_word`
- `test/test_item18_places.py::test_66_numeric_certificate_on_level_percepts`
- `test/test_item18_stack.py::test_80_numeric_certificate_keeps_its_bar_with_the_stack_built`
- `test/test_item20_round7_episodes.py::test_content_query_retains_entries_in_requesting_stm_and_preserves_perception`
- `test/test_learned_legality.py::test_the_words_left_row_teaches_attention_what_cannot_run`
- `test/test_item18_trust.py::test_51_training_and_serving_keep_the_same_open_answer_and_different_authority[False]`
- `test/test_joint_objectives.py::test_real_sentence_roots_and_final_ends_have_same_canonical_roles`
- `test/test_math_chain_section14.py::test_forced_c_e_closings_exercise_empty_search_mint_and_question_storage`
- `test/test_mind_generativity.py::test_current_grammar_recovery_by_depth_training_and_chain_length`
- `test/test_mtm_remember_and_states.py::test_attention_network_reads_reserved_tail_uniformly_and_owns_params_cleanly[sigma_pi]`
- `test/test_objective_ownership.py::test_trial_consumers_share_one_record_and_answer_cannot_write_it`
- `test/test_mnist.py::test_real_mnist_subset_trains_one_short_batch[False]`
- `test/test_mnist.py::test_real_mnist_subset_trains_one_short_batch[True]`
- `test/test_output_percept_pyramid.py::test_returned_words_pay_for_a_transposition_with_the_same_byte_counts`
- `test/test_pretrain_to_age.py::test_guided_scene_training_reads_each_cue_before_the_same_field`
- `test/test_reference_description.py::test_ordinary_description_keeps_its_phrase_and_scores_by_containment[headless]`
- `test/test_reference_description.py::test_ordinary_description_keeps_its_phrase_and_scores_by_containment[noun-head]`
- `test/test_reading_curriculum.py::test_supplied_text_reader_preserves_shared_work_spent_during_sentence_scoring`
- `test/test_reduction_pressure.py::test_native_packed_unary_preference_still_records_every_sentence`
- `test/test_sentence_path.py::test_kept_verbal_output_trains_the_motor_network_from_live_cognition[inverse_sigma_pi]`
- `test/test_sentence_path.py::test_kept_verbal_output_trains_the_motor_network_from_live_cognition[inverse_sigma_pi-uncut]`
- `test/test_thought_intuition.py::test_firing_metadata_reaches_chooser_and_choice_loss_reaches_its_parameters`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[4-0]`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[4-1]`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[4-2]`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[8-0]`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[8-1]`
- `test/test_word_admission.py::test_33_grounded_xor_with_word_boundary[8-2]`

## Accepted speed after sweep repairs

`make -o .venv/.installed-bin speed_gate` on the final producer source exited **0**:

- **300.6269929811283 words/s** (threshold **290.98**).
- 8,859 words / 29.468411708978238 seconds, 9 scored steady bricks.
- **0 graphs, 0 program rebuilds, 0 MLX rebuilds**.
- No host-read exception during MLX page construction.
- The unchanged gate excludes its first measured brick; the all-ten-brick aggregate was 289.397 words/s.
- MPS, MLX-native, bf16, B=48, four cortices, the standard warmup and workload. Source is the working-tree implementation over `a18adb87ba`, not a new commit.

Final speed log: `/private/tmp/item08-speed-accepted.log`. Changes remain in the `main` working tree. The original plan, `.claude/`, and pre-existing `todo.md` edits were preserved.
