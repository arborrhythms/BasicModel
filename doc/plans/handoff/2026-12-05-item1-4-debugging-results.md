# Item 1.4 debugging results

The local BasicModel branch `item1-4` contains 13 commits from the requested `main` revision `0fdd102b7c` through `0c1c6b83d3`. Each row below names the addressed handoff test. The commit column refers to the local BasicModel repository.

## Sections 3.2 and 5a

| Test | Result and cause | Commit |
|---|---|---|
| `test_item17_echo::test_echo_a_word_and_its_mark_with_its_own_looks` | Passed with the canonical reading operators. The untrained reader repeated unary operators. | `93764256ca` |
| `test_item17_root_trace::test_the_word_from_its_look_to_the_walks_leaf` | The canonical operators addressed the original repeated ask/lift and capacity failure. All five training rounds passed in isolation and on ArborStudio. A separate full-length local run failed before the optimizer step with non-finite gradients in the concept and attention parameters. Two subsequent full-length runs with autograd anomaly detection passed, so the originating operation is unresolved. | `d67e45d08f` |
| `test_item17_echo::test_the_state_is_enough_for_two_words` | Passed with the canonical reading operators, allowing the second word to arrive. | `93764256ca` |
| `test_item17_word_said_back::test_production_operands_are_available_before_the_answer_is_scored` | Passed with the canonical reading operators. The earlier fixture could spend its rounds on the first word. | `93764256ca` |
| `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word` | Passed with attend and interpret available for the departure at the second word. | `fba4513414` |
| `test_item17_looks::test_38a_every_word_is_read_once` | Passed with attend and interpret available for the supplied reading. | `fba4513414` |
| `test_item17_looks::test_30_33a_35_36_42_the_bank_the_where_wires_garbage_the_same_look_and_an_unknown_word` (§5a) | Passed. The supplied reading now reaches the unknown word under the fixture’s named operators. | `fba4513414` |
| `test_interpret_bias::test_fresh_reader_interprets_each_word_once` | Passed the original assertions after 32 teaching presentations. The untaught model repeated marker. | `74469e5219` |
| `test_reading_curriculum::test_curriculum_gate_counts_one_word_only_for_active_rows` | Passed with attend, interpret and surface available. | `fba4513414` |
| `test_native_attention_field::test_native_reads_one_supported_word_and_charges_only_kept_trial` | Passed under the same menu. The original trial-meter assertion is intact. | `fba4513414` |
| `test_item20_round5_repair::test_default_pinned_banks_use_the_declared_word_bound` | Changed the obsolete operator-bank size assertion to one slot per attention round. The word and byte bounds still apply. | `e486729c98` |
| `test_grammar_object_leaves::test_grammar_deposits_each_word_with_its_own_code[aligned]` | Passed with attend and interpret. The fixture now deposits one leaf per word. | `fba4513414` |
| `test_interleave_lifecycle::test_failed_open_read_leaves_the_input_and_teacher_address` | Passed with the named ladder reading operators. The retry still checks the input and teacher address. | `fba4513414` |
| `test_interleave_lifecycle::test_input_encoder_bytes_and_sentence_boundaries` | Passed with the named ladder reading operators. The byte and boundary assertions are intact. | `fba4513414` |
| `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks` | Passed when supplied the sum operation that the cross-brick memory fixture exercises. | `93764256ca` |
| `test_item14_unmuxed_read::test_2_a_words_symbol_returns_its_rows_and_no_others` | Passed after selecting Felix’s actual staged slot, including delimiters, and declaring the fixture’s one-concept inverse wiring. | `f98b81f0fa` |
| `test_item17_in_order::test_a_supplied_reading_in_order_scores_in_order_and_the_exchanged_one_does_not` | Passed with attend and interpret available to the supplied reading. | `fba4513414` |
| `test_math_chain::test_the_ordinary_vp_composes_by_supplied_looks_that_are_charged` | Passed four independent starts. Named the ordinary verb rule for the VP and supplied the source-order reading. The untaught model had repeated marker and lift. Word admission, composition and positive meter charges are all still asserted. | `0c1c6b83d3` |
| `test_percept_collection_binding::test_bind_percept_collection_reads_membership_not_coordinate_overlap[2.0-True]` | Passed. The scalar was present, but the interval’s randomly signed witness weights could give it zero membership. Declared positive witness weights in the fixture. All four boundary values passed, with three additional passes at 2.0. | `3c9bf6e52a` |
| `test_selected_relation_meaning::test_forward_anchor_capture_survives_text_and_grammar_changes` | Passed six independent runs. Repeated attend and done left one of the two anchor readings empty. Supplied both one-word readings. | `08c8ab1d99` |
| `test_form_subspaces::test_native_lesson_certificate` | Passed six independent starts. Exact spelling and strict form containment are checked on the nominating word percepts. The concept-field test now checks that both concepts have positive evidence at the plural occurrence and a later look narrows to one word. Against evidence remains possible for either concept. | `3225607f15` |
| `test_item135_look_history::test_compose_round_history_records_the_grammar_choice_through_done` | Trace only. The test unpacks three values from a four-value chooser call. The compiler wraps that exception in a higher-order loop error. The separate whole-sentence capture failure comes from `setW`. | — |
| `test_item16_things::test_e7_put_back_with_a_sentence` | Passed after setting each nominated concept’s inverse to its own percepts in this exact image reconstruction fixture. The equality assertions are intact. | `f98b81f0fa` |
| `test_item18_trust::test_51_training_and_serving_keep_the_same_open_answer_and_different_authority[False]` and `[True]` | Putting conjunction on the active grammar menu addressed the observed extra write. Moved the existing root check before retrieval to confirm both paths write one two-child conjunction at the expected trust. Both reached the later `best_match` evidence assertion on ArborStudio and failed there, as on older main. One local training run instead closed on a single word. A diagnostic that supplied both words and the compose choice still missed a clause write on one of three training runs, so that experiment was left out. | `1e5a921c4a` |

## Section 3.3

| Test | Result and cause | Commit |
|---|---|---|
| `test_ltm_consolidation::TestProvisioning::test_provisioned_rows_are_real_encodings` and related provisioning tests | The representative case passed in targeted testing. The previously reported intermittent miss is unresolved. Supplying looks during truth provisioning remains a design decision under section 5. | — |
| `test_identification_evidence::test_native_sentence_carries_paired_identification_to_its_row` | Passed six independent starts. Compare the stored input evidence at admission. The closing thought can change the final field’s evidence. Added a check that the final field still points to the admitted row. | `6f88870104` |
| `test_item20_round7_episodes::test_content_query_retains_entries_in_requesting_stm_and_preserves_perception` | Passed with a supplied one-word reading. The original fixture could use its rounds without writing the clause it queried. | `93764256ca` |

## Section 3.4

Commit `7b67a5ee99` releases a stream’s trial stores when its sentence closes with neither a clause nor a location. Retaining every finished path reproduced the overflow on the eighth training call. After the fix, all 15 calls completed with all 30 paths retained and zero live trial leases after each close. The extended regression also checks that releasing one stream preserves its neighbor’s live tree. The shared-strata case and clause-scope tests passed (7 tests). The separate finite-coordinate exception mentioned in the handoff was not reproduced in this probe.

## Verification

- At the trial-release commit, the 31 surviving files from “Picking this up” had 451 passed, 5 failed, 11 skipped and 2 existing expected failures. The list’s 32nd file, `test_item14_round_ranges.py`, was deleted before the requested starting commit. All five failures also occurred in Claude’s cleanup run. Three were subsequently fixed on this branch (the unknown word, cross-brick memory and fresh reader). The other two concern the output walk and whole-path omission.
- During iteration, the pinned-bank file also exposed an unrelated missing-configuration exception mismatch (`KeyError` where the test expects `ValueError`). Both bank tests passed.
- The final revision `0c1c6b83d3` ran the 31 regression files and 23 additional assigned case IDs on ArborStudio with a newly taught cut. In 492 cases, 474 passed, 5 failed, 11 skipped and 2 were expected failures. The failures were the output walk, whole-path omission, loop-history capture, and both trust variants. All 25 of the other 28 assigned cases passed in that run.
- The same 28 selected cases on the laptop gave 24 passed and 4 failed. The additional failure was the intermittent non-finite gradient in the word-to-leaf test.
- The full suite ran on the starting revision, not on the final revision. At `0fdd102b7c`, pytest reported 7,509 passed, 108 failed, 57 errors, 355 skipped, 7 xfailed and 4 xpassed. Comparing distinct JUnit case IDs to the earlier `c2da3aab78` baseline gives 26 cases that passed there and failed or errored on the pinned revision. Twenty of those 26 appear in the handoff’s earlier list of 25. Of the 26, 17 passed on the final regression run, one remained failing (the trace-only loop-history case), and eight were outside the final selection. Counts by distinct case ID differ from pytest totals because multiple reports can share an ID.

## Pinned revision versus the older baseline

These cases passed at `c2da3aab78` and failed or errored at `0fdd102b7c`. The last column gives the result at the final revision when that case was included in the regression run.

| Test | Pinned revision | Final regression run |
|---|---|---|
| `test_form_subspaces::test_native_lesson_certificate` | failure | passed |
| `test_grammar_object_leaves::test_grammar_deposits_each_word_with_its_own_code[aligned]` | failure | passed |
| `test_interleave_lifecycle::test_failed_open_read_leaves_the_input_and_teacher_address` | failure | passed |
| `test_interleave_lifecycle::test_input_encoder_bytes_and_sentence_boundaries` | failure | passed |
| `test_interpret_bias::test_fresh_reader_interprets_each_word_once` | failure | passed |
| `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks` | failure | passed |
| `test_item135_look_history::test_compose_round_history_records_the_grammar_choice_through_done` | failure | failure |
| `test_item14_unmuxed_read::test_2_a_words_symbol_returns_its_rows_and_no_others` | failure | passed |
| `test_item16_naming::test_n1_interpret_makes_nothing` | error | outside final run |
| `test_item16_naming::test_n2_each_known_alone` | error | outside final run |
| `test_item16_things::test_e7_put_back_with_a_sentence` | failure | passed |
| `test_item17_echo::test_the_state_is_enough_for_two_words` | failure | passed |
| `test_item17_in_order::test_a_supplied_reading_in_order_scores_in_order_and_the_exchanged_one_does_not` | failure | passed |
| `test_item17_looks::test_38a_every_word_is_read_once` | failure | passed |
| `test_item17_word_said_back::test_production_operands_are_available_before_the_answer_is_scored` | failure | passed |
| `test_item18_finish::test_equal_codes_are_said_by_their_given_object_references` | failure | outside final run |
| `test_item20_round5_repair::test_default_pinned_banks_use_the_declared_word_bound` | failure | passed |
| `test_loop_of_looks::test_10_interpret_departure_keeps_the_focus_that_reached_its_word` | failure | passed |
| `test_native_attention_field::test_native_reads_one_supported_word_and_charges_only_kept_trial` | failure | passed |
| `test_one_attention::test_native_attention_keeps_every_complete_letter_run` | failure | outside final run |
| `test_percept_collection_binding::test_bind_percept_collection_reads_membership_not_coordinate_overlap[2.0-True]` | failure | passed |
| `test_reading_curriculum::test_curriculum_gate_counts_one_word_only_for_active_rows` | failure | passed |
| `test_reading_curriculum::test_order_lesson_gate_reports_list_inverse_separately` | failure | outside final run |
| `test_reduction_pressure::test_native_packed_unary_preference_still_records_every_sentence` | failure | outside final run |
| `test_sentence_fullgraph_regions::test_whole_sentence_forward_fullgraph_no_breaks` | failure | outside final run |
| `test_whole_path_repairs::test_two_explore_paths_credit_their_own_compose_and_attention_state` | failure | outside final run |
