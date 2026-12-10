# Operator Catalogue

For implementers. [The Model Loop](ModelLoop.md) says what each operator does; this page lists every dispatch spelling of [complete.grammar](../data/complete.grammar) with the test that checks it, and records where the code and the grammar file disagree. The tables are read by [test_operator_catalogue.py](../test/test_operator_catalogue.py).

## Inventory

The dispatch spellings of [complete.grammar](../data/complete.grammar), by the list each is declared in.

| Phase | Operations |
| --- | --- |
| Percept synthesis and analysis | `boundary`, `synthesize` |
| Compose and generate | `conjunction`, `disjunction`, `symbolize`, `interpret`, `part`, `whole`, `implies`, `ask`, `not`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `compound`, `surface`, `swap`, `marker` |
| Additional compose rules | `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity`, `sign`, `bind`, `measure`, `pending` |
| Thought at a completed boundary | `ask`, `query`, `part`, `whole`, `not`, `non`, `bind`, `exist`, `define`, `is-a`, `has-a`, `infer`, `inferBackward`, `intuit`, `implies`, `act`, `measure`, `boundary`, `internalIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` |
| Loop controls | `attend`, `enqueue`, `dequeue`, `apply`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `extend`, `intend`, `intersection`, `union`, `nothing`, `everything`, `remember`, `imagine`, `noun`, `verb`, `act`, `done`, and `Delimiter1` through `Delimiter16` |

Each spelling with the test that checks it. T1 is a unary rule on the tree, T2 a binary one; P, C and A are perception, cognition and action at a round; S2 is a thought on a closed sentence.

| Accepted spelling | Category and effect | Unit or focused behavioral test |
| --- | --- | --- |
| `symbolize`, `interpret` | T1. A concept to its symbol; a symbol to the other concept it holds. | [test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word](../test/test_item14_symbolize.py) |
| `sign` | T1. Keep the word as its lexical carrier. | [test_sign_keeps_the_lexical_carrier](../test/test_operator_catalogue.py) |
| `measure` | T1 and S2. Cancel shared evidence; the remainder stays on the winning lane. | [test_measure_cancels_shared_evidence_in_scope](../test/test_operator_catalogue.py) |
| `lift`, `lower` | T1. One order up; one order down; inverses. | [test_72_lift_and_lower_have_opposite_orders_and_kernels](../test/test_item18_operators_a.py) |
| `marker` | T1. Shift the lanes by the form; keep the form. | [test_86_marker_preserves_form_and_has_an_exact_selected_inverse](../test/test_item18_marker.py) |
| `pending` | T1. Mark an operator awaiting its operand. | [test_pending_preserves_the_operator_cue](../test/test_operator_catalogue.py) |
| `ask` | T1 and S2. Mark a question; in thought, descend into it. | [test_ask_preserves_the_complete_open_question_and_schedules_same_controller](../test/test_query_executors.py) |
| `conjunction`, `disjunction`, `not`, `non` | T2: idea/intension (min for, max against); (max for, min against). T1 and S2: exchange the lanes; clear them. | [test_35_operator_sets_use_the_common_two_lane_logic](../test/test_item18_extend.py) |
| `add`, `subtract`, `multiply`, `divide` | T2. Arithmetic in the chart, on each lane alone. | [test_71_arithmetic_is_in_the_chart_on_each_lane](../test/test_item18_operators_a.py) |
| `part`, `whole` | T2 and S2. Ordered parthood, and its converse; in thought, graded containment. | [test_geometric_part_and_whole_restrict_the_first_operands_domain](../test/test_item13_stm_prediction.py) |
| `implies` | T2 and S2. Ordered antecedent and consequent; in thought, containment. | [test_closing_part_and_implies_never_ask_thought_authorization](../test/test_sentence_identity.py) |
| `compound` | T2. Two constituents as one, headed by the second. | [test_compound_inverse_search_is_bounded_by_the_supplied_primed_symbols](../test/test_compound_cases.py) |
| `surface` | T2. A surface form attached to its content. | [test_surface_content_chart_and_witness_inverse](../test/test_identity_cube.py) |
| `swap` | T2. Exchange the children of a held binary node. | [test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps](../test/test_stm_parse.py) |
| `bind` | T2 and S2. Fill an open reference with a chosen referent. | [test_bind_menu_excludes_unknown_result_order_and_preserves_legal_referents](../test/test_trust_round2.py) |
| `overlap`, `underlap`, `complement`, `connected` | T2. Common parts; common wholes; the second less the first; overlap or shared boundary. | [test_book_relations_return_their_witness_fields](../test/test_item13_stm_prediction.py) |
| `internalIdentity` (internal identity) | T2 and S2. Agreement of the two operands' parts. | [test_internal_identity_compares_all_represented_parts_in_both_directions](../test/test_item13_stm_prediction.py) |
| `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` | T2 and S2. Agreement of wholes; of parts and wholes; of referents. | [test_identity_equations_compare_external_isomorphic_and_referential_identity](../test/test_item125_state_and_personalities.py) |
| `attend` | P. One look replaces the attended buffer. | [test_each_look_records_its_request_and_the_where_and_code_of_its_word](../test/test_item17_tree_attend_trial.py) |
| `enqueue` | P. The buffer's unit becomes a leaf at the end of the vine. | [test_i_a_look_alone_keeps_nothing_in_stm_and_an_enqueue_keeps_its_percepts](../test/test_item14_single_output.py) |
| `conceptualize`, `visualize` | P. Buffer to field through one Σ; field or rooted STM entry back to buffer. | [test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows](../test/test_item14_tree_operators.py) |
| `Delimiter1–Delimiter16` | P. A delimiter read sets a learned context for the chooser. | [test_each_delimiter_can_supply_its_own_context](../test/test_item135_delimiters.py) |
| `apply` | C. Present the root to the field and remove it. | [test_apply_presents_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
| `parts`, `wholes`, `cognize` | C. The field down, up, or up then down with the delay (`attend`/`cognize` decay STM recency by `1/8`). | [test_field_directions_and_one_pump_delay](../test/test_item14_tree_operators.py) |
| `extend`, `intend` | C. Illuminate parts (`.reverse()`) and wholes (`.forward()`) independently; triangulate spreading activation back to peak concept. | [test_extend_illuminates_parts_and_wholes_without_sibling_bleed](../test/test_graph_idea_homomorphism.py) |
| `intersection`, `union` | C. Bilattice intersection/union directly on live graph node activations in `CognitiveState` (and incoming STM extension); `visualize` reads overlap as input. | [test_graph_intersection_union_and_overlap_with_visualize](../test/test_graph_idea_homomorphism.py) |
| `nothing`, `everything` | C. Darken (zero) or illuminate (full `for`) the symbolic field. | [test_nothing_and_everything_darken_and_illuminate_field](../test/test_item14_tree_operators.py) |
| `imagine` | C and P. The field down through every order, and what it lights into the buffer. | [test_imagine_falls_through_every_order_and_fills_the_sensory_buffer](../test/test_item14_tree_operators.py) |
| `noun`, `verb` | C. Keep the one strongest active concept that reads one time, or two; darken the rest. | [test_concept_temporal_arity_identifies_one_time_nouns_and_two_time_verbs](../test/test_item115_stm_cognition_bind.py) |
| `remember` | C. Snapshot the STM root as it stands, neither writing nor stripping `.state`, clear STM, charge conceptual-field reconstruction loss, and commit directly to `LongTermMemory` (`Ideas`) on close. | [test_remember_writes_directly_to_ltm_with_recon_loss](../test/test_mtm_remember_and_states.py) |
| `dequeue` | C. Transfer the head entry's symbol back into cognition (`CognitiveState`) and remove it from STM; inverse of `enqueue`. | [test_dequeue_drops_the_oldest_entry_and_uses_it_for_nothing](../test/test_item14_tree_operators.py) |
| `act` | A and S2. Map live symbols (`CognitiveState`) via `MotorNetwork` into a `MotorCortex` brush stroke accumulating until close; in thought, record an emission. | [test_act_reads_live_symbols_without_popping_stm](../test/test_item14_tree_operators.py) |
| `done` | A. Close the row. | [test_done_without_act_leaves_motor_output_empty](../test/test_item14_tree_operators.py) |
| `query` | S2. Recall the best match for the top of STM. | [test_content_query_keeps_all_roles_and_conflicting_fact_sources](../test/test_query_executors.py) |
| `exist` | S2. The evidence the description itself carries. | [test_40_signed_existence_is_maximum_and_analogy_is_separate](../test/test_item18_extend.py) |
| `is-a`, `has-a` | S2. Graded containment; written as a Π or a Σ relation. | [test_directed_definition_queues_one_bridge](../test/test_item18_operators_a.py) |
| `define` | S2. Equality of the two codes; both directions written. | [test_74_define_writes_two_parts_and_counts_their_witnesses](../test/test_item18_operators_a.py) |
| `infer`, `inferBackward` | S2. A rule applied to a premise; a rule's antecedent sought as a subgoal. | [test_backward_writes_unknown_question_then_forward_uses_filled_premise](../test/test_thought_infer.py) |
| `intuit` | S2. The learned intuition deposits into the knowing field. | [test_intuit_deposits_its_intuited_basic_block_then_closes](../test/test_item18_shared_expectation.py) |
| `boundary` | S2 and percept cover. The least whole holding both with no third part between. | [test_boundary_thought_finds_contiguous_whole_and_rejects_intruder](../test/test_item125_state_and_personalities.py) |
| `synthesize` | Percept cover. Two parts added; analysis recovers them. | [test_synthesis_analysis_recomposes_the_percept](../test/test_operator_catalogue.py) |

## Review: where the code and the grammar disagree

Found by reading the code at `ab7adc88c9`. The changes from there to `b54af185ff` (the shared attention encoding, the `close` alias) touch none of these. Each is a place where [The Model Loop](ModelLoop.md) could not follow the grammar file.

**Declared and not run**

1. **`not` is not on the loop's compose menu.** `NotLayer` is marked `field_only`, and a `field_only` rule without `stm="field"` is skipped when the menu is built. `non` and `measure` are on it. `not` is on the generate menu only.
2. **`swap` has no generate operator.** The generate catalogue drops rules that keep their pair.
3. **The `<operator>` lists do nothing**, apart from counting the Delimiters. The loop's operators are fixed in `LanguageSpace`. So `parts` under `<thought>` and `wholes` under `<compose>` are the same kind of thing: both are loop field operators, and `parts` is not a thought.
4. **The Delimiters are not choices** and take no round, though they are listed as loop controls. All sixteen are one learned mixture; none has an effect of its own.
5. **Resolved (2026-12-10):** `intersection` and `union` on graph activations (`CognitiveState`) moved to canonical loop controls in [complete.grammar](../data/complete.grammar) alongside `extend` and `intend`, while idea-level lattice rules on intensions use `conjunction` and `disjunction`.
6. **The `PartSpace` rules are parsed and read by nothing**; `boundary` there has no layer.

**Does something other than what is declared**

7. **`has-a` is scored one way and written the other.** `is-a` and `has-a` share one executor that scores "I1 is part of I2". At commit `has-a` (like `whole`) has its operands exchanged, so *bicycle has wheel* is written as wheel-in-bicycle on evidence computed for bicycle-in-wheel. `whole` is exchanged before scoring by its `permutation`; `has-a` has none.
8. **`exist` reads no memory.** The grammar says it looks up evidence in LTM. It returns the size of the description's own lanes. An LTM reader for existence is written and granted to no thought.
9. **`part`, `is-a`, `has-a` and `implies` in thought never give evidence against**, and read neither LTM nor the taxonomy. The reader of stored part rows belongs to the retired `isPart`.
10. **`swap` does not exchange the two newest entries.** It exchanges the children of the best-matching binary node anywhere in the tree, and leaves that node's value as it was. Its two legality checks also differ: one asks for a held binary node, the other for two entries.
11. **`whole` is the converse of `part` only in flat mode.** Laid out, both are headed by I1 with separate learned maps, and `permutation` reaches neither compose nor generate.
12. **The eight mereological relations are one operation on the tree** (the mean). `stm="field"` only admits them to the menu; no layer reads a field because of it.
13. **`intuit` ignores its operand**, and reports an evidence pair that is always (0, 0).
14. **`non` differs by face**: on the tree it keeps the form; in thought it clears every role.
15. **`inferBackward` is told apart from `infer` only by having a permutation**; both receive premise and rule in the same places.

**Says nothing when it does nothing**

16. `visualize`, `parts`, `wholes` and `cognize` have no precondition and no cost: a chooser can spend the whole budget on them unpenalised.
17. `act` removes the root even when nothing is painted (no column left, or the way back lights nothing; under a captured loop, an entry held only by value).
18. `attend` and `visualize` overwrite a unit that was not enqueued; the word stays unread and nothing reports it.
19. `apply` removes its entry for good, while what it added to the field lasts only until the row's next look replaces the field.

**Naming**

20. `act` is one name for three things with one running flag: the loop's operator, a thought, and the generate walk's terminal.
21. *Boundary* is the percept-cover rule, the least-whole thought, an asymmetry measure in `Ops`, and the closed sentence at which thought is allowed.
22. Subtraction clips at zero and division by zero gives zero, so neither is invertible there; the arithmetic layers' shared docstring calls them commutative.
23. The grammar's header says a structural rule "also supplies one checked thought operator"; its thought list, and the code, say a structural declaration never authorizes thought.

## Retired from the complete grammar

`verb`, `change`, `modifier`, `preposition`, `isTrue`, `isPart`, `isWhole` and `isEqual` are commented out in their lists. A grammar that declares them can still use their implementations.
