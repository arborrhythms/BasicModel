# Operator Catalogue

For implementers. [The Model Loop](ModelLoop.md) says what each operator does; this page lists every dispatch spelling of [complete.grammar](../data/complete.grammar) with the test that checks it, and records where the code and the grammar file disagree. The tables are read by [test_operator_catalogue.py](../test/test_operator_catalogue.py).

## Order domains

`IDEA` carries a grammatical order. `S0` comprises `N0` and `E0` at one
moment. `S1` comprises `N1`, `V1` and `E1`. At higher orders these are
`Nk`, `Vk` and `Ek`. The `verb` field selects only multi-moment predicates
at k ≥ 1. The determiner `lower` maps Sk to S(k−1) for k ≥ 1. Its inverse
`lift` needs room in the configured order range.

The graph judgments return orderless `R` (compiled tag `REL`). For
`part(x,y)`, order(x) ≤ order(y). For `whole(x,y)`, order(x) ≥ order(y).
The [grammar](../data/complete.grammar) declares these constraints for
the shared attachment and generation tables.

## Inventory

The dispatch spellings of [complete.grammar](../data/complete.grammar), by the list each is declared in.

| Phase | Operations |
| --- | --- |
| Percept synthesis and analysis | `boundary`, `synthesize` |
| Compose and generate | `conjunction`, `disjunction`, `symbolize`, `interpret`, `part`, `whole`, `implies`, `not`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `swap`, `marker` |
| Additional compose rules | `define`, `project`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `sign`, `bind`, `measure`, `pending`, `is`, `is_not`, `measure_rel`, `measure_lp`, `collapse` |
| Thought operators | `recall`, `part`, `whole`, `not`, `non`, `bind`, `define`, `is-a`, `has-a`, `infer`, `inferBackward`, `intuit`, `implies`, `act`, `measure`, `boundary`, `internalIdentity`, `externalIdentity`, `referentialIdentity` |
| Loop controls | `look`, `enqueue`, `dequeue`, `apply`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `extend`, `intend`, `intersection`, `union`, `nothing`, `everything`, `remember`, `imagine`, `noun`, `verb`, `act`, `done` |

Each spelling with the test that checks it. T1 is a unary rule on the tree, T2 a binary one; P, C and A are perception, cognition and action at a round; S2 is a thought on available operands.

| Accepted spelling | Category and effect | Unit or focused behavioral test |
| --- | --- | --- |
| `project` | Unary WFF. Retain the input order and project its idea onto neighboring concepts without recording a world observation. | [test_live_project_menu_in_serial_and_parallel](../test/test_item09_projection.py) |
| `symbolize`, `interpret` | T1. A concept to its symbol; a symbol to the other concept it holds. | [test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word](../test/test_item14_symbolize.py) |
| `sign` | T1. Keep the word as its lexical carrier. | [test_sign_keeps_the_lexical_carrier](../test/test_operator_catalogue.py) |
| `is`, `is_not`, `measure_rel`, `measure_lp`, `collapse` | Defined-node OA/FA readouts: parallel/crossed alignment, K3/LP measurement, and oriented Boolean collapse; retain their syntax and source. | [test_explicit_state_readouts_and_oriented_ties](../test/test_item08_state.py) |
| `measure` | T1 and S2. Cancel shared evidence; the remainder stays on the winning lane. | [test_measure_cancels_shared_evidence_in_scope](../test/test_operator_catalogue.py) |
| `lift`, `lower` | T1. One order up; one order down; inverses. | [test_72_lift_and_lower_have_opposite_orders_and_kernels](../test/test_item18_operators_a.py) |
| `marker` | T1. Shift the lanes by the form; keep the form. | [test_86_marker_preserves_form_and_has_an_exact_selected_inverse](../test/test_item18_marker.py) |
| `pending` | T1. Mark an operator awaiting its operand. | [test_pending_preserves_the_operator_cue](../test/test_operator_catalogue.py) |
| `conjunction`, `disjunction`, `not`, `non` | T2: idea/intension (min for, max against); (max for, min against). T1 and S2: exchange the lanes; clear them. | [test_35_operator_sets_use_the_common_two_lane_logic](../test/test_item18_extend.py) |
| `add`, `subtract`, `multiply`, `divide` | T2. Arithmetic in the chart, on each lane alone. | [test_71_arithmetic_is_in_the_chart_on_each_lane](../test/test_item18_operators_a.py) |
| `part`, `whole` | T2 and S2. Ordered parthood, and its converse; in thought, graded containment. | [test_geometric_part_and_whole_restrict_the_first_operands_domain](../test/test_item13_stm_prediction.py) |
| `implies` | T2 and S2. Ordered antecedent and consequent. Thought checks LTM conditional evidence and the chronology of occurrence endpoints. | [test_closing_part_and_implies_never_ask_thought_authorization](../test/test_sentence_identity.py) |
| `modifier` | T2. Restrict the first operand in its own basis. `swap` reverses the roles. | [test_head_restriction_and_phase](../test/test_identity_credit.py) |
| `surface` | T2. A surface form attached to its content. | [test_surface_content_chart_and_witness_inverse](../test/test_identity_cube.py) |
| `swap` | T2. Exchange the children of a held binary node. | [test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps](../test/test_stm_parse.py) |
| `bind` | T2 and S2. Fill an open reference with a chosen referent. | [test_bind_menu_excludes_unknown_result_order_and_preserves_legal_referents](../test/test_trust_round2.py) |
| `overlap`, `underlap`, `complement`, `connected` | T2. Common parts; common wholes; the second less the first; overlap or shared boundary. | [test_book_relations_return_their_witness_fields](../test/test_item13_stm_prediction.py) |
| `internalIdentity` (internal identity) | T2 and S2. Agreement of the two operands' parts. | [test_internal_identity_compares_all_represented_parts_in_both_directions](../test/test_item13_stm_prediction.py) |
| `externalIdentity`, `referentialIdentity` | T2 and S2. Agreement of wholes or of referents. Intersect internal and external agreement for isomorphism. | [test_identity_equations_compare_external_isomorphic_and_referential_identity](../test/test_item125_state_and_personalities.py) |
| `look` | P. One look replaces the attended buffer. | [test_8_the_request_is_formed_only_for_the_rows_that_look](../test/test_attention_look_act.py) |
| `enqueue` | P. The buffer's unit becomes a leaf at the end of the vine. | [test_i_a_look_alone_keeps_nothing_in_stm_and_an_enqueue_keeps_its_percepts](../test/test_item14_single_output.py) |
| `conceptualize`, `visualize` | P. Buffer to field through one Σ; field or rooted STM entry back to buffer. | [test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows](../test/test_item14_tree_operators.py) |
| `apply` | C. Present the root to the field and remove it. | [test_apply_presents_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
| `parts`, `wholes`, `cognize` | C. The field down, up, or up then down with the delay (`look`/`cognize` decay STM recency by `1/8`). | [test_field_directions_and_one_pump_delay](../test/test_item14_tree_operators.py) |
| `extend`, `intend` | C. Illuminate parts (`.reverse()`) and wholes (`.forward()`) independently; triangulate spreading activation back to peak concept. | [test_extend_illuminates_parts_and_wholes_without_sibling_bleed](../test/test_graph_idea_homomorphism.py) |
| `intersection`, `union` | C. Bilattice intersection/union directly on live graph node activations in `CognitiveState` (and incoming STM extension); `visualize` reads overlap as input. | [test_fullgraph_compile_extend_intend_intersection_union](../test/test_graph_idea_homomorphism.py) |
| `nothing`, `everything` | C. Darken (zero) or illuminate (full `for`) the symbolic field. | [test_nothing_and_everything_darken_and_illuminate_field](../test/test_item14_tree_operators.py) |
| `imagine` | C and P. The field down through every order, and what it lights into the buffer. | [test_imagine_falls_through_every_order_and_fills_the_sensory_buffer](../test/test_item14_tree_operators.py) |
| `noun`, `verb` | C. Keep the one strongest active concept that reads one time, or two; darken the rest. | [test_concept_temporal_arity_identifies_one_time_nouns_and_two_time_verbs](../test/test_item115_stm_cognition_bind.py) |
| `remember` | C. Stage a closed WFF without clearing STM or changing `.state`. Charge reconstruction loss. Reject repeats and writes above the sentence allowance. | [test_remember_writes_directly_to_ltm_with_recon_loss](../test/test_mtm_remember_and_states.py) |
| `dequeue` | C. Transfer the head entry's symbol back into cognition (`CognitiveState`) and remove it from STM; inverse of `enqueue`. | [test_live_basic_model_loop_dequeue_compile_decay_and_bind_tail](../test/test_item115_stm_cognition_bind.py) |
| `act` | A and S2. Map live symbols (`CognitiveState`) via `MotorNetwork` into a `MotorCortex` brush stroke accumulating until close; in thought, record an emission. | [test_act_says_each_leaf_the_tree_takes_and_leaves_stm](../test/test_item14_tree_operators.py) |
| `done` | A. End the operator loop for the current sentence. | [test_done_without_act_leaves_motor_output_empty](../test/test_item14_tree_operators.py) |
| `recall` | S2. Recall the best match for the top of STM. | [test_content_query_keeps_all_roles_and_conflicting_fact_sources](../test/test_query_executors.py) |
| `is-a`, `has-a` | S2. The same signed relation read as thought `part` (geometrically bounded by concept codes for *knowing*, Alec 2026-12-15; contrast `query`/`recall`/`is_part` for *heard* LTM testimony), with member first for `is-a` and whole first for `has-a`. | [test_directed_definition_keeps_one_edge_for_sleep](../test/test_item18_operators_a.py) |
| `define` | S2. Equality of the two codes; both directions written. | [test_74_define_writes_two_parts_and_counts_their_witnesses](../test/test_item18_operators_a.py) |
| `infer`, `inferBackward` | S2. A rule applied to a premise; a rule's antecedent sought as a subgoal. | [test_backward_writes_unknown_question_then_forward_uses_filled_premise](../test/test_thought_infer.py) |
| `intuit` | S2. The premise selects the basic concepts for the learned map. Both predicted lanes are returned and an open knowing field receives the prediction. | [test_intuit_deposits_its_intuited_basic_block_then_closes](../test/test_item18_shared_expectation.py) |
| `boundary` | S2 and percept cover. The least whole holding both with no third part between. | [test_boundary_thought_finds_contiguous_whole_and_rejects_intruder](../test/test_item125_state_and_personalities.py) |
| `synthesize` | Percept cover. Two parts added; analysis recovers them. | [test_synthesis_analysis_recomposes_the_percept](../test/test_operator_catalogue.py) |

## System 1 (Animal Cognition) vs. System 2 (Human Cognition)

Every `<operator>` and `<rule>` in [complete.grammar](../data/complete.grammar) carries `system="1"` or `system="2"` (validated by [grammar.xsd](../data/grammar.xsd) and exposed via `Grammar.operator_systems` / `Grammar.system_operators()`), aligned 1-to-1 with [operator-ages.json](../data/lessons/operator-ages.json):

| System | Band | Operators & Rules |
| --- | --- | --- |
| **System 1** (`system="1"`) | Animal cognition (`age < 1.50`) | Loop: `look`, `enqueue`, `dequeue`, `conceptualize`, `visualize`, `cognize`, `imagine`, `intersection`, `union`, `nothing`, `everything`, `remember`, `noun`, `act`, `done`. Compose: `sign`, `implies`, `not`, `conjunction`, `disjunction`, `measure`, `overlap`, `underlap`, `complement`, `connected`. Thought: `recall`, `not`, `implies`, `act`, `measure`, `boundary`. Generate: `act`, `implies`, `not`, `conjunction`, `disjunction`. |
| **System 2** (`system="2"`) | Human cognition (`age >= 1.50`) | Loop: `apply`, `parts`, `wholes`, `extend`, `intend`, `verb`. Compose: `symbolize`, `interpret`, `part`, `whole`, `define`, `non`, `pending`, `lift`, `lower` (`lower_unary`), `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `swap`, `marker`, `bind`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `project`, `is`, `is_not`, `measure_rel`, `measure_lp`, `collapse`. Thought: `part`, `whole`, `non`, `bind`, `define`, `is-a` *(planned: `equals`)*, `has-a` *(planned: `comprises`)*, `infer`, `inferBackward` *(planned: `implies`)*, `intuit`, `internalIdentity`, `externalIdentity`, `referentialIdentity`. Generate: `interpret`, `symbolize`, `part`, `whole`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `marker`, `modifier`, `surface`, `swap`. |

## Execution Tiers (WFF Descent vs. Thinking Operators)

The canonical 2-tier classification lives in [OperationSeats.py](../bin/OperationSeats.py) (`OperatorTier`) and is checked against [complete.grammar](../data/complete.grammar) by [test_operator_tiers.py](../test/test_operator_tiers.py).

| Tier | Enum | Role | Operators |
| --- | --- | --- | --- |
| **WFF** | `WFF` | Extensional operators executed automatically in lock-step with Descent (`apply()` / `visualize()` under the operator node; order-2 graph nodes above order-1 POS word classes). | `intersection`, `union`, `conjunction`, `disjunction`, `not`, `non`, `overlap`, `underlap`, `complement`, `connected`, `part`, `whole`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `implies`, `modifier`, `surface`, `project`, `equal`, `generic`, `assertPart`, `boundary`, `is-a`, `has-a`, `define`, `nothing`, `everything`, `add`, `subtract`, `multiply`, `divide` |
| **Thinking** | `THINKING` | Thinking operators executed at Summit to transform `CognitiveState`, STM, MTM, LTM, or motor state before final Descent (and Ascent when computing model error), decoupled from order-2 POS verb seats. | `symbolize`, `interpret`, `sign`, `lift`, `lower`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `extend`, `intend`, `imagine`, `measure`, `infer`, `inferBackward`, `intuit`, `noun`, `verb`, `look`, `enqueue`, `dequeue`, `apply`, `swap`, `pending`, `marker`, `remember`, `recall`, `bind`, `act`, `done` |

### Pipeline Slot Budgets

For lane-pipelined Ascent/Descent and Thought scheduling, [OperationSeats.py](../bin/OperationSeats.py) exposes `TWO_SLOT_OPERATORS` and `operator_slot_budget(name)`.

| Slot budget | Operators | Rationale |
| --- | --- | --- |
| **2 slots** | `extend`, `imagine`, `intersection`, `union`, `remember`, `bind` | `extend`/`imagine`/`intersection`/`union` use the two-tick `IntensionProjection` (`query.second`) state machine; `remember` and `bind` perform the heavy memory/superposition writes. |
| **1 slot** | All other operators in `OPERATOR_TIERS` | Single-round execution within the standard Ascent/Thought/Descent cadence. |

## Review: active code vs. grammar gaps

1. **`swap` has no generate operator.** Generate drops rules that keep their pair.
2. **Control declarations:** `parts` and `wholes` dispatch through `OperatorControl` (`bin/Language.py`). The sixteen retired delimiter names run nothing and are on no menu; `<retired>` keeps their chooser rows and positional flag places so that older checkpoints load at the same addresses.
3. **`PartSpace` rules** (`boundary`) are parsed without a dedicated layer.
4. **Unpenalized / silent no-ops:** `visualize`, `parts`, `wholes`, and `cognize` carry no precondition failure charge; `act` pops even when no stroke is painted; `look`/`visualize` overwrite an unenqueued unit silently; `apply` removes its STM root while its field contribution clears on the next `look`.
5. **Overloaded names / semantics:** `act` names the loop op, thought op, and generate terminal; `boundary` names the percept rule, least-whole thought, `Ops` asymmetry score, and legacy controller hook; `non` clears both lanes on the tree vs. clearing all roles in thought; `infer` vs. `inferBackward` differ only in operand permutation; arithmetic subtraction/division clip or zero rather than commuting.

## Retired from the complete grammar

`verb`, `change`, `preposition`, `isTrue`, `isPart`, `isWhole` and `isEqual` are commented out in their lists. A grammar that declares them can still use their implementations.

`exist` (signed occurrence evidence, or the strongest trusted matches to the requested extension on each lane) is commented out of the default thought menu since 2026-12-16. Grammars that declare it, as the explicit test grammars do, still run it: [test_40_signed_existence_is_maximum_and_analogy_is_separate](../test/test_item18_extend.py).
