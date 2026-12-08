# The Model Loop

The model runs in a loop after an input is presented. The model first attends to the input with open attention, then chooses to attend, remember, think, and act until it closes the round.

## One Open Attention Round
The model takes one broad reading of the available input before choosing a focus. The result is a cognitive state, a field of percepts, concepts, and symbols, with evidence for and against each one.

- **Bottom-up Cognition**
The model represents the input to the concepts and symbols they support. It carries location forward so that similar content at two places can still be examined separately.
  - **Perceptual Space**
The model registers what occurred and where and when it occurred. In text, the ending of *cats* supplies an observable difference from *cat*, even though the words share most of their parts.
  - **Conceptual Space**
Percepts activate candidate concepts with independent amounts of evidence for and against each one. At the *cats* occurrence, both *cat* and *cats* can have positive evidence, and either can also have negative evidence.
  - **Symbolic Space**
Learned signs and their ties to concepts make possible symbolic readings available. A word occurrence can therefore participate in grammar while retaining the location and form by which it was recognized.
- **Present-evidence reconstruction**
The opening `attend()` reads the available percepts at the requested `.where` and `.when`. Propagate both evidence lanes through the learned weights using only the current observation (`z⁰`). For reconstruction, `reverse()` projects the concepts supported by this look back onto its percepts. When reconstructing missing content, withhold that content from the forward pass and use it only to score the reconstruction.
- **Unit-delay constraint**
The unit-delay state (`z⁻¹`) has zero influence on this pass, including percept selection, gain, and conceptual or symbolic priming. With the current input, request, and weights fixed, changing only the delay must leave the selected percepts, both evidence lanes, and the reconstruction unchanged. Differences between current readings may guide a subsequent focussed look.
The [opening priming test](../test/test_open_look.py) varies both lanes on a learned delayed edge while holding the present evidence fixed. It checks the conceptual spread in both its direct and prepared forms. The sentence regression in the same file fixes the bank and checks the entire opening through decoded percepts. The [numeric regression](../test/test_item14_unit_delay.py) makes the same comparison for intensity input.

## Multiple Focussed Attention Rounds

On each round the model chooses an operation according to the current field, the request, and what it holds in short-term memory (STM).
A look can narrow the evidence, a thought can change what is available for the next round, and an action can contribute to the requested output.
#### Expected STM traversal for comprehension

The loop presents a rooted STM point with `think()` and advances the conceptual field with `cognize()`. The following preorder examples describe the item 1.3 design. Commit `0587300e6` removed `SymbolField.focus_process` and process gating. In the current complete grammar, `SymbolField.anticipate` runs a plain MLP over the bank keys, per-order STM context and source lanes. Its [utterance test](../test/test_item13_pending_utterance.py) checks that the predictor runs and produces finite outputs.

Visit the operator tree in preorder (root, left subtree, right subtree). For a predictor application, `think()` presents the current STM reference via internal `apply()`. Call `cognize()` while the cue is present, then release it from focus. Releasing the cue preserves the recurrent state just computed and the STM links needed to resume a pending operator. Run the final word’s cognitive round before reading the result.

On the live symbol field, `everything()` makes every candidate eligible for a noun application. Eligibility alone supplies no observed evidence. `nothing()` closes every candidate and silences the predictor. `from_percepts()` gives each observed symbol eligibility equal to the stronger of its two evidence lanes while retaining both lanes. Clearing STM releases the pending cue and operand. The learned predictor weights persist across that clear. [Supplied-tree and utterance tests](../test/test_item13_pending_utterance.py) · [Field opening tests](../test/test_item13_stm_prediction.py)

For *brighten(lamp)*, start with every predictor node eligible. The *brighten* round sets the illumination carried into the *lamp* round. Only lit predictor nodes participate in transforming the selected lamp at T0 into its expected state at T1. With no nodes lit, the verb contributes no change. With every node forced lit for both verbs, the illumination carries no distinction between *brighten* and *dim*.

For a basic-level noun presented in preorder, the predictor can run the noun round with only the process units retained from the verb. The traversal supplies the current noun and its evidence. A named token can supply its own identity, and an exact symbol-bank point can be recognized by content alone. In the lamp test, changing the presented noun redirects the forecast while the retained units stay fixed. The ordinary parser still uses STM links to locate operands as it builds the tree. A reduced expression such as a union has a field of participants and requires its own test. [Preorder noun and transitive forecast tests](../test/test_item13_pending_utterance.py)

A binary field operation such as `union` takes two `apply` calls within the same mental time step. The first holds the operand by reference. The second combines both operands on their for and against lanes. Neither application calls `cognize()`. Their result is available to the enclosing operation. The same timing applies to binary field intersection. Finish an in-place binary reduction before admitting a verb that depends on its result into the active STM tree. The completed M0 or its reference becomes the operand. The verb can then keep its pending M1 and its selected process units across the noun’s cognitive round. Independent branches retain their grammatical scope.

Each completed `cognize()` advances mental time once. It pumps CS and SS using the input already delivered by `attend()`. PS handles input and subsequent requests for another look. The bottom-up pass reads the held activity across orders. Its top-down pass projects the resulting state back to the basic level, where the prediction is available for the next thought. The two passes share one round boundary. A predicted bright lamp can therefore be present in thought before any percept confirms it. Every graph pump supplies its own unit delay.

The checkpoint currently keeps both concept lanes before applying the symbols’ Π. This preserves the operands needed by delayed concept edges. For example, if two symbols each multiply the same two concept seats, exchanging those seats leaves both symbol readings identical. The observed symbol products alone cannot recover the entering concept lanes in that case. The [covered-symbol regressions](../test/test_item13_opening_transitions.py) exercise both a principal-only table and this loss of information.

A modifier applied to a process returns the selected predictor units. STM can mark the completed modifier–verb phrase as pending again. Its operand round then uses those units to transform the noun. The initial process field has every unit eligible. The spatial noun and temporal process have different roles even when the same application rule visits both. [Nested application test](../test/test_item13_stm_prediction.py)

A verb reads the two evidence lanes at each seat of its operand. For example, in `VP(not(union(A,B)))` the union completes before the lane exchange. In `VP(union(not(A),B))` only A's lanes are exchanged. The same subtree read handles `non` and explicit `measure` before the noun enters the selected predictor. [Scoped operand test](../test/test_item13_stm_prediction.py)

An M0 can hold a point read from the resulting activity without a named symbol. Selecting a point and measuring a two-lane truth are distinct reads. A point alone cannot in general reconstruct all its witnesses. Erasmus can postpone measurement until the whole scoped expression has contributed its evidence. Reading the result of an action also requires the corresponding effect to have run.

### Run-loop operator chart

An **intension** is a vector whose coordinates place an idea in conceptual space. Applying a symbol presents its vector as an **idea (M0)**. A composed idea can also occupy an M0 before it has a name. An **extension** is a field indexed by the identities of graph nodes, with evidence for and against at each node. A coordinate of the idea and a node illuminated by the idea are two distinct senses of *part*.

An **intensional function** takes ideas as operands. Π and Σ can use learned graph connections to process an idea. An **extensional function** takes existing node activations as operands. In the proposed run loop, grammar can express *the wheel is part of the bicycle*. The mind can imagine the bicycle and its graph can illuminate the wheel. Access to that field belongs to the architecture beneath the grammatical expression.

| Operator or family | Operand → result or effect | Place in the run loop |
| --- | --- | --- |
| Π, Σ | Ideas → a reading shaped by learned identifications (Π) or memberships (Σ) | Intensional functions used in processing ideas. The same connections carry activity when the graph runs. |
| `partOf(a,b)`, `wholeOf(b,a)` | Two ideas → exact parthood judgment | Intensional predicates. Compare the codes directly. |
| `part`, `whole` | Two represented operands → a relation with ordered roles | Grammar expresses parthood in either direction. The current thought reading grades containment. The current field implementation restricts the candidate nodes using the other operand’s projected parts or wholes. |
| `is-a`, `has-a`, `define` | Symbols in ordered grammatical roles → a relation retained in memory | *S is S* teaches a Π identification. *S has S* teaches a Σ membership. `define` records both directions of a definition. |
| `symbolize`, `interpret`, `sign` | Concept → its symbol, symbol → a concept it holds, or word occurrence → its lexical carrier | Grammar can represent and recover a reference. |
| `union`, `intersection`, `not` (`negate`), `non` (`ignore`), `measure` | Represented operands → a combined reading, exchanged lanes, cleared lanes, or measured evidence | Grammar scopes these operations. Applying the corresponding operation seat by seat to an active field is an extensional use. |
| `overlap`, `underlap`, `complement`, `connected`, `internaIdentity` | Two represented operands → a mereological relation | Current field implementations read common parts, common wholes, residual parts, contact, or agreement of part memberships. These witness reads belong beneath grammar in the proposed design. |
| `lift`, `lower`, `add`, `subtract`, `multiply`, `divide` | Ideas → an idea at another order or with transformed coordinates | Intensional operations available during composition and generation. |
| `extension(idea)` | Current concept in STM or another CS point → parts and wholes fields | Architectural. `extend(..., with_wholes=True)` reads the idea once at its order and returns both projections. |
| `parts`, `wholes` | Seeded node activations → lower or upper field | Architectural. `parts()` follows Σ membership down through the concepts identified by each symbol’s Π. `wholes()` follows those relationships up. |
| `intension(extension)` | Parts and wholes fields → representative CS point at the requested order | Proposed architectural read. Extending the result tests whether it represents the supplied field. The existing single-field centroid and the proposed triangulation use different evidence to choose the point. [Architecture](Architecture.md#extend-and-the-field-of-understanding) |
| `think`, `imagine`, `conceptualize`, `visualize`, `cognize` | STM idea → concept activity or imagined percepts. Percepts ↔ concept activity. Current field → next field. | The loop presents, imagines, or advances activity. An imagined effect can supply the field for an extensional operation. |
| `compound`, `surface`, `marker`, `swap`, `pending` | Constituents and their references → a structured expression, a marking, reordered operands, or a pending application | Syntax and STM keep the operands and their roles available. |
| `ask`, `query`, `bind`, `exist` | Description or open role → question, retrieved evidence, or bound reference | Grammar represents the request. Its selected executor reads memory or binds an operand. |
| `implies`, `infer`, `inferBackward`, `intuit` | Ideas, rules, or a goal → a conditional, a consequence, a premise to seek, or inferred activity | Grammar can represent a conditional. A thought round uses it or applies a learned intuition. |
| `stop`, `boundary`, `uniform`, `synthesize` | Perceptual units ↔ a perceptual whole | Perceptual analysis and synthesis. The runtime inventory below gives the provenance of `uniform`. |
| `attend`, `enqueue`, `next`, `dequeue`, `act`, `done`, `Delimiter1`–`Delimiter16` | Input, attended buffer, STM, or output buffer → a look, a tree or buffer update, emission, or close | Attention, traversal, and motor controls. Delimiter choices apply learned effects to the attended context. |

**Parthood has a definition on ideas.** For comparable code coordinates, `partOf(a,b)` holds when every coordinate of `a` is at most the corresponding coordinate of `b`. The graph shapes the positions of the codes during learning. Agreement with the graph requires every graph part’s code to lie below its whole’s code. Inferring graph parthood from code order also requires the converse. Positive Π and Σ folds preserve an existing coordinate order under the conditions studied. The live placement rule does not enforce both directions throughout conceptual space. Even without an explicit `negate()`, a perceptual upper bound can stop accepting an enlarged query. [Code predicate](../bin/Layers.py) · [Placement](../bin/MereologicalCodes.py) · [Monotonicity of the folds](Spaces.md#monotonicity-of-the-lift--lower-chain) · [Perceptual bounds](../bin/BasicPercepts.py)

**An operator can have an extensional effect without requiring a second definition.** For an intensional function `f` applied to idea `a`, its effect can be read as `extend(f(a), with_wholes=True)`. To compute that effect from the input field alone, any two ideas with the same extension must still have the same extension after applying `f`. This gives a test for each operator. For the reverse mapping, a proposed intension of a field is the idea at the most active node after extending all the field’s active nodes and combining their evidence. The current field key computes an activity-weighted mean at one order. Recovering the original idea and recovering an idea with the same extension are separate tests. [Field projection and key](../bin/FieldProjection.py)

**Current grammar exposure.** The complete grammar explicitly offers `parts` and `wholes` as loop choices, and offers field-valued compose rules. The proposed boundary reserves direct field access for the architecture. The current thought evaluators also score `is-a` and `has-a` using operand vectors. For *bicycle has wheel*, the writer queues the operands in English order while Σ replay expects the member first. [Complete grammar](../data/complete.grammar) · [Thought evaluators](../bin/Queries.py) · [Relation writer](../bin/PartClosing.py) · [Replay](../bin/Consolidation.py)

### Grammar and runtime names

A CS point or a concept identity can be extended directly. An identity lights its own seat even when another concept has the same code. `extend(..., with_wholes=True)` returns both directions from one starting field. `FieldProjection.extend` reads the point at its order on both evidence lanes. At higher orders it calls `cs_reverse_presence` to descend to the basic level. At order zero the matched field is already at that boundary. A point can be newly composed and have no stored symbol identity.

The complete grammar declares operations by phase. The STM chooser also supplies tree controls. The following inventory uses the dispatch spellings in [complete.grammar](../data/complete.grammar) and [Language.py](../bin/Language.py).

| Phase | Operations |
| --- | --- |
| Percept synthesis and analysis | `stop`, `boundary`, `uniform`, `synthesize` |
| Compose and generate | `intersection`, `union`, `symbolize`, `interpret`, `part`, `whole`, `implies`, `ask`, `not`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `compound`, `surface`, `swap`, `marker` |
| Additional compose rules | `overlap`, `underlap`, `complement`, `connected`, `internaIdentity`, `sign`, `bind`, `measure`, `pending` |
| Thought at a completed boundary | `ask`, `query`, `part`, `whole`, `not`, `non`, `bind`, `exist`, `define`, `is-a`, `has-a`, `infer`, `inferBackward`, `intuit`, `implies`, `act`, `measure` |
| Loop controls | `attend`, `enqueue`, `dequeue`, `imagine`, `think`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `next`, `act`, `done`, and the grammar's sixteen delimiter choices (`Delimiter1` through `Delimiter16`) |

The specification calls the evidence exchange `negate` (grammar `not`) and the clearing of both lanes `ignore` (grammar `non`). A generated `non` needs its witness to recover the discarded evidence. The traversal names `think` and `cognize` select the timing of presentation and pumping. The chooser reads STM in prefix order. An earlier predictor fixture supplied an explicit `change` node. The active grammar has no such rule. The complete grammar uses the unary `pending` rule to mark an operator subtree. The proposed gated traversal retains its illumination across the next round. When an operand follows it on the STM vine, the predictor reads that operand through the retained units. A compound can retain the pending subtree and operand as its two children. For a bound order-zero symbol, the selected units specify a shared two-lane update at the operand’s active seats. A point without an addressed seat uses the gated geometric forecast.

The [current utterance test](../test/test_item13_pending_utterance.py) supplies the reading order and runs three written commands through the plain predictor. The held-out *dim lantern* prediction and the scoped union in *brighten lamp lantern* are acceptance cases for the proposed traversal.

### Preorder execution contract

Use the [glossary’s definitions of concept and symbol](Glossary.md#what-the-layers-make), [paired evidence](Glossary.md#evidence-and-logic), and [STM and unit delay](Glossary.md#memory). A leaf presents an M0 or its CS reference. An M1 supplies ordered links. Visit the operator first and traverse its children in application order. Keep the original grammatical roles when the conditioning child is stored on the right.

* **Apply.** Present one reference in the current operator’s scope. Keep a pending operand and a return point while visiting a child subtree. On return, use the child’s completed value. A same-step reduction consumes both operands before its parent can use the result.
* **Cognize.** Percepts and symbols carry activity between rounds. The pump forms the concepts for this round from the held percepts and the entering symbol activity. A principal pass-through uses the same row for its symbol and concept. STM supplies focus through the reference presented by `think()`. Commit the resulting activity before releasing the cue. PS runs on the opening input and on attention requests.
* **Boundaries.** Compose and generate provide directional faces. A thought effect runs when selected on completed content. Percept reads, reference writes, motor actions and stream termination keep their own effects. Counting children alone cannot determine elapsed mental steps.

For `union(A,B)`, visit union and apply A and B in order within one mental step. For `brighten(union(A,B))`, first complete the in-place operand reduction for admission into STM. On the execution traversal, present brighten, cognize, present the completed operand, cognize. The predictor reads the completed field through the two child references. It carries both evidence lanes at each represented seat. A separate weighted centroid supplies the geometric context for each order. Preserve both child references for reconstruction. Releasing the verb cue leaves the motor queue intact.

The table defines the contract for each accepted dispatch spelling. The test column names the particular behavior checked. Full compilation of arbitrary nested trees is still open. The tested pending application and same-step field reductions are the starting cases.

| Accepted spelling | Operand, result or effect | Unit or focused behavioral test |
| --- | --- | --- |
| `stop`, `boundary`, `uniform` | PS cover declarations. Stop has one input and one output in either direction. Boundary and uniform each join two units or expose two units in analysis. The [May 30 analyzer plan](https://github.com/arborrhythms/BasicModel/blob/5d1c45b40f/doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter.md) proposed a boundary indicated by surface evidence (whitespace in compatibility mode) and a near-midpoint fallback called `uniform`. These routes entered the grammar on June 2 in `45bcf82aa1`. The directional test checks arity. In the book a boundary is the nominal division between parts (§2.3.2). | [test_percept_cover_rule_has_directional_operands](../test/test_operator_catalogue.py) |
| `synthesize` | Combine two percepts. Analysis recovers a pair whose synthesis gives the original whole. | [test_synthesis_analysis_recomposes_the_percept](../test/test_operator_catalogue.py) |
| `symbolize`, `interpret` | Apply Π forward to the concept to find its symbol, then inverse from the symbol to its denoted concept. Preserve the reference across the two applications. | [test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word](../test/test_item14_symbolize.py) |
| `intersection`, `union`, `not`, `non` | Apply the scoped field operation to its child references and retain both evidence lanes. The lattice pair takes two applications. Negation exchanges the lanes and non clears both. | [test_35_operator_sets_use_the_common_two_lane_logic](../test/test_item18_extend.py) |
| `part`, `whole` | Bind the two formal roles in order. The chart carries the encompassing operand, the second argument of part and the first of whole. At a thought boundary read the relation. On conceptual fields the first argument supplies the candidate seats. Project the second downward for part or upward for whole and intersect on those seats. | [test_geometric_part_and_whole_restrict_the_first_operands_domain](../test/test_item13_stm_prediction.py) |
| `internaIdentity` (internal identity) | Compare both operands’ projected parts (equation 3.11). For each represented part compare its two membership lanes. Opposition is the largest absolute lane difference across all parts. Support is the minimum agreement (one minus that difference). An unread operand withholds judgment. The result carries both operand identities. | [test_internal_identity_compares_all_represented_parts_in_both_directions](../test/test_item13_stm_prediction.py) |
| `overlap`, `underlap`, `complement`, `connected` | Return witnesses on CS seats. Overlap reads common parts and underlap common wholes. Complement takes the part first and its enclosing whole second. Connected admits shared parts and positive-dimensional shared boundary faces of grounded spatial cells. | [test_book_relations_return_their_witness_fields](../test/test_item13_stm_prediction.py) |
| `implies` | Keep antecedent and consequent as ordered roles. Compose the conditional without firing its consequent during parsing. | [test_closing_part_and_implies_never_ask_thought_authorization](../test/test_sentence_identity.py) |
| `ask` | Keep the question and its open roles. At the thought boundary schedule the question on the controller. | [test_ask_preserves_the_complete_open_question_and_schedules_same_controller](../test/test_query_executors.py) |
| `lift`, `lower` | Apply the order change to the operand and preserve the direction when returning its result to the parent. | [test_72_lift_and_lower_have_opposite_orders_and_kernels](../test/test_item18_operators_a.py) |
| `add`, `subtract`, `multiply`, `divide` | Apply the chart operation to ordered operands and map its result back. Subtraction clips negative differences. Division by zero returns zero in the affected coordinate. | [test_71_arithmetic_is_in_the_chart_on_each_lane](../test/test_item18_operators_a.py) |
| `compound` | Keep the two constituent links and their composed value. Generation searches the supplied primed candidates for a decomposition. | [test_compound_inverse_search_is_bounded_by_the_supplied_primed_symbols](../test/test_compound_cases.py) |
| `surface` | Apply the surface transformation in its context. Recover the content using the supplied witness during generation. | [test_surface_content_chart_and_witness_inverse](../test/test_identity_cube.py) |
| `swap` | Exchange the two child links of the selected binary node before compiling its subsequent traversal. | [test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps](../test/test_stm_parse.py) |
| `marker` | Apply the selected marking to one operand and preserve the lexical form needed for its inverse. | [test_86_marker_preserves_form_and_has_an_exact_selected_inverse](../test/test_item18_marker.py) |
| `sign` | Keep the word as the lexical carrier for perceptual readout. | [test_sign_keeps_the_lexical_carrier](../test/test_operator_catalogue.py) |
| `bind` | Resolve an open role against eligible referents and retain its selected identity for the enclosing operation. | [test_bind_menu_excludes_unknown_result_order_and_preserves_legal_referents](../test/test_trust_round2.py) |
| `measure` | Apply once to the scoped pair, cancel shared evidence and return the remainder on the winning lane. | [test_measure_cancels_shared_evidence_in_scope](../test/test_operator_catalogue.py) |
| `pending` | Present the operator and operand onto the STM tree; plain-MLP `ActivationPredictor` reads STM and field context directly across arrivals. | [test_plain_mlp_symbol_field_anticipates_and_compiles_fullgraph](../test/test_item13_stm_prediction.py) |
| `query` | At a completed boundary, use the held description to retrieve matching content with its evidence and references. | [test_content_query_keeps_all_roles_and_conflicting_fact_sources](../test/test_query_executors.py) |
| `exist` | Read the strongest signed witness for the description. Keep exact support available to the proof reader. | [test_40_signed_existence_is_maximum_and_analogy_is_separate](../test/test_item18_extend.py) |
| `define` | At the thought boundary write the two directed definition relations with their witnesses. | [test_74_define_writes_two_parts_and_counts_their_witnesses](../test/test_item18_operators_a.py) |
| `infer`, `inferBackward` | Apply a rule to its premise to obtain a consequence. In the backward direction open a question for the missing premise. | [test_backward_writes_unknown_question_then_forward_uses_filled_premise](../test/test_thought_infer.py) |
| `intuit` | Apply the learned intuition to the held content and deposit the inferred basic-level activity on the selected stream. | [test_intuit_deposits_its_intuited_basic_block_then_closes](../test/test_item18_shared_expectation.py) |
| `attend` | Read the selected perceptual extent into the attended buffer and keep its location with the look. | [test_each_look_records_its_request_and_the_where_and_code_of_its_word](../test/test_item17_tree_attend_trial.py) |
| `enqueue` | Place the unit the current look took, what the attended buffer holds, in STM so a later look can replace the attended buffer. | [test_i_a_look_alone_keeps_nothing_in_stm_and_an_enqueue_keeps_its_percepts](../test/test_item14_single_output.py) |
| `dequeue` | Drop the oldest STM entry, the root with what is under it: it leaves the tree and is used for nothing, with no generation and no output. The entry after it becomes the root. Not offered on an empty tree. | [test_dequeue_drops_the_oldest_entry_and_uses_it_for_nothing](../test/test_item14_tree_operators.py) |
| `think` | Present the point at the STM root, the oldest entry, at its conceptual order, then remove the entry from STM. Not offered on an empty tree. | [test_think_presents_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
| `conceptualize`, `visualize` | Read attended sensory activity through one forward Σ, or project current order-zero activity through its inverse to the attended buffer. | [test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows](../test/test_item14_tree_operators.py) |
| `parts`, `wholes`, `cognize` | Project the current conceptual field down, up, or up then down in one chooser round. | [test_field_directions_and_one_pump_delay](../test/test_item14_tree_operators.py) |
| `is-a`, `has-a` | Keep a directed M1 for replay across Π or Σ respectively. | [test_directed_definition_queues_one_bridge](../test/test_item18_operators_a.py) |
| `imagine` | Take the oldest STM entry, the root with what is under it, down the model's way back to the basic percepts and light the attended buffer with it: each basic percept at the most any of the entry's leaves gave it, the strongest of them attended. The entry stays on the tree, and the buffer holds no unit to enqueue. Not offered on an empty tree. | [test_imagine_is_the_way_back_from_the_root_to_every_basic_percept](../test/test_item14_tree_operators.py) |
| `act` | Take the oldest STM entry, the root with what is under it, down the model's way back to the basic percepts (the motor field) and emit them with their stream, location and activity; the entry leaves STM. The public answer routes these emissions to the text or intensity output. Not offered on an empty tree. | [test_act_speaks_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
| `next` | Rotate the STM vine, carrying the referenced subtree with its root. | [test_next_carries_the_root_with_what_is_under_it](../test/test_item14_stm_tree.py) |
| `done` | Close the selected stream. Return the emissions already made, including an empty response. | [test_done_without_act_leaves_motor_output_empty](../test/test_item14_tree_operators.py) |
| `Delimiter1–Delimiter16` | Apply the selected learned delimiter effect to the attended delimiter context. Each choice has its own menu seat and trainable effect. | [test_each_delimiter_can_supply_its_own_context](../test/test_item135_delimiters.py) |

### System1 Operations
These operations control what the model attends to, keeps in STM, takes from STM, or sends to action. A row can take them in different orders and repeat a look while ambiguity remains.
  - **`attend`** — Look up percepts by subjective `.where` and `.when`, replacing the attended buffer. A later look can examine the final *s* while evidence for both *cat* and *cats* is still available. It incurs a reconstruction gain when it is called and matches the input.
  - **`enqueue`** — Put the unit the current look took, what the attended buffer holds, in STM. The occurrence remains available after another look replaces the attended buffer. Nothing reaches STM from a look in any other way.
  - **`act`**, **`think`** and **`dequeue`** — The three ways an entry leaves STM; each takes the oldest entry, the root of the vine with what is under it, and the entry after it becomes the root. Alec, 2026-12-08: "we have think() operation, which is an apply of the last element in the queue to cognition, and an act(), which is an apply of that same element to the motor cortex. We can also dequeue(), which is a drop(). But those are the three options for elements leaving stm, and enqueue is the one way in from sensory cortex." Asked whether `think` and `act` remove the element: "yes, and both use it. Drop will not use it. that means that act() maps through motor cortex and is routed to text or intensity outputs from there." Asked whether the element is the oldest entry: "Yes". `next` changes which entry is the root without removing one.
  - **`dequeue`** — Drop the oldest STM entry. It is used for nothing: no generation, no output.
  - **`imagine`** — Light the attended buffer with a thought: the top-down half of `cognize`. The oldest STM entry goes down the way back (`Salience.reverse`, as `act` generates) to a presence on every basic percept, and the strongest of them stand in the attended buffer, the sensory field a look fills, where the next look reads them. The entry is not consumed. The magnitude of a thought is then the activity of a field the network reads, and whether one thing is part of another a comparison of two such fields, with no truth value returned to it. `visualize`, the single reverse Σ step, reads the current conceptual field. Alec, 2026-12-07: "So build imagine() as the top-down reverse() call it will end up illuminating the sensory cortex (our attended buffer, lets use that name), and then the model should be able to learn parthood without a boolean by having that projection at input."
  - **`act`** — Take the oldest STM entry to the motor field and emit it, then remove it from STM. The entry is generated the way a look reads percepts up, taken back: each leaf's concepts go down the reverse path (`Salience.reverse`, the one attention's request and the reconstruction take) to the basic percepts, and the strongest are emitted at the leaf's `.where` (Alec, 2026-12-07: "so that motor cortex is an exact analog of the somatosensory cortex"). A leaf whose concepts give no basic percept a presence emits nothing, so an untaught model says nothing. Repeated acts speak the entries in the order they arrived. For a spoken answer, each act contributes its basic-percept activity and location to the response, routed to the text or intensity output. At sentence close, the public output decodes the emitted percepts using the same spelling and placement operations as reconstruction. A completed reading with no act returns silence, even if STM holds a known word or the grammar offers a generate rule. It incurs an output gain when it is called and matches the output.
  - **`act` in the grammar's thought section** — A grammar may also declare `act` as a thought operation (`act.thought` in `complete.grammar`) and as the generate walk's terminal. These share the one name, running flag and menu row with the loop's `act`, but they are separate executors: a thought-level `act` emits a meaning that the generate walk realizes, and the loop's `act` paints the motor field. Alec, asked about a thought-level `act` being ignored when the loop's `act` also runs: "This is not intended". Where the loop's `act` painted nothing in the batch, the thought-level emission is what is spoken (`Models.reverseOutput`). Where both emitted in one batch, the motor field still speaks alone; unifying the two is open.

  Alec, 2026-12-07: "1. `attend` makes a look and fills the percept buffer with the unit it took. 2. `enqueue` does percept buffer → STM 3. dequeue does STM → output buffer 4. So I think push, pop, drop, retain might all be unnecessary." The loop holds no `retain`, `drop`, `push` or `pop`, and no motor queue apart from STM. The ruling of 2026-12-08 above replaces the third step: `dequeue` is the drop, and `act` takes the entry from STM to the motor field itself, so there is no output buffer between `dequeue` and `act`.
  - **`done`** — End the focussed rounds for this input. The response consists of what the model has emitted and can be empty.
  - **`query`** — Use the held cue’s `.where` and `.when` to search across subjective space. Every retained episode is eligible regardless of age. The work budget limits the records read back. The result keeps the question that was searched, including when it remains unanswered.
  - **`cognize`** — Advance CS and SS by one round with the held percepts and recurrent symbol activity, including any STM focus presented by `think()`. A concept’s principal pass-through symbol carries its two lanes at the same row address. Recreate the conceptual field from those seats and the held percepts through Σ, then project up and back down. Temporal inputs read the entering seats throughout the pump. A second pump can use what the first produced. The attended buffer keeps its percepts, activities and unit throughout. [Held-input and unit-delay test](../test/test_item14_tree_operators.py)
  - **`parts` and `wholes`** — Project the current field down or up through Σ membership and Π identification. Starting from an idea first requires illuminating its graph nodes.

#### Relations on individual Sigmas and Pis

  - **`conceptualize` and `visualize`** — Follow Σ forward from perceptual parts to a conceptual whole, or in reverse from the whole to its perceptual parts.
  - **`symbolize` and `interpret`** — Follow Π forward from a concept to its symbol, or in reverse from a symbol to the concepts it holds.

### System2 Operations
These operations work on the meaning and grammatical structure of the material the model is considering. The grammar distinguishes building an expression, evaluating a completed expression in thought, and unfolding a meaning for output.
  - **`think`** — The cognitive presentation of an STM reference through `apply()`: the oldest entry is presented and then leaves STM, as `act` takes it to the motor cortex (Alec, 2026-12-08, above). The name distinguishes this act of thinking from motor `act()`.
  - **`inferBackward`** — Follow an implication from its consequent toward a candidate premise.
  - **`exist`** — Read the available evidence for the completed description from memory.
  - **`sign`** — Keep the lexical carrier at its site so generation can recover its perceptual form.
  - **`infer`** — Use a premise and an applicable rule (such as a verb, inference) to derive a consequence. The next graph pump carries the selected premise to its consequent.
  - **`implies`** — Build a conditional relation from an antecedent and a consequent. Its conceptual evaluation asks how far the antecedent is contained in the consequent.
  - **`interpret(symbolize(X))`** — The two operations of the relations above, taken on a concept the tree holds: `symbolize` finds the symbol that holds X, and `interpret` finds the other concept that symbol holds. From a word this is its object, which lets a retained word serve as an operand by virtue of its meaning; from an object it is its word, which supplies a word that can be emitted for the object the model has in mind. This replaces the separate `interpret` and `name` of earlier drafts (2026-12-06).
  - **`next`** — Rotate the head entry and its subtree to the tail. The next entry becomes the head. Rotation preserves an empty or single-entry vine.
  - **`bind`** — Connect an open reference in a meaning to an accessible candidate in MTM. The result records the selected referent and the evidence for that choice.
  - **`ask`** — Turn a meaning into a question, carrying forward any roles still open. A completed question can request a subgoal or a memory search for an answer.
  - **`define`** — Declare an identity evidence between the two terms of a proposed definition: "is".

### Binary operations on concepts
  - **`union`** — Form a reading that admits either operand. On paired evidence it takes the greater support for and the lesser support against.
  - **`intersection`** — Form a reading that satisfies both operands. On paired evidence it takes the lesser support for and the greater support against.
  - **`is-a`** — In *a robin is a bird*, the two symbols supply the operands. The directed M1 teaches the predicate symbol's Π to identify the subject concept.
  - **`has-a`** — In *a bicycle has a wheel*, the two symbols supply the operands. The intended Σ entry lets the bicycle concept read the wheel symbol.
  - **`part(a,b)`** — Keep the portion of `a` under `b`. Full parthood means the restriction retains all of `a`.
  - **`whole(b,a)`** — Keep the whole of `b` that covers `a`.

  These operations retain both evidence lanes on the candidate seats. The chart keeps the encompassing operand and both role references. The field computation follows the learned hierarchy and leaves the resulting idea available as an operand without naming it. Episodic recall uses its surviving concept identities.

  - **`add`** — Add the operands coordinate by coordinate in the model’s arithmetic representation. The result is mapped back into the bounded concept coordinates.
  - **`subtract`** — Subtract the second operand from the first in that representation. A negative difference is clipped to zero before mapping back.
  - **`multiply`** — Multiply the corresponding coordinates of the two operands. The resulting products are mapped back into the bounded concept coordinates.
  - **`divide`** — Divide the first operand’s coordinates by the corresponding coordinates of the second. The implementation handles zero denominators explicitly and bounds the returned values.
  - **`swap`** — Exchange the two children of a binary node. This gives the model the opposite argument order while retaining both children.

### Unary operations on concepts
  - **`negate`** — Negate a reading by exchanging its evidence for and against. A reading with evidence on both sides still has evidence on both sides after negation.
  - **`measure`** — Collapse the operand’s evidence pair in compose or at a thought boundary. For support `p` and opposition `n`, the signed result is `(p − n) / (1 − p·n)`. Equal poles, including two saturated poles, give zero. Positive results occupy the for lane and negative results occupy the against lane by magnitude. For example, `(.8, .5)` becomes `(.5, 0)`. Measurement discards shared evidence, so the grammar provides no generate inverse.
  - **`ignore`** — Withhold affirmation and denial of the operand. The marked operand remains available as a witness even though its two evidence values are cleared.
  - **`lift`** — Raise an operand by one conceptual order. The raised value can fill a grammatical role at that higher order.
  - **`lower`** — Take an operand down one conceptual order. The complete grammar calls this unary operation `lower` and selects the implementation named `lower_unary`.

### Misc. Syntactic operations
  - **`compound`** — A compound corresponds to the fragment of a sentence that occurs at some derivation of the grammar (i.e. it may comprise multiple words).
  - **`surface`** — Attach a surface transformation to a word (tense, aspect) with the rest of the sentence as context.
  - **`marker`** — Apply a learned grammatical marking to one operand. The choice among the marker’s learned effects depends on the operand (it may be punctuation or verbal syntactic sugar).

## Online verb learning and sleep

Once open attention has admitted the current observation, the adjacent observed states at `z⁻¹` and `z⁰` supply one verb lesson in both directions. Apply the verb forward to the earlier operand and score against the later one. Apply its tied inverse to the observed later operand and score against the earlier one.

*Sleep* is the offline phase on CPU and includes memory consolidation. Its scheduling is independent of sentence boundaries and may span many sentences between runs. During sleep, train verbs on explicit material: for example, a recorded transition identifying the verb and both operand states supports the same forward and inverse lessons. An LTM intension supports training only on the semantic content it encodes, up to its recorded trust. If an endpoint is absent, an inferred endpoint cannot serve as an observed training target. Repeated replay adds no evidential trust to the entry.

### Future Work
  - **Cognitive feedback to PS.** The present PS grammar provides synthesis and analysis faces. The proposed feedback lets cognition request a finer look at the properties of this occurrence (`analyze`) or chunk its parts into a larger percept (`synthesize`). Conflict on both lanes and repeated absence on both lanes are candidate inputs to the learned request. Evaluate on held-out readings at matched accuracy, counting PS work, extra looks and elapsed time.
  - **`externalIdentity`** compares the wholes to which the two entities belong. They are externally identical when those wholes are the same (equation 3.12).
  - **`isomorphicIdentity`** compares structure across domains. A reference and its referent can have corresponding parts and wholes within their respective domains (glossary, “isomorphism”). Within a single mereological context, equation 3.13 defines mereological identity by the conjunction of internal and external identity.
  - **`referentialIdentity`** compares two references by their referent. Equal references qualify directly. When a referent is itself a reference, equation 3.14 applies the comparison recursively (§2.4.3).

These definitions come from [The Whole Part](background/theWholePart.epub), §2.3.3, §2.4.3, the equation catalogue and the glossary.

### Retired from the complete grammar

The declarations for `verb`, `change`, `modifier`, `preposition`, `isTrue`, `isPart`, `isWhole` and `isEqual` are commented in their original phases. Grammars that explicitly declare these operators can still use their implementations.
