# The Model Loop

The model runs in a loop after an input is presented. It first attends to the input with open attention, then chooses one operation a round — to attend, remember, compose, think or act — until it closes the sentence. A second, separate loop of thoughts runs on the closed sentence.

This page states what each operator does as the code does it at `b54af185ff` ([complete.grammar](../data/complete.grammar), [SentenceAttends.py](../bin/SentenceAttends.py), [Language.py](../bin/Language.py), [Memory.py](../bin/Memory.py), [Queries.py](../bin/Queries.py), [ThoughtFaces.py](../bin/ThoughtFaces.py)). Where the code and the grammar file disagree, the code is described and the difference is listed [at the end](#review-where-the-code-and-the-grammar-disagree). Terms are in the [Glossary](Glossary.md).

Evidence is a pair of lanes, written (for, against). STM is one tree per row: a *vine* of entries, oldest first, each entry the root of a subtree. The *root* is the oldest entry; the *end* is the newest.

## One Open Attention Round

The model takes one broad reading of the input before choosing a focus. It is no round: no chooser is consulted, no unit is taken, nothing reaches STM.

- **Bottom-up cognition.** Percepts (what, where, when) light candidate concepts on both lanes, and the concepts light the symbols that hold them. Location is carried, so like content at two places stays apart.
- **Present evidence only.** The open look uses the current observation alone. The unit-delay state has no influence on it. [Opening tests](../test/test_open_attend.py) · [numeric regression](../test/test_item14_unit_delay.py)
- **What it leaves.** The opening field (the row's conceptual field at round 0) and an attended buffer holding the strongest basic percepts with no unit to enqueue. The percepts the last sentence's entries kept are forgotten.

## Multiple Focussed Attention Rounds

On each round one chooser scores every operator on one menu, reading the current field, the STM tree, the round's attention encoding (computed once and shared with the look), and the last delimiter's context. Each row takes exactly one operator, and every choice costs one round whether or not it does anything.

**The menu, in order:** `attend`, `done`, the fragment reads, the compose rules (binary, then unary), `enqueue`, the tree operators (`next`, `act`, `dequeue`, `imagine`, `think`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`), and the reverse rules where `roundReverseRules` is set (off by default).

**Within a round, by stage** (a row passes through one): enqueue; look; `act`, `imagine`, the field operators, then removal of the root for `act`/`think`/`dequeue`, then `next`; a reverse rule; a compose rule. Then the next round's choice.

**Legality.** Under learned legality (the default) any running operator may be chosen in an open row. One whose precondition fails does nothing, still costs the round, and is charged (`operator.illegal`). Under hard legality such choices are masked, and a row whose choice does nothing closes.

**Which operators run.** `rulesAvailable` names them. `*` names the rules, `attend`, `enqueue` and `done`; the tree operators must be named or opened by age (`enqueue`, `act` at 1.0; the rest at 2.75). The default is `* -done`: a row may take `done` only when no word is left. `close` is accepted as another name for `done`.

**How a row ends.** By `done`, by having no legal choice, or by the round limit. A rule taken with no word left is a closing round; `syntacticOrder` caps their count. At the close the tree is evaluated and the end of the vine becomes the tree's one node. With `act` running, the output is only what `act` painted; otherwise it is every percept STM still holds.

**Costs.** There is no charge per round. A row is charged for illegal choices, for the length of what `act` painted, for taking nothing but `done`, and for memory load from arrivals and rule applications.

### Chart

Where each operator reads and writes. *Buffer* is the attended buffer (one look's percepts and, where it took one, a unit). *Field* is the row's conceptual field. *Motor* is the painted output.

| Operator | Reads | Writes | STM root |
| --- | --- | --- | --- |
| attend | input, field, STM, last place | buffer, field, look history | stays |
| enqueue | buffer's unit | new leaf at the end of the vine | stays |
| conceptualize | buffer | field (order zero; higher orders cleared) | stays |
| visualize | field | buffer | stays |
| imagine | root and its subtree | buffer | stays |
| think | root | field (added) | removed |
| cognize | buffer, field, previous field | field | stays |
| parts, wholes | field | field | stays |
| next | vine | vine (root moves to the end) | rotated |
| dequeue | — | vine | removed |
| act | root and its subtree | motor | removed |
| a unary rule | end of the vine | a node over it | stays |
| a binary rule | the last two entries | one node over both | stays |
| done | — | closes the row | stays |

### Expected STM traversal for comprehension

Words arrive by `attend` then `enqueue`, and rules compose them at the end of the vine, so the newest material is reduced first. What leaves STM leaves from the root, oldest first: `think` presents it to the field, `act` speaks it, `dequeue` drops it, and `next` passes over it. A verb's operator subtree is marked `pending`; its next completed sibling is its operand. A binary field operation (`union`, `intersection`) completes within one mental step; each `cognize` advances mental time once.

## Category 1: operations on the tree

These are the grammar's `<rule>`s. They take entries of the STM vine and leave a node.

- **A unary rule** takes the end of the vine. A new node replaces it in the vine, with the old entry as its one child.
- **A binary rule** takes the last two entries: I1 the older, I2 the newest. One node replaces both, with children (I1, I2), and the vine is one shorter.
- **The node** holds the rule's value and the operator's concept, and takes its other fields (order, references, place, time) from the *head* operand: I1 unless the rule says `head="I2"`.
- **Needs.** A binary rule needs two entries; a unary one needs one; `swap` needs a held binary node. A unary rule is not offered straight after its own inverse.
- **Two numeric modes.** Where an entry is laid out as form and two lanes (embedding data, conceptual width above the part width), a rule acts on the lanes as stated below and the form is the weighted centroid of the operands' forms. Otherwise (*flat*) a rule acts on the whole vector, and `not`, `non`, `measure`, `lift`, `lower`, `ask`, `sign` and `pending` leave the value as it is.
- **Generation** runs a rule backwards on a node to recover its operands. A reverse is *exact*, needs a *witness* (one known operand), is a *search* over known candidates, or is absent.

### Unary operations on concepts

  - **`symbolize`** — The concept's symbol. On the tree the value is unchanged; the reference is what changes.
  - **`interpret`** — The other concept a symbol holds: a word to its object, an object to its word. Unchanged on the tree during the loop; the object's code is placed when the tree is evaluated. Reverse needs the resolved bank.
  - **`sign`** — Keep a word as its lexical carrier. Value unchanged. Compose only.
  - **`not`** — Exchange the two lanes. Its own inverse; exact.
  - **`non`** — Clear both lanes and keep the form. Reverse needs the withheld operand as witness.
  - **`measure`** — Collapse the lanes: with s = (p − n) / ((1 − p) + p(1 − n)), the result is (max(s, 0), max(−s, 0)). Equal lanes give (0, 0). No reverse.
  - **`lift`** — One order up. **`lower`** — one order down. They share one learned lane map and are exact inverses of each other.
  - **`marker`** — Apply one of the learned markings: the form is kept and the lanes are shifted by a function of the form. Exact reverse. Laid-out mode only.
  - **`pending`** — Mark an operator subtree whose operand has not yet arrived. Value unchanged.
  - **`ask`** — Mark a description as a question. A learned lane map, the identity until trained; exact reverse.

### Binary operations on concepts

  - **`intersection`** — (min for, max against). **`union`** — (max for, min against). Reverse is a search over known candidates, then recovery of the lanes: it finds a reading, not the lost derivation.
  - **`add`**, **`subtract`**, **`multiply`**, **`divide`** — With a = atanh(I1) and b = atanh(I2) on each lane alone: tanh(a + b); tanh(max(a − b, 0)); tanh(a·b); tanh(a / b), where division by zero gives zero. Reverse is a search.
  - **`part`** — I1 is the part and I2 the whole. Flat: the value is I2's. Laid out: a learned map of I1 given I2. On fields: I1's evidence where I2's parts reach. Reverse needs a witness.
  - **`whole`** — The converse: I1 is the whole. Flat: the value is I1's. On fields: I1's evidence where I2's wholes reach.
  - **`implies`** — Antecedent I1, consequent I2, kept as ordered roles; the consequent does not fire. Flat: their mean. Reverse needs a witness.
  - **`compound`** — Two constituents read as one; the head is I2. Reverse is a search over known cases.
  - **`surface`** — Attach a surface form I1 (tense, aspect) to content I2; the head is I2. Given the marker, the content is recovered exactly.
  - **`swap`** — Exchange the two children of a held binary node, the one whose value best matches the end of the vine. The node's value is not recomputed.
  - **`bind`** — Fill an open reference in the end of the vine with a referent chosen off the tree. It takes one entry; I2 is the referent. Compose only.
  - **`overlap`**, **`underlap`**, **`complement`**, **`connected`**, **`internaIdentity`**, **`externalIdentity`**, **`isomorphicIdentity`**, **`referentialIdentity`** — On the tree each is the mean of its operands with both children kept. Their meaning is read from the fields of the two children: common parts; common wholes; I2 less I1; overlap or a shared boundary; and agreement of parts, of wholes, of both, and of referents. No reverse.

## Category 2: operations on perception, cognition and action

These are not rules: they have no operands on the grammar's page and leave no node. The first three groups are chosen at a round of the loop. The last runs after the sentence has closed.

### System1 Operations

**Perception**

  - **`attend`** — One look. Pick one unread occurrence (sampled in training, the best otherwise) and replace the buffer with its strongest basic percepts, and its unit if it is a word. The field becomes this look's field. Nothing reaches STM; a unit not yet enqueued is lost and its word stays unread.
  - **`enqueue`** — The one way into STM. Put the buffer's unit at the end of the vine as a leaf holding its percepts, and mark the word read. Needs a unit and room.
  - **`conceptualize`** — Read the buffer through the order-zero Σ into the field. The higher orders are cleared. Needs a percept in the buffer.
  - **`visualize`** — The inverse: take the field down the order-zero Σ's way back and replace the buffer with the strongest basic percepts.
  - **`imagine`** — Take the root, with what is under it, all the way back to the basic percepts and replace the buffer with them. The root stays.
  - **`Delimiter1`–`Delimiter16`** — Not choices. When a look lands on a delimiter, its first byte selects a learned mixture of sixteen effects, and the mixture is added to the chooser's key until the next delimiter.

**Cognition**

  - **`think`** — Present the root to the field at its order, added to what is there, then remove it from STM. A named entry lights its own concept; an unnamed one lights the concepts its value matches.
  - **`cognize`** — One pump: merge the buffer's order-zero concepts into the field, then one pass up through the orders and one pass down, with the previous field as the delayed input. Mental time advances once.
  - **`wholes`** — The pass up alone. **`parts`** — the pass down alone.
  - **`next`** — Move the root, with what is under it, to the end of the vine. Nothing with one entry.
  - **`dequeue`** — Drop the root with what is under it. It is used for nothing.

**Action**

  - **`act`** — Take the root, with what is under it, down the way back to the basic percepts and paint them on the motor field in the tree's order, each at its leaf's place. The root then leaves STM.
  - **`done`** — Close the row. The answer is what was painted, and can be empty.

### System2 Operations

A thought runs only on a closed sentence, never during reading or generation. One episode runs for each row, on the sentence's question (its meaning with the open references left open), under a work budget of 32. The same chooser picks each thought from a menu of the listed operations whose roles can be filled from what the episode holds; it may also conclude. A thought reads conceptual space and LTM and holds its results in the thought's own STM. LTM is written only when the episode commits, and only for the kept path.

Roles: a two-place thought reads `[I1, verb, I2]`. `permutation="I2,I1"` exchanges the written operands.

  - **`ask`** — With open roles: descend into the question as a sub-episode in the same budget, and return with what it found. With none: as `query`.
  - **`query`** — Search LTM with the top of STM as the cue and push the one best match onto STM. Concludes nothing.
  - **`bind`** — Fill one open reference from the situation's referents and this episode's recalled rows.
  - **`exist`** — The evidence the description itself carries: the size of each lane of its code. It reads no memory.
  - **`part`**, **`is-a`**, **`has-a`**, **`implies`** — How far I1's code is contained in I2's: for = shared size / size of I1; against is always zero. **`whole`** is `part` with the operands exchanged. They differ in what is written at commit: `is-a` teaches a Π identification, the others a Σ membership, with the part first.
  - **`define`** — How nearly the two codes are equal. At commit both directions are written as memberships.
  - **`not`**, **`non`**, **`measure`** — As on the tree, applied to the held meaning: exchange its lanes; clear it entirely; collapse its lanes.
  - **`infer`** — Apply a held rule to a held premise. The premise must match the rule's antecedent by identity, an equality, or a taxonomy path. The conclusion's lanes are each the least of the premise's support, the match, and that lane of the rule. With the rule open, search LTM for one.
  - **`inferBackward`** — Match the rule's consequent and return its antecedent as an open subgoal.
  - **`intuit`** — Run the learned intuition over the row's observed order-zero concepts and deposit the result in the knowing field. Its operand is not read.
  - **`boundary`** — The least whole that holds both operands with no third part between: for = containment less intrusion, against = the intrusion.
  - **`externalIdentity`**, **`isomorphicIdentity`**, **`referentialIdentity`** — Compare the two operands' wholes; their parts and wholes; their referents.
  - **`act`** — Record its operand as an emission. It speaks only if the loop's `act` painted nothing.

### Percept cover

The `PartSpace` section declares **`boundary`** and **`synthesize`** forward (parts to a whole) and reversed (a whole to parts). `synthesize` adds its two parts and keeps the residual, so analysis recomposes exactly. Neither is on the loop's menu.

## Inventory

The dispatch spellings of [complete.grammar](../data/complete.grammar), by the list each is declared in.

| Phase | Operations |
| --- | --- |
| Percept synthesis and analysis | `boundary`, `synthesize` |
| Compose and generate | `intersection`, `union`, `symbolize`, `interpret`, `part`, `whole`, `implies`, `ask`, `not`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `compound`, `surface`, `swap`, `marker` |
| Additional compose rules | `overlap`, `underlap`, `complement`, `connected`, `internaIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity`, `sign`, `bind`, `measure`, `pending` |
| Thought at a completed boundary | `ask`, `query`, `part`, `whole`, `not`, `non`, `bind`, `exist`, `define`, `is-a`, `has-a`, `infer`, `inferBackward`, `intuit`, `implies`, `act`, `measure`, `boundary`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` |
| Loop controls | `attend`, `enqueue`, `dequeue`, `imagine`, `think`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `next`, `act`, `done`, and `Delimiter1` through `Delimiter16` |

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
| `intersection`, `union`, `not`, `non` | T2: (min for, max against); (max for, min against). T1 and S2: exchange the lanes; clear them. | [test_35_operator_sets_use_the_common_two_lane_logic](../test/test_item18_extend.py) |
| `add`, `subtract`, `multiply`, `divide` | T2. Arithmetic in the chart, on each lane alone. | [test_71_arithmetic_is_in_the_chart_on_each_lane](../test/test_item18_operators_a.py) |
| `part`, `whole` | T2 and S2. Ordered parthood, and its converse; in thought, graded containment. | [test_geometric_part_and_whole_restrict_the_first_operands_domain](../test/test_item13_stm_prediction.py) |
| `implies` | T2 and S2. Ordered antecedent and consequent; in thought, containment. | [test_closing_part_and_implies_never_ask_thought_authorization](../test/test_sentence_identity.py) |
| `compound` | T2. Two constituents as one, headed by the second. | [test_compound_inverse_search_is_bounded_by_the_supplied_primed_symbols](../test/test_compound_cases.py) |
| `surface` | T2. A surface form attached to its content. | [test_surface_content_chart_and_witness_inverse](../test/test_identity_cube.py) |
| `swap` | T2. Exchange the children of a held binary node. | [test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps](../test/test_stm_parse.py) |
| `bind` | T2 and S2. Fill an open reference with a chosen referent. | [test_bind_menu_excludes_unknown_result_order_and_preserves_legal_referents](../test/test_trust_round2.py) |
| `overlap`, `underlap`, `complement`, `connected` | T2. Common parts; common wholes; the second less the first; overlap or shared boundary. | [test_book_relations_return_their_witness_fields](../test/test_item13_stm_prediction.py) |
| `internaIdentity` (internal identity) | T2. Agreement of the two operands' parts. | [test_internal_identity_compares_all_represented_parts_in_both_directions](../test/test_item13_stm_prediction.py) |
| `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` | T2 and S2. Agreement of wholes; of parts and wholes; of referents. | [test_identity_equations_compare_external_isomorphic_and_referential_identity](../test/test_item125_state_and_personalities.py) |
| `attend` | P. One look replaces the attended buffer. | [test_each_look_records_its_request_and_the_where_and_code_of_its_word](../test/test_item17_tree_attend_trial.py) |
| `enqueue` | P. The buffer's unit becomes a leaf at the end of the vine. | [test_i_a_look_alone_keeps_nothing_in_stm_and_an_enqueue_keeps_its_percepts](../test/test_item14_single_output.py) |
| `conceptualize`, `visualize` | P. Buffer to field through one Σ; field back to buffer. | [test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows](../test/test_item14_tree_operators.py) |
| `imagine` | P. The root, taken all the way back, lights the buffer; it stays. | [test_imagine_is_the_way_back_from_the_root_to_every_basic_percept](../test/test_item14_tree_operators.py) |
| `Delimiter1–Delimiter16` | P. A delimiter read sets a learned context for the chooser. | [test_each_delimiter_can_supply_its_own_context](../test/test_item135_delimiters.py) |
| `think` | C. Present the root to the field and remove it. | [test_think_presents_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
| `parts`, `wholes`, `cognize` | C. The field down, up, or up then down with the delay. | [test_field_directions_and_one_pump_delay](../test/test_item14_tree_operators.py) |
| `next` | C. The root moves to the end of the vine. | [test_next_carries_the_root_with_what_is_under_it](../test/test_item14_stm_tree.py) |
| `dequeue` | C. Drop the root; it is used for nothing. | [test_dequeue_drops_the_oldest_entry_and_uses_it_for_nothing](../test/test_item14_tree_operators.py) |
| `act` | A and S2. Paint the root on the motor field and remove it; in thought, record an emission. | [test_act_speaks_the_oldest_entry_and_removes_it](../test/test_item14_tree_operators.py) |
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

Found by reading the code at `ab7adc88c9`. The changes from there to `b54af185ff` (the shared attention encoding, the `close` alias) touch none of these. Each is a place where the English above could not follow the grammar file.

**Declared and not run**

1. **`not` is not on the loop's compose menu.** `NotLayer` is marked `field_only`, and a `field_only` rule without `stm="field"` is skipped when the menu is built. `non` and `measure` are on it. `not` is on the generate menu only.
2. **`swap` has no generate operator.** The generate catalogue drops rules that keep their pair.
3. **The `<operator>` lists do nothing**, apart from counting the Delimiters. The loop's operators are fixed in `LanguageSpace`. So `parts` under `<thought>` and `wholes` under `<compose>` are the same kind of thing: both are loop field operators, and `parts` is not a thought.
4. **The Delimiters are not choices** and take no round, though they are listed as loop controls. All sixteen are one learned mixture; none has an effect of its own.
5. **`F = intersection(F)` and `F = union(F)`** are parsed and then skipped; no dispatcher was found for them.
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
17. `act` removes the root even when nothing is painted (no column left, or the way back lights nothing; under a captured loop, an entry held only by value). `next` with one entry is a silent no-op.
18. `attend`, `imagine` and `visualize` overwrite a unit that was not enqueued; the word stays unread and nothing reports it.
19. `think` removes its entry for good, while what it added to the field lasts only until the row's next look replaces the field.

**Naming**

20. `act` is one name for three things with one running flag: the loop's operator, a thought, and the generate walk's terminal.
21. *Boundary* is the percept-cover rule, the least-whole thought, an asymmetry measure in `Ops`, and the closed sentence at which thought is allowed.
22. `internaIdentity` is misspelt throughout, and is the one identity with no thought.
23. Subtraction clips at zero and division by zero gives zero, so neither is invertible there; the arithmetic layers' shared docstring calls them commutative.
24. The grammar's header says a structural rule "also supplies one checked thought operator"; its thought list, and the code, say a structural declaration never authorizes thought.

## Online verb learning and sleep

Once open attention has admitted the current observation, the adjacent observed states at `z⁻¹` and `z⁰` supply one verb lesson in both directions: the verb applied forward to the earlier operand is scored against the later, and its tied inverse applied to the later is scored against the earlier.

*Sleep* is the offline phase on CPU and includes memory consolidation. It is scheduled apart from sentence boundaries. During sleep, verbs train on explicit material: a recorded transition naming the verb and both operand states. An LTM intension supports training only on the content it encodes, up to its recorded trust. An inferred endpoint is not an observed target, and replay adds no trust.

### Retired from the complete grammar

`verb`, `change`, `modifier`, `preposition`, `isTrue`, `isPart`, `isWhole` and `isEqual` are commented out in their lists. A grammar that declares them can still use their implementations.
