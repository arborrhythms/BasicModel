# The Model Loop

The model runs in a loop after an input is presented. It first takes in the whole input with open attention. Then, one operation at a time, it attends, remembers, composes, thinks and acts, until it closes the sentence. Once the sentence is closed it may think about it. For the full specification of the single-MLP attention inputs and outputs, see [Attention](Attention.md).

Evidence has two lanes, written (for, against). A concept has an intension, its *idea*, and an extension, its *field*; the field is the space of symbolic activations. Short-term memory (STM) holds up to eight chunks, each a small tree; the one most recently attended is the head ([STM spec](plans/2026-12-09-stm-cognition-and-bind.md)). Other terms are in the [Glossary](Glossary.md).

## One Open Attention Round

The model takes one broad reading of the input before choosing a focus.

- **Bottom-up cognition.** Percepts (what, where, when) light candidate concepts on both lanes, and concepts light the symbols that hold them. Location is carried, so like content at two places stays apart.
- **Present evidence only.** The open look uses the current observation alone; the delayed state has no part in it.
- **What it leaves.** Cognition active, and through it the field. Nothing reaches STM, and no choice is spent.

## Multiple Focussed Attention Rounds

On each round the model chooses one operation from one menu, reading cognition, the field and STM. Every choice costs a round, whether or not it does anything.

- **Legality is learned.** Any operation may be chosen. One whose precondition fails does nothing and is charged.
- **Availability grows with age.** Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operations on perception and cognition later.
- **Ending.** A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost.** There is no charge per round. A row pays for illegal choices, for the length of its answer, for doing nothing at all, and for the load it puts on memory.

The operations fall into four groups by what they act on.

| Group | Acts on | Operators |
| --- | --- | --- |
| STM | the tree | `enqueue`, `dequeue`, `remember`, `bind`, `act`, `done` |
| Cognition | the cognitive graph | `attend`, `conceptualize`, `visualize`, `cognize`, `extend`, `intend`, `intuit` |
| Idea | ideas, at their order | `conjunction`, `disjunction`, the mereological operators, verbs and surface transformations, `implies`, arithmetic |
| Field | symbolic activations | `apply`, `intersection`, `union`, `nothing`, `everything`, `negate`, `ignore`, `measure`, `symbolize`, `interpret`, `sign` |

### Expected STM traversal for comprehension

Words arrive by `attend` and enter the tree by `enqueue`. `attend` also highlights the root in STM that the model is working on, so no separate operation steps through the chunks. `dequeue` transfers a concept from STM back to cognition (the inverse of `enqueue`; novel composed ideas without a base concept allocate a temporary concept and pass-through symbol in MTM without quantizing onto base concepts), `act` speaks it, and `remember` keeps it.

## STM operators

These move content between the tree and everything else. A node of the tree holds a result beside the application that made it.

  - **`enqueue`** — From the cognitive graph to the tree: the symbol of what is active becomes a node in STM.
  - **`dequeue`** — From the tree to the cognitive graph: the inverse of `enqueue`, transferring the head concept back into cognition (`CognitiveState`) and removing it from STM. Known concepts light their symbol seat directly; novel composed ideas allocate a temporary concept at the idea's order in MTM (`BindSymbolLinks`) with a single pass-through symbol activation (no soft-quantization onto base concepts).
  - **`remember`** — Store an M in LTM. It incurs a loss in proportion to how far the intension fails to reconstruct the conceptual field.
  - **`bind`** — Join two elements whose identities are one. MTM links a high-order temporary `Sigma` symbol over the bound identities in the same temporary concept table (with a pass-through symbol in `CognitiveState`) and reference-counts it for scheduled deletion when no longer used.
  - **`act`** — Client of live symbols (`CognitiveState`): run the learned `MotorNetwork` over live symbolic activations (base symbols and reserved tail seats) and paint a brush stroke onto `MotorCortex`, accumulating strokes across rounds until sentence close writes to output. Leaves STM untouched.
  - **`done`** — Close the row.

## Cognition operators

These drive the cognitive graph. None of them reads or writes the field directly. Conceptualization and visualization are defined in the appendix of [The Whole Part](background/theWholePart.epub) ("Relations").

  - **`attend`** — One look: read one place in the input into cognition. It can instead highlight the root in STM that the model is working on. It pumps cognition one step and advances `.when`: this is the tick.
  - **`conceptualize`** — The whole function: activity rises from sensation toward concepts.
  - **`visualize`** — The part function, its reverse: activity falls from concepts toward sensation.
  - **`cognize`** — Pump the recursion in cognition without a new look: activity rises through the orders and falls back, with the previous state as its delayed input. It is the same pump that `attend` drives, and it can serve as the tick as well.
  - **`extend`** — Illuminate both parts (`.reverse()`) and wholes (`.forward()`) independently from an active concept or STM root without sideways sibling bleed.
  - **`intend`** — Triangulate spreading activation across `extend` back to the single peak concept (inverse of `extend`).
  - **`intuit`** — The same pump at the basic level only. It may prove unnecessary if `cognize` is always called.

## Idea operators

These act on ideas, the intensions of concepts. Each computes a new idea at the order of its operands. Every operator is itself a noun or a verb; a verb sits one order above the nouns it applies to, ready to process them as they arrive. Concepts whose support spans nodes at one time (present-tick edges only) correspond to nouns (synchronic objects or states), whereas concepts spanning two times across orders through the temporal delay correspond to verbs (diachronic transitions or actions). In generation an operator runs backwards, from a result to its operands.

### Mereological operators

Each takes two ideas and computes a new idea at that order. They follow [The Whole Part](background/theWholePart.epub), where visualization makes parts by intersection and conceptualization makes wholes by union (appendix, "Mereology"). Graph-node operations use `intersection` and `union` directly on `CognitiveState` (with `visualize` projecting shared activation back to sensory input as overlap), while idea-level lattice operations in STM use `conjunction` and `disjunction`:

  - **`conjunction`** — Idea meet in STM: `(least for, greatest against)` / coordinate product, producing a new intension.
  - **`disjunction`** — Idea join in STM: `(greatest for, least against)` / probabilistic sum, producing a new intension.
  - **`part`** — One operand as a part of the other. **`whole`** — the converse.
  - **`overlap`** — Common parts. **`underlap`** — common wholes.
  - **`complement`** — One operand less the other.
  - **`connected`** — Overlap, or a shared boundary.
  - **`boundary`** — The least whole that holds both operands with nothing between them.
  - **Identity** — Internal: agreement of parts. External: of wholes. Isomorphic: of both. Referential: of referents.

### Verbs and surface transformations

Markers, delimiters, tense and aspect are all surface transformations, and all are modelled as verbs in the tree. Each operates on nodes at some order of the tree and sits one order above them.

  - **`marker`** — A learned surface transformation of the node it sits over. Past tense sits on top of a verb and adds a *d* to its end; at a lower level of the tree the same verb turns *see* into *saw*.
  - **Delimiters** — Verbs of the same kind, applied to the span they close.
  - **`surface`** — A surface form (tense, aspect) attached to its content.
  - **`compound`** — Two constituents read as one.
  - **`swap`** — Exchange the two children of a node.

### Relation and arithmetic

  - **`implies`** — An antecedent and a consequent, kept in that order. The consequent does not fire.
  - **`add`**, **`subtract`**, **`multiply`**, **`divide`** — Arithmetic on each lane alone.

## Field operators

These act on the field, the space of symbolic activations.

  - **`apply`** — Present an idea to the field: its symbols become active. It replaces `think`.
  - **`intersection`**, **`union`** — Bilattice meet `(min for, max against)` and join `(max for, min against)` on live graph activations (`CognitiveState`) against the incoming STM extension (or prior field). Together with `visualize()`, LTM/cognition can observe graph overlap back as sensory input.
  - **`negate`** (`not`) — Exchange the two lanes.
  - **`ignore`** (`non`) — Clear both lanes and keep the form.
  - **`nothing`**, **`everything`** — Darken (clear symbolic activation) or illuminate (set full activation) across the field.
  - **`measure`** — Cancel the evidence the lanes share; the remainder stays on the stronger lane.
  - **`symbolize`** — Select the word for an active object.
  - **`interpret`** — The reverse: select the object for an active word.
  - **`sign`** — Follow a word to what it entails. A synonym for `entails`.

## Value operations

Some operations must return a value, such as a truth value, and a graph has no logical return. The result is therefore visualized: it is cast into perceptible space, where it can be read like anything else that is perceived.

  - **`ask`** — Return the truth value at the region of conceptual space that a sentence specifies.
  - **`part`** — `part(a, b)` cannot hand back a number between −1 and 1. Its answer is a visualization in which the part of *a* that is present in *b* takes the value 1 and the part of *a* that is not present in *b* takes the value 0. Tentatively this is the visualization of `intersection(a, b) + (a − b)`. The book states the same thing as a proportion: *a* is a part of *b* to the degree that the visualization of *a* and *b* is the whole of the visualization of *a* (Equation 2.1, and section A.2 for the continuous form).

## System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and long-term memory (LTM); LTM is written only when the episode is kept.

  - **`query`** — Recall the best match in LTM for what is held. Concludes nothing.
  - **`exist`** — The evidence a description itself carries.
  - **`is-a`**, **`has-a`** — When kept, `is-a` teaches an identification and `has-a` a membership.
  - **`define`** — How nearly two operands are equal. When kept, a membership each way.
  - **`infer`** — Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule.
  - **`inferBackward`** — Match a rule's consequent and return its antecedent as a new question.
  - **`act`** — Offer a meaning as the answer.

## Probably obsolete

  - **`lift`**, **`lower`** — One order up; one order down.
  - **`imagine`** — In effect `visualize`.
  - **`next`** — `attend` highlights the root in STM instead.
  - **`wholes`**, **`parts`** — The single passes of `conceptualize` and `visualize`.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

For every spelling with its test, and for where the code departs from this page, see the [Operator Catalogue](OperatorCatalogue.md).
