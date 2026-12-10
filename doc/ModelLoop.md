# The Model Loop

The model runs in a loop after an input is presented. It first takes in the whole input with open attention. Then, one operation at a time, it attends, remembers, composes, thinks and acts, until it closes the sentence. Once the sentence is closed it may think about it. For the full specification of the single-MLP attention inputs and outputs, see [Attention](Attention.md).

By default (`architecture.singlePassExplore=false`), when a reading produces remembered MTM slots (`.state`), each saved parse can be scored alongside the final rooted STM, and without a remembered slot, explore trials can still replay the reading and depart at eligible reading, binding, thought, or output choices (matching the [proposed STM, cognition, and pool-based binding spec](plans/2026-12-09-stm-cognition-and-bind.md)). Set `architecture.singlePassExplore=true` to compose once by default and restrict unremembered explore departures to downstream thought or output choices.


Evidence has two lanes, written (for, against). A concept has an intension, its *idea*, and an extension, its *field*. Short-term memory (STM) holds up to eight chunks, each a small tree; the one most recently attended is the head ([STM spec](plans/2026-12-09-stm-cognition-and-bind.md)). Other terms are in the [Glossary](Glossary.md).

## One Open Attention Round

The model takes one broad reading of the input before choosing a focus.

- **Bottom-up cognition.** Percepts (what, where, when) light candidate concepts on both lanes, and concepts light the symbols that hold them. Location is carried, so like content at two places stays apart.
- **Present evidence only.** The open look uses the current observation alone; the delayed state has no part in it.
- **What it leaves.** A conceptual field. Nothing reaches STM, and no choice is spent.

## Multiple Focussed Attention Rounds

On each round the model chooses one operation from one menu, reading its conceptual field and STM. Every choice costs a round, whether or not it does anything.

- **Legality is learned.** Any operation may be chosen. One whose precondition fails does nothing and is charged.
- **Availability grows with age.** Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operations on perception and cognition later.
- **Ending.** A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost.** There is no charge per round. A row pays for illegal choices, for the length of its answer, for doing nothing at all, and for the load it puts on memory.

Most operations read the field and write the field. A few move content between the field and something else.

| Operation | Reads | Writes |
| --- | --- | --- |
| attend | the input | field |
| conceptualize, visualize, think, cognize | field | field |
| enqueue | field | tree |
| dequeue | tree | field |
| remember | tree | LTM |
| act | tree | the answer |
| done | — | closes the row |

### Expected STM traversal for comprehension

Words arrive by `attend` and enter the tree by `enqueue`. `attend` also highlights the root in STM that the model is working on, so no separate operation steps through the chunks. `dequeue` returns a finished tree to cognition, `act` speaks it, and `remember` keeps it.

## Operations on the tree

A rule applies an operator to the tree in focus and leaves one node, which holds the result beside the application that made it. Every operator is a noun or a verb. A verb sits one order above the nouns it applies to, ready to process them as they arrive. In generation a rule runs backwards, from a node to its operands.

### Reference

  - **`symbolize`** — Select the word for an active object.
  - **`interpret`** — The reverse: select the object for an active word.
  - **`sign`** — Follow a word to what it entails. A synonym for `entails`.

### Truth

  - **`not`** — Negate: exchange the two lanes.
  - **`non`** — Ignore: clear both lanes and keep the form.
  - **`measure`** — Cancel the evidence the lanes share; the remainder stays on the stronger lane.

### Verbs and surface transformations

Markers, delimiters, tense and aspect are all surface transformations, and all are modelled as verbs in the tree. Each operates on nodes at some order of the tree and sits one order above them.

  - **`marker`** — A learned surface transformation of the node it sits over. Past tense sits on top of a verb and adds a *d* to its end; at a lower level of the tree the same verb turns *see* into *saw*.
  - **Delimiters** — Verbs of the same kind, applied to the span they close.
  - **`surface`** — A surface form (tense, aspect) attached to its content.
  - **`pending`** — A verb waiting for the noun it will process.
  - **`compound`** — Two constituents read as one.
  - **`swap`** — Exchange the two children of a node.

### Relation and arithmetic

  - **`bind`** — Join two elements whose identities are one. It can create a temporary symbol, at an order high enough in the tree to comprise both, that stands for the two as one thing.
  - **`implies`** — An antecedent and a consequent, kept in that order. The consequent does not fire.
  - **`add`**, **`subtract`**, **`multiply`**, **`divide`** — Arithmetic on each lane alone.

## Mereological operations on intensions

These act on the intension of a concept, its idea, or on its extension, its field. They follow the definitions in [The Whole Part](background/theWholePart.epub), where visualization makes parts by intersection and conceptualization makes wholes by union (appendix, "Mereology").

  - **`intersection`** — The common part: (least for, greatest against).
  - **`union`** — The common whole: (greatest for, least against).
  - **`part`** — One operand as a part of the other. **`whole`** — the converse.
  - **`overlap`** — Common parts. **`underlap`** — common wholes.
  - **`complement`** — One operand less the other.
  - **`connected`** — Overlap, or a shared boundary.
  - **`boundary`** — The least whole that holds both operands with nothing between them.
  - **Identity** — Internal: agreement of parts. External: of wholes. Isomorphic: of both. Referential: of referents.

## Value operations

Some operations must return a value, such as a truth value, and a graph has no logical return. The result is therefore visualized: it is cast into perceptible space, where it can be read like anything else that is perceived.

  - **`ask`** — Return the truth value at the region of conceptual space that a sentence specifies.
  - **`part`** — `part(a, b)` cannot hand back a number between −1 and 1. Its answer is a visualization in which the part of *a* that is present in *b* takes the value 1 and the part of *a* that is not present in *b* takes the value 0. Tentatively this is the visualization of `intersection(a, b) + (a − b)`. The book states the same thing as a proportion: *a* is a part of *b* to the degree that the visualization of *a* and *b* is the whole of the visualization of *a* (Equation 2.1, and section A.2 for the continuous form).

## Operations on perception, cognition and action

These build no node. The four that read and write the field are described in the appendix of [The Whole Part](background/theWholePart.epub) ("Relations").

### System1 Operations

**Perception**

  - **`attend`** — One look: read one place in the input and write it to the field. It can instead highlight the root in STM that the model is working on. It pumps cognition one step and advances `.when`: this is the tick.
  - **`conceptualize`** — The whole function: the field rises from sensation toward concepts.
  - **`visualize`** — The part function, its reverse: the field falls from concepts toward sensation.
  - **`enqueue`** — Transfer from the cognitive graph to the tree: the symbol of what is active in the field becomes a node in STM.

**Cognition**

  - **`think`** — One serial step on the field: what the active symbol means is written back to the field.
  - **`cognize`** — Pump the recursion in cognition without a new look: the field rises through the orders and falls back, with the previous field as its delayed input. It is the same pump that `attend` drives, and it can serve as the tick as well.
  - **`dequeue`** — Transfer from the tree to the cognitive graph: the head tree is compiled in cognition and its result presented to the field.
  - **`remember`** — Store an M in LTM. It incurs a loss in proportion to how far the intension fails to reconstruct the conceptual field.

**Action**

  - **`act`** — Speak the tree in focus: take it back down to percepts and emit them in the tree's order at their places.
  - **`done`** — Close the row.

### System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and long-term memory (LTM); LTM is written only when the episode is kept.

  - **`query`** — Recall the best match in LTM for what is held. Concludes nothing.
  - **`bind`** — Bind one open reference to a referent from the situation or from what was recalled, under a temporary symbol that comprises both.
  - **`exist`** — The evidence a description itself carries.
  - **`is-a`**, **`has-a`** — When kept, `is-a` teaches an identification and `has-a` a membership.
  - **`define`** — How nearly two operands are equal. When kept, a membership each way.
  - **`infer`** — Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule.
  - **`inferBackward`** — Match a rule's consequent and return its antecedent as a new question.
  - **`intuit`** — The same pump as `cognize`, at the basic level only: learned intuition deposits what it expects into the field of what is known. It may prove unnecessary if `cognize` is always called.
  - **`act`** — Offer a meaning as the answer.

## Probably obsolete

  - **`lift`**, **`lower`** — One order up; one order down.
  - **`imagine`** — In effect `visualize`.
  - **`next`** — `attend` highlights the root in STM instead.
  - **`wholes`**, **`parts`** — The single passes of `conceptualize` and `visualize`.

## Trust, narrative and `.state`

A user can load a set of truths into LTM with a degree of trust. LTM trains the network on them up to that degree and no further.

The stories one point of view supplies are all given the same coordinate on `.state`, apart from every other source. The concepts that belong to that source therefore cohere, and its narrative comes to be recognized as one thing: a worldline in `.state`.

`.state` is the fifth dimension of a concept, the one dimension beyond space and time. It is the space of multiple interpretations: different accounts of one event, alternative parses, puns, and the thousand words for one picture. The presumption is that reality is described by how this space varies across accounts and narratives, much as a wave equation describes its system in higher dimensions.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

For every spelling with its test, and for where the code departs from this page, see the [Operator Catalogue](OperatorCatalogue.md).
