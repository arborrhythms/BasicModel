# The Model Loop

The model runs in a loop after an input is presented. It first takes in the whole input with open attention. Then, one operation at a time, it attends, remembers, composes, thinks and acts, until it closes the sentence. Once the sentence is closed it may think about it. For the full specification of the single-MLP attention inputs and outputs, see [Attention](Attention.md).

By default (`architecture.singlePassExplore=false`), when a reading produces remembered MTM slots (`.state`), each saved parse can be scored alongside the final rooted STM, and without a remembered slot, explore trials can still replay the reading and depart at eligible reading, binding, thought, or output choices (matching the [proposed STM, cognition, and pool-based binding spec](plans/2026-12-09-stm-cognition-and-bind.md)). Set `architecture.singlePassExplore=true` to compose once by default and restrict unremembered explore departures to downstream thought or output choices.


Evidence has two lanes, written (for, against). Short-term memory (STM) holds a row of entries, oldest first; each entry is a tree. The *root* is the oldest entry and the *end* is the newest. Other terms are in the [Glossary](Glossary.md).

## One Open Attention Round

The model takes one broad reading of the input before choosing a focus.

- **Bottom-up cognition.** Percepts (what, where, when) light candidate concepts on both lanes, and concepts light the symbols that hold them. Location is carried, so like content at two places stays apart.
- **Present evidence only.** The open look uses the current observation alone; the delayed state has no part in it.
- **What it leaves.** A conceptual field, and an attended buffer holding the strongest percepts. Nothing reaches STM, and no choice is spent.

## Multiple Focussed Attention Rounds

On each round the model chooses one operation from one menu, reading its conceptual field, STM, and what it has just attended. Every choice costs a round, whether or not it does anything.

- **Legality is learned.** Any operation may be chosen. One whose precondition fails does nothing and is charged.
- **Availability grows with age.** Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operations on perception and cognition later.
- **Ending.** A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost.** There is no charge per round. A row pays for illegal choices, for the length of its answer, for doing nothing at all, and for the load it puts on memory.

The operations are of two kinds. *Rules* compose the entries of STM into trees. The rest move content between perception, cognition and action.

| Operation | Reads | Writes | Root of STM |
| --- | --- | --- | --- |
| attend | the input | attended buffer, field | stays |
| enqueue | attended buffer | a new entry at the end | stays |
| conceptualize | attended buffer | field | stays |
| visualize | field | attended buffer | stays |
| imagine | the root | attended buffer | stays |
| think | the root | field | removed |
| cognize, parts, wholes | field | field | stays |
| next | — | — | moved to the end |
| remember | STM tree | MTM (next .state slot); single winner saved to LTM at done | cleared |
| dequeue | — | — | removed |
| act | the root | the answer | removed |
| a unary rule | the end | a node over it | stays |
| a binary rule | the last two entries | one node over both | stays |
| done | — | closes the row | stays |

### Expected STM traversal for comprehension

Words arrive at the end, by `attend` then `enqueue`, and rules compose them there, so the newest material is reduced first. What leaves STM leaves from the root, oldest first: `think` takes it into cognition, `act` speaks it, `dequeue` drops it, `next` passes over it.

## Operations on the tree

A rule replaces the entries it takes with one node that keeps them as children. A unary rule takes the end. A binary rule takes the last two: I1 the older, I2 the newer. The node inherits its order, place and time from its head, I1 unless noted. In generation a rule runs backwards, from a node to its operands; some reverses are exact, some need one operand known, some are a search.

### Unary operations on concepts

  - **`symbolize`** — The concept's symbol.
  - **`interpret`** — The other concept a symbol holds: a word to its object, an object to its word.
  - **`sign`** — Keep a word as a word.
  - **`not`** — Exchange the two lanes. Its own inverse.
  - **`non`** — Clear both lanes and keep the form: neither affirmed nor denied.
  - **`measure`** — Cancel the evidence the lanes share; the remainder stays on the stronger lane.
  - **`lift`**, **`lower`** — One order up; one order down. Exact inverses.
  - **`marker`** — Apply a learned marking that shifts the lanes and keeps the form. Exactly reversible.
  - **`pending`** — Mark an operator whose operand has not yet arrived.
  - **`ask`** — Mark a description as a question.

### Binary operations on concepts

  - **`intersection`** — (least for, greatest against). **`union`** — (greatest for, least against).
  - **`add`**, **`subtract`**, **`multiply`**, **`divide`** — Arithmetic on each lane alone. Subtraction stops at zero.
  - **`part`** — I1 as a part of I2. **`whole`** — the converse.
  - **`implies`** — I1 the antecedent, I2 the consequent, kept in that order. The consequent does not fire.
  - **`compound`** — Two constituents read as one; the head is I2.
  - **`surface`** — A surface form I1 (tense, aspect) attached to content I2; the head is I2.
  - **`swap`** — Exchange the two children of a node already built.
  - **`bind`** — Join two elements whose identities are one. It can create a temporary symbol, at an order high enough in the tree to comprise both, that stands for the two as one thing.
  - **Mereological relations** — Each keeps both operands and is read from their fields. `overlap`: common parts. `underlap`: common wholes. `complement`: I2 less I1. `connected`: overlap or a shared boundary. Internal, external, isomorphic and referential identity: agreement of parts, of wholes, of both, and of referents.

## Operations on perception, cognition and action

These take no operands from the grammar and build no node.

### System1 Operations

**Perception**

  - **`attend`** — One look: pick one unread place in the input and fill the attended buffer with its strongest percepts. It pumps cognition one step and advances `.when`: this is the tick. Nothing is remembered yet.
  - **`enqueue`** — The one way into STM: what was just attended becomes a new entry at the end, and its word counts as read.
  - **`conceptualize`** — The attended buffer lights its basic concepts in the field.
  - **`visualize`** — The reverse: the field lights the percepts of its basic concepts in the buffer.
  - **`imagine`** — The root, taken all the way back down to percepts, fills the buffer. The root stays.
  - **Delimiters** — Not chosen. Reading a delimiter sets a learned context that colours the choices after it.

**Cognition**

  - **`think`** — Present the root to the field and remove it from STM.
  - **`cognize`** — Pump the recursion in cognition without a new look: the field rises through the orders and falls back, with the previous field as its delayed input. It is the same pump that `attend` drives, and it can serve as the tick as well.
  - **`wholes`** — The rise alone. **`parts`** — the fall alone.
  - **`next`** — Pass over the root: it moves to the end.
  - **`remember`** — Snapshot the current STM tree into MTM at the current `.state` slot, clear STM, and advance `.state` (up to `maxStates`) so a distinct parse can be built; at `done`, single-pass exploratory scoring selects and saves **one** winning parse per stream to LTM.
  - **`dequeue`** — Drop the root unused.

**Action**

  - **`act`** — Speak the root: take it back down to percepts, emit them in the tree's order at their places, and remove it from STM.
  - **`done`** — Close the row.

### System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and long-term memory (LTM); LTM is written only when the episode is kept.

  - **`ask`** — Descend into an open question, and return with what was found.
  - **`query`** — Recall the best match in LTM for what is held. Concludes nothing.
  - **`bind`** — Bind one open reference to a referent from the situation or from what was recalled, under a temporary symbol that comprises both.
  - **`exist`** — The evidence a description itself carries.
  - **`part`**, **`whole`**, **`is-a`**, **`has-a`**, **`implies`** — How far one operand is contained in the other. When kept, `is-a` teaches an identification and the others a membership.
  - **`define`** — How nearly two operands are equal. When kept, a membership each way.
  - **`not`**, **`non`**, **`measure`** — As on the tree, applied to the held meaning.
  - **`infer`** — Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule.
  - **`inferBackward`** — Match a rule's consequent and return its antecedent as a new question.
  - **`intuit`** — The same pump as `cognize`, at the basic level only: learned intuition deposits what it expects into the field of what is known. It may prove unnecessary if `cognize` is always called.
  - **`boundary`** — The least whole that holds both operands with nothing between them.
  - **External, isomorphic and referential identity** — Compare two operands' wholes; their parts and wholes; their referents.
  - **`act`** — Offer a meaning as the answer. It speaks only if the loop's `act` said nothing.

## Trust, narrative and `.state`

A user can load a set of truths into LTM with a degree of trust. LTM trains the network on them up to that degree and no further.

The stories one point of view supplies are all given the same coordinate on `.state`, apart from every other source. The concepts that belong to that source therefore cohere, and its narrative comes to be recognized as one thing: a worldline in `.state`.

`.state` is the fifth dimension of a concept, the one dimension beyond space and time. It is the space of multiple interpretations: different accounts of one event, alternative parses, puns, and the thousand words for one picture. The presumption is that reality is described by how this space varies across accounts and narratives, much as a wave equation describes its system in higher dimensions.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

For every spelling with its test, and for where the code departs from this page, see the [Operator Catalogue](OperatorCatalogue.md).
