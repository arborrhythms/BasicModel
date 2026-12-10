# The Model Loop

The Basic Model is a model of mind built as a cognitive graph: percepts rise into concepts, and symbols hold the concepts. It does not work by predictive processing. It is not trained to guess what comes next; what it says is read from what it perceives and what it remembers. That allows the development of psychological personas whose minds are free of hallucination and of relative truth.

The model runs in a loop after an input is presented. It first takes in the whole input with open attention. Then, one operation at a time, it attends, remembers, composes, thinks and acts, until it closes the sentence. Once the sentence is closed it may think about it. For the full specification of the single-MLP attention inputs and outputs, see [Attention](Attention.md).

A concept has an intension, its *idea*, and an extension, its *field*; the field is the space of symbolic activations. Short-term memory (STM) holds up to eight chunks, each a small tree; the one most recently attended is the head ([STM spec](plans/2026-12-09-stm-cognition-and-bind.md)). Other terms are in the [Glossary](Glossary.md).

## One Open Attention Round

The model takes one broad reading of the input before choosing a focus.

- **Bottom-up cognition.** Percepts (what, where, when) light candidate concepts, and concepts light the symbols that hold them. Location is carried, so like content at two places stays apart.
- **The delayed state.** In animal cognition the open look uses the current observation alone, and the delayed state has no part in it. Otherwise the delayed state takes part as well.
- **What it leaves.** Cognition active, and through it the field. Nothing reaches STM, and no choice is spent.

## Multiple Focussed Attention Rounds

On each round the model chooses one operation from one menu, reading cognition, the field and STM. Each operator takes one round.

- **Legality is learned.** Any operation may be chosen. One whose precondition fails does nothing and is charged.
- **Availability grows with age.** Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operations on perception and cognition later.
- **Ending.** A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost.** Each operator, that is each round, has a small cost. A row also pays for illegal choices, for the length of its answer, for doing nothing at all, and for the load it puts on memory.

The operations are grouped by what they act on. Ideas and fields are the two sides of a concept, so their operators are operations on cognition.

- **Sensory cortex** — `attend`, `imagine`, `analyse`, `synthesize`
- **Cognition**, the cognitive graph — `cognize`, `imagine`, `intuit`, `wholes`, `parts`, `lift`, `lower`
  - **One level** — `conceptualize`, `visualize`, `symbolize`, `interpret`
  - **Idea**, the intension — the mereological operators, nouns and verbs, `implies`, arithmetic
  - **Field**, the extension — `apply`, `bind`, `negate`, `ignore`, `measure`, `sign`
- **STM**, the adjunct that operates cognition — `enqueue`, `dequeue`, `remember`, `done`
- **Motor cortex** — `act`

### Expected STM traversal for comprehension

Words arrive by `attend` and enter STM by `enqueue`. `attend` also highlights the root in STM that the model is working on, so no separate operation steps through the chunks. `dequeue` removes a finished node, `remember` keeps it, and `act` writes what is active to motor cortex.

## Sensory cortex operators

Two operators fill the sensory cortex, one from each side. Two more guide the percepts in work they already do with primitive guidance.

- **`attend`** — Fill the sensory cortex from the input: one look at one place. It can instead highlight the root in STM that the model is working on. It pumps cognition one step and advances `.when`: this is the tick.
- **`imagine`** — Fill the sensory cortex from the active conceptual state.
- **`analyse`** — Tell the percepts when to divide wholes.
- **`synthesize`** — Tell the percepts when to combine parts.

## Cognition operators

These drive the cognitive graph.

- **`cognize`** — The general bottom-up operation on the graph: activity rises through the orders, with the previous state as its delayed input. It does not involve thinking. It is the same pump that `attend` drives, and it can serve as the tick as well.
- **`imagine`** — The general top-down operation on the graph: activity falls from the active concepts to the sensory cortex.
- **`intuit`** — The same pump as `cognize`, at the basic level only. It may prove unnecessary if `cognize` is always called.
- **`wholes`** — The whole function over multiple orders. `conceptualize` is the same function at one level.
- **`parts`** — The part function over multiple orders. `visualize` is the same function at one level.
- **`lift`** — Project a selected symbol one order higher.
- **`lower`** — Project a selected symbol one order lower.

### One level

Four words name the running of Σ and Π at a given level. They allow a finer-grained analysis than the graph does, and they do not place their results in the graph, although they use its layers. Conceptualization, visualization, symbolization and interpretation are defined in the appendix of [The Whole Part](background/theWholePart.epub) ("Relations").

- **`conceptualize`** — The Σ layer at one level: the whole function.
- **`visualize`** — The inverse Σ layer: the part function.
- **`symbolize`** — The Π layer: select the word for an active object.
- **`interpret`** — The inverse Π layer: select the object for an active word.

### Idea operators

These act on ideas, the intensions of concepts. Each computes a new idea at the order of its operands. In generation an operator runs backwards, from a result to its operands.

#### Mereological operators

Each takes two ideas and computes a new idea at that order. The two operands should be held in STM: otherwise `apply` has to create them in the graph as nodes, which is expensive for temporaries. That optimization is to be learned, not hard-wired.

Sometimes an operation such as parthood is carried out in the graph instead, because its arguments already exist there as nodes. A binary operation cannot return a value within the graph. Its result can be computed, though, and represented as input: it is `imagine`d, so that the network processes it as input and not as activation over the set of nodes.

The operators follow [The Whole Part](background/theWholePart.epub), where visualization makes parts by intersection and conceptualization makes wholes by union (appendix, "Mereology").

- **`intersection`** — The common part: (least for, greatest against).
- **`union`** — The common whole: (greatest for, least against).
- **`part`** — One operand as a part of the other.
- **`whole`** — The converse of `part`.
- **`overlap`** — Common parts.
- **`underlap`** — Common wholes.
- **`complement`** — One operand less the other.
- **`connected`** — Overlap, or a shared boundary.
- **`boundary`** — The least whole that holds both operands with nothing between them.
- **`internalIdentity`** — The two have the same parts (Equation 3.11).
- **`externalIdentity`** — The two have the same wholes (Equation 3.12).
- **`isomorphicIdentity`** — Both at once. The book calls this mereological identity (Equation 3.13, section 2.3.3).
- **`referentialIdentity`** — Two references are equal, or their referents are referentially identical (Equation 3.14, section 2.4.3).

The four identities are graph operations: each compares what the graph holds below, above, or at the referents of its two operands.

#### Nouns and verbs

Every operator is itself a noun or a verb. Both are learned implicitly.

The order of the graph rises by one every time step, so order and time are one axis: one order up is one tick later. A noun and a verb are told apart by the orders of their sources.

- A **noun** reads one order. All its sources come from one tick.
- A **verb** reads two adjacent orders: the noun as it was, at order *k* on the last tick, and the noun as it is, at order *k*+1 on this one. Reading two orders is reading two times. The verb therefore sits one order above the earlier noun and level with the later one, which is how it carries the one into the other. While it is active, the noun is processed differently than it otherwise would be.

The code measures the same thing. `concept_temporal_arity` marks a concept as a noun when all its edges lie in the present tick, and as a verb when it reads the delayed state, directly or through a concept that does. The delay is the only edge that brings the previous tick's order into the current one. The two tests would differ only for a concept that read two orders within one tick, without the delay.

An example, as the intended reading. In *the cat jumped*, *cat* is a noun: it is formed at one order, from what one tick shows. *jumped* is a verb one order up: it holds the cat of the last tick beside the cat of this one, and stands for the change between them. With *jumped* active, the same *cat* is carried from its earlier state to its later one, where alone it would simply be recognized.

Surface transformations are verbs of the same kind. Markers, delimiters, tense and aspect each sit one order above the nodes they change. Past tense sits on top of a verb and adds a *d* to its end; at a lower level of the tree the same verb turns *see* into *saw*.

Two operators isolate the active symbol in each case. They are proposed, and are not yet in the code.

- **`noun`** — Isolate the active noun: the one symbol active among those formed at a single order.
- **`verb`** — Isolate the active verb: the one symbol active an order above the noun it applies to.

L1 regularization should leave only one symbol active per noun or verb, which is what would make each isolable. This part needs a fuller specification. Still open: what `noun` and `verb` return (a node, or an activation), and how a verb's effect on its noun is measured.

#### Relation and arithmetic

- **`implies`** — An antecedent and a consequent, kept in that order. The consequent does not fire.
- **`add`** — Arithmetic sum, on each lane alone.
- **`subtract`** — Difference, likewise.
- **`multiply`** — Product, likewise.
- **`divide`** — Quotient, likewise.

### Field operators

These act on the field, the space of symbolic activations. An activation has two lanes, written (for, against). `apply` and `bind` are the unary and the binary operation within the tree that have an effect on the graph; MTM handles both, to manage any temporary nodes they create.

- **`apply`** — Unary. Present an idea to the field: its symbols become active. It replaces `think`.
- **`bind`** — Binary. Join two elements whose identities are one. It can create a temporary symbol, at an order high enough to comprise both, that stands for the two as one thing.
- **`negate`** (`not`) — Exchange the two lanes.
- **`ignore`** (`non`) — Clear both lanes and keep the form.
- **`nothing`** — Darken the field: clear symbolic activation across it.
- **`everything`** — Illuminate the field: set full activation across it.
- **`measure`** — Cancel the evidence the lanes share; the remainder stays on the stronger lane.
- **`sign`** — Follow a word to what it entails. A synonym for `entails`.

## STM operators

STM is an adjunct to cognition, and operates it.

- **`enqueue`** — Add the specified node, or the active one, to STM.
- **`dequeue`** — Remove it from STM.
- **`remember`** — Store an M in LTM. It incurs a loss in proportion to how far the intension fails to reconstruct the conceptual field.
- **`done`** — Close the row.

## Motor cortex operators

- **`act`** — Write the activation on the graph to motor cortex. Motor cortex writes to the output at the end of the round.

## Value operations

Some operations must return a value, such as a truth value, and a graph has no logical return. The result is therefore visualized: it is cast into perceptible space, where it can be read like anything else that is perceived.

- **`ask`** — Return the truth value at the region of conceptual space that a sentence specifies.
- **`part`** — `part(a, b)` cannot hand back a number between −1 and 1. Its answer is a visualization in which the part of *a* that is present in *b* takes the value 1 and the part of *a* that is not present in *b* takes the value 0. Tentatively this is the visualization of `intersection(a, b) + (a − b)`. The book states the same thing as a proportion: *a* is a part of *b* to the degree that the visualization of *a* and *b* is the whole of the visualization of *a* (Equation 2.1, and section A.2 for the continuous form).

## System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and long-term memory (LTM); LTM is written only when the episode is kept.

- **`query`** — Recall the best match in LTM for what is held. Concludes nothing.
- **`exist`** — The evidence a description itself carries.
- **`is-a`** — When kept, teaches an identification.
- **`has-a`** — When kept, teaches a membership.
- **`define`** — How nearly two operands are equal. When kept, a membership each way.
- **`infer`** — Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule.
- **`inferBackward`** — Match a rule's consequent and return its antecedent as a new question.
- **`act`** — Offer a meaning as the answer.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

Nouns and verbs are both learned implicitly. That learning may be speeded up in sleep, where the truth held in LTM is presented to the network in a training phase.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

For every spelling with its test, and for where the code departs from this page, see the [Operator Catalogue](OperatorCatalogue.md).
