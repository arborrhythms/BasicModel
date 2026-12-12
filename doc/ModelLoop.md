# The Model Loop

The Basic Model is a model of mind built as a cognitive graph: percepts rise into concepts, and symbols hold the concepts. It does not work by predictive processing. It is not trained to guess what comes next; what it says is read from what it perceives and what it remembers. That allows the development of psychological personas whose minds are free of hallucination and of relative truth.

This document defines the loop the model runs on an input, the attention network that drives the loop, and the operators the loop can choose.

## Terms

- **Concept** — A node of the cognitive graph. It has an intension and an extension.
- **Idea** — The intension of a concept.
- **Field** — The extension of a concept: the space of symbolic activations. An activation has two lanes, written (for, against).
- **Order** — The level of a concept in the graph. Order rises by one every time step, so one order up is one tick later.
- **STM** — Short-term memory: up to eight chunks, each a small tree. The chunk most recently attended is the head ([STM spec](plans/2026-12-09-stm-cognition-and-bind.md)).
- **MTM, LTM** — Medium-term memory, where things are tried before they are kept, and which manages temporary nodes; long-term memory, which keeps what is remembered.
- **Round** — One choice of one operator.
- **Row** — One sentence of the batch, from its first round to `done`.
- **`.state`** — The pair attention writes on a percept: how open the look was to its counting for, and to its counting against ([State](#state)).

Other terms are in the [Glossary](Glossary.md).

## The loop

After an input is presented the model runs three phases in order.

- **Open attention** (one round) — Reads the whole input broadly. No operator is chosen.
- **Focussed attention** (many rounds) — Chooses one operator per round until the row closes.
- **Thought** (a fixed budget) — Works on the closed sentence's question.

### One Open Attention Round

The model takes one broad reading of the input before it chooses a focus.

- **Direction** — Bottom-up. Percepts (what, where, when) light candidate concepts, and concepts light the symbols that hold them.
- **Location** — Carried, so like content at two places stays apart.
- **Delayed state** — Excluded in animal cognition, where the open look uses the current observation alone. Otherwise it takes part.
- **Result** — Cognition active, and through it the field. Nothing reaches STM, and no choice is spent.
- **State** — [1, 1] on every percept: nothing is filtered.

### Multiple Focussed Attention Rounds

There are no separate explore and exploit passes. On each round one operator loop chooses one operator from one menu, reading cognition, the field and STM. From one open-attention observation it can build one complex WFF, `S₁ AND S₂ AND S₃`, calling `remember` for each clause and reusing the fragments the clauses share ([One loop and complex WFFs](#one-loop-and-complex-wffs)).

- **Legality** — Learned. Any operator may be chosen; one whose precondition fails does nothing and is charged.
- **Availability** — Grows with age. Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operators on perception and cognition later.
- **Ending** — A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost** — Each operator, that is each round, has a small cost. A row also pays for illegal choices, for the length of its answer, for doing nothing at all, for the load it puts on memory, and for a WFF that is not valid or does not reconstruct the open-attention conceptual field.

#### Expected STM traversal for comprehension

Words arrive by `look` and enter STM by `enqueue`. `look` also highlights the root in STM that the model is working on, so no separate operator steps through the chunks. `dequeue` returns a finished node to cognition and removes it from STM, `remember` keeps the constructed clause without clearing the fragments that later clauses share, and `act` writes what is active to motor cortex.

### System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, that is its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and LTM; LTM is written only when the episode is kept. The thought operators are defined under [Thought operators](#thought-operators).

## Attention

Three networks run in a round. **Attention** chooses the round's operator. **`look`** forms the request when the operator is `look` or a fragment. **`act`** forms the stroke when the operator is `act`. Each has its own layers, and no hidden vector passes between them; they read one shared encoding of the round, computed once. The full specification is in [Attention](Attention.md); the lists below summarize it.

### The shared encoding

- **Cognition, present** — The activation over the concept rows, on both lanes.
- **Cognition, primed** — The delayed priming trace over the same rows.
- **Temporary pools** — The activations of the unified temporary concept links (`BindSymbolLinks`) that `bind` and novel `dequeue`/`apply` share in `CognitiveState`.
- **Proprioception** — The record of the previous mental state (which operator was drawn, whether it ran, words left, a unit in the buffer, room in motor cortex, the now, the place of the last look, the place of the last stroke, and the look history in two values), and Attention's own percepts.
- **Percepts** — The percept rows of the state, which `look` alone reads.
- **STM** — Each node of the tree (intension, evidence, order, activity, whether it holds an operator or a child, its `.where` and `.when`, which operator made it, its recency, whether it is remembered) and the depth of the vine.

### Attention

- **Reads** — The cognitive state and the STM state, and nothing else.
- **Operator scores**, to the chooser — One score per operator on the menu, from its hidden state and each operator's read of the pending structure in STM. The chooser applies legality and takes one.
- **Its own percepts** — Written each round from its hidden state onto the last rows of proprioception. `look` and `act` read them in the same round, and Attention reads them in the next.

### `look` and `act`

- **`look`** — Reads the shared encoding; the place of its own last look reaches it on proprioception's rows. Gives the request: what to ask for and against, and the `.where` start, `.where` end and `.when` of the look. The request is formed only for the rows that chose `look` or a fragment.
- **`act`** — Reads the shared encoding, where the place of its own last stroke lies on proprioception's rows, and weighs the symbols of the cognitive state. Gives the stroke's concepts and its `.where`.

## State

`.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept meets the observer, that is at `look`. `look` attends to `.state` as it does to `.where` and `.when`.

- **Presence** — An unsigned scalar on the percept, on the way up and on the way back. A percept is never negative.
- **Sign** — Belongs to the edge. One presence counts for a concept that reads it by a positive weight and against a concept that reads it by a negative one.
- **`.state`** — A pair in 0..1 that attention writes on a percept: how open the look is to its counting for, and how open to its counting against.
  - `[0, 0]` — not looked at.
  - `[1, 0]` — open only to its counting for.
  - `[0, 1]` — open only to its counting against.
  - `[1, 1]` — open to how it is.
- **Request** — `look` gives two learned lanes on every concept: openness to evidence for it, and to evidence against it.
- **The way back** — Salience is the inverse of the way up, also called imagination or visualization: each lane of the request goes down by the Sigmas' own inverse, and each percept row gives every occurrence it reads its value times its read of that occurrence. Each lane goes down alone, and a percept is as open on a lane as the request on that lane depends on it, whichever way: the sign of a weight is applied by the way up, which sends the percept's presence to a concept's for pile or against pile, not by the way back. An occurrence's value on a lane is the greatest over its rows. The two lanes are not netted.
- **Filter** — The percept's presence reaches a concept's for pile capped by the first value (`min(s₀, x)`) and its against pile capped by the second (`min(s₁, x)`). Attention adds no evidence and reweighs none: it selects which percepts enter and, for each, which way of counting may pass.
- **Admission** — A percept enters the sensory cortex by the mean of its two values, so evidence for and evidence against both count, each in proportion.
- **Open attention** — The open round is the unfiltered case, `[1, 1]` everywhere, and a request of `1` on everything reproduces it. A focussed look is charged for failing to reconstruct the open-attention field, so a one-sided look is possible and costs something.
- **Collapse** — `measure` applied to a concept's lanes. What the two share is cancelled, and the remainder is certainty. Focus builds certainty by choosing which evidence to admit; the open round is the reference that shows what was left out.
- **Memory** — `remember` neither writes `.state` nor strips it. The pair is written on the percept at `look`, passes into the concepts with everything else, and is transformed as the concepts combine. `remember` stores the idea as it stands.
- **One `.state`** — There is no label that names a reading. Two readings differ in `.state` only where they were reached by different looks.
- **`architecture.openStateAttention`** — On by default. Off, every percept is read at `[1, 1]`; the pairs are still written.

Determinacy arises only where an expectation meets evidence. Evidence alone does not collapse, and expectation alone is hallucination.

### One loop and complex WFFs

Separate explore and exploit passes are to be replaced by one operator loop that can call `remember` for each interpretation it constructs. The loop starts from one open-attention observation. It can reuse a well-supported fragment, try a different attachment or binding, and submit each resulting clause. Clauses that share a fragment refer to the same Idea.

The result is one complex WFF built from Ideas and Relations. "Alec typed" is the one-clause case. More generally the root expresses S₁ AND S₂ AND S₃. One sentence can therefore hold both compatible facts and alternative readings: for "I saw the man with the telescope", the WFF can retain both attachments.

A relation is kept whole, with its ordered operands. If the field supports both "Alec helped Bea" and "Bea helped Alec", pooling the people and the verb loses who helped whom; two whole clauses under AND do not. Each clause carries the `.state` its own looks wrote, because that is already part of its concepts. The row is scored for the validity of the WFF and for how well it reconstructs the open-attention conceptual field.

A row remembers one sentence ([Complex WFFs](plans/2026-12-10-complex-wff-and-fork-retirement.md)): `remember` records the tree at the root and leaves STM as it was, and the sentence close writes that tree to LTM, which joins nothing. Each row is read once, with no second path beside it: the choices of the reading are credited by the sentence remembered against the empty WFF.

## Operators

### Kinds

An operator is classified by what it acts on. Ideas and fields are the two sides of a concept, so their operators are operations on cognition.

| Kind | Acts on | Operators |
| --- | --- | --- |
| Sensory | The sensory cortex | `look`, `analyse`, `synthesize` |
| Graph | The cognitive graph, over all orders | `cognize`, `imagine`, `intuit`, `wholes`, `parts`, `extend`, `intend`, `lift`, `lower` |
| Level | Σ and Π at one level | `conceptualize`, `visualize`, `symbolize`, `interpret` |
| Idea | The intension of a concept | `conjunction`, `disjunction`, mereological operators, identities, `noun`, `verb`, `implies`, arithmetic |
| Field | The extension of a concept | `apply`, `bind`, `intersection`, `union`, `negate`, `ignore`, `nothing`, `everything`, `measure`, `sign` |
| STM | Short-term memory | `enqueue`, `dequeue` |

Three operators, `act`, `remember` and `done`, compute nothing new and exist for their side effect ([Side-effect operators](#side-effect-operators)).

### Sensory operators

`look` fills the sensory cortex from the input. The graph operator `imagine` fills it from the other side, from the active conceptual state. `analyse` and `synthesize` guide the percepts in work they already do with primitive guidance.

| Operator | Definition |
| --- | --- |
| `look` | Fill the sensory cortex from the input: one look at one place. Alternatively, highlight the root in STM that the model is working on. `look` pumps cognition one step and advances `.when`; this is the tick. |
| `analyse` | Tell the percepts when to divide wholes. Not yet a loop operator in the code. |
| `synthesize` | Tell the percepts when to combine parts. Not yet a loop operator in the code. |

### Cognition operators

#### Graph operators

These act on the graph over all its orders.

| Operator | Definition |
| --- | --- |
| `cognize` | The general bottom-up operation: activity rises through the orders, with the previous state as its delayed input. It does not involve thinking. It is the pump that `look` drives, and can serve as the tick. |
| `imagine` | The general top-down operation: activity falls from the active concepts through every order and fills the sensory cortex. |
| `intuit` | The pump of `cognize` at the basic level only. It may prove unnecessary if `cognize` is always called. |
| `wholes` | The whole function over all orders. |
| `parts` | The part function over all orders. |
| `extend` | Illuminate the parts and the wholes of an active concept, or of the STM root, each independently and with no spread to siblings. |
| `intend` | The inverse of `extend`: bring the spread activation back to the single peak concept. |
| `lift` | Project a selected symbol one order higher. |
| `lower` | Project a selected symbol one order lower. |

#### Level operators

Four operators run Σ and Π at a given level. They permit a finer analysis than the graph operators do. They use the graph's layers and do not place their results in the graph. Conceptualization, visualization, symbolization and interpretation are defined in the appendix of [The Whole Part](background/theWholePart.epub) ("Relations").

| Operator | Layer | Definition |
| --- | --- | --- |
| `conceptualize` | Σ | The whole function at one level. |
| `visualize` | Σ⁻¹ | The part function at one level. |
| `symbolize` | Π | Select the word for an active object. |
| `interpret` | Π⁻¹ | Select the object for an active word. |

#### Idea operators

These act on ideas. Each computes a new idea at the order of its operands. In generation an operator runs backwards, from a result to its operands.

**Mereological operators.** Each takes two ideas. They follow [The Whole Part](background/theWholePart.epub), where visualization makes parts by intersection and conceptualization makes wholes by union (appendix, "Mereology"). The meet and the join exist at two levels: `conjunction` and `disjunction` act on ideas in STM and produce a new intension, while `intersection` and `union` act on the live activations of the graph and are [field operators](#field-operators).

| Operator | Result |
| --- | --- |
| `conjunction` | The meet of two ideas: (least for, greatest against). |
| `disjunction` | The join of two ideas: (greatest for, least against). |
| `part` | One operand as a part of the other. |
| `whole` | The converse of `part`. |
| `overlap` | Common parts. |
| `underlap` | Common wholes. |
| `complement` | One operand less the other. |
| `connected` | Overlap, or a shared boundary. |
| `boundary` | The least whole that holds both operands with nothing between them. |

The two operands should be held in STM. Otherwise `apply` has to create them in the graph as nodes, which is expensive for temporaries. That optimization is to be learned, not hard-wired.

An operation such as parthood may instead be carried out in the graph, when its arguments already exist there as nodes. A binary operation cannot return a value within the graph. Its result is therefore computed and represented as input: it is `imagine`d, so that the network processes it as input and not as activation over the set of nodes.

**Identities.** The four identities are graph operations. Each compares what the graph holds below, above, or at the referents of its two operands.

| Operator | Holds when | The Whole Part |
| --- | --- | --- |
| `internalIdentity` | The two have the same parts. | Equation 3.11 |
| `externalIdentity` | The two have the same wholes. | Equation 3.12 |
| `isomorphicIdentity` | Both hold. The book calls this mereological identity. | Equation 3.13, section 2.3.3 |
| `referentialIdentity` | Two references are equal, or their referents are referentially identical. | Equation 3.14, section 2.4.3 |

**Nouns and verbs.** Every operator is itself a noun or a verb. Both are learned implicitly. Because order and time are one axis, the two are distinguished by the orders of their sources.

- **Noun** — Reads one order. All its sources come from one tick.
- **Verb** — Reads two adjacent orders: the noun as it was, at order *k* on the last tick, and the noun as it is, at order *k*+1 on this one. It sits one order above the earlier noun and level with the later one, and so carries the one into the other. While it is active the noun is processed differently than it otherwise would be.

The code measures the same distinction by time. `concept_temporal_arity` marks a concept as a noun when all its edges lie in the present tick, and as a verb when it reads the delayed state, directly or through a concept that does. The delay is the only edge that brings the previous tick's order into the current one. The two tests would differ only for a concept that read two orders within one tick, without the delay.

Example, as the intended reading. In *the cat jumped*, *cat* is a noun: it is formed at one order, from what one tick shows. *jumped* is a verb one order up: it holds the cat of the last tick beside the cat of this one, and stands for the change between them. With *jumped* active, the same *cat* is carried from its earlier state to its later one; alone it would simply be recognized.

Surface transformations are verbs of the same kind. Markers, delimiters, tense and aspect each sit one order above the nodes they change. Past tense sits on top of a verb and adds a *d* to its end; at a lower level of the tree the same verb turns *see* into *saw*.

| Operator | Definition |
| --- | --- |
| `noun` | Keep the one strongest active noun and darken the rest of the field. |
| `verb` | Keep the one strongest active verb and darken the rest of the field. |

L1 regularization should leave only one symbol active per noun or verb, so that the strongest is the only one. It remains open how a verb's effect on its noun is measured.

**Relation and arithmetic.**

| Operator | Definition |
| --- | --- |
| `implies` | An antecedent and a consequent, kept in that order. The consequent does not fire. |
| `add` | Sum, on each lane alone. |
| `subtract` | Difference, on each lane alone. |
| `multiply` | Product, on each lane alone. |
| `divide` | Quotient, on each lane alone. |

#### Field operators

These act on the field. `apply` and `bind` are the unary and the binary operation within the tree that have an effect on the graph. MTM handles both, to manage any temporary nodes they create.

| Operator | Arity | Definition |
| --- | --- | --- |
| `apply` | 1 | Present an idea to the field: its symbols become active. It replaces `think`. |
| `bind` | 2 | Join two elements whose identities are one. MTM links a temporary symbol, at an order high enough to comprise both, that stands for the two as one thing, and deletes it when it is no longer used. |
| `intersection` | 2 | The meet, (least for, greatest against), of the live activation of the graph with the incoming extension from STM. |
| `union` | 2 | The join, (greatest for, least against), of the same two. |
| `negate` | 1 | Exchange the two lanes. Spelt `not` in the code. |
| `ignore` | 1 | Clear both lanes and keep the form. Spelt `non` in the code. |
| `nothing` | 0 | Darken the field: clear symbolic activation across it. |
| `everything` | 0 | Illuminate the field: set full activation across it. |
| `measure` | 1 | Cancel the evidence the lanes share; the remainder stays on the stronger lane. |
| `sign` | 1 | Follow a word to what it entails. A synonym for `entails`. |

### STM operators

STM is an adjunct to cognition, and operates it.

| Operator | Definition |
| --- | --- |
| `enqueue` | Add the specified node, or the active one, to STM. |
| `dequeue` | The inverse of `enqueue`: return the head to cognition and remove it from STM. A known concept lights its own symbol; a newly composed idea is given a temporary concept in MTM. |

### Side-effect operators

| Operator | Definition |
| --- | --- |
| `act` | Write the activation on the graph to motor cortex, as one stroke. Strokes accumulate over the rounds, and motor cortex writes to the output when the sentence closes. STM is left untouched. |
| `remember` | Store the idea at the root in LTM, as it stands. It neither writes `.state` nor strips it: the two lanes written at `look` are by then part of the idea's concepts. It may be called once for each clause of a complex WFF, and incurs a loss in proportion to how far the WFF fails to reconstruct the open-attention conceptual field. |
| `done` | Close the row. |

### Value operations

Some operations must return a value, such as a truth value, and a graph has no logical return. The result is therefore visualized: it is cast into perceptible space, where it can be read like anything else that is perceived.

| Operation | Returned as |
| --- | --- |
| `ask` | The truth value at the region of conceptual space that a sentence specifies. |
| `part` | A visualization in which the part of *a* that is present in *b* takes the value 1, and the part of *a* that is not present in *b* takes the value 0. |

`part(a, b)` cannot hand back a number between −1 and 1. Tentatively its answer is the visualization of `intersection(a, b) + (a − b)`. The book states the same thing as a proportion: *a* is a part of *b* to the degree that the visualization of *a* and *b* is the whole of the visualization of *a* (Equation 2.1, and section A.2 for the continuous form).

### Thought operators

These run in the thought phase, on a closed sentence.

| Operator | Definition |
| --- | --- |
| `recall` | Push the best LTM match for the top of STM and cache its reference in MTM. Concludes nothing. |
| `exist` | The evidence a description itself carries. |
| `is-a` | When kept, teaches an identification. |
| `has-a` | When kept, teaches a membership. |
| `define` | How nearly two operands are equal. When kept, a membership each way. |
| `infer` | Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule. |
| `inferBackward` | Match a rule's consequent and return its antecedent as a new question. |
| `act` | Offer a meaning as the answer. |

## Operator arguments in the code

An operator exists in the code in one of three forms, and each form takes its arguments differently. `I1` and `I2` are inputs and `O1` is the output, as [the grammar](../data/complete.grammar) writes them.

### Loop operators

A loop operator takes no operands. It acts on the rows of the batch that chose it, and reads its arguments from the state of the round. The names are those of `LanguageSpace` in [Language.py](../bin/Language.py); the stores are those each operator declares it writes.

| Operator | Reads | Requires | Writes |
| --- | --- | --- | --- |
| `look` | The sensory request | Nothing | STM, activation |
| `enqueue` | The unit in the buffer | A unit in the buffer, and room in STM or an entry to evict | STM, activation |
| `dequeue` | The root | A root | STM |
| `apply` | The root | A root | STM, activation |
| `act` | The live symbols | Room in motor cortex | STM, activation |
| `remember` | The root | A root | STM |
| `conceptualize` | The buffer | Percepts in the buffer | Activation |
| `visualize` | The field, or the root | Nothing | STM, activation |
| `imagine` | The field | Nothing | STM, activation |
| `parts`, `wholes`, `cognize`, `extend`, `intend` | The field | Nothing | Activation |
| `intersection`, `union` | The field and the root | Nothing | Activation |
| `noun`, `verb` | The field | Nothing | Activation |
| `nothing`, `everything` | Nothing | Nothing | Activation |
| `done` | Nothing | Nothing | Nothing |

### Tree rules

A tree rule takes its operands from nodes of the STM tree and leaves its result as a node. In generation the same rule runs from the result to the operands.

| Signature | Operators |
| --- | --- |
| `O1 = f(I1)` | `symbolize`, `interpret`, `sign`, `ask`, `not`, `non`, `pending`, `lift`, `lower`, `marker`, `measure` |
| `O1 = f(I1, I2)` | `part`, `whole`, `implies`, `conjunction`, `disjunction`, `add`, `subtract`, `multiply`, `divide`, `compound`, `surface`, `bind`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` |
| `O1, O2 = f(I1, I2)` | `swap` |
| `U = f(U, U)` | `boundary`, `synthesize`, on percepts |

`whole` is `part` with its operands exchanged. `bind`, `symbolize` and `pending` take `I1` as their head, and `surface` takes `I2`.

#### Application consumes arity, recursion consumes time, and abstraction increases order.

In the proposed curried reading, `helps(Alec)` still takes one argument. It can accept `Bea` on a later tick at the same conceptual order as `helps`. Here arity counts unfilled argument places. The temporal arity described under **Nouns and verbs** counts the ticks a concept reads. A further application need not raise the verb or its next operand.

[Item 1.0](plans/2026-12-11-stm-roots-in-cognition.md) proposes that both the verbal tree and the object tree live in cognition. The verbal tree serves as the scratchpad for constructing the object tree. Its unfinished phrases are themselves cognitive objects, typically around Order 1. STM holds ordered references to active roots of both trees. MTM manages their temporary nodes.

#### Proposed sentence syntax for Item 1.0

Working draft for [`complete.grammar`](../data/complete.grammar). The productions
below describe the understanding that a verbal tree constructs. The operator
tables above describe the current implementation.

`S` is the start symbol. `S0` describes a perceptual event or idea. `S1` relates
understandings or combines judgments. These are grammatical categories. Conceptual
order depends on the operands and the abstractions used to construct them.
An `S1` can itself be an operand of another relation, so two categories suffice
even when cognition uses many orders.

```text
S  → S0 | S1

S0 → event
   | intersection(S0, S0)
   | union(S0, S0)
   | ignore(S0)
   | add(S0, S0)
   | subtract(S0, S0)
   | multiply(S0, S0)
   | divide(S0, S0)

S1 → mereology(S, S)
   | conjunction(S1, S1)
   | disjunction(S1, S1)
   | negate(S1)
   | ignore(S1)

mereology(A, B)
   → part(A, B)
   | convenience(A, B)

convenience(A, B)
   → whole(A, B)
   | overlap(A, B)
   | underlap(A, B)
   | complement(A, B)
   | boundary(A, B)
   | connected(A, B)
   | internalIdentity(A, B)
   | externalIdentity(A, B)
   | isomorphicIdentity(A, B)
   | referentialIdentity(A, B)
```

At `S0`, `intersection` and `union` combine activity in the perceptual field.
The only negative operation is `ignore` (`non`), which clears both evidence lanes
and preserves the form. Ignoring a tree leaves open whether it is there.
At `S1`, `negate` (`not`) exchanges the lanes and can express the judgment that
the tree is absent. Arithmetic acts on each lane separately.

An operand of either category may be transformed before use. In the following
schema, `X` stands for either `S0` or `S1`. The transformation preserves the
grammatical category. `lift` and `lower` change conceptual order by one where
that projection exists. `measure` cancels shared evidence.

```text
X → lift(X) | lower(X) | measure(X)
```

**Primitive and convenience operations.** Take `part(A, B)` as the primitive
mereological relation. The grammar can keep short names for recurring expressions.
`convenience` groups these names in the draft. It adds no operator to the model.

For each represented candidate X, read `parts(A)` as the evidence for
`part(X, A)` and `wholes(A)` as the evidence for `part(A, X)`. Keep the witnesses
and both evidence lanes when combining or comparing these fields.

| Convenience operation | Definition |
| --- | --- |
| `whole(A, B)` | `part(B, A)` |
| `overlap(A, B)` | Common witnesses of `part(X, A)` and `part(X, B)`. |
| `underlap(A, B)` | Common witnesses of `part(A, X)` and `part(B, X)`. |
| `complement(A, B)` | Given `part(A, B)`, the parts of B left after removing A. The second operand is the whole. |
| `boundary(A, B)` | A and B share a boundary if and only if some whole W has A and B as parts and has no other part. |
| `connected(A, B)` | A and B overlap or share a boundary. |
| `internalIdentity(A, B)` | The parts of A and B agree in both directions. |
| `externalIdentity(A, B)` | The wholes of A and B agree in both directions. |
| `isomorphicIdentity(A, B)` | `conjunction(internalIdentity(A, B), externalIdentity(A, B))` |
| `referentialIdentity(A, B)` | A and B are the same reference, or their referents are recursively identical under this rule. |

For `boundary`, start with the common wholes given by `underlap(A, B)`. Keep
each W whose represented constituent parts are exactly A and B. One such W
suffices, even if a larger common whole also contains C. This reading counts
the immediate constituents of W, so a part of A does not itself count as a
third constituent of W.

**Parthood, typing and implication.** Read `part(A, B)` in English operand order,
“A is part of B.” For “A is a B,” keep the token first and raise the type before
applying `part`. Lifting the completed relation would instead take that relation
itself as an object.

```text
part(wheel, bicycle)       the wheel is part of the bicycle
part(Fido, lift(dog))      Fido is a dog
part(dog, lift(animal))    being a dog implies being an animal
```

The proposed reading of `implies(A, B)` is `part(A, lift(B))` when A and B are
generalizations. The raising belongs to the second operand. Recording the
implication does not fire the consequent. The converse of `part(A, lift(B))`
is written `whole(lift(B), A)`. Successor may use the same token–type construction.
Its precise operands remain open.

**Graph reference is implication.** When R refers to T, the directed edge
from the reference to its referent has the same form as implication.

```text
reference(R, T) ≡ implies(R, T) ≡ part(R, lift(T))
```

For example, two distinct references R and S can both imply the same referent T.
Following those edges establishes `referentialIdentity(R, S)`. A single edge
from R to T expresses the reference itself. It does not equate R with T.

**Equality ties nodes.** When cognition establishes `A = B`, it ties the nodes
for A and B. The tie is symmetric. For example, R and S may both refer to T
while remaining distinct expressions. If equality is established between R
and S themselves, the tie joins R and S.

**Before adoption.** Check that executing the field operations reconstructs the
event without requiring a single consolidated concept. Verify that the grammar
distinguishes ignoring from denying, preserves operand order under reversal and
can express a nested implication as an `S1`. A single remembered root can then
hold a compound judgment even with `memoriesPerSentence=1`.

### Thoughts

A thought takes one or two operands, each of a stated kind.

| Operand kinds | Thoughts |
| --- | --- |
| A meaning | `act`, `bind`, `not`, `non`, `measure`, `intuit` |
| A description | `ask`, `recall` |
| A concept | `exist` |
| Two concepts | `part`, `is-a`, `has-a`, `define`, `implies`, `boundary`, `internalIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` |
| Two references | `infer` |

`whole` is `part`, and `inferBackward` is `infer`, each with its two operands exchanged.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

Nouns and verbs are both learned implicitly. That learning may be speeded up in sleep, where the truth held in LTM is presented to the network in a training phase.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

## Further reading

- [Attention](Attention.md) — Attention, `look` and `act` in full: shapes, weights and optimizer ownership.
- [Operator Catalogue](OperatorCatalogue.md) — Every spelling with its test, and where the code departs from this page.
- [STM spec](plans/2026-12-09-stm-cognition-and-bind.md) — STM as decaying activation, the temporary pools, and `.state`.
- [Glossary](Glossary.md) — Terms.
