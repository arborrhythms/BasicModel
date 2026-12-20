# The Model Loop

The Basic Model reconstructs the presented situation. Percepts rise into
concepts, and symbols hold the concepts. Local expectation losses help
train this reading. Voluntary rehearsal can explore a possible future
without continually predicting the next input. A model can still err,
so the source of each observation matters.

This document defines the loop the model runs on an input, the attention network that drives the loop, and the operators the loop can choose.

By default (`architecture.singlePump=true`), each focused decision uses [One graph pump per unit of cognition](plans/2026-12-16-single-pump-cognition.md). Attention issues a stroke directly to motor cortex from the graph and STM that it just read. Only an accepted stroke reaches the next ascent as proprioception. The descent computes sensory expectation independently. Set `singlePump=false` to run the legacy request loop.

## Terms

- **Concept** — A node of the cognitive graph. It has an intension and an extension.
- **Idea** — The intension of a concept.
- **Field** — The extension of a concept: the space of symbolic activations. An activation has two lanes, written (for, against).
- **Order** — The level of a concept in the graph. Order rises by one every time step, so one order up is one tick later.
- **STM** — Short-term memory holds up to eight chunks. Each is a well-formed formula (WFF) represented as a tree. The chunk most recently attended is the head ([STM spec](plans/2026-12-09-stm-cognition-and-bind.md)).
- **MTM, LTM** — Medium-term memory, where things are tried before they are kept, and which manages temporary nodes; long-term memory, which keeps what is remembered.
- **Round** — One decision tick. The default chooses one operator. Pipelined schedules can select compatible operations together.
- **Sentence** — One input in a batch. Each sentence has its own operator budget.
- **`.state`** — The pair attention writes on a percept: how open the look was to its counting for, and to its counting against ([State](#state)).

Other terms are in the [Glossary](Glossary.md).

## The loop

One open-attention round reads the input broadly. Focused attention then
chooses work according to the active schedule. Reading, composing, thinking and acting can
interleave until `done` or the round limit. When the operator loop ends for a
sentence, the model writes any staged WFF to LTM and delivers the motor output
accumulated for that sentence.

### One Open Attention Round

The model takes one broad reading of the input before it chooses a focus.

`Occurrence.stage_position` sets the sentence tick. The word bank holds
the half-open interval [tick, tick + 1). Pixels, the scene bracket over
observed pixels, composite things and scalar cues inherit the same
interval. An opening without word slots uses the same staged position.
Padding has no interval. An empty scene retains its spatial bracket but
contributes no pixel factor to the temporal product.

- **Direction** — Bottom-up. Percepts (what, where, when) light candidate concepts, and concepts light the symbols that hold them.
- **Location** — Carried, so like content at two places stays apart.
- **Delayed state** — Excluded in animal cognition, where the open look uses the current observation alone. Otherwise it takes part.
- **Result** — Cognition active, and through it the field. Nothing reaches STM, and no choice is spent.
- **State** — [1, 1] on every percept: nothing is filtered.

### Multiple Focussed Attention Rounds

There are no separate explore and exploit passes. In the default schedule the loop chooses one operator from one menu, reading cognition, the field and STM. From one open-attention observation it can build one complex WFF, `S₁ AND S₂ AND S₃`, reusing shared fragments and calling `remember` on the WFF attention selects ([One loop and complex WFFs](#one-loop-and-complex-wffs)).

- **Legality** — Learned. Any operator may be chosen; one whose precondition fails does nothing and is charged.
- **Availability** — Grows with age. Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operators on perception and cognition later.
- **Ending** — The operator loop ends for the current sentence when attention chooses `done` or reaches the round limit. The answer is what `act` produced, and may be empty.
- **Cost** — Each operator has a small cost. The cost for each sentence also accounts for illegal choices, for the length of its answer, for doing nothing at all, for the load it puts on memory, and for a WFF that does not reconstruct the open-attention conceptual field.

#### Expected STM traversal for comprehension

A `look` presents a perceptual unit. An `enqueue` puts its symbol at the
application end of the ordered [STM roots](STM.md#item-10-working-roots).
The head is the first root. A reduction replaces its operands with a new
root and preserves their order in the graph. A suspended phrase stays
addressable while a later fragment reduces to its next operand.

`dequeue` presents the head to cognition and releases the working reference.
`remember` stages a closed expression without removing it. `act` writes a
motor stroke from cognition. None of these operations ends the sentence.

### Thought within focused attention

Attention can work on a partial understanding as soon as the operands of a
[thought operator](#thought-operators) are available. For example, while reading
“Then I moved it”, attention can use the current fragment to `recall` a prior
event, inspect the candidate, and choose whether to `bind` the pronoun before
finishing the sentence. Recall leaves the question open. The next round can
read another word, revise the tree, reason further or `act`.

Every WFF in STM is eligible for `remember` as soon as it enters STM.
Attention selects which WFF to remember and when. For example, it can
remember “the box” while still reading “the box was empty”. Closing the
sentence has no bearing on eligibility. The operator loop continues after
`remember`, with the same round budget for reading, thinking and acting.

The [serial episode adapter](../bin/ThoughtStream.py) handles outstanding
requests for sentence paths and explicit answers. A field marked
`thought_completed` cannot open another episode. Focused attention still
needs to own the remaining serial choices for unconcluded fields.

## Registered rounds

Consider reading “red cup” while beginning a spoken response. The following
illustrates compatible operations. The tests use supplied schedules and
simpler inputs. They do not establish learned recognition of cups.

| Tick | Attention issues | Other networks execute |
| --- | --- | --- |
| Opening | Look at “red” | The broad reading establishes the conceptual field. |
| 1 | Enqueue if the look delivers a unit | Sensation reads “red”. |
| 2 | Idle on a reserved channel | Cognition consumes the receipt or retires a failed enqueue once. |
| 3 | Look at “cup”, imagine the handle and act | No new evidence from that choice is available yet. |
| 4 | Select compatible work from the old snapshot | Sensation reads “cup”, Cognition paints at the prior focus and Action uses the earlier reading and cursor. |

A second way to use a full buffer is to issue `enqueue` and `look`
together. Cognition takes the old unit while Sensation refills the slot.
The command carries the lane, sentence and issuing tick. A stale command
cannot write into a new sentence. Credit belongs to the issuing decision.
`blink` clears the selected sensory records and focus while leaving the
pending word, STM and motor canvas intact.

With the optional field, call `model.sensory_readout()` after the pass.
Compare observed and imagined lanes at examined addresses before reading
the blend. For example, an imagined handle might expose two curved edges
below a named concept. **Proposed discovery experiment.** Let `cognize()`
examine these edges together for a previously unnamed opening large enough
for a finger. That inference can motivate a new look. The imagined edges
alone cannot establish that this cup has an intact handle.

[Stage 3 tests](../test/test_item10_stage3.py) cover read permutations,
credit boundaries and CPU eager restart. A registered restart rebuilds
the graph from the same pre-sentence weights, optimizer, input and random
state, verifying the carry at the saved tick. Ordinary training checkpoints
remain at brick breaks. [Lane tests](../test/test_item10_sentence_bricks.py)
exercise early stop and reuse. [Surface tests](../test/test_item10_sensory_surface.py)
check that imagination supplies neither a receipt nor a memory admission.

## Attention

Cognition maintains concepts and operates on STM. Attention chooses work,
Sensation forms a request and Action forms a stroke. In three-way execution
Cognition, Sensation and Action read the committed snapshot after selection. In four-way execution Attention
issues the next commands while the other networks read the registered
commands and previously committed Attention memory. See
[execution schedules](Attention.md#execution-schedules).

### The shared encoding

- **Cognition, present** — The activation over the concept rows, on both lanes.
- **Cognition, primed** — The delayed priming trace over the same rows.
- **Temporary pools** — The activations of the unified temporary concept links (`BindSymbolLinks`) that `bind` and novel `dequeue`/`apply` share in `CognitiveState`.
- **Proprioception** — The record of the previous mental state (which operator was drawn, whether it ran, words left, a unit in the buffer, room in motor cortex, the now, the place of the last look, the place of the last stroke, and the look history in two values), and Attention's own percepts.
- **Percepts** — The percept rows of the state, which `look` alone reads.
- **STM** — The root indices address a shared node bank. Attention reads each live seat in prefix order, including its evidence, intension, operator and operand roles. MTM exposes the two activation lanes of those seats after the identity slots in cognition.

### Attention

- **Reads** — The cognitive state and the STM state, and nothing else.
- **Operator scores**, to the chooser — One score per operator on the menu, from its hidden state and each operator's read of the pending structure in STM. The default chooser takes one. Staged choice applies legality and reservations per head.
- **Its own percepts** — Written each round from its hidden state onto the last rows of proprioception. Synchronous `look` and `act` use this write immediately. Registered consumers read the previous write.

### `look` and `act`

With the default single pump, Attention issues a stroke from the current tree
and encoding before any simultaneous tree writes. Motor cortex commits it to
the canvas. The next ascent reads its address and strength through
proprioception. Only the sensory prediction descends through the graph.

With `singlePump=false` the separate networks work as follows.

- **`look`** — Reads the shared encoding (last look's place via proprioception) and emits only the two-lane intension `(ask, ask_against)` `[B, concept_dim, 2]` over conceptual space (no separate `.where`/`.when` heads), which `Salience` inverts through cognition to illuminate `.what`, `.where`, `.when`, and `.state`. Formed only for streams choosing `look` or a fragment.
- **`act`** — Reads the shared encoding (last stroke's place via proprioception) and weighs live symbols of the cognitive state via one or two Sigma-Pi layers to write strokes onto motor cortex, dispatched at close.

## State

### Attention as a four-valued question

At a concept, read the two lanes of the selecting `.state` prospectively.
They express how much the mind seeks evidence for and against the concept.
The returned evidence answers a different question. Each lane varies
independently between zero and one.

| Lanes | Question directed to the field | Evidence returned by an encounter |
|---|---|---|
| (0, 0) | Neither pole requested | Neither supported nor opposed |
| (1, 0) | Seek support | Supported |
| (0, 1) | Seek counterevidence | Opposed |
| (1, 1) | Look either way | Disputed |

Openness to both poles does not assert a contradiction. Conversely,
conflicting observations need not cancel. The single pump descends from
the activated field, including any highlight from `attend`. The sensory
mix scales each observed lane by `(1 - b) + b * expected`, leaving room
for unexpected input when `b < 1`. The strongest-concept read ranks
eligible concept and location pairs by the sum of their two evidence
lanes and preserves the winning pair. Thus a disputed event can be highly
salient even when the difference of its two lanes is zero. The STM leaf
holds the selected concept and retains its sensory support.

On the [normalized sparse path](Architecture.md#sparse-conceptual-orders),
Pi evaluates symbol conjunctions in the current conceptual space. Sigma
alone raises order. The shared activation cap applies once per reading
to the current contribution, before delay and bias. It leaves the stored
vectors used for part and whole comparisons unchanged.

### Encoding and legacy look requests

`.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept meets the observer, that is at `look`. `look` attends to `.state` as it does to `.where` and `.when`.

- **Presence** — Unsigned scalar on each percept, both bottom-up and top-down.
- **Two-channel non-negative Σ (`collapseEveryOrder=no`)** — Strictly non-negative `(w⁺, w⁻)` weights route presence into separate `for` and `against` piles (`F_C = tanh(w⁺·f + w⁻·a)`, `A_C = tanh(w⁺·a + w⁻·f)`); there are zero negative weights and zero `for - against` collapse between orders.
- **`.state`** — `(sought, avoided)` pair in `0..1` written at `look`: `[0, 0]` (unattended), `[1, 0]` (for only), `[0, 1]` (against only), `[1, 1]` (open).
- **The way back** — `look` emits `(ask, ask_against)` intensions mapped to `[V, B, 2]` concept demands. Between concepts (`Order >= 1`, `Salience.above`), `w⁺ᵀ` keeps lane and `w⁻ᵀ` swaps lanes. At Order 0 (the sensory cortex boundary, **Alec, 2026-12-15**), `look()` uses **same-lane routing** (`s₀` via `w⁺ᵀ`, `s₁` via `w⁻ᵀ`) so wide `[1, 1]` comprehension admits co-present objects cleanly and focused `[1, 0]` / `[0, 1]` looks admit only the asked pole onto percepts and `.where`/`.when` event bands (`Salience.event_band_asked`), never netted; `imagine()` keeps **`w⁻ᵀ` lane-swapping** at all orders (including Order 0 into `SensoryField.imagined`), preserving top-down *apoha* where imagining a concept paints its opposing features as expected-absent (`[0, 1]`).
- **Filter and admission** — The mean openness at an occurrence multiplies its intensity. At the percept-to-concept boundary each lane independently multiplies the resulting percept presence. The delay stores that filtered pair. See the [attention filter](plans/2026-12-10-open-state-attention.md#the-way-up-the-filter).
- **Collapse & Memory** — Open-attention leaves `[1, 1]` everywhere. `measure` cancels shared `(for, against)` evidence; `remember` stores the WFF's concepts as they stand without writing or stripping `.state`. (`architecture.openStateAttention` defaults on.)

Determinacy arises only where an expectation meets evidence. Evidence alone does not collapse, and expectation alone is hallucination.

### One loop and complex WFFs

One operator loop can build several WFFs from one open-attention observation.
It can reuse fragments and consider alternative attachments before it calls
`remember`. For “I saw the man with the telescope”, the two attachments can
appear under a disjunction. Use conjunction for jointly asserted judgments.
By default, the first successful `remember` stages the selected WFF. The
positive integer `architecture.memoriesPerSentence` sets this allowance
per stream. An open expression, an unchanged root already recorded, or a
full allowance costs a failed action and leaves prior records intact.
Only a successful write consumes a slot. The next sentence starts fresh.

A relation is kept whole, with its ordered operands. If the field supports both "Alec helped Bea" and "Bea helped Alec", pooling the people and the verb loses who helped whom; two whole clauses under AND do not. Each clause carries the `.state` its own looks wrote, because that is already part of its concepts. The model scores how well the remembered WFF reconstructs the open-attention conceptual field.

The default allowance permits one tree, which may be a
[complex WFF](plans/2026-12-10-complex-wff-and-fork-retirement.md).
`remember` records the tree at the root and leaves STM intact. When the
operator loop ends, LTM stores the staged roots with their operand links.
With an allowance above one, LTM keeps distinct roots without inserting
a conjunction.
The model assigns credit to the choices made during reading by comparing
the remembered WFF with the empty WFF.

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

In single-pump reading, attention selects from the indexed input on
each round. The [sensory cortex](Architecture.md#one-attention) holds
up to 64 located percepts per lane by default. A word and its parts can
occupy several seats. If the sentence has more than 64 occurrences,
attention can bring other occurrences into view on later rounds.

The ascent proposes a leaf. Attention reads the live STM roots and
proprioceptive cursor directly (`SharedEncoding.pump_fields` / `root_view`),
and single-pump STM sizes response storage dynamically from native spans
rather than a fixed 256-slot buffer. An accepted `enqueue` commits the leaf
using its original bank address and updates the reading position in
proprioception. Discarding a proposal leaves the occurrence available.
A seat can therefore be reused without losing the reader's place.

On the explicit look path, `look` fills the sensory cortex from the input. The graph operator `imagine` fills it from the other side, from the active conceptual state. `analyse` and `synthesize` guide the percepts in work they already do with primitive guidance.

| Operator | Definition |
| --- | --- |
| `look` | Fill the sensory cortex from the input: one look at one place. Alternatively, highlight the root in STM that the model is working on. `look` pumps cognition one step and advances `.when`; this is the tick. |
| `blink` | Clear selected sensory lanes when the model has a paintable field. |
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

**Identities.** Three graph comparisons suffice for four identities. Each compares what the graph holds below, above, or at the referents of its two operands.

| Operator | Holds when | The Whole Part |
| --- | --- | --- |
| `internalIdentity` | The two have the same parts. | Equation 3.11 |
| `externalIdentity` | The two have the same wholes. | Equation 3.12 |
| Isomorphism (derived) | Both hold. The book calls this mereological identity. | Equation 3.13, section 2.3.3 |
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
| `implies` | Temporal following. Keep antecedent and consequent in that order without firing the consequent. |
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
| `remember` | Stage the selected WFF for LTM with its existing `.state`. Score its reconstruction of the opening conceptual field. Reject an open or already recorded root, or a full sentence allowance. |
| `done` | End the operator loop for the current sentence. |

### Value operations

Some operations must return a value, such as a truth value, and a graph has no logical return. The result is therefore visualized: it is cast into perceptible space, where it can be read like anything else that is perceived.

| Operation | Returned as |
| --- | --- |
| `part` | A visualization in which the part of *a* that is present in *b* takes the value 1, and the part of *a* that is not present in *b* takes the value 0. |

`part(a, b)` cannot hand back a number between −1 and 1. Tentatively its answer is the visualization of `intersection(a, b) + (a − b)`. The book states the same thing as a proportion: *a* is a part of *b* to the degree that the visualization of *a* and *b* is the whole of the visualization of *a* (Equation 2.1, and section A.2 for the continuous form).

### Thought operators

The `<thought>` section declares operations on meanings and references. Its grouping specifies operand contracts, not a schedule.

| Operator | Definition |
| --- | --- |
| `recall` | Push the best LTM match for the top of STM and cache its reference in MTM. Concludes nothing. |
| `exist` | The evidence a description itself carries. |
| `is-a` | When kept, teaches an identification. |
| `has-a` | When kept, teaches a membership. |
| `define` | How nearly two operands are equal. When kept, a membership each way. |
| `infer` | Apply a held rule to a premise that matches its antecedent. The conclusion is no stronger than the premise, the match, or the rule. |
| `inferBackward` | Match a rule's consequent and return its antecedent as a new question. |
| `act` | Write a motor stroke from live cognitive activation. Further rounds may follow. |

## Operator arguments in the code

[`complete.grammar`](../data/complete.grammar) declares each operation in the
direction it runs. A signature counts explicit operands and results. The
round supplies access to stores, activation and any inverse witness separately.
[`Grammar.operation_signatures()`](../bin/Language.py) lists each declaration
by section and spelling, including controls and percept operations.

| Inputs → outputs | Call | Examples |
| --- | --- | --- |
| 0 → 0 | `f()` | `look`, `enqueue`, `dequeue`, `remember`, `act`, `done` act on the current state |
| 1 → 1 | `O1 = f(I1)` | `lift`, `not`, `recall` |
| 2 → 1 | `O1 = f(I1, I2)` | `part`, `modifier`, `synthesize` |
| 1 → 2 | `I1, I2 = f(O1)` | Generate the operands of `part` or analyze a synthesized percept |
| 2 → 2 | `O1, O2 = f(I1, I2)` | `swap` in either direction |

The structural subclasses are `UnaryOperation`, `BinaryOperation` and
`PairOperation`. A declared inverse exchanges the input and output counts.
The same spelling can have several forms. For example, composing `bind` takes
the mention and a candidate, while its thought form takes one meaning.
`UnaryThought` and `BinaryThought` count the bound arguments. An explicitly
open role keeps its position in the question. For example, asking which part
belongs to a given whole supplies only the second operand.

### Loop operators

A loop operator takes no operands. It acts on the sentences in the batch for which attention chose it, and reads its arguments from the state of the round. The names are those of `LanguageSpace` in [Language.py](../bin/Language.py); the stores are those each operator declares it writes.

| Operator | Reads | Requires | Writes |
| --- | --- | --- | --- |
| `look` | The sensory request | Nothing | STM, activation |
| `enqueue` | The unit in the buffer | A unit in the buffer, and room in STM or an entry to evict | STM, activation |
| `dequeue` | The root | A root | STM and cognitive activation |
| `apply` | The root | A root | STM, activation |
| `act` | The live symbols | Room in motor cortex | Motor cortex |
| `remember` | The selected WFF | A closed, unrecorded root and an unused sentence slot | Staged WFF and STM remembered flag |
| `conceptualize` | The buffer | Percepts in the buffer | Activation |
| `visualize` | The field, or the root | Nothing | STM, activation |
| `imagine` | Active concepts | Nothing | Imagined record when the surface is enabled |
| `parts`, `wholes`, `cognize`, `extend`, `intend` | The field | Nothing | Activation |
| `intersection`, `union` | The field and the root | Nothing | Activation |
| `noun`, `verb` | The field | Nothing | Activation |
| `nothing`, `everything` | Nothing | Nothing | Activation |
| `done` | Nothing | Nothing | Nothing |

### Tree rules

A tree rule takes its operands from nodes of the STM tree and leaves its result as a node. Generation runs from result to operands only for the rules declared in `<generate>`.
The next generation work is to test exact recovery versus semantic replay for the remaining forms. A declared reverse alone does not guarantee exact wording.

| Signature | Operators |
| --- | --- |
| `O1 = f(I1)` | `symbolize`, `interpret`, `sign`, `not`, `non`, `pending`, `lift`, `lower`, `marker`, `measure` |
| `O1 = f(I1, I2)` | `part`, `whole`, `implies`, `conjunction`, `disjunction`, `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `bind`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity` |
| `O1, O2 = f(I1, I2)` | `swap` |
| `U = f(U, U)` | `boundary`, `synthesize`, on percepts |

`whole` is `part` with its operands exchanged. `bind`, `symbolize` and `pending` take `I1` as their head, and `surface` takes `I2`.

#### Application consumes arity, recursion consumes time, and abstraction increases order.

In the proposed curried reading, `helps(Alec)` still takes one argument. It can accept `Bea` on a later tick at the same conceptual order as `helps`. Here arity counts unfilled argument places. The temporal arity described under **Nouns and verbs** counts the ticks a concept reads. A further application need not raise the verb or its next operand.

The first [Item 1.0 milestone](plans/2026-12-11-stm-roots-in-cognition.md)
uses the verbal tree as the working formula for building the object tree.
Their roots may share operands. MTM reclaims a temporary seat only after the
last reference is released. The [root tests](../test/test_item10_stm_roots.py)
compare suspended and uninterrupted application, change the final object,
exchange the roles and reuse released seats. The [pending cue
test](../test/test_operator_catalogue.py) checks that the waiting operator
survives. Parallel execution of recalled trees remains a later experiment.

#### Sentence syntax

[`complete.grammar`](../data/complete.grammar) defines the operator inventory and
the sentence signatures. `S` accepts either start category. `I1` and `I2` in a
result position inherit the corresponding operand's category. The chooser may
attempt an ill-typed reduction. It leaves the stack untouched and costs a failed action.

```text
S    → IDEA | REL
IDEA → event | pending(IDEA)
     | add(IDEA, IDEA) | subtract(IDEA, IDEA)
     | multiply(IDEA, IDEA) | divide(IDEA, IDEA)
REL  → part(S, S) | whole(S, S) | implies(S, S)
     | overlap(S, S) | underlap(S, S) | complement(S, S) | connected(S, S)
     | internalIdentity(S, S) | externalIdentity(S, S) | referentialIdentity(S, S)
     | conjunction(REL, REL) | disjunction(REL, REL) | not(REL)
X    → non(X) | lift(X) | lower(X) | measure(X)
     | symbolize(X) | interpret(X) | sign(X) | marker(X)
     | surface(S, X) | bind(X, S) | modifier(X, S)
```

`X` stands for either category. A leaf starts as an IDEA. `swap` permutes nodes.
`intersection` and `union` combine graph activity. `non` ignores by clearing
both lanes. Only a REL admits `not`, which exchanges support and denial.
`measure` cancels shared evidence. A REL can itself be an operand.

Conceptual order is independent of category. `lift` and `lower` move one order
where the projection exists. A lifted IDEA remains an IDEA. A REL between
basic events need not be abstract. Application consumes arity and recursion
consumes time. Neither operation forces a lift.

**Primitive and derived operations.** `part(A, B)` reads “A is part of B.”
`parts` and `wholes` traverse the cognitive graph and, where a legal aligned
comparison domain exists, read structural containment directly on the concept
codes. The following table distinguishes operations defined on the structural
codes themselves (and across orders by inverse decoding) from operations that
must remain graph operations.

For each represented candidate X, read `parts(A)` as the evidence for
`part(X, A)` and `wholes(A)` as the evidence for `part(A, X)`. Keep the witnesses
and both evidence lanes when combining or comparing these fields.

**Code-level mereological operations** vs. **graph-level operations**:

- **Code-level operations** (`part`, `whole`, `proper_part`, `degree`, `parts`,
  `wholes`, `overlap`, `underlap`, `fusion`, `intersection`, `union`): computed
  within a single order on `[0, 1]^d` placement codes (or dual `[lower_bound,
  upper_bound]` interval bounds on percepts so coordinatewise containment
  avoids false inclusions without requiring one orthogonal bit per
  constituent). Across orders, per-order Σ spaces remain decoupled; **Option A**
  decodes concepts from any order down through monotone two-channel reverse
  flow (`CodeMereology.cross_order_codes` / `Salience.reverse_lanes`) onto the
  common Order-0 / basic-percept basis before comparing containment or graded
  overlap.
- **Graph-level operations** (`equal` / node-tying identity, `boundary`,
  `complement`, immediate vs. transitive constituent links, ordered operand
  roles, grounded spatial face adjacency): remain structural operations over
  the cognitive graph and its typed links rather than raw coordinate comparisons
  on placement codes alone.

| Convenience operation | Kind | Definition |
| --- | --- | --- |
| `whole(A, B)` | Code | `part(B, A)` |
| `overlap(A, B)` | Code | Common witnesses of `part(X, A)` and `part(X, B)`. |
| `underlap(A, B)` | Code | Common witnesses of `part(A, X)` and `part(B, X)`. |
| `complement(A, B)` | Graph | Given `part(A, B)`, the parts of B left after removing A. The second operand is the whole. |
| `boundary(A, B)` | Graph | A and B share a boundary if and only if some whole W has A and B as parts and has no other part. |
| `connected(A, B)` | Graph / Grounded | A and B overlap or share a boundary (or adjacent unit spatial cells). |
| `equal(A, B)` | Graph | Equality ties the graph nodes for A and B symmetrically without merging raw placement codes. |
| `internalIdentity(A, B)` | Graph / Profile | The parts of A and B agree in both directions. |
| `externalIdentity(A, B)` | Graph / Profile | The wholes of A and B agree in both directions. |
| `isomorphicIdentity(A, B)` | Graph / Profile | `conjunction(internalIdentity(A, B), externalIdentity(A, B))` |
| `referentialIdentity(A, B)` | Graph | A and B are the same reference, or their referents are recursively identical under this rule. |

For `boundary`, start with the common wholes given by `underlap(A, B)`. Keep
each W whose represented constituent parts are exactly A and B. One such W
suffices, even if a larger common whole also contains C. This reading counts
the immediate constituents of W, so a part of A does not itself count as a
third constituent of W.

**Three readings of implication**

| Reading | Expression | Interpretation |
| --- | --- | --- |
| Temporal following | `implies(A, B)` | A precedes B. The structural rule retains the pair. Thought checks the order of stored event occurrences. Recording a pair alone never fires B. |
| Material implication | `part(A, B)` | Inclusion of A in B. |
| Taxonomic membership | `part(token, type)` | Use an existing type directly. If B still needs abstraction, compose `part(A, lift(B))`. |

For “Fido is a dog”, an already abstract dog type needs no lift. There is no
equal-order precondition or fused membership production. The thought operation
`is-a` is a directional bridge. Graph references express a directed dependency.
Following two references to the same target can establish referential identity
without asserting temporal succession or tying the two expressions.

Internal and external identity compare complete represented evidence profiles.
A shared part or whole alone cannot establish agreement elsewhere. Referential
identity additionally needs the reference links. Isomorphism uses the intersection
of both aligned profile judgments on both lanes. It has no separate operator.

**Equality ties nodes.** When cognition establishes `A = B`, it ties the nodes
for A and B. The tie is symmetric. For example, R and S may both refer to T
while remaining distinct expressions. If equality is established between R
and S themselves, the tie joins R and S.

**Recall as STM moves into cognition**

Today [recall](../bin/ThoughtFaces.py) passes the requested meaning and explicit
LTM references to the [bounded reader](../bin/Queries.py). The top of STM cues
episodic recall, which excludes held rows and requests at most one episode.
The semantic read can also match propositions. A miss leaves the question open.
Recall by itself concludes nothing.

For Item 1.0, use the focused cognitive root as that cue. Keep the durable LTM
index in MTM across close and reactivate the referenced tree with its ordered
operands, evidence lanes and `.state`. STM then needs only a focus handle.
Protect referenced entries through Sleep. Retrieving a root should neither
bind it automatically nor consume a `remember` slot.

### Thoughts

A thought takes one or two operands, each of a stated kind.

| Operand kinds | Thoughts |
| --- | --- |
| A meaning | `act`, `bind`, `not`, `non`, `measure`, `intuit` |
| A description | `recall` |
| A concept | `exist` |
| Two event references | `implies` |
| Two concepts | `part`, `is-a`, `has-a`, `define`, `boundary`, `internalIdentity`, `externalIdentity`, `referentialIdentity` |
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
