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
- **`.state`** — The trace attention leaves on a percept: how it was sought and how it was avoided ([State](#state)).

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
- **State** — Unset. What is not attended is not collapsed.

### Multiple Focussed Attention Rounds

There are no separate explore and exploit passes. On each round one operator loop chooses one operator from one menu, reading cognition, the field and STM, building one complex WFF (`S₁ AND S₂ AND S₃`) from one open-attention observation by calling `remember` for each clause it constructs while reusing shared `Idea` fragments across clauses ([Joint state and complex WFFs](#joint-state-and-complex-wffs)).

- **Legality** — Learned. Any operator may be chosen; one whose precondition fails does nothing and is charged.
- **Availability** — Grows with age. Reading and composing come first; `enqueue` and `act` open at age 1, the remaining operators on perception and cognition later.
- **Ending** — A row ends by `done`, or at the round limit. The answer is what `act` produced, and may be empty.
- **Cost** — Each operator, that is each round, has a small cost. A row also pays for illegal choices, for the length of its answer, for doing nothing at all, for the load it puts on memory, and for failing to validate its WFF or reconstruct the open-attention conceptual field. Because the sentence is scored for WFF validity and reconstitution of the conceptual field, richer multi-clause descriptions naturally recruit distinct attention-encoded `.state`s.

#### Expected STM traversal for comprehension

Words arrive by `attend` and enter STM by `enqueue`. `attend` also highlights the root in STM that the model is working on, so no separate operator steps through the chunks. `dequeue` returns a finished node to cognition and removes it from STM, `remember` contributes the constructed clause (retaining its derivation's `.state`) without clearing shared `Idea` fragments needed by later clauses, and `act` writes what is active to motor cortex.

### System2 Operations

Thought runs only on a closed sentence. One episode works on the sentence's question, that is its meaning with the open references left open, under a fixed budget. The same chooser picks each thought, and may conclude. A thought reads conceptual space and LTM; LTM is written only when the episode is kept. The thought operators are defined under [Thought operators](#thought-operators).

## Attention

One network, evaluated once per round, both chooses the round's operator and, when that operator is `attend`, says where to look. The full specification is in [Attention](Attention.md); the lists below summarize it.

### Inputs

- The trunk reads the state of the round and produces one hidden state *h*.
  - **Cognition, present** — The open activation over the concept rows, on both lanes.
  - **Cognition, primed** — The delayed priming trace over the same rows.
  - **Words left** — Whether unread words remain in the sentence.
  - **Place** — The last attended `.where` start and extent, and the `.when` band.
  - **STM** — The held tree nodes (intension, evidence, order, activity, whether each holds an operator or a child) and the depth of the vine.
  - **Temporary pools** — The activations of the unified temporary concept links (`BindSymbolLinks`) that `bind` and novel `dequeue`/`apply` share in `CognitiveState`.
- The operator head reads *h* and three further inputs.
  - **Tree key** — A summary of the active STM root, with any recent delimiter context.
  - **Loop context** — Depth, room, the pending unit, and whether there is a root.
  - **Pending structure** — The operators and arguments waiting in STM.

### Outputs

- ***h***, to both heads — The shared hidden state of the round.
- **Operator scores**, to the chooser — One score per operator on the menu. The chooser masks them for legality and takes one. An operator is selected by attending to its place on the `.where` axis.
- **Sensory request**, to the look — Used when `attend` is chosen: what to ask for, and the `.where` start, `.where` end and `.when` of the look.

## State

`.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept meets the observer, that is at `attend`. This section states the design; the code does not yet behave this way, and the [STM spec](plans/2026-12-09-stm-cognition-and-bind.md) lists where it differs.

- **Presence** — An unsigned scalar on the percept, on the way up and on the way back. A percept is never negative.
- **Sign** — Belongs to the edge. One presence counts for a concept that reads it by a positive weight and against a concept that reads it by a negative one.
- **Use** — How much the concepts active now use a percept as positive evidence, and how much as negative. Two lanes, kept apart and never netted.
- **`.state`** — The use of a percept at the time it was attended: a pair in 0..1.
  - (0, 0) — unattended: open attention.
  - (1, 0) — sought: its presence counts for what is active.
  - (0, 1) — avoided: its presence counts against what is active.
  - (1, 1) — conflict: it counts both ways.
- **Admission** — A percept enters the sensory cortex by the sum of its two lanes. Strong evidence in either direction makes it important, and conflict most of all. The direction travels with the percept as `.state` and never decides whether it is seen.
- **Selection only** — Attention decides where a question is put to the field; the evidence alone decides the answer. Two observers with the same evidence collapse it the same way.
- **Collapse** — `measure` applied to the lanes. What the two share is cancelled, and the remainder is certainty. Open attention admits every interpretation; focus builds certainty by eliminating conflicting evidence.
- **Memory** — `.state` is not written or assigned in `remember`; it is already stamped at `attend` (wavefunction collapse) by the direction of attention. `remember` contributes each derived clause together with the `.state` under which its derivation supports it into the complex WFF (`S₁` under α, `S₂` under β) and LTM, preserving joint correlations across operands rather than pooling marginals across states.

Determinacy arises only where an expectation meets evidence. Evidence alone does not collapse, and expectation alone is hallucination.

### Joint state and complex WFFs

We propose replacing separate explore and exploit passes with one operator loop that can call `remember()` for each interpretation it constructs. The loop starts from one open-attention observation. It can reuse a well-supported fragment, try a different attachment or binding, and submit each resulting clause with its `.state`. Clauses that share a fragment can refer to the same Idea. Once their operands are ready, cognition can evaluate their state-conditioned applications together.

The result is one complex WFF built from Ideas and Relations. “Alec typed” is the one-clause case. More generally, the root can express S₁ AND S₂ AND S₃, with each clause retaining the state in which it holds. The scope of AND is what makes this work: the field supports S₁ under α and S₂ under β. That lets one sentence describe both compatible facts and alternative readings. For “I saw the man with the telescope,” the WFF can retain both attachments while a read conditioned on α or β recovers who had the telescope in that interpretation.

The proposed `.state` coordinate answers a question that `.where` and `.when` leave open: under which understanding of the event does this relation hold? “Alec typed a sentence” and “Alec pressed a sequence of keys” can describe the same act, at the same place and time, at different levels of detail. Both descriptions may be accurate. Giving each a state lets the graph retain what each contributes and share the Ideas they have in common. In that sense, `.state` serves as a fifth dimension of the model’s event space. Its values distinguish readings. The numerical distance between two state labels need carry no meaning of its own.

Physics offers a reason to preserve the joint state. Imagine two particles moving in opposite directions along a line. Across many trials, each particle is equally likely to move left or right. Those two individual summaries discard the most informative fact: whenever one goes left, the other goes right. Language has the same problem. If the field supports “Alec helped Bea” under α and “Bea helped Alec” under β, pooling the people and the verb loses who helped whom. A state belongs with the complete relation, including its ordered operands. During training, both readings can carry weight while preserving that correlation. This property already exists in classical joint distributions. Quantum superposition adds relative phase and interference, which would require further structure in the model. [IBM Quantum Learning on classical correlations](https://quantum.cloud.ibm.com/learning/en/courses/basics-of-quantum-information/multiple-systems/classical-information) · [IBM Quantum Learning on superposition](https://quantum.cloud.ibm.com/learning/en/modules/quantum-mechanics/superposition-with-qiskit)

That gives `remember()` a precise role in the single loop. Each call contributes a clause together with the state under which its derivation supports it. The complex WFF asserts “S₁ holds under α, and S₂ holds under β.” A later `measure()` within α can ask who helped whom. A question whose answer agrees across states—“Did someone help?”—can draw on both. A question whose answer differs can preserve that ambiguity until further evidence favors a reading. This is the justification for combining exploration and exploitation in one sentence: the graph can learn from what the readings agree on while remembering exactly where they part company.

## Operators

### Kinds

An operator is classified by what it acts on. Ideas and fields are the two sides of a concept, so their operators are operations on cognition.

| Kind | Acts on | Operators |
| --- | --- | --- |
| Sensory | The sensory cortex | `attend`, `analyse`, `synthesize` |
| Graph | The cognitive graph, over all orders | `cognize`, `imagine`, `intuit`, `wholes`, `parts`, `extend`, `intend`, `lift`, `lower` |
| Level | Σ and Π at one level | `conceptualize`, `visualize`, `symbolize`, `interpret` |
| Idea | The intension of a concept | `conjunction`, `disjunction`, mereological operators, identities, `noun`, `verb`, `implies`, arithmetic |
| Field | The extension of a concept | `apply`, `bind`, `intersection`, `union`, `negate`, `ignore`, `nothing`, `everything`, `measure`, `sign` |
| STM | Short-term memory | `enqueue`, `dequeue` |

Three operators, `act`, `remember` and `done`, compute nothing new and exist for their side effect ([Side-effect operators](#side-effect-operators)).

### Sensory operators

`attend` fills the sensory cortex from the input. The graph operator `imagine` fills it from the other side, from the active conceptual state. `analyse` and `synthesize` guide the percepts in work they already do with primitive guidance.

| Operator | Definition |
| --- | --- |
| `attend` | Fill the sensory cortex from the input: one look at one place. Alternatively, highlight the root in STM that the model is working on. `attend` pumps cognition one step and advances `.when`; this is the tick. |
| `analyse` | Tell the percepts when to divide wholes. Not yet a loop operator in the code. |
| `synthesize` | Tell the percepts when to combine parts. Not yet a loop operator in the code. |

### Cognition operators

#### Graph operators

These act on the graph over all its orders.

| Operator | Definition |
| --- | --- |
| `cognize` | The general bottom-up operation: activity rises through the orders, with the previous state as its delayed input. It does not involve thinking. It is the pump that `attend` drives, and can serve as the tick. |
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
| `remember` | Contribute a derived clause together with the `.state` stamped by its `attend` derivation into the complex WFF (`S₁ AND S₂ AND S₃`) and LTM. `remember` does not write `.state`, preserves joint operand correlations under that `.state`, and incurs a loss in proportion to how far the WFF fails to reconstruct the open-attention conceptual field. |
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
| `query` | Recall the best match in LTM for what is held. Concludes nothing. |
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
| `attend` | The sensory request | Nothing | STM, activation |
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

### Thoughts

A thought takes one or two operands, each of a stated kind.

| Operand kinds | Thoughts |
| --- | --- |
| A meaning | `act`, `bind`, `not`, `non`, `measure`, `intuit` |
| A description | `ask`, `query` |
| A concept | `exist` |
| Two concepts | `part`, `is-a`, `has-a`, `define`, `implies`, `boundary`, `internalIdentity`, `externalIdentity`, `isomorphicIdentity`, `referentialIdentity` |
| Two references | `infer` |

`whole` is `part`, and `inferBackward` is `infer`, each with its two operands exchanged.

## Online verb learning and sleep

Two adjacent observed states give one verb lesson in both directions: the verb applied to the earlier state is scored against the later, and its inverse applied to the later is scored against the earlier.

Nouns and verbs are both learned implicitly. That learning may be speeded up in sleep, where the truth held in LTM is presented to the network in a training phase.

*Sleep* is the offline phase and includes memory consolidation. It is scheduled apart from sentence boundaries. In sleep, verbs train on recorded transitions that name the verb and both states. An inferred state is not an observed target, and replay adds no trust.

## Further reading

- [Attention](Attention.md) — The attention network in full: shapes, weights and optimizer ownership.
- [Operator Catalogue](OperatorCatalogue.md) — Every spelling with its test, and where the code departs from this page.
- [STM spec](plans/2026-12-09-stm-cognition-and-bind.md) — STM as decaying activation, the temporary pools, and `.state`.
- [Glossary](Glossary.md) — Terms.
