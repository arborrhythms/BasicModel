# Glossary

*The terms of the model, each with one meaning. Where a term names something
in the source, the source's name follows in backticks. A term used in another
definition is in italics the first time it appears there. Where a definition
rests on a decision, the decision is quoted.*

**Cognition.** The operation of System 1 on *percepts* and *concepts* and of
System 2 on *symbols*. Both belong to cognition. For example, learning a
movement as a unit from repeated experience can occur in System 1. Referring
to that movement by name also engages System 2.

**Basic Model.** A model of mind built as a cognitive graph: percepts rise
into concepts, and symbols hold the concepts. It does not work by predictive
processing. It is not trained to guess what comes next; what it says is read
from what it perceives and what it remembers. Expectation may select among
what the evidence admits and never fills in what the evidence does not
supply.

## The layers

**Pi.** A matrix whose rows are products. A row's value in a reading is the
product of its members' values, each a number from 0 to 1, so a row is present
only as far as every member is. Its entries are zero or above; it has no
negative entry. The symbols' Pi reads two lanes per concept. Each product selects
a lane from each member, so one symbol can join a cat's for lane with a
dog's against lane. A request for that product goes back to the selected
lanes. The first Pi, over percepts, reads presence. A row is a hypercone of the space beneath it: the Pi is
"identity/generalization on a hypercone", and what falls
inside the cone is the same thing. A Pi makes what needs all of its members: the *basic
percepts* at order zero, and the *symbols* above it. Nothing is one to one: a
row may be read by any number of concepts, and a concept reads up to
`sigmaInputs` admitted rows (extended by tied concepts when full). It builds upward, from
*parts*. In the source: `SparsePi4` / `PiLayer3` above order zero, and `SparsePositivePi` (on `SparsePositiveSVDLayer`) for basic percepts.

**Not.** The parameter-free reduction of a selected Sigma's evidence.
Its two piles sum to F for and A against. With `architecture.notScale` at
one the nonlinear concept splits `tanh(F - A)` into its positive and
negative parts. The linear order-zero chart splits the clamped difference.
At zero the two outputs are `tanh(F)` and `tanh(A)`. Each lane may then
carry evidence into the next order even when the other is active.
The grammar's explicit negation is `Language.NotLayer`.

**Conceptual ladder.** One concept present at more than one order. "Cat" is
a proper noun, a noun and a count noun: the one cat, the kind, and the unit
that is counted, each at its own order, and the three are one ladder, each a rung. A
concept is raised to a further order when it and a concept of that order
entail each other ("let mutual entailment raise the order of the lower-order
concept to the same order (though a column existing at multiple orders)"), so
that the two may read each other at one order without a cycle between orders.

**Tied concepts.** Two concepts of one order that read each other. A concept
reads at most `sigmaInputs` inputs; when its list is full, a second concept
of its order is made and tied to it, so that the pair holds what one could
not ("mutual parthood can create sufficient room"). A word and its object
are tied in the same way. Two concepts of one order cannot read each other
directly, so each reads the other at a raised rung of its ladder.

**Embedding.** The topology of conceptual space: where each concept's
vector lies among the others, and its training. It is trained from the activation over concepts
and not from the surface context, so that concepts that are active together
come to lie together.

**Sigma.** A selected matrix of weighted sums. Its learned weights are held
at zero or above. The wiring chooses up to `sigmaInputs` reads per concept.
Each input lane has its own effective signed coefficient. A positive
coefficient counts that lane toward F, and a negative one counts it toward A.
The for lane starts with the signed LDU coefficient W. The against lane
starts with −W. Two nonnegative learned weights on each selected connection
adjust the against coefficient upward and downward. Both start at zero, so
loading weights saved before this change reproduces the original read.
At order zero a basic percept contributes only its presence, from 0 to 1.
The *Not* determines how the two sums become the concept's output lanes. A Sigma makes *concepts*: what any one of its members can be
enough for. A column divides the space beneath it by a hyperplane: the Sigma
is "set creation / bifurcation on a hyperplane", and what lies on one side
is the set. In the source: `SelectedSigma`.

**Thing, kind.** What the two epistemic levels of an order make. A Pi makes a
*thing*, a basic percept or a symbol: which are the same, by a region. A Sigma
makes a *kind*, a concept: which belong together, by a list. A kind collects
any number of things, from every lower order and from none at or above its
own: `green things` collects Felix and it collects cats.

**Epistemic level.** One Pi or one Sigma ("My nomenclature
is *epistemic levels* as opposed to orders (which are half as many)"). Every
*order* has two epistemic levels, its Pi and its Sigma, so there are half as
many orders as epistemic levels. The source calls the matrix of a level a
layer (`PiLayer3`, `SigmaLayer3`); a layer is never an order.

**Pi, Not, Sigma.** The structure at every order. The Pi produces a basic
percept at order zero or a symbol above it. The Sigma counts the evidence
for and against a concept. The parameter-free Not reduces the result when
enabled for the model. The reduction applies the signed LDU to the difference of the lanes and
adds the against lane's learned adjustment before charting. This preserves
the submitted model's floating-point evaluation order for its weights.

**Entry.** One place of a matrix: a member of a row of a Pi, or a weight of a
Sigma on one input.

## What the layers make

**Percept.** What perception finds in the input: a form, with its place and
its time. A percept is a discriminant, a thing that is found or not found. It
bears no meaning. Its *code* lies in *perceptual space*. Percepts are "the
perceived positive and negative aspects" of concepts, "or more precisely,
hyperconic regions of them".
"Percepts" said of what the conceptual layers take in means both *basic
percepts* and *symbols* (Alec, 2026-11-27): each is found or not found, and
each has an activation that an order above can read.
A percept's *presence* is an unsigned number: a percept is never negative,
on the way up or on the way back (Alec, 2026-12-10).

**Basic.** Of order zero. A *basic percept* is one row of the first Pi over
its *parts* and its *properties*. It is an occurrence, an event: "all of
their constituent percepts occur at the same time, so there is no basis for
abstraction into a noun". The word over its occurrences is
its concept of order zero; the word as a thing is that concept's symbol;
a kind of words, such as noun, collects those symbols. The *basic level* is the basic
percepts and the concepts of order zero. A mind with the basic level alone reads
no symbols.

**Concept.** What bears meaning. Each reading has a for lane and an
against lane. Both can carry evidence when the Not is off. With the Not on
they hold the positive and negative parts of a single signed value.
With the Not off, refinement measures the evidence held on both lanes at a
reading by their minimum, including for a concept of order zero.
Its meaning is a point of *conceptual space*. A concept is a kind of objects:
it "is created implicitly by Sigma or when nominated by MTM when recognizing
that the objects form a kind". What its Sigma reads are
rows of a Pi, basic percepts and symbols. From a statement such as "Felix is
a cat" MTM makes a link of part to whole or of member to kind, depending on
the orders of the two.

**Field.** The extension of a concept, as the *idea* is its intension: the
space of symbolic activations. An operator
on ideas computes a new idea at the order of its operands; an operator on the
field changes what is active.

**Symbol.** A row of a Pi: a thing, as a region of sameness about one
concept. Every concept has its symbol, made with the concept's row; the
concept is the symbol's principal, at a weight of one, and the Pi may cover
other concepts: each is an entry of the symbol's Pi row, admitted where a
member is stated or observed, begun at the start of a learned number and
learned. What a symbol covers is its row's entries; no list of members is
kept beside them. Of two that are the same, "we don't want to represent both with one vector, we want a region in
semantic space. So the region specification for similarity is defined with
the pi". It is "a neighborhood of identity", and it is
what lets a concept be reasoned over with other concepts. Its fold is the fold
of a basic percept, the product over its constituents, each raised to its weight, and its
constituents are coordinates of conceptual space, as a basic percept's are
coordinates of perceptual space. The concepts that are the same thing are what
falls in its region; a coordinate on which they differ has no weight, so the
region is a cone in the subspace of what they share. A symbol has no dimensions and "does not live in any space,
which is what makes its collection by sigma so set-like".
It is its constituents occurring together: "a basic percept or symbol is
created implicitly by PI or when nominated by MTM when recognizing that their
constituents always occur together". A statement such as "Felix is my cat",
which says that two are the same, is each concept holding an entry on the
other's symbol one step back. A concept of order zero reads no symbol.

**Order.** How far a concept stands above the basic percepts. The zeroth
order, the *basic level* or basic order, "covers basic percepts and the first
concepts. Symbols and concepts beyond that are first-order, and so on". So an order is a Pi and then a Sigma, and the count rises with
each Sigma passed and nowhere else. A symbol is a
cone in the conceptual space of the order beneath its own and never mixes
concepts of two orders,
since "the concepts at every order live in spaces with different
geometries"; a kind collects from every epistemic level below its own. A concept of
order zero is read from basic percepts. A concept formed above symbols is one
order above the concepts those symbols read. An order is raised implicitly,
by any concept formed above symbols, and explicitly, by statements that
share a side: "Felix is a cat" and "Ciao is a cat" call for a concept of cat
one order higher that ranges over both.
Order zero has room for as many concepts as there are basic percepts, and
each order above has half the room of the one below.

**Noun, verb.** The order of the graph rises by one every time step, so
order and time are one axis: one order up is one tick later. A *noun* reads
one order, and all its sources come from one tick. A *verb* reads two
adjacent orders, the noun as it was and the noun as it is; it sits one order
above the earlier noun and level with the later one, and carries the one into
the other. Both are learned implicitly. The source measures the same
distinction by time (`concept_temporal_arity`): a concept is a noun when all
its edges lie in the present tick, and a verb when it reads the *unit delay*,
directly or through a concept that does. The operators `noun` and `verb` keep
the one strongest active concept of the kind and darken the rest of the
field. Markers, delimiters, tense and aspect are verbs: surface
transformations that sit one order above the nodes they change.

## Evidence and logic

**Lane.** A symbol's evidence is two numbers from 0 to 1: evidence for, and
evidence against. Zero on both lanes is no evidence. The two lanes go no
further than the Not, which takes for less against as the symbol's one value
and gives the Sigma that value and its not-value; a Sigma reads no pair of
lanes. A percept's code has no lanes: it is read for, to a
degree within 0 to 1, and nothing is read against it. A place and a time are
wires, each wire `c` held as the pair `c` and `1 - c`.
The sign of evidence belongs to the *entry*: one presence counts for a
concept that reads it by a positive weight and against a concept that reads
it by a negative one. A percept's *use* does have two lanes (see *State*).

**Negation.** Three different things, which the model keeps apart.

- *Evidence against* is a value on a symbol's against lane. It comes from a
  concept whose value is below zero, read by the Pi as the second of its two
  lanes.
- *A denial* is an entry of a Sigma on a thing's not-value whose weight is
  above zero: the concept is told against by that thing's presence. It is
  made implicitly, by the gradient, where teaching raises the weight of a
  not-value the wiring proposed ("the gradient should be able to make a not
  entry, that is the implicit definition"); a weight cannot cross zero, so a
  read whose weight falls to zero is dropped at the sentence's boundary and
  the thing may be proposed again, its side drawn anew. An omission, a thing
  expected that did not come, teaches through the gradient. The Pi has none.
  The denials of a model are listed by `ConceptStore.denials`, each as its
  order, concept, input and weight.
- *Non-presence* is a percept at 0. It asserts nothing and contributes
  nothing: "We infer the absence of a thing by a negative weight on another
  things presence, the thing itself has at most a non-presence, not an
  asserted absence" (Alec, 2026-12-01).
- *The operator `not`* of a sentence or of a thought exchanges the two lanes
  of what it is put on (`FieldLogic.reduce`).

**Ternary logic.** The logic of one signed value: true, false, and neither.
A concept in a reading is ternary. On values between the three, the layers
take products and the squashed sum.

**Intersection, union (graph operators).** Bilattice meet (`(min for, max against)`) and join (`(max for, min against)`) acting directly on live cognition-graph node activations (`CognitiveState`), paired with `extend` (illuminating parts via `.reverse()` and wholes via `.forward()`) and `intend` (spreading-activation peak triangulation). Calling `visualize()` on an intersected graph field casts shared graph overlap back into perceptible sensory space as input.

**Conjunction, disjunction (idea operators).** Binary compose/generate operations on ideas/intensions in STM (`ConjunctionLayer`, `DisjunctionLayer`), producing a new intension rather than directly mutating graph activations. After taxonomic placement trials, `extend(conjunction(A, B))` converges toward `intersection(extend(A), extend(B))` and `extend(disjunction(A, B))` converges toward `union(extend(A), extend(B))`, testing that the graph's mereology has been imposed on conceptual-space codes. There is no third pair named `and` and `or`.

**Quaternary logic.** The logic of two lanes: true, false, neither, and both.
Evidence is quaternary. "Both" is never a concept's value at one percept: it
stands across the percepts of one reading, the concept read for at one and
against at another (`order_zero_both`), or as two concepts, one for presence
and one for absence.

## The spaces

**Perceptual space.** The space of forms. A point of it is a percept's code:
64 coordinates for its place in the tower of particles and 64 for its place
in the tower of properties, followed by its `.where` and its `.when`. It is the positive unit hypercube. No meaning
is stored in it. In the source it is held by `PartSpace` and `WholeSpace`.

**Conceptual space.** The space of meanings. A concept's meaning is a point
of it, and so is an idea, the meaning of a whole sentence. There is one for
each order: "the concepts at every order live in spaces with different
geometries", "since it is not clear that the space of nouns, for example,
should be constrained by the space of events". A concept's
value in a reading is signed; the coordinates of its meaning are held at zero
or above, in pairs of poles. Its topology, which concepts lie near which,
is the *embedding* of the concepts. In the source: `ConceptualSpace`.

**Symbolic space.** The symbols, taken together. Percepts and concepts live in
topological spaces; symbols do not. It "is a set and a space of
points; each symbol has no space (i.e. dimensionality)": a
symbol is a point with no coordinates and no address. What is known of a
symbol is which concepts its row reads, and which concepts read it.

**Perceptual towers.** The two orders in which percepts are built. The tower
of *particles* is rooted in the parts: characters at the bottom, then runs
of characters, then forms. The tower of *properties* is rooted in the whole:
the class of all characters at the top, then narrower classes. "Part" and
"whole" name the relation between any two things; a particle and a property
may each be a part or a whole of an object. "Bottom-up" and "top-down" are
said of the whole stack of orders, not of the towers. A basic percept is the meeting of the two: a
row over its parts and its properties. Only a strict whole in the part tower
is evidence against a form.

**Particles.** The members of the part-rooted tower, also written "parts"
where the kind is meant. A particle is a run of adjacent
characters; a form's parts are its characters and the longer parts that lie
inside it. In a code the parts are a lower bound: they start at all zeros and
are joined by the greatest. The parts that are stored are the *catalog*. See
[Mereology](Mereology.md#percept-code).

**Table of forms.** The perceptual space's table of text forms
(`FormLinks`): the bytes are rows 0..255, and every other row is a form with
two ordered links to its parts one byte shorter. A stored form's identity is
its row, one row a spelling. A form is read as one once it has been read as
a whole unit `chunkPromotionThreshold` times. See
[Spaces](Spaces.md).

**Multi-word read.** Two or more words read by the basic level at one time
from one look, into one idea the grammar may take as one constituent; an
option, off by default (`FragmentRead`, `fragmentBias`). See
[Language](Language.md#the-looks).

**Properties.** The members of the whole-rooted tower, written "wholes" in
older passages and in the source. A
property is defined by what belongs to it, a set of characters or a number
for a feeling, or by other properties. In a code the properties are an upper
bound: they start at all ones, under the class of all characters, and are
joined by the least.

**Ignoto.** The unknown percept: what has not been made out. It lies between
the two corners, *nothing* (a code's parts at all zeros) and *everything*
(its properties at all ones), and its code is those two bounds alone. Before
anything is made out there is one. When something is made out in it, the thing is a
particle and the ignoto without it is a property, and what is left is an
ignoto again. See [Mereology](Mereology.md#why-this-design), "Open above and
below".

**Code.** The vector of a percept in perceptual space. No code lies inside
another's unless the one form is a part of the other.

## Parts, kinds and the order between them

**Mereology.** The relation of part and whole at the perceptual level, and the
order it gives: a thing is at or above each of its parts and at or below each
of its wholes. The same relation over symbols is *taxonomy*. Parthood
is shared size, and it is not symmetric: `is` is part of `this`, and `this` is
not part of `is`. It is held in two ways that are not to be
read as one another ([Mereology](Mereology.md)). *Geometric* parthood is read
from codes and answers "looks like": one code lies inside another. *Asserted*
parthood is a relation kept in LTM and answers "is": "cats are animals" is one
row of `LTM1`.

**Taxonomy.** What the relation of part and whole becomes among symbols.
"Mereology is part-whole relation at the perceptual level which, when it
occurs over symbols, becomes a taxonomy (because the sigma fold makes the
concepts abstract)". Among percepts a whole holds its
parts; among symbols a kind holds its members, since what a symbol stands for
has been made abstract by a Sigma. "Felix is a cat" and "Ciao is a cat" make
cat a kind over Felix and Ciao. The taxonomy and the relations of `LTM1` are
one structure, read by `Taxonomy.capture_taxonomy`.

## The grammars

**Application and cognitive round.** In STM execution, `apply` presents one reference to the current operation. The operation can hold that reference for its next operand. `cognize` advances the recurrent CS and SS state by one mental step. A pair of operand presentations can share a step. The [model loop](ModelLoop.md#expected-stm-traversal-for-comprehension) specifies where the pump occurs.

**Operator.** One thing the loop can choose in a round. An operator is
classified by what it acts on: the sensory cortex (`look`, `analyse`,
`synthesize`), the cognitive graph over all orders (`cognize`, `imagine`,
`intuit`, `wholes`, `parts`, `lift`, `lower`), Sigma and Pi at one level
(`conceptualize`, `visualize`, `symbolize`, `interpret`), an *idea* (the
mereological operators, the identities, `noun`, `verb`, `implies`,
arithmetic), the *field* (`apply`, `bind`, `negate`, `ignore`, `nothing`,
`everything`, `measure`, `sign`), or STM (`enqueue`, `dequeue`). Three exist
for their side effect: `act` writes to motor cortex, `remember` writes to
LTM, `done` closes the row. Each operator, that is each round, has a small
cost. The [model loop](ModelLoop.md) defines each; the
[operator catalogue](OperatorCatalogue.md) gives its spelling and its test.
`apply` replaces the former `think`, and there is no `next`: `look`
highlights the root in STM that the model is working on.

**Cognize, imagine.** The two general operations on the graph. `cognize` is
bottom-up: activity rises through the orders, with the previous state as its
delayed input, and it does not involve thinking. `imagine` is top-down:
activity falls from the active concepts through every order and fills the
sensory cortex. `wholes` and `parts` are the whole and the part function over
all orders; `conceptualize` and `visualize` are the same functions at one
level and do not place their results in the graph. `lift` and `lower`
project a selected symbol one order higher or lower.

**Identity.** Four graph operations, after *The Whole Part*. Two things are
*internally* identical when they have the same parts, *externally* identical
when they have the same wholes, *isomorphically* identical when both hold
(the book's mereological identity), and *referentially* identical when two
references are equal or their referents are referentially identical. In the
source: `internalIdentity`, `externalIdentity`, `isomorphicIdentity`,
`referentialIdentity`, each both a rule on the tree and a thought.

**Value operation.** An operation that must return a value, such as a truth
value. A graph has no logical return, so the result is visualized: it is
cast into perceptible space and read like anything else that is perceived.
`ask` and `part` are such. A binary operation carried out in the graph on
arguments that already exist there as nodes has its result `imagine`d, so
that the network takes it as input and not as activation over the nodes.

**Grammar.** A set of operators, each taking meanings and giving a meaning,
with a chooser that picks the next operator. The model has three, and all
three belong to the mind that has symbols: "compose, think, and generate
grammars all operate as system 2, on top of system 1".

**Compose grammar.** The grammar of reading. Its operators take the meanings
of a sentence's words and join them, step by step, into one idea, the meaning
of the sentence. Its chooser is `OperationSelectionLayer`.

**Think grammar.** The grammar of thought, also called the thought grammar.
Its operators work on what is already known: the ideas held in STM and what a
query brings from LTM. They change knowing into knowing between the reading of
a sentence and any answer. Among them are `recall`, `ask` and `exist`.

**Generate grammar.** The grammar of speaking, the inverse of compose. Its
operators take an idea apart, step by step, into words in their order
(`BasicModel.generate`, with the chooser `GeneratePolicy`). The order of the
words of an output comes from it.

## Memory

**Time.** The model has one time: "one integer clock and one sinusoidal
encoding of it". The clock is an integer on the model, and
its code is made in one place and held on the model beside it, where every
reader reads it. A percept's `.when` is the code of that clock at the
percept's creation; it is composed into the concept, which is opaque: a
reader uses the composed intension as a whole and takes no age out of it,
and a store writes no time over a row. The present is on proprioception's
record, in the same code. Any
temporal value a network reads is "sinusoidal (continuous), not incremental
(ticks)"; the integer is for what is not learned. The
same holds of any count or position: no learned weight reads an integer, and
a linear difference is used only as a metric inside a cost.

**Unit delay.** A delay of one step on percepts, which are basic percepts
and symbols: their activations are stored, "so that the delayed versions
are available for conceptual input at subsequent orders" (Alec,
2026-11-27). For basic percepts one step is one sentence, opening to
opening; for concepts one step is one look, the opening being look zero,
and openings are compared with openings (plan §9.5). The layers above then read what is
there now beside what was there one step back, and learn a change (there
now and not before) or a sequence of two with no operation of their own.
Nothing is subtracted. Built behind `architecture.perceptDelay` (on by
default): a basic percept one step back is a second input of the
order-zero Sigma, and a concept one step back is a column of the concept
store.

**Look cycle.** The one update of the conceptual field at each look, the
opening being look zero (Alec, 2026-11-27): the delayed set, decayed; up
through the structure, each order's new activation met by expectation; down
through it, masked by `look`'s prediction (no mask while attention is
fully open); and what is left kept as the delayed set for the next look.
The spread of priming is that up-and-down traversal, and is no step of its
own. The observed field is kept beside it, unchanged, as the unit delay. What is left, the trace, is what the request of `look` reads of the
looks before (`LookNetwork.prime`).

**Idea.** One conceptual point (intension) at *any* conceptual order (`0, 1, 2, …`),
held as a row of an `Ideas` store (`Memory.Ideas` / `LongTermMemory` in durable
LTM, or working nodes in `DecayingSTMState` / `STMChunks`). An idea carries its
content and spatiotemporal coordinates (`.what`, `.where`, `.when`, `.state`),
its conceptual `order` (`int8`, `-1` when unspecified), signed `trust`, `activity`,
optional `referent`, `row_names` count, and episodic `episodic_concepts` /
`episodic_values`. *(Canonical technical term for what older notes called `M0` /
`LTM0`.)*

**Relation.** A directed binary link between ideas, symbols, or other
relations (`is-a`, `has-a`, `part`, `implies`/transition, or `type`), held as a
row of a `Relations` store (`Memory.Relations`, attached as `.parts` on an
`Ideas` store, and relational tree topology in `DecayingSTMState` / `STMChunks`).
A relation's kind is not stored and not classified: its readers take what
they need from its two ends and their places. *(Canonical technical term for what older notes called `M1` /
`LTM1`.)*

**STM.** Short-term memory: the decaying-activation chunks held while a
sentence is read and thought about in a single-parent tree (`DecayingSTM` /
`STMChunks`). The head is the live chunk with highest recency (`1.0` on enqueue
or look, decaying by `1/8` per cognition tick). In the source:
`ShortTermMemory` (with working idea/relation rows in `Ideas` / `Relations`).
A tree is moved, never copied, and operators act on the head alone. STM is
an adjunct to cognition, and operates it: `enqueue` adds the active node and
`dequeue` returns the head to cognition and removes it.

**MTM.** Medium-term memory: manages the unified per-stream table of temporary
concepts and pass-through symbols (`BindSymbolLinks` / `TemporaryConceptLinks`)
shared by `bind()` (high-order temporary `Sigma` identity equivalence classes)
and `apply()` / `dequeue()` on novel STM ideas (single pass-through symbol +
concept activation at the idea's order without forced base quantization),
reference-counting active slots and scheduling unreferenced ones for deletion
(`sweep_deleted`). Legacy host-side reference/candidate/pending bookkeeping is
quarantined in `ReferenceLedger`; `recall()` places LTM results into STM, and
implicit `Pi`/`Sigma` candidate rows live directly on each `Layer` (`Layers.Layer`).
In the source: `MediumTermMemory`.

**Candidate.** An implicit `Pi` or `Sigma` row/entry on trial directly inside
its owning `Layer`, starting near nothing and promoted or forgotten according to
its value as a member.

**Tie.** A word's link to an object, kept on `ConceptualSpace` (`WordTies` inside `WordLexicon`) with a certainty of its own.
An object is looked for before one is made, so two words may be tied to one
object; what tells them apart is each tie's certainty, which rises when the
word and the object are active together and the tie holds, and falls when it
does not. In the source: `WordTies`.

**Cone.** The region of a row of a Pi in the space beneath it: weight on the
coordinates its members share, none on a coordinate on which they vary, and an
against side for what its nearest neighbours hold that it does not ("that class is defined as a conic region in similarity space,
which may in fact be a subspace of that space").

**Slot.** A place of episodic memory: one concept of a moment, with its value.
A row of LTM keeps an idea, which is semantic memory, and a few slots, which
are episodic memory ("Entry should be slot in episodic
memory (the idea is semantic memory)"). A slot holds a concept and not a
percept. Which concepts of the moment fill the slots is not
settled: not the most active; "perhaps least expected, or sentence dominant
such as np, vp". A query on LTM matches against the rows' slots. In the
source: `episodic_concepts`, `episodic_values`; four to a row, by
`episodicConcepts`.

**LTM.** Long-term memory: what is kept across sentences and episodes. Its
`Ideas` rows (`LongTermMemory`, legacy alias `LTM0`) hold ideas at any order
alongside episodic slots of their moment, and its `Relations` rows (`.parts`,
legacy alias `LTM1`) hold binary relations between ideas, symbols, and
relations. It is recalled by content inner product or metadata query and
projected into cognition / STM.
`remember` stores an idea in LTM and is charged in proportion to how far the
intension fails to reconstruct the conceptual field. It neither writes `.state` nor strips it: the two lanes
written at `look` are by then part of the idea's concepts, and the idea is
stored as it stands (Alec, 2026-12-10).

## Attention

**Look.** "One act of attention while a sentence is read. It filters the
perceptual field by a saliency map from attended concepts, which will filter
on both the what/where of conceptual space, and carries those selected
percepts into the activation space on all existing concepts". In the model the filter is a number from 0 to 1 at each percept
of the sentence, and the first look of a sentence takes all of it at once.
There is one act of attention, `look`; nothing forbids an act, and what was
read is lowered, not removed.

**Request.** What `look` gives: a mask over all concepts, on two lanes,
and a place. The for lane, what is looked for, and the against lane, what
is looked away from, are both learned (`LookNetwork.request`; see *State*).
A look carries the request down the matrices of the way up as the
*salience map*, onto what each percept is and onto where it is.

**`look`.** The operator of the menu that makes a look, and the network
that forms its request. The network has its own first layer over the
round's shared encoding and the place of its own last look, and the
request's layers. It runs only for the rows that chose `look` or a
fragment operator. In the source: `LookNetwork`; see
[Attention](Attention.md).

**Open attention, focussed attention.** The two kinds of round. The one
open round reads the whole input broadly: nothing is masked, no operator is
chosen, nothing reaches STM, and no `.state` is set. Each focussed round
chooses one operator from one menu; when the operator is `look`, the look
is narrowed by the request. In animal cognition the open look uses the
current observation alone; otherwise the delayed state takes part.

**Attention network.** The network that chooses the round's operator. It
reads the cognitive state and the STM state and nothing else, and gives one
score per operator of the menu and its own percepts, which it reads at the
next round. `look` and `act` are networks of their own; the three share one
encoding of the round and no hidden vector. In the source:
`AttentionNetwork`; see [Attention](Attention.md).

**State.** `.state` is the trace attention leaves on a percept. `.where` and
`.when` are stamped when a percept is produced; `.state` is stamped when it
meets the observer, at `look` (Alec, 2026-12-10). It is the percept's *use*
at that time: how much the concepts then active use it as positive evidence,
and how much as negative. The two are kept in separate lanes, each from 0 to
1, and are never netted. Nothing on both is unattended, the open round; the
first alone is sought; the second alone is avoided; both is conflict. A
percept is admitted to the sensory cortex by the sum of the two lanes, so
strong evidence either way makes it important, and the direction travels
with it without deciding whether it is seen. The look stamps the two lanes in the source
(`BasicPercepts.stamp_bank_state`), and state attention is on by default
(`architecture.openStateAttention`); the
[STM spec](plans/2026-12-09-stm-cognition-and-bind.md) lists what remains
for `remember()` and the single operator loop. From the percept the two lanes are muxed into the concepts that read it and
are transformed as those concepts combine. There is one `.state`: no label
names a reading, and two readings differ in it only where they were reached
by different looks.

**Collapse.** The loss of one lane to the other: `measure` cancels what the
two lanes share, and the remainder is certainty. Attention selects and does
not weigh. It decides where a question is put to the field, and the evidence
alone decides the answer, so two observers with the same evidence collapse
it the same way. Evidence alone does not collapse, and expectation alone is
hallucination. The sense is epistemic, and no claim about physics.

**Bank.** The one lookup of a sentence's percepts, held on the device for all
of that sentence's looks. It holds the sentence's *field of percepts*; a look
selects rows of it and looks nothing up again. In the source: `PerceptBank`.

**Occurrence.** A percept as it occurs in the input, with its span: a part's
event, a word, a known form of several parts, a whole that covers them. One
percept may occur at several places; each is an occurrence of its own.

**Field of percepts.** The input bank keeps each occurrence at its own
location. After the wide opening, a single-pump text walk can share a
content reference across occurrences. Each occurrence keeps its own start
and end addresses. The source supplies its observation time.

**Sensory cortex.** The bounded set of occurrences presented by value
during one pump. `architecture.sensoryCortex` defaults to 100 seats per
lane. Each selected occurrence carries its `.what`, both endpoints of
`.where`, the source `.when` and the current attention `.state`.
Unselected occurrences remain available in the bank. See the original
[attended table, §19.116](plans/2026-11-14-sigma-pi-layers.md).

**Attended percepts.** The older setting `architecture.attendedPercepts`
defaults to 256. It now sizes the list of first-Pi row IDs and strengths
retained with a leaf and used by motor and tree reads. Several rows can
respond to one selected occurrence. The change in meaning is recorded in
[§9.17.5.10, part 3](plans/2026-11-23-item1-4-verbs-in-the-field.md).

**Wire.** A connection with fixed endpoints. Its signal is the value carried
on that connection. Two occurrences of the same word at different places
use the same `.where` wires. Each occurrence carries the grid values read
at its own place. STM can retain those values with the occurrence.

**Where, when.** The place and the time of a percept, carried on wires of
their own beside its what, from one fixed sinusoid for each. A row of a Pi
reads its input whole, "which incudes the .where and .when that get muxed into
it when read from a percept ... so that the basic percept can decide to
include or drop the .where and .when fields as the gradient determines". An occurrence keeps a place; a generalization holds none. The Pi
alone reads these wires; no concept has a weight of its own on one.

**Expectation.** A guess at the network's activation, computed in the
architecture, on the structure's own Pi, Not and Sigma. It is built in and
turned on by a parameter of the model. It is made at each `look()`: "we want
to expect perceptual and symbolic activation and then learn that stage by
stage as we move over the orders". At each order what was
expected is compared with what arrives there, and it is not trained through
the way up and the way down again. Its stages are the basic percepts, the
concepts and the symbols, and not the output. The top-down reconstruction is a
different thing, and nothing fills a blind spot: "we would just expect that as
a prediction error, since a missing bit in a large domain requires a finely
detailed reconstruction". Expectation "is not counted as evidence, it is just
removing some of the burden from later layers". It joins
the signal as a gain on what arrives, with its gradient stopped, and as a
prime of selection. What it gives is the *expected field*.

**Intuition.** What the operator `intuit` gives when thought calls it: the
*intuited field*, from a Pi, Not, Sigma of its own that stands outside the
architecture ("it is called from an operator, whereas expect
is built in to a model parameter"). The operator writes it into knowing,
marked as intuition. It is not the expected field.

**Analysis, synthesis.** Synthesis is the way up: the Pi builds rows from
parts and properties, and the Sigma builds concepts from rows. Analysis is
the way down, and what drives it is conceptual attention: a request over
concepts carried down onto the what and the where, "over both particles and
properties". It reads the same matrices as the way up, by
their transposes, and has no weights of its own.
The operators `analyse` and `synthesize` are to tell the percepts when to
divide wholes and when to combine parts, work the percepts already do with
primitive guidance. Neither is yet an operator of the loop in the source.

## The assessment

**Assessment.** The external tool that measures what a model can do
(`bin/Assessment.py`). It reads a model and changes no weight.

**Age.** A model's mental age: one number, in years, determined by the
assessment. Each thing a model is asked to do before understanding and
identity are tested (a word said back, a sentence read in order, its words
counted, the grammar's rules one at a time) has an age in one list, about
the age at which a child learns it. "A model's age is determined by the
assessment, not "grade"". The age is a parameter of the
model and of its XML, read and written by the assessment; a test asks for a
mental age, and the assessment says whether the model is qualified for it.

## Place

**Grid.** The spatial parameter: a space filled with sinusoids, in which
every percept has its place. Its code at a place is copied into the basic
percept there, beside the percept's `.what` and `.when`; on the way back the
percept's `.where` is separated and matched against it, which gives the place
of what the `.what` selected in the percept codebook. It is fixed: nothing of
it is learned. It has three axes. A place is three whole numbers, and its
code is twelve wires, the four wires of one ladder for each axis. The body is
at the origin: text lies on the positive x axis, the model's own stores (part
rows, whole rows, conceptual slots) on the positive z axis, and intensities in
boxes off both axes, the blind spot that keeps a feeling from the place of a
letter or of the model's own ([Spaces](Spaces.md)). Each range of places is a
box of the space, and no two boxes share a place; no axis indexes the
modality. It is named for the grid cells of the entorhinal
cortex, which code place periodically at several scales. In the source it is
`WhereRegistry.grid`.
