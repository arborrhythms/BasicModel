# Item 1.3: sequence learning over LTM

*Part of item 1.3 of [todo](../../todo.md). Alec's words of 2026-12-01, in
the order he gave them, with the editor's readings marked.*

## A neural transition matrix

"we need to be doing temporal learning over LTM, and we have only a loose
spec for that; M1 links that point down (to an M0) and forward (to another
M1). Their linkage effectively creates a markov transition table over the M0
as states. It is similar to the part-whole links used in cognition (meaning
the percepts, concepts, and symbols in general)."

"MTM is already combining and promoting things explicitly, but a neural
transition matrix would be an important augmentation. The best place for
that is probably the basic order pi-sigma, but we may want to separate it
from the knowledge graph somehow, like a band of order zero that does not
get promoted. As with the other explicit to implicit implicit training, the
pairs of M0 we collect in LTM can be used to train the transitions, so that
behavior doesn't have to actually jump around in the long term store of
LTM."

During LTM replay, the shared symbol predictor learns the next field from the current
occurrence and, when available, the preceding occurrence linked to it in M1.
Its existing per-order context holds the mean of the two field points and the current
point. Starting from a single cue, recall carries its own preceding field forward at each
step. The tests recover A–B–A–C and choose different exits from a shared intermediate
symbol in two sequences stored interleaved. These tests supply the occurrence links.
Learning a word–object tie from ordinary presentations is a separate acceptance test below.
See [the replay tests](../../test/test_item13_sequence_learning.py).

## Learning a sequence as a unit

Prefer continuous changes in cognitive activation and weights wherever they can
do the work that MTM currently manages explicitly. In particular, a recurring
transition can function as a unit when its activation conditions the next
transition. An existing recurrent row could learn this distinction. Counting
newly promoted rows alone would miss it.

Test P–B–A–C and Q–B–A–D with the same percepts for B and A on both paths.
Measure the order-one field after a focussed cognitive round at B following P and following Q. The opening read of B itself is fixed by its percepts. If those fields differ,
exchange their delayed order-one activations on entry to A, keeping A and the
remaining inputs fixed. A corresponding exchange of the predicted exits would
show that the learned state carries the relevant history. This experiment leaves
the network free to learn a distributed unit. The
order-one exchange test (`test_item13_sequence_exchange.py`) checked both
the intact exit preferences and their reversal. It ran only with
`inverseSigmaPi=false` and was deleted with that setting on 2026-12-22, so the
experiment has no test now. It exchanged the opening buffer. Once opening
attention is independent of delay, identical B observations can give identical opening
buffers even when recurrent thought distinguishes the histories. The experiment must
capture and exchange the post-cognition field to test that distinction.

Cross-sentence reference poses a separate requirement. After “A lamp fell,”
the model must retain enough context to resolve “It broke” to that particular
lamp, even if several lamps activate the same concept. MTM may still need to
maintain that reference across the sentence boundary. Evaluate that ability
when replacing an explicit identity operation with a learned one.

## Sequence requirements

It is part of item 1.3 (Alec, 2026-12-01: "It can go with 1.3"; "This is not future work, this is 1.3 as a part of sequence learning."). His answers
to five questions, the same day:

- *What is a state?* "M0 that we store in LTM are particular points. Learned
  behaviors traverse fixed points. The delayed conceptual activations that
  are introduced for verbs is probably a single mechanism that should serve
  sequence learning also."
- *One step back only, and order zero only?* "This is a network over
  concepts, and I'd say no, we want stimuli/response to operate on general
  (high-order) concepts."
- *What does it output to?* "a sequence ought to be able to do multiple
  outputs from a given input, as when singing."
- *Where does replay run?* "I think LTM is the training for the sequence,
  but the sequence execution is neural (on symbols/concepts and their delayed
  versions)".
- *The link from one memory to the next.* "If LTM is stored in order, we can
  assume that link. The link is especially important when that is not the
  case, or when we are storing relative truth parts explicitly (temporal
  order can be always implicit, I guess)."

"I think we also have references for 'he said that she said that', which are
also versions of relative truth (they should be treated as temporally
atomic, just as M0's without any M1 links)."

Editor's reading, to be confirmed: the transitions are learned on the
one-step-back inputs that every order already has (`architecture.perceptDelay`:
a basic percept one step back at order zero, a concept one step back
above), so no second mechanism is added; this replaces the first thought of
a band at order zero alone.

On clauses (Alec, 2026-12-01): "clauses within a compound sentence is
temporally atomic; the sentence itself must use links, and cannot be reduced
to a single M0. 'He said that she said that' is probably two M1 links over
three M0 concepts with an unnamed reference within the M0's to signify the
missing location in the sentence:

    He said X
    She said X
    That

We will need to write the grammar to accommodate those clauses asa
independent sentences." So it is the clause that is temporally atomic, an M0
with no relation inside it; the compound sentence is the chain of its clauses.
Not built: the grammar that reads each clause as a sentence of its own, and
the unnamed reference that stands in a clause for the one that follows.

On the single head (Alec, 2026-12-01), of the rule that "everything going
into LTM has a single head, a relation or an idea": "The sentence (at one
time) has an M1 link as 'he said' and 'S' as its two children, so it's still
a single head, and it corresponds to the parse tree. But we are storing M0
and M1 as [separate] array, with M1s referencing M0s (or concepts) by
index". So a compound sentence keeps a single head: an M1 whose two children
are the clause and the sentence that fills its open place, as the parse tree
has it. M0 and M1 are two arrays, and an M1 names an M0 or a concept by its
index.

On the two jobs of a relation (Alec, 2026-12-01): "Creating a multi-clause
sentence is the same as creating a sequence." "M0 should be a dense tensor;
since there are not unique ideas (M0) for every sentence, and we may have M1
stored for a given time instead of an M0, we need a temporally-indexed data
structure that contains a reference into M0 or M1 which is the single head
for the sentence (or sequence) at that time." So there is one kind of relation:
the child that fills a clause's open place is the one that points forward. Three
stores: M0, a dense tensor of ideas; M1, the relations, each naming an M0 or a
concept and the next M1 by index; and a table indexed by time whose entry is
the single head of the sentence or sequence at that time, a reference into
M0 or into M1.

On the name (Alec, 2026-12-01): "M1 should be called relations, not links."
The editor's sentences above say relation; his earlier words are left as he
wrote them.

On what it is for (Alec, 2026-12-01): "part of the point of sequence
learning: if we train word-object and object-word often enough, we will
build up a khorlo of isness." (*Khorlo*, Tibetan *'khor lo*; Alec: "better translated as a small vortex or
whirlpool".) The word leads to the object and the object back to the word,
each by a learned transition, and the two close a small whirlpool.

The ordinary alternation lesson is tested in
[stage B](../../test/test_item14_meta_concept.py). Reciprocal transitions
between observed M0 occurrences support a word–object tie. The
[two-name test](../../test/test_item13_reciprocal_naming.py) exercises the same
links during predictor replay and probes each direction after a stream reset.
The current rule for publishing the columns is described in the
[naming lesson](2026-11-28-item1-3-operation-mux-spec.md#first-production-lesson-written-as-tests).

What this item removes (Alec, 2026-12-01): "We are moving all explicit
network operations to implicit learning and test-design"; "leave the current
LTM explicit behavior, remove in 1.3". With the training on LTM built, the
operations that state an entry at the moment of a statement go: `define`
writing the mutual reading of a word and its object, a stated kind admitting
its entry, and the tied concept made on the spot for a full list. "MTM can
help with writing LTM, and conceptual training on LTM should create order
relations over indexed concepts. (e.g. relation(concept#5, MTM0#7) will end
up creating concept#11 eventually at its higher order, in virtue of
training."

Also removed in this item (Alec, 2026-12-01: "remove in 1.3"):
`SentenceAttends.where_match`, which gives each reading of a run of letters a
score by rule. "'When attention asks for a word, each reading gets a score'
is not neural. Words are known by their entropy; a long run length is
preferred because it explains more letters as a unit. but ultimately, words
are known as units because they are taught that way, in tests where units
that are multi-word or subword will incurr a hgiher loss." The preference
among readings then comes from learned weights and the loss.

Consolidation and forgetting (Alec, 2026-12-01): "If consolidation is
training cognition with LTM, it is 1.3 (Which we will probably split a/b so
two LLMs can run it). Simple forgetting can go with LTM architecture in
1.3". Both were unscheduled in [FutureWork](../FutureWork.md#2-forgetting-and-consolidation).

## Replay and rollout contract

At sentence close, `LTM0.keep_transitions` joins consecutive M0 occurrences of the same
stream with directed M1 relations. A stream reset ends the chain. Replay samples surviving
relations by stable row name. Physical neighbors alone supply no target. A retained preceding
occurrence supplies one step of history where available.

The expectation loss trains both lanes of the next symbol field. Several target symbols can
be active on the same tick. At rollout, the first cue initializes the field and each predicted
field becomes the next input. The stored sequence and its targets are unnecessary during
rollout. [Replay, branch and simultaneous-output tests](../../test/test_item13_sequence_learning.py)

Sequence replay currently runs in the model's expectation loss. Item 1.35 owns the shared
consolidation pass that will drive candidate admission. The cutover must retain the statement
as durable evidence, demonstrate that replay alone establishes the naming or kind relation,
and allow a full row to extend during consolidation. Until that pass exists, `Interpret.define`,
`ConceptIndex.index_part_row`, and `ConceptStore.state` still have statement-time effects.
