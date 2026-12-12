# Short-Term Memory

## Item 1.0 working roots

Each stream has `stmCapacity` root indices, in order, padded with -1.
`ShortTermMemory.roots` exposes this array. The first entry is the head for
`remember` and `dequeue`. Reductions consume the newest operands. A fragment
can stay open while later operands reduce to another root. The grammar's
pending-operand reader can then find both roots again.

During a choice, `CognitiveState.with_tree` places the live graph's two
evidence lanes after the explicit binding seats and before the percepts.
`TreeSymbols.symbols` translates bank-relative indices to that round's
absolute symbol indices. Both kinds of tree share one differentiable node
table with the existing grammar. A permanent seat gets its order from the
inventory boundaries. A temporary expression without a permanent seat has
one result-order witness on the node. Root handles contain neither value
nor order. The existing inverse position index remains for readers of
`STMChunks.STACK`.

`TreeSymbols.resume` moves a suspended root to the application end or
exposes a held operand there. A reduction creates a fresh parent with
ordered operand links. Several parents can refer to one node. The prefix
read presents each seat once, while clause capture and reclamation follow
every edge. MTM's `BindSymbolLinks` manages free seats and references
functionally in the loop. Only explicit binding establishes identity.

`architecture.memoriesPerSentence` defaults to 1. A successful
`remember` snapshots the closed tree for the durable write. An open or
unchanged root and a full allowance incur the existing failed-action cost.
The allowance resets on the next sentence. Larger values allow distinct
roots to be recorded without adding a conjunction. Parallel execution of
several recalled trees is a later milestone.

See the [plan](plans/2026-12-11-stm-roots-in-cognition.md) and
[CPU regression tests](../test/test_item10_stm_roots.py).

## Relation to LLMs, Formal Concept Analysis, and DisCoCat

STM is the local working set that replaces the anonymous residual-state view of
many LLM descriptions. It holds unquantized ideas while the parser decides which
typed DisCoCat-like reductions should apply. Those ideas are still grounded in
the Formal Concept Analysis side of the model: their slots point back to
part/whole support, concept order, and codebook rows rather than floating as
untyped context vectors.

## Overview

ConceptualSpace is an STM container plus a grammatical CPU; it owns no atomic
forward fold (see [Spaces.md](Spaces.md#shorttermmemory)). The **short-term
memory (STM)** is the structure CS manages: a per-batch working set of
unquantized CS "ideas" that the model accumulates across a sentence and
reduces at the sentence boundary. This chapter is the single reference for
what the STM is, how it fills, what reads it, and how its end-states chain
into long-term memory.

![Memory: in focus, familiar, known, and the long-term strata](diagrams/memory_strata.svg)

The stores are named by stratum. `Ideas` is the occurrence
store, one idea per entry; `Relations` is its relation stratum, one pair of
references per row; and `LTM2` names relations over relations, an `Relations` row
that references another row. `Ideas` and `Relations` are their short-lived
counterparts, and MTM (`MediumTermMemory`) holds the identities in play
between working memory and the durable stores. All of them live in
[Memory.py](../bin/Memory.py), and each has one role: STM is the working set
of the sentence being read, position-addressed and live to the gradient; MTM
holds identities, and what a written row left pending, for as long as they
are in play; LTM is the one durable history of ideas and relations, read by
content, with each idea named by its time.

All state is in one of these memories. STM is the state within a sentence:
the state of `look` and of everything that changes from word to word. Its
default eight root positions index the sentence's working fragments.
An `enqueue` brings a symbol into the working set and a reduction builds a
new application over its operands. LTM is the state between sentences: it is written
at a sentence's end and is cold, so what is wanted from it is brought into
STM before it is used. The one exception is the unit delay
([Architecture](Architecture.md), "The look cycle"), whose kept activations
stay on the conceptual space as a delay on the wires and not as a memory.
In each memory tier 0 holds ideas and tier 1 the relations over them.

During a sentence, STM's `proprioception.look_history` holds the active path's
look records in tensor columns indexed by turn. A narrowed look records its
concept IDs and evidence, its extent, the streams that looked, and its forecast
surprise. The interpretation decision records the request, scores and choice
probabilities used to inspect or train the grammar. The occurrence columns in the same STM record identify the
selected word, whether it had alternatives, and the probabilities of its
selection and proposal. Its place and code are read from the sentence bank. The chunk for the look holds the returned percepts and their
activity. The concept and percept forecast
errors accumulate in two totals per stream, and the sentence's path supplies the
totals charged at sentence close.

A temporal sequence has one head. A single look can leave one idea.
With two looks the head is an ordered pair of occurrences. Each further
look extends the right end. For example, three arrivals A, B, C leave
`(A, (B, C))`, with three occurrence rows and two links. A repeated word
has a fresh occurrence and its own place. The grammar-free text reader
follows these links in attention order. Reconstruction places the
percepts using the stored spatial coordinates. The LTM commit closes
the round and advances MTM once for the stream.

Grammar can also take two subexpressions as operands. The selected
semantic operator may keep their relation or produce a single idea.
The recorded syntax keeps its head handle, so following it requires no
search through other relations written during the close. A thought's
first occupied role carries its metadata and serves as its head.

Two cadences write the STM, selected by `<serial>` (legacy configs derive
it from `symbolicOrder > 0`; see
[Architecture.md](Architecture.md)):

```
SERIAL    one idea per word (push)
PARALLEL  one whole-slab pass (set all slots)
```

The trainable target configuration is `MentalModel.xml`: serial,
`<data><dataType>embedding</dataType>`, `<attention>` unset (which resolves to
`"off"`; see [Section 4](#4-attentional-filtering)), sentence prediction on
and FineWeb data.

---

The terminal conceptual STM owns one `ModelState` (`stm.model_state`). It
holds the model's present tick and its encoded value, shared by reading,
thought and production. Only the tick is saved in a checkpoint, under its
existing name `when_time`.

Beside it STM owns proprioception's `CarriedState` (`stm.proprioception`,
[Proprioception.py](../bin/Proprioception.py)): the state carried from step to
step. During a reading it holds the last selected native interval per stream.
Proprioception's record gives the location values at the first and last
occupied addresses of that interval on rows of its own, beside the present,
and the next request reads them there with the existing concept activity. A
fresh reading starts with an empty interval. Alternative readings restore and
select this state with their STM. The sentence roots each tick names are
saved in a checkpoint as its extra state.

## 1. STM data model

`ShortTermMemory` ([Memory.py](../bin/Memory.py)) is a `Layer`
(not a `Space`): it carries no SubSpace and no forward / reverse
tensor-map contract. ConceptualSpace builds one at construction as
`self.stm` and treats it as the primary structure it manages.

**Capacity.** Default `8`, set via
`<ConceptualSpace><stmCapacity>N</stmCapacity></ConceptualSpace>`
(`DEFAULT_CAPACITY = 8`). Eight sits inside Miller's $7 \pm 2$ band, the
working-set size psycholinguistics ascribes to human short-term memory. The
capacity is the number of entries of each row's vine, fixed at construction.
What a rule made hangs under its entry and leaves the count. The tree is stored
in `2 x stmCapacity` places for each row (`STMChunks.nodes`), the fifteen nodes
of a full binary tree over eight entries and one more; the vine's bound is read
back as half the places (`STMChunks.entries`). With eight entries on the vine, or
no place free, a new node is dropped: an arrival is not placed, a binary rule
changes nothing, and the round is spent (`STMChunks.room`). Only the physical shifter of the ungated serial path (Section 2) rolls,
dropping the oldest.

**STM is one tree.** The working set is `B x 2 stmCapacity` nodes held in the
`STMChunks.FIELDS` tensors. Each row's STM is one rooted tree, and it is the
only place: nothing is held off it. Its right side is the vine. A node's
`STACK` is its place on the vine counted from the head (0, the root, the first
entry of the sentence) to the end (`DEPTH - 1`, the newest), $-1$ for a node off
the vine.
`CHILDREN` names a binary node's left and right ($-1$ none). A node is held when it is on the vine or a child of a held node
(`STMChunks.held`). Readers address the vine newest first: position 0 is the end
(`STMChunks.at`, `stack_indices`).

A node with a concept row gets its order from the inventory's contiguous
blocks. STM keeps the block ends once per stream. Only a rowless expression
needs an explicit result order. The node holds its vector `[form | meaning]`,
concept row, activation and two tagged references
`(tag, value)`, each `SYMBOL`, `IDENTITY_REF` (an MTM identity), `ACTION` (a
journal column of this reading), `RELATION` (an `Relations` handle) or `OCCURRENCE`
(an `Ideas` address); the bound identity and its timeline; its place on the
vine; the tick of its last read; its `.where` and `.when` bands; its two truth
lanes; and its children. Each row also has its place, where it reads from
(`PLACE`). An arrival takes a node no tree holds, the first never read, and is
pushed at the end of the vine (`deposit`). A node is read when it is a compose
operand, when a bind to it is kept, when its value is refreshed into the
window and when recall returns it; being offered in a menu is not a read. The
physical shifter `_stm_shift_and_push` described below remains only on the
ungated serial path.

**Rules act at the end of the vine.** A binary rule reads the last two entries
of the vine and leaves one new node in their place whose left and right are
the two it read; a unary rule (`interpret` and `bind` among them) rewrites the
entry it reads in place (`apply_choice`). The new node starts as a copy of the
grammatical head and takes the rule's value; what the rule read stays in the
tree under it. So what a rule makes hangs to the left of the vine, the vine
shortens by one for each binary rule, and a sentence wholly reduced is one
node at the root, its idea. The tree is read in preorder: the root first, then its
left, then its right (Alec, 2026-12-06: "Root first, then left, then right.
That's preorder"; "we need preorder for the compile step"). An operator is
therefore met before what it reads. The leaves come in the same order under
that walk (`STMChunks.leaf_order`): each vine entry's subtree in the vine's
order, each rule node's left before its right, which gives the words in the
order they were read. The end is the only
place a new node can join what is there: an entry inside the vine already has
the entry after it on its right, and joining two inside entries would cross a
link. Swap exchanges the left and right of one node a binary rule made, the
one whose value best matches the choice's candidate (`STMChunks.swap_node`).
The root is the head of the vine (`STMChunks.root`), the oldest entry. It
leaves the tree with what is under it (`STMChunks.dequeue`) by one of three
operators of the compose loop: `act` reads it (`STMChunks.act`) and takes it
down the way back to the motor field, which it emits; `think` presents its
point to cognition; `dequeue` drops it unused. Alec, 2026-12-08: "we have
think() operation, which is an apply of the last element in the queue to
cognition, and an act(), which is an apply of that same element to the motor
cortex. We can also dequeue(), which is a drop(). But those are the three
options for elements leaving stm, and enqueue is the one way in from sensory
cortex." Asked whether `think` and `act` remove the element: "yes, and both
use it. Drop will not use it. that means that act() maps through motor cortex
and is routed to text or intensity outputs from there." `imagine` reads the
root and what is under it without removing them (`STMChunks.act`), and `next`
puts it at the end of the vine (`STMChunks.next`), so reading the root and
taking `next` goes through the vine in order and comes round. The tree keeps no
separate place a row reads from.

**A reverse rule splits the root.** `STMChunks.split(state, gate, left, right,
binary)` (`bin/Memory.py:486`) removes each gated row's root with what is under
it and leaves its parts in its place: `left` becomes the root and, where
`binary`, `right` stands after it; every later entry keeps its order after them.
A later `act` therefore speaks the first part first. The parts are leaves that
hold a value alone, with no percepts, no operator and no children. A row with no
root is unchanged, as is a row without room for the parts: a binary split on a
full vine, or too few free places once the root is gone. The parts come from
the learned inverse, even where the tree composed the root itself. Alec,
2026-12-08, on what a reverse rule gives on such an entry: "The learned
inverse". He also said: "all of those operators are just sigmas/pis and their
inverses within the tree; see the work on applying and currying in 1.3".

**The parts are the graph's reverse.** Alec, 2026-12-08: "We might be able to
do inversion by relying only on reverse() within the network", and "the
currying work entails apply() and process(), where process is just calling
.forward() on the graph. so we need to call .reverse() on the graph."
`split_entry(language, stm, gate, choice)` (`bin/SentenceAttends.py:2180`) is the
call a round operator makes. `choice` `[B]` indexes the generate faces, binary
first and then unary; each generate face is the same module that the compose
face runs in the rounds. The root's value goes through that module's own
`.reverse()` (`reversed_parts`, `bin/SentenceAttends.py:2217`), on the content
its forward composes (`content_operand`). There is no bank, no search and no
call into `bin/Generative.py`. A module with no `.reverse()`, or whose
`.reverse()` raises without a bank (`GrammarLayer.raise_no_inverse`,
`bin/Layers.py:3134`), does not split: its rows are unchanged, so a round that
chooses it changes nothing in the tree. The parts keep their gradient to the
root's value and to the module's weights. Nothing in `bin/` calls
`split_entry` yet; the reverse rules are not on the round menu.

In the rounds, a binary compose rule runs its module's forward in
`OperationSelectionLayer._stacked_reduced` (`bin/Language.py:8288`-`8297` at
`76884b7abd`), and a unary one in `_apply_op` (:8372). `Extension.apply`
(`bin/Extension.py:204`) and `Extension.compose` (:300) are not on this path.
They evaluate extensions (concept sets) for thought and recall, through
`GrammarLayer.compose_extend` (`bin/Layers.py:3025`). Their inverse,
`Extension.generate` (`bin/Extension.py:364`), needs the operands as well as
the parent. The table gives each generate face of `data/complete.grammar` in the
lesson model (`test_item18_expect.lesson`). Lines are in `bin/Language.py` at
`76884b7abd` unless named.

| Face | Forward in the rounds | `.reverse()` with no bank? | What the split leaves |
| --- | --- | --- | --- |
| `part` | `PartLayer.forward` :4613, returns `right` | No: raises (:4623) | Row unchanged |
| `whole` | `WholeLayer.forward` :4706, returns `left` | No: raises (:4713) | Row unchanged |
| `implies` | `SumLayer.forward` :3085, the mean | Yes: `SumLayer.reverse` :3093 | `(parent, parent)`, which composes back to the parent |
| `intersection` | `IntersectionLayer.forward` :2608 | No: needs a `basis` (:2624) | Row unchanged |
| `union` | `UnionLayer.forward` :2769 | No: needs a `basis` (:2782) | Row unchanged |
| `add`, `subtract`, `multiply`, `divide` | `ChartArithmeticLayer.kernel` :4312 | No: needs a `basis` (:4271) | Row unchanged |
| `compound` | `CompoundLayer.compose` :3648, reads the staged native cases | No: needs a `case_bank` (:3696) | Row unchanged |
| `surface` | `SurfaceLayer.compose` :3895 | Yes: `reverse = generate` (:3916, :3953) | A marker from the learned `marker_prior`, and the content that remains |
| `ask` | `NullLayer.forward` :4818, identity | Yes: :4823 | The value |
| `not` (generate face only) | `NotLayer.forward` :2457 | Yes: :2468, its own forward | The two evidence lanes exchanged; the value unchanged in the code representation |
| `non` | `NonLayer.forward` :2526 | No: raises (:2535) | Row unchanged |
| `lift` | `LiftLayer.compose` :4089 | Yes: :4096 | The value lowered again |
| `lower_unary` | `MarkerUnaryLayer.compose` :4054 | Yes: :4062 | The value with the absent marker taken off |
| `interpret` | `InterpretLayer` (`bin/Interpret.py:240`) | No: the generate face `NameReference` (:4777) has no `.reverse()` | Row unchanged |
| `symbolize` | `SymbolizeLayer` (`bin/Interpret.py:217`) | No: the generate face `SymbolReference` (:4755) has no `.reverse()` | Row unchanged |

`part`, `whole`, the lattice faces and the arithmetic faces lose information
in the forward pass. `part(A, B)` is `B` and `whole(A, B)` is `A`, so the
other operand is not in the result. `intersection`, `union` and the
arithmetic faces map two codes of width `D` to one code of width `D`, and many
pairs give each result. No reverse of these modules can recover two operands
from one result. A choice among the pairs that give it is a search: the
generate walk searched a bank of codes for one. `implies` has the same
problem. Its reverse is not the operands but the pair `(parent, parent)`,
which composes back to the parent. Only `surface` has a learned reverse with
weights of its own.

**A leaf that holds a value alone is said as a known word.** Alec, 2026-12-08:
"Raw values are allowed at intermediate notes, but not at leaf nodes, because
we share the langauge corpus." `act` (`Attends._act`,
`bin/SentenceAttends.py:754`) speaks the nodes `STMChunks.spoken`
(`bin/Memory.py:406`) gives under the acted root, in preorder, so the surface
order is the tree's order. These are each node that holds percepts and each
leaf that holds a value alone. `STMChunks.act` (:428) gives their percept
columns and `STMChunks.unspoken` (:444) the values of the leaves that kept no
percepts, in the same columns. A leaf that kept its percepts is generated from
them (`Attends._generate`). A leaf that holds a value alone is said in its own
column (`Attends._say`, `bin/SentenceAttends.py:776`) as follows:
- The leaf's value is read as the nearest word that has a surface, by the
  walk's lexical retrieval (`Generative.lexical_candidates`,
  `bin/Generative.py:347`).
- That word's concept alone goes down the same way back to the basic percepts
  (`Salience.reverse`), and the strongest of those percepts are painted.

The word is a hard choice. Its presence carries the straight-through gradient
of its readback score, so the leaf's value still receives a gradient from what
was painted. A node with children is never painted itself; it is spoken by its
leaves. A tree whose leaves all kept percepts is painted in preorder too.
Before this change it was painted in the order of the nodes' places in the
pool. The two orders differ only where a place freed by a removed entry was
taken again by a later leaf of the same entry. Under a captured loop, `act`
paints the kept percepts alone, because the lexical retrieval reads the
vocabulary eagerly.

When both operands are resolved (a concept symbol, a bound identity with a
value, or a compressed node) the result keeps its value and no references;
otherwise it keeps `ACTION` references to the operands' journal columns, which
is where the close finds the chain (Section 10). A composed node carries the
identity of its head: a unary result its operand's, a headed binary result its
head side's, and a bind its selected token, else its head's identity, else a
fresh one. A node that holds its identity's value is named (`NAMED`): the
first publication of an identity names the mention at the end of the vine,
which takes the identity's value under its own stamp, and a later publication
writes the value into that node (`ChunkJournal.publish`). A named node stays in
the tree under the nodes the rules make over it. `refresh` reads a node's
identity from a named node other than itself, and `bind_menu` offers the named
nodes after what MTM reaches. A headless binary result and a verb phrase carry no identity ($-1$):
`refresh` reads such a node's own value, `bind_menu` never offers it as an
antecedent, and it never inherits the left operand's identity
(`ChunkJournal.apply`).

**Resets.** At the kept close the end of the vine becomes the tree's one node,
with a reference to the entry just written and that entry's stamp, and every
other node is cleared (`keep_close`). A soft reset at a sentence's end clears
the tree (`soft_reset_rows`); a hard reset at a document's end clears it and
the discourse (`ShortTermMemory.clear`). Recall pushes a returned entry at the
end of the vine with its references, vector, trust (as its two lanes) and
stored `.when`, and returns its identities to MTM (`EntryRead.push_recalled`); an
entry a node already holds is not pushed again. A recalled idea enters as
the store holds it: its node's time column takes the time wires the idea
holds, and its identities re-enter MTM at the tick of the recall
(`EntryRead.recall_identities`). Each path of a sentence
owns its tree until the paths are compared, and the kept path's tree is what
the close writes.

**MTM in the compose window.** MTM's accessible identities and candidates are
prepended to the symbol array that conceptual space reads, ahead of the
words, up to `mtmPrepend` entries fixed at construction and ordered by each
token's latest event, so identities and recalled chains lead the compose
window at every order (`PrependedSymbols.stage`). An unpromoted token's entry
carries a transient id from MTM's preallocated pool (`nVectors + i` for pool
seat $i$, taken when the token opens and released when it expires or is
promoted) and has no codebook row; a promoted token's entry carries its
symbol and row. The entry's form is its name's form, or the centroid of its
mentions' forms, and its meaning is the token's current value. A token with
an alternative timeline has a second entry carrying that timeline's value,
and a modal continuation binds to it explicitly. The entries stay in the
symbol array; none is placed in STM. `bind` is a binary compose operation
(`BindLayer`): its left operand is the mention at the end of the vine and its
right a referent MTM reaches or a named node of this sentence's tree, offered
once each beside a dummy that keeps the mention's own content (`bind_menu`), at
any order, each a column of the menu the one chooser scores. What MTM reaches
is three groups laid side by side in one table of fixed width, all staged
before the sentence's loop (`PrependedSymbols.reachable`): the identities MTM
holds, registered when a sentence published them, at the front of the symbol
array (`PrependedSymbols.discourse`); recent LTM, the rows of the stream's
recent situation and their referents (`ReferenceBank` `ids`, `values` and
`orders`, staged by `BasicModel._sentence_reference_bank`, Section 11); and the
concepts the sentence's words resolve to at each order, their codebook rows read
by index (`ReferenceBank.types`, staged by `BasicModel._sentence_reference_types`).
A referent of an earlier sentence is read from these alone; STM holds none. It returns the identity's current
value, and the kept close applies the kept binds to MTM once. `bind` is the
only binder: a determiner is a cue input to it, and its content test is
containment, not distance
([Mereology](Mereology.md#asserted-and-geometric-parthood)).

**The tree, the concepts held and the idea.** A concept is a part of a
sentence, and an idea is the vector in conceptual space that corresponds to a
whole sentence. A sentence's tree is the trace of its read:
the actions the grammar took, each operation's operands and result
(`operation_values`) and the leaves, kept by `SentenceStrata.Trace` and
indexed once for a path by `ReadingIndex`, which gives each action its
operands, its parent and its word. Nothing is written into `Ideas` or `Relations`
for the tree: `Tree` and `CompositionView` answer from the trace, a node's
address is the trace's first name plus the node's action, and what the close
marks on a node is kept with the trace. The tree holds the words' concepts,
the formula in its syntactic form. Comprehension is a second stage, outside
the tree: `Comprehension.Evaluation` executes the tree's actions on a small
stack, shifting and reducing as the tree has them, on the words' objects.
What it gives is staged beside the tree in the path's `IdeaStack`, an `Ideas`,
so the sentence's idea has the layout of an `Ideas` row, and each row is named
by the address of the tree node it comes from (`IdeaStack.name_for`): the
idea and its tree share one index. The concepts held in
STM, the nodes of the tree with an identity and what the
sentence says of them, are read and written by comprehension as the read did.
It starts from a copy of them taken when the sentence begins
(`HeldConcepts.snapshot`); where the read refreshed an operand from one of
them, comprehension reads its own copy at that action; where the read wrote
to one, comprehension writes its own value, in the same order; and before the
kept close the values STM keeps are comprehension's, not the read's
(`HeldConcepts.install`).

**MTM's life.** An MTM token, an identity or a candidate, expires when more
than `mtmHorizon` kept closes (16 by default) have passed in its stream since
its last reference, and at `mtmCapacity` (64 by default) the token with the
oldest access is evicted; neither changes an LTM row. The end of a document
and the epoch boundary leave MTM as it is. A token also records whether its
name is resolved: a name read
with no antecedent opens a pending token, and a kind, a merge with a resolved
token or promotion resolves it, while a verb phrase that updates the token's
value does not.

**What is pending.** MTM also holds what a written row left unresolved, for
as long as it is pending: an open question's slots, a forward reference, a
name awaiting its referent, an operand not yet known
(`MediumTermMemory.hold_pending`). The row itself stores none of it. For
example, "he said she said x" with x unknown is written as one idea, and MTM
holds x as pending against that row until x resolves; readers of the row see
the pending reading through MTM (`pending_meaning`), and a row dropped by
forgetting releases what MTM held for it.

**Buffer.** The data is a single per-batch tensor
`[B, cap, concept_dim]` plus a `[B]` long depth-pointer vector recording
how many slots each row has filled (saturating at `cap`). STM contents are
runtime working state, not learned weights. `concept_dim` is the full CS output
width reserved for the event payload; positional/temporal columns are preserved
when a config gives CS nonzero `nWhere` / `nWhen`. Each entry is thus one wide
concept vector, the full concept-space width of the composed value, held
beside the symbol activation field. The open sentence's
temporary identity is that vector, computed in STM and open to
reinterpretation; what persists is what the kept close writes. The
intersection that `bind` needs is computed on read, never stored.

**Spatial index.** The current conceptual eight-space
has its own range in the model's shared `.where` allocation.
`ConceptualSpace.where` exposes the slots' sinusoidal indices, using the
same encoding as the perceptual codebooks. A slot keeps its location when
ideas are pushed, reduced or cleared. The content's codebook address stays
separate. The kept close writes the sentence's semantic content to LTM,
with its slots beside it (Section 10). A read places only what it
interprets; the earlier placements stay as the occupied slots with their
`.where`/`.when` stamps.

**Attention and STM.** A look asks for concepts and returns them by what the
sentence's percepts are and where they stand
([Architecture](Architecture.md#one-attention),
[Language](Language.md#the-looks)). STM is what moves the request: `look`
asks for the word level in general and changes the place it asks for from the
state of STM, so as to find the next word not yet read. Its inputs
(`LookNetwork`) are the sentence's open field, the trace the looks before
left, the place of the last look, and the whole STM stack: each entry, the
top first, gives its value, whether it is held, the live operand order in
both legacy order positions to preserve the projection width, its activation and the kinds of its two references, and the depth closes it
(`STMChunks.request_view`). The stack is read through a weight that starts
at zero, so the reduce after one word can come to inform the look at the
next. Each path of a sentence reads its own STM.
A form that was interpreted is lowered in the sentence's percept bank over its
extent, so a request that did not change finds the next word. Where the
returned set holds a word concept, the grammar may interpret the occurrence
selected by the attention request: the call is made with probability `architecture.interpretBias` (1 by
default), and the chooser decides the rest, interpret or abstain.
Interpretation supplies one word to the grammar. During the reading lesson each taught
request and grammar decision contributes its cross entropy.

**The walk's log in episodic memory** ("make the log
conceptual activation stored in episodic memory, so that you are not just
bolting on memory and structures to the algorithm"). What a walk did at a
step is held as the activation of concepts in the episodic slots of that
step's chunk: the concept of the act, the concepts of its place, and the
concepts of what it returned. The grammar's own concepts are used where they
exist, and concepts are declared for what has none; the log is no structure
of its own. The slots of the walk's last chunks are among what the chooser
reads, and what it does with them is learned by the gradient; nothing
forbids an act because of them. A behaviour that lasts is a chain of acts,
replayed from STM or LTM, and in the end held as concepts ("I would expect long-term behaviors to be learned as behavior chains that
can be replayed in STM or LTM , and eventually in concepts").

No region boundary is learned. A look's extent is the activity the salience
map gives: an event is in the look to the degree that both what it is and
where it stands are salient, and what is not active is absent on both lanes,
never evidence against. A learned boundary could not be trained: a
straight-through surrogate cannot see the read it did not make, so its
gradient pushes an admitted item further in and an excluded one further out,
and learned regions saturate open or collapse to nothing. Of a look's error
only the request and the weights that read the where are taught; the first
Pi's entries and the weights that read the what take none of it, so that
perception keeps its one teacher, the reconstruction.

During a sentence, `SentenceField` carries source-support indices beside
the eight STM slots: pushes move the previous placements, unary operations
retain their witnesses, and binary operations join their witnesses. The
indices refer to the sentence's percept bank and its original
`.where`/`.when` stamps. The scorer reads these stamps and all occupied
slots; it never places the earlier reads again. The field has its own
allowance and charges one `serial-word-loop` unit per read.

**`ShortTermMemory` owns its live buffers.** The idea stack is not proxied
off `SymbolSubSpace`. Each chunk field is a plain (non-`nn.Module`-buffer)
attribute `_live_<field>`, set with `object.__setattr__` so STM state stays
out of the traced graph's inputs; `_buffer`, `_depth` and the other fields
are views of them. `capacity` and `concept_dim` read an attached
`SymbolSubSpace`'s `_idea_capacity` / `_stm_payload_dim`, which must equal the
construction (`attach_word_subspace` raises otherwise), and nothing resizes
after construction. There is a single live store regardless of attachment.

**API.** Idea stack: `push(b, idea)`, `pop(b)`, `peek(b, n=0)`
(`peek(b, 0)` = most recent), `snapshot(detach=False)`, `size(b)`,
`is_full(b)`, `is_empty(b)`, `clear(b=None, hard=True)`,
`ensure_batch(batch)`, and `ensure_capacity(capacity)`, which refuses any
capacity beyond the construction. Batch push primitives (masked / whole-slab
writers used by the per-word and parallel forwards): `push_step(ideas)`,
`push_step_masked(ideas, gate_b_1)`, `push_window_batch(ideas)`. The
functional chunk operations (`deposit`, `apply_choice`, `keep_close`,
`refresh`, `bind_menu`, `locate`) live on `STMChunks`. The signal router
consumes `stm.snapshot()` as its slab input.

**Lifecycle.** At a sentence or document reset ConceptualSpace clears STM
softly: each row's tree is cleared (`STMChunks.soft_reset_rows`). The epoch
reset clears STM hard, freeing every node and expiring the thought stores (see "Memory module and thought
stamps" below and [Spaces.md](Spaces.md#reset-cascade-hard-vs-soft)).

---

## 2. Serial sequencing

In SERIAL / GRAMMATICAL mode each word traverses a per-word path: surface
lookup $\to$ `PartSpace.forward` (the synthesis front end; a form's code is
the set of its parts, [Mereology](Mereology.md)) $\to$ `ConceptualSpace.forward`, which
does the STM bookkeeping ([Spaces.py](../bin/Spaces.py)):

1. **Perceive (overwrite via `_stm_shift_and_push`).**
   `_stm_shift_and_push(idea)` ([Spaces.py](../bin/Spaces.py)) is
   the perceive step. At capacity, slots $0\ldots(\text{cap}-2)$ shift
   into $1\ldots(\text{cap}-1)$ and the new idea lands in slot $0$ (the
   newest slot); the oldest idea (the last slot $\text{cap}-1$) falls off.
   Below capacity it is a plain push: shift the occupants right and write
   slot $0$. Under `<serialObjectMeta>` (default off), `p` indexes the
   independent sentence-word slab. Inside that iteration PartSpace gathers
   **all** of word $p$'s radix/chunk constituents and takes the max of their
   codes (`synthesize_word_parts`); the batch-padded raw width may exceed the
   eight-wide PS field. The live PS and WS readings bind strictly by
   location; the resulting concept records its actual subsymbolic order and
   full ordered support. Its current-word location is selected for
   `stm.push_step_masked(idea_bd, commit_b_1, orders=..., grammar_orders=...)`,
   which commits once using the word-active column
   `inputSpace._word_last_slot_mask[:, p:p+1]`
   (`BasicModel._per_word_body_step`, [Models.py](../bin/Models.py)). The local
   raw staging resets for word $p+1$; it is not an STM or PS-capacity axis.
   Flag off (or a legacy input without the word-loop tensors) falls
   back to the original per-slot path.
2. **Language dispatch.** The signal router dispatches grammar ops over
   the STM contents (read-only via CS, write-required via SS).
3. **One operation per round.** `LanguageSpace.choose_operation` presents
   the newest two occupied slots to the shared `OperationSelectionLayer`.
   Binary candidates and unary candidates at both positions compete in one
   softmax. Three fixed rounds follow each word, with early STOP; the sentence
   closing runs up to twice capacity. A binary choice removes one slot, while a
   unary choice changes its selected slot without changing occupancy. STOP is
   forbidden until the complete STM fits the sentence's allowance (one slot
   for an absolute sentence, three for a relative one; Section 9) and the
   phase allowance; online rounds allow `K - 1` occupied slots, which reserves
   the next word's slot. Holding a load is a cost and not a prior on the
   scores: for depth $d$ and allowance $a$ the fraction $d/a$ held is charged
   at every recorded step, under `reductionCost`, and the chooser is shown how
   much of its budget is left as a sinusoidal code, so that a grammar lesson
   can teach it when to fold; the deadline masks are fixed. With required
   reductions $r = \max(d - a, 0)$ and remaining rounds $n$, when
   remaining rounds equal required reductions, unary and STOP candidates are
   masked. An initially infeasible budget may still leave an incomplete
   sentence; an attempted push into a full stack is an assertion failure. The
   chooser and its training are in
   [Language](Language.md#one-operation-per-round), and the whole
   paths a sentence is read along in
   [Architecture](Architecture.md#whole-paths-and-concept-episodes).

> **Convention pin — newest-at-slot-0, shift-RIGHT.** The **free / newest**
> slot is **slot $0$** and the rolling window shifts **right**, dropping
> the oldest (the last occupied slot, $\text{cap}-1$ at capacity).
> `peek(n)` counts $n$ back from the newest, so it reads slot $n$
> directly; `snapshot()` returns the live slab **newest-first**.
> `_stm_shift_and_push` shifts right and writes in one pass; the named
> primitive `_stm_shift_for_predict` ([Spaces.py](../bin/Spaces.py)), which
> only frees slot $0$, stays off the forward path for unit tests, since a
> separate physical shift would double-shift the buffer.
>
> A binary fold reads the two newest stack entries as `(left, right)`: left
> is the older, right the newest, and the recorded operand rows follow that
> order. A composite entry, the result of a fold, carries concept row $-1$;
> concept rows live at the leaves, and the structure above them lives in the
> reading's derivation record, which exists only while the sentence is read.

---

## 3. Parallel sequencing

In PARALLEL mode the per-stage forward sees the whole sentence at once:
the slab `[B, N, D]` **is** the STM, each of the $N$ positions its own
slot. `ConceptualSpace.forward` writes it through the `folded.shape[1] > 1`
branch: `_stm_set_all_slots(slab)` ([Spaces.py](../bin/Spaces.py)) writes
all $N$ positions directly as the slot stack (no shift, no mean-reduction).
The slab is position-ordered (position $0$ oldest, $N-1$ newest); under the
newest-at-slot-0 convention it is **flipped** along the position axis so the
slab's newest lands at slot $0$. If $N >$ cap it keeps the last `cap`
positions (dropping the oldest, as the serial rolling window does) and then
flips; if $N <$ cap it zeroes the unfilled (older) tail so a prior pass's
state cannot leak through. Mean-reducing the slab to one idea would destroy
per-slot identity and make the reverse emit the same reconstruction in every
slot.

---

## 4. Attentional filtering

Attention is content based in every mode: what reaches STM is chosen by what
the percepts are and where they stand, and nothing selects by a position or a
time alone. Serial reading is not a separate regime: a sentence's looks start
with the open run, the whole sentence at once, and each later look is one call
of `look` ([Language](Language.md#the-looks)).

**CS$\to$PS: the look.** The concepts a look asks for are carried down to the
sentence's percept bank as the salience map, and an event is in the look to
the degree that both what it is and where it stands are salient
([Architecture](Architecture.md#one-attention)). What lies away from where the
request looks is lowered by degree, by the magnitude of what asks; nothing is
cut and there is no floor. No window is centred on a word's position: the
place a look asks for comes from the request, carried down through the
first Pi's entries onto the where, and the request moves with the state of STM (Section
1). The word that is interpreted enters STM as one idea; the percepts around
it reach it only through the concepts the look returned.

**CS$\to$SS taxonymic mask.** On the symbolic side the inverse
recommender zeros **non-admissible** codebook rows before a lift / lower
(union / intersection) reduction so an operand can only resolve to a row
of the right grammar category and conceptual order. The admissible row
set is built by `priming_kwargs_for_slots`
([Language.py](../bin/Language.py)) — intersecting `refs_by_category`
with `refs_by_order` per slot — and applied in the recommender's
`_row_mask` closure ([Layers.py](../bin/Layers.py), nested in
`Ops._binary_op_recommend`), which admits only the category/order-matched
rows plus the $\bot$ / $\top$ sentinels. A parallel `_row_weights` closure
multiplies a taxonymic **priming** mask over the admitted rows (the
`left_priming` / `right_priming` weights from `taxonomy.priming_mask`).

**Guidance-signal contract.** The taxonymic mask is a guidance signal: it
biases which codebook rows a reduction may consult, given the current word
and grammar state, and it is read from the codebook's category and order
metadata, which is content. A reading of another modality, such as an image,
uses the same look: its request is over concepts and its where is that
modality's own places, so nothing of the pipeline changes with it.

---

## 5. Routing parser: SS-analysis vs CS-execution {#routing-parser}

The grammar runs through the signal router (`LanguageLayer`,
[Language.py](../bin/Language.py)); `SymbolSubSpace` owns it as
`self.languageLayer`. Conceptually the work splits in two:

- **SS-analysis** — `SymbolSubSpace.compose`
  ([Language.py](../bin/Language.py)) is the analysis stage: a soft
  superposition over the taxonymic codebook that selects, per-space, a
  **hard rule dict** `current_rules = {space_role: list[list[int]]}` — an
  outer per-space_role entry holding one inner rule-id list **per batch
  row** on the full-router path, or a single batch-shared inner list on
  the default-only path (`_default_compose_rules`, `_flatten_selected_rules`
  tolerate both shapes, plus the legacy flat `list[int]` per-space_role
  form). It chooses *which* reductions fire.
- **CS-execution** — actually applying the chosen reductions (lift,
  lower, union, intersection, swap, quantize, not) to the concept tensors
  runs CS-side in `ConceptualSpace.forward` and the WholeSpace
  stack-route path, with the per-space `SyntacticLayer` cursors
  ([Language.py](../bin/Language.py)) executing the unary $\pi$ /
  $\sigma$ folds on reverse. Only lift / lower / union / intersection
  consult the codebook (inverse-recommended); swap / quantize / not are
  tensor-only.

> **The split is a clean code boundary only on the default-only path.**
> When the grammar is *default-only* (every rule is
> the unary $\pi$ / $\sigma$ fold), `compose` emits `current_rules` from
> the grammar XML and runs **no** tensor reduction, and the per-space
> `SyntacticLayer.forward` / `reverse` cursors do the CS-side execution,
> a clean analysis/execution separation. On the **full-router**
> path, however, `LanguageLayer.compose` does **both**: it selects the
> rules *and* folds the slab tensorially through the op modules
> (`OperationSelectionLayer.forward` $\to$ `op(left, right)`),
> caching the root state. The per-space `SyntacticLayer` cursors are then
> **deliberately bypassed** on that path, guarded by
> `not _grammar_is_default_only`
> ([Language.py](../bin/Language.py), the `SyntacticLayer.forward`/
> `.reverse` guard), so that the reduction is
> not double-applied. In the full-router case the SS-analysis and
> CS-execution stages are therefore **co-located** inside
> `LanguageLayer.compose` rather than separated across modules.

`_grammar_is_default_only` is computed from the configured grammar at
`SymbolSubSpace.__init__` ([Language.py](../bin/Language.py)) and gates
both `compose` and `generate`.

---

## 7. Per-word router firing

The `<routerWireSerial>` knob ([model.xsd](../data/model.xsd)) gates
when the router fires on the serial path:

| Value | Behaviour |
|---|---|
| `per-word` | fire per word; boundary fire off |
| `boundary` | fire only at the sentence boundary |
| `both` | **(default)** per-word AND boundary both fire |
| `off` | neither fires |

The **per-word fire** is the C stage of the peer pipeline:
`LanguageSpace.compose` runs over the B-stage STM snapshot and its timestamped
result becomes visible to B two symbolic indices later. On the normal MPS
fullgraph it is part of the tensor `while_loop` and the serial grammar route
remains capture-clean. With `BASICMODEL_MPS_WORD_LOOP_FULLGRAPH=0`, the same C
stage runs in the static host scheduler. The **boundary fire**
(`BasicModel._chart_compose_at_C`, [Models.py](../bin/Models.py)) runs
iff `router_wire_serial in ('boundary', 'both')`.

---

## 8. Masked-word reconstruction via priming

Masked words enter the pipeline as **all-zeros** percept slots. On
reverse, the router fills the blank via a best-fit codebook walk biased
by the taxonymic prior, POS selection, and accumulated prediction — it
reconstructs the most plausible word for the slot given the grammar
context and the codebook geometry.

**Priming machinery.** The bias enters through `left_priming` /
`right_priming` in `Basis.lift` / `Basis.lower`
([Spaces.py](../bin/Spaces.py)), forwarded down to the inverse
recommender's `_row_weights` closure ([Layers.py](../bin/Layers.py),
nested in `Ops._binary_op_recommend`) where
each admitted codebook row is scaled by its taxonymic priming weight (the
$\bot$ / $\top$ sentinels pinned to $1.0$). Primed rows are preferred in
the argmax that selects the operand. `test/test_primed_reverse_hard_mask.py`
exercises this path.

**Tests.** The reverse roundtrip and reconstruction tests are
`test/test_stm_reverse_roundtrip_lift_lower.py`,
`test/test_stm_reverse_roundtrip_union_intersection.py`, and
`test/test_stm_recon_from_cleared_cache.py`.

---

## 9. Relative vs absolute end-states

An absolute sentence ends in one working slot: its verb phrase applied to its
subject fuses into one idea point. A generic subject or an operand that
references a relation makes the clause relative: it ends in three slots,
`[left, predicate, right]`, with native references and no fused point, and
the stack holds them newest-first as `[right, left, predicate]`
(`sentence_row_slots`). STOP becomes eligible only when the stack fits this
allowance; the close then compresses the kept reading into memory (Section
10). `NP -> S` keeps an embedded absolute point; `NP -> REF(S)` carries a
relative clause by reference. Each path's clause journal records these
endings, and its references stay local to the path until the paths are
compared. The close registers children before the entry that encloses them,
and registration gives embedded content no assertion authority. An absolute
enclosing clause can fuse only when all its operands have points: a relation is
a constraint between entries, not a region, so a point fused over a relation
reference would differ from its neighbours only by an arbitrary row code, and
coverage over it would measure nothing. Relativity therefore propagates upward.
A bare noun phrase is an idea whose implicit verb phrase is *occurs*.

The operation budget of Section 2 bounds the close:
`_stm_reduce_to_single_S` runs at most $2K$ closing rounds for STM capacity
$K$, capped by a positive `syntacticOrder`. The default budget completes the
reduction. A manually undersized cap can still leave an incomplete forest,
which is tagged incomplete and cannot publish a program or a memory entry.

At the close an `Ideas` entry keeps one signed trust from $-1$ to $1$: above
zero its idea is held true to that degree, below zero held false, and at zero
it lights nothing. Evidence on both lanes is written as two rows, one on each
lane, so both and neither stay distinct; an `Relations` relation keeps its two
lanes, `truth_plus` and `truth_minus`. A source's trust is not stored apart:
it sets the row's trust when the entry is written (Section 10, "Trust"), and
sentence content never selects its own trust. Luminosity reads idea entries
only. See
[Reasoning](Reasoning.md) for the relation readers and the declared `true`
thought operator.

---

## 10. LTM as the chain of STM end-states

`symbolSpace.ltm_store` is the one `Ideas` for all completed clauses, and its
relation stratum `Relations` is `ltm_store.parts`; there is no alternative backing
store. Storage alone does not certify that a described referent exists, and
production observations must provide their owned end state.
[Clause admission](../bin/ClauseRow.py),
[observation writer](../bin/Models.py).

STM and LTM differ in form and in life: STM is position-addressed, live to the
gradient and displaced by what arrives next; LTM is content-addressed,
detached and forgotten by activity. In use they are one chain: a recalled entry
lives in STM while it is active, working memory being the activated part of
long-term memory, and the kept close is the one writer from STM to LTM. A
composed idea enters LTM when its sentence ends; what was merely held is not
stored. Whether an entry stays is decided by its activity, which its surprise
sets when it is written and use raises, so encoding is broad, retention
selective, and there is no separate admission gate (Craik and Lockhart 1972;
Cowan 2001).

**Layout.** LTM is two tables, `Ideas` and `Relations`; everything else a store
holds is a cache, rebuilt from the columns and never saved, or named
auxiliary state such as the count, the clock and the forgetting counters
(each store's `columns`, `caches` and `auxiliary` in
[Memory.py](../bin/Memory.py)). An `Ideas` entry is one idea, and its
columns are one paired vector `[form | meaning]` in `slots[capacity, nDim]`,
whose form block's last four coordinates hold its time (`time`, read through
`entry_time`); its `trust`; its `referent`; its slots
(`episodic_concepts`, `episodic_values`); and its `activity`. Each column has
its reason: the time says when the row was written and names it; the trust is
how far the idea is held true; the referent is what the idea is of, one
optional reference to a concept or to another row by its time, written from
the reference the close selected and by a promotion, and empty for most
sentences; the slots are what the idea extends to (below); and the
activity decides whether the row stays (below). The idea is semantic memory
and the slots episodic memory ("Entry should be slot in
episodic memory ( the idea is semantic memory)"). An idea is an intension and
its slots its extension, and two ideas can have one extension: a kind of one
member and that member leave equal slots, and the referent tells them
apart. Recall, consolidation and coordinate observations all use `order_of_row`.
A live reference supplies its current order. Only a row without a pointer can use
the empty reference payload for an expression's order. With neither, the episodic
members determine the order, defaulting to zero for an empty entry. Loading an
old checkpoint drops the redundant order byte for every pointer. There is no
separate time or order column. Which rows are
truths is read from their trust, a row of nonzero trust being one. An `Relations`
row is two tagged references,
`refs[capacity, 2]` with `ref_kinds[capacity, 2]`: `OCCURRENCE` (an `Ideas`
row by its time), `SYMBOL` (a concept or word) or `RELATION` (another `Relations`
row); a zero tag marks an empty seat. The tags, never the integers'
magnitudes, decide traversal. A row has its two lanes, `truth_plus` and
`truth_minus`, and its `activity`, and no time of its own: its time is that
of the rows it references. It stores no type, no operator and no composed
value: if-then and temporal chaining, whole-part, definition and
type-token are told apart by what the references are, their tags and their
situations (`.when`, `.where`, symbol; `Relations.readings`).
A link from one kept idea to the next (`architecture.ideaTransitions`, off
by default) is such a row with a mark (`Relations.transition_rows`); `Relations.parts`
and `Relations.wholes` do not give it.
A row that references a row is read as `LTM2` (`Relations.stratum`). `Relations` has no
polarity column, so trust-derived evidence on a negative statement is written
with its two poles exchanged.

**Compression at the close** (`ClauseRows.write_clause`). The kept reading is
walked from its leaves. A sentence that is not a relation is one `Ideas` idea,
its value, whatever its operands: a sentence whose words are all known
concepts becomes one idea, its verb phrase applied to its subject, and so does
a sentence with an unresolved operand (a pending name, an unknown word
standing for itself, an open slot) or a verb over a completed relation. What
is unresolved is held in MTM while it is pending (Section 1, "What is
pending"), never stored as a chain. A relation, `part`, `whole` or `implies`
between two operands, is an `Relations` pair over its operands' entries, even when
both sides are known, and a relation whose operand is a relation is a chain
of pairs whose top row is the sentence. There is no separate sentence row.
Parse-only operations (surface markers, determiners that only select, order
operations) never become rows, and no row carries an operator. An idea's
referent names the identity it was composed over, where the close selected
one. A row whose unknowns later resolve is not rewritten: thought writes the
value to MTM and, when kept, an inference idea. Reading an entry into words
generates from its vector and the current grammar; a sentence's structure is
reconstructed from its vector, inexactly.

References name whole entries, never a part of one, and only entries written
earlier (or planned earlier in the same close), so the reference graph is
acyclic: a self or later reference fails, and protection from forgetting is
transitive. An occurrence handle is a row's time, not an identity: identity,
and a mention's reading as a name/value pair, live in MTM. Several references
may tie to one identity and share its value without unfolding into one
another, so a relation may refer to itself through a shared identity while
the references between stored entries stay acyclic; readers stop at a
repeated occurrence, and neither a cycle nor a binding grants evidence.
Admission
preflights clause dependencies and native concept capacity: an insufficient
store raises before publishing a child prefix, and nested readings reserve
their complete transaction. Embedded clauses are written at zero trust.

**Trust.** An `Ideas` row's trust is set when it is written and never changed
after; a relation's lanes can only rise, when it is asserted again.
A truth-store entry (`Models.store_truths`, or `provision_ltm` for a
configuration's own truths) is written at the trust it is given. A sentence
read in training is written at the model's trust (`<trust>`, set by
WikiOracle in the configuration it trains with) times the certainty of the
sentence's words. A sentence of a conversation is written at zero, so it
lights nothing and cannot certify its own referents. A kept thought is
written at what its premises give, the least on each lane. A relation takes
the same number on the lane of its sign.

**Time.** The model has one integer clock, and the clock's sinusoidal code
is made in one place and held on the model beside it, where every reader
reads it. A percept is given its `.when` at its creation, and the time is
composed into the concept with the rest of it. A concept is opaque: every
reader uses the composed intension as a whole, and none takes the time out
of it to make an age (Alec, 2026-12-11). The present is on proprioception's
record, which Attention reads through the field. The store writes no time
over a row: a row is the intension it was given, also where its write was
delayed (`Ideas._write_point`). A row is named by a count of the names the
store has issued, so the store's order is the order of its writes, and a
row is found by its name (`row_name`, `index_of_row`). A `Relations` row, a
definition written by `Interpret.define` included, has no time wires. An
identity's event history is ordered by its rows' names. There is no recall
by time: memory is read by content, and a temporal cue is matched through
the whole intension (`Ideas.recall_intension`). A node of STM keeps its own
time column, the clause's `.when`.

**Reading again.** A sentence read again is a new row: no write is matched to
an earlier one by its source, its document or its content, and no stored
trust changes. A reasserted relation joins its two poles with the stored ones
by maximum rather than appending a duplicate claim, and raises the relation's
activity.

**Retrieval.** There is no word index over memory and no index from a
concept to its rows. Retrieval by a word is
either a match by content or a lookup of the `Relations` rows that reference the
word's symbol (`Relations.rows_referencing(SYMBOL, word)`). A content read takes
the question's field of understanding, the set of active concepts its
operators leave when applied to its words' sets (for "red ball", what the
sets of red and of ball share): each operand's set gives one result over the
newest `ltmWindow` rows, matched against their slots in `Ideas` order by
order and never reduced across orders or across rows, and the question's
operators combine the results as they combine sets (`EpisodicMemory.matches`,
`relevance`, `ExtendedRecall.matches`). Both sides are concepts, never percept
codes: a question's set holds each active concept with its value, and a
row's slots hold each kept concept as one signed value whose size is its
certainty, on the lane of its sign. At each order, a row's result is the sum
over its slots of that order of the slot's value times the question's
value for that concept on the slot's lane, divided by the question's squared
length at that order, and at most one; only a row's largest slot for a
concept on a lane counts. The results of the orders are joined by the least,
as `intersection` joins them. Rows are ranked by that result, newer first
among ties; a row a read returns has its activity raised. Explicitly
addressed rows are read directly (`EntryRead.cued_rows`).

**One history.** `Ideas` and `Relations` are one history for the whole model: no
row records which stream wrote it, and the rows a batch of several streams
writes at one close enter the history in the order of their streams. A read
enters the stream that asked. No read is scoped to a document, and a
document has no row of its own. The working stores keep their batch axes:
STM, MTM, the expectation context and the policies hold one row per stream.
The legacy `get_stm_chain` adapter is a read view of the store's rows in time
order, not a separate writer. An internal thought or provisioned fact cannot
become an external predecessor through recency alone: the recent situation
(Section 11) admits only the rows its own stream's kept closes wrote, held by
reference.
[Prediction context](../bin/Layers.py),
[meaning roles](../bin/Meaning.py).

**Slots.** Every `Ideas` row has, beside its idea, a few slots, empty where
its idea has no extension: up to `episodicConcepts`, each one concept of the
row's moment with one signed value (for minus against), in one flat list
with no order axis (`episodic_concepts`, `episodic_values`). For an input
sentence they are taken from its field of understanding, whatever their
orders; for a kept thought, from its idea's extension, taken from its kept
tree or, where it has none, from its generate walk (`EpisodicMemory.select`,
`for_meaning`). Which concepts of the moment fill the slots is not settled:
not the most active ("Most active is clearly not useful;
perhaps least expected, or sentence dominant such as np, vp, ?"). Zero
readings are absent. No place or pole pair is stored; the row's time
supplies time. A close that writes only an `Relations` relation writes no slot,
and is counted. A recall matches the entry of concepts of the top of the STM
stack against the rows' slots and pushes the best row at the end of the
requesting stream's vine (`EntryRead.push_recalled`), one row a query, at the
row's own time; other streams are unchanged. A row a node of the tree holds is
left out. A slot's signed value $v$ stands for the pole pair
$(\max(v, 0), \max(-v, 0))$; the signed value belongs to these stored
references only. Forgetting carries the columns with their
rows. The slots are
the reading of their moment, not perceptual memory: a percept that had no concept
when it was seen leaves nothing, where a word stood is not kept, and `reverse`
returns the percepts that the concepts' definitions give at the recall. See
[Architecture](Architecture.md#episodic-and-semantic-memory-in-the-two-systems).

**Definitions.** `Interpret.define` makes a word and its object tied
concepts: each reads the other in the concept store, at a raised rung of its
ladder, by entries that are learned as any entries are; no `Relations` row is
written for it. A word read as its object is mapped at trust one, and so is
the object it reaches ("At one for now"). A word with several objects, or an
object with several words, has one tie per pair, and reading a defined word
again states nothing new. One derived index over the store's graph
(`Definitions.DefinitionIndex`) finds the word for a form or unit, a word's
objects and an object's words without scanning; it is rebuilt when the
store's entries change.

**Checkpoints.** Each store saves its declared columns and auxiliary state
through `state_dict`; caches are rebuilt and never saved, and nothing rides a
semantic sidecar. Loading validates before importing: an `Ideas` referent must
name a retained row or a concept, an `Relations` reference must name a live row
with no cycle and no duplicate pair, a trust or an activity must lie in its
range, and a column whose shape differs from the construction raises. An
older layout is converted only where it maps exactly: its evidence pair
becomes the signed trust, its activity starts at `activityDefault`, its
episodic record is flattened into the row's slots, a retained row's
selected reference becomes its referent and what its bindings held pending
moves to MTM, and every retired field it drops is named in a warning. A row
holding both trust lanes, or rows without unique times, are rejected before
any store is loaded. [Checkpoint migration](../bin/MemoryCheckpoint.py).

**Activity.** Every row of either store has one activity, a number from 0 to
1 that says how much the row is in use (`MemoryActivity`). A write sets it
to `activityDefault` (0.5): no sentence is estimated (Section 11), so the
kept close gives no surprise to set it from. An access adds `activityStep` (0.1): a row that recall
returns, a relation read as evidence, a pair written again; a read on a path
counts only if that path is kept. A pass of forgetting multiplies every
activity below one by `activityDecay` (0.9). For example, a row written at
0.5 and returned twice by recall stands at 0.7, and after three passes with
no read it stands at about 0.51. An activity of one is never lowered and its
row never dropped. An `Ideas` row not yet promoted whose activity reaches
`activityPromotion` (0.9) is promoted: its idea becomes a concept
(`MemoryConsolidation.consolidate`), which keeps the idea as the row holds it, the new
concept is written as the row's referent, and the row's activity is set to
one. The concept's order is its
referent's where the row had one, and one above the greatest order among its
slots' concepts where it had none.

**Forgetting.** LTM forgets in Sleep and nowhere else (`BasicModel.sleep`,
`Forgetting.sleep_pass`); the pass never runs inside an open sentence. It
decays every activity as above. Where occupancy has reached `forgetHighWater`
(90%), or an earlier pass fell short, it drops the rows of least activity,
ties to the older row, down to `forgetLowWater` (70%), so the same state
always deletes the same rows. Use, not isolation, decides: an isolated row may stay because it
is used, and a sentence its context already predicted was written with
little surprise and goes first unless it is read. Forgetting never merges
near-duplicate entries.

An idea goes only when nothing refers to it. A whole's reference to each
of its parts is counted and goes with the whole. A pass drops a remembered
sentence whole: its head with everything under it. Kept whatever their activity: the rows another row names as
its referent, the ends of a relation that reaches outside the store or that
another relation names, and the live roots, the rows held by the last
understanding, the thought history and the expectation context
(`Forgetting.sleep_pass`). Deleted entries are compacted out of the
fixed-capacity store rather than left as dead slots behind a live mask
(`Ideas.compact_rows`): every reference already holds an entry's time, so
compaction gathers the survivors in time order, no reader needs a live mask,
and MTM releases what it held pending for a removed row. The relation
stratum has its own pass (`forget_parts`) in the same sleep with the same
water marks, and rows that other relations reference are kept.

The pass reports its cut-off, the counts before and after, the protected
count and whether the target was reached, and its counters round-trip with
tensor state. Protected roots can keep it from reaching the
target, and the store can fill before the next sleep; both stay
visible rather than bypassing protections.

Concept reclamation is separate: at maximum preallocation, after all streams
close, erase unreferenced exact redundancies, smallest meaning first,
while retaining a representative. Unused mints with no definition, reference,
posting or sparse placement can also be reclaimed, without requiring them
to match each other. Smallness cannot erase a referenced or defined concept.
Distinct individuals are not merged by
matching descriptions. Unreferenced zero-relevance identity/change columns can
also be pruned. A freed physical seat receives a fresh monotonic identity and
cleared moments; no retired handle can denote its replacement.

Storage does not establish existence. Existence is read from rows of nonzero
trust, so a conversation's rows, written at zero, support nothing, and model
activation alone cannot establish a degree. See
[Existence evidence](ExistenceEvidence.md).

---
## 11. The recent situation

No sentence is estimated from the sentences before it, and no close is
taken as a target. The shared `ActivationPredictor` of
`SymbolExpectation` is read only within a sentence, by the word read and the
field read during the read. What carries from one sentence to the next is
each stream's recent situation. At a kept close each row the close wrote is
admitted to it by its address, with the symbols and activations the close
gave it (`SymbolExpectation.include_occurrence`), up to a window of eight. A
frame read from the situation carries one point, an idea's vector or the
head of a sentence stored as a relation chain (`SituationFrame.from_row`);
the stored row keeps both tagged endpoints for a relational read. Its
readers are the word read's context (`WordExpectation`), the candidate frames
and event cases of the sentence's reference bank
(`BasicModel._sentence_reference_bank`), thought's accessible individuals
(`ThoughtLTMCapability.bind_reference`) and the context records of selected
thought. Composition does not search LTM for an identity: `bind` reads the
situation's rows as the bank stages them before the loop (Section 1, "MTM in
the compose window"). Clearing the
situation removes that cross-sentence carrier. Word provenance remains the
current sentence's own reconstruction record when its subject refers to an
earlier occurrence.

## 13. Interaction LTM and the What stack

Beside the chain of STM end-states (Section 10), `WhatInteractionMemory`
keeps a per-row chronological sequence of **interaction slots** for the What
loop.
Each slot (`What.LTMSlot`) has two independently optional halves:

| Slot | Operation | Stack effect |
|---|---|---|
| `(input, —)` | OPEN | pushes an unanswered question |
| `(input, output)` | COMPLETE | no change |
| `(—, output)` | CLOSE | pops the most recent unanswered input (LIFO) |

The stack is the *imbalance* of the sequence: **parity** means no unmatched
input-only slot. There is no frame object and no in-place edit of an
opening slot; a later output-only slot closes it. The API on the layer
(`bin/Layers.py`):

- `append_what_slot(slot, b)` — validates (an empty slot and an unmatched
  close are rejected; closure pressure must not decrease while questions
  are open), detaches both halves from the live graph, appends the
  chronological record with its grammar trace, and trims only *balanced*
  prefixes when `ltmCapacity` is exceeded (an open question is never
  evicted).
- `get_what_slots` / `open_what_slots` / `what_open_depth` /
  `what_at_parity` — read-only views, oldest first.
- `what_context(question, b)` — the target-free chooser context: the
  question's coordinates, the input / output presence masks and
  representations, the open depth, parity, and the current closure
  pressure. `Model._what_grammar_context` folds it into the 29-dim vector
  the grammar chooser's `what_projection` consumes.
- Row hard resets clear the row's slots and its pressure; soft resets do
  not.

The output half always records the response the model actually produced,
never the desired `Data` answer.

SymbolSpace always owns exactly one `Layers.WhatInteractionMemory`, available
as `SymbolSubSpace.what_memory`. `Model._what_memory()` returns this owner.
Expectation has no interaction-memory copy or delegate API. Provisioning
resets the What episode at its hard interaction boundary; suspending external
expectation does not preserve that episode. The **episode credit boundary**
is explicit: an episode ends with `end_what_episode(b, detach=True)`; under
`<whatThinkingDetach>episode` the values appended inside an episode stay
live on the autograd graph until `end` (called after the optimizer step),
so a root answer loss can reach states created at earlier iterations;
under the default `slot` every value is detached at append. `what_context()`
also exposes `open_question` (the newest unanswered input) and
`latest_output` for the resolve step.

`Model.think` understands once and resolves through the ordinary thought
controller, which records its nested questions and typed returns on this
same memory as levelled thought records (see "Thought and query reads"
below); a row whose history that controller owns appends no What slot. The
slot rules above still govern the What records: append-only, an opening
never edited, and an output that is the model's own.

---

## See also

- [Spaces.md](Spaces.md): ConceptualSpace as STM container; the
  `ShortTermMemory` API; Sigma / Pi ownership.
- [Architecture.md](Architecture.md): modes of operation (serial /
  parallel); the per-word operational flow; whole paths.
- [Language.md](Language.md): the signal router, `compose` / `generate`,
  GrammarLayer reductions.
- [Mereology.md](Mereology.md): parthood as shared size;
  the relations the relative predicates draw on.
- [Reasoning.md](Reasoning.md), [Logic.md](Logic.md): the truth surfaces
  and tetralemma trust.
- [ExpectationRetention.md](ExpectationRetention.md): the shared
  predictor and `expect`.
- [Params.md](Params.md): `<stmCapacity>`, `<mtmPrepend>`,
  `<routerWireSerial>`, `<ltmCapacity>`, `<episodicConcepts>` and the
  forgetting settings.

## Slot provenance for the fold ladder

Beside its chunks, the STM keeps one fixed-shape provenance slab
`_wholes` `[B, capacity, 3]` of longs, newest at slot 0 like the buffer:
per slot the index of the coarser analysis whole (the word) the unit
belongs to, the unit's loop position and the clause whole's index; `-1`
means none (a fold across wholes has no whole and is no single unit).
The slab is CS-owned sentence state exactly like the reference slabs: the
compiled word loop carries it through `torch.while_loop` beside the STM
chunk tensors (fullgraph), and the only mutation paths are the pure
primitives `ShortTermMemory.functional_wholes_push` (masked slot-0 push),
`functional_wholes_reduce` (a top-2 fold keeps a whole or clause only when
both operands shared it) and `functional_wholes_reset` (a sentence
boundary); the eager methods `note_whole_masked`, `note_reduce_wholes`
and `same_whole_rows` wrap them.  `same_whole` / `shared_whole` /
`newest_units` are the tensor reads.

The reduce step (eager and compiled alike) turns the slab into the
grammar's `chunk` licensing: `_chunk_structural_prior` is a `[B, 1, R]`
additive logit, the learned `chunk_prior` on a pair the tiling places in
one whole (word or clause) and `-1e4` elsewhere, handed to the Language
chooser as `op_prior`.  After the fold, `_chunk_reduce_provenance`
appends a chosen chunk of two units with concept ids to the
ConceptualSpace's fixed proposal slab (`[B, 32, 3]` plus a count, also
loop-carried), looks the pair up in the admitted phrase-row table
(`chunk_row_table`, `[64, 3]`) and, when admitted, references the phrase's
row at the folded slot (`apply_phrase_rows`). `ConceptualSpace.Reset`
drains the proposal slab into the host counts that admit phrases.

Committing live state under the compiler: every STM
property setter (`_buffer`, `_depth`, the order and reference slabs,
`_wholes`) goes through `ShortTermMemory._assign_live`, which copies in
place when compiling and the shapes match. With a `torch.while_loop` in
the graph, dynamo (torch 2.14 nightly) drops a later attribute
*assignment* of an attribute assigned earlier in the same graph (the
per-forward seed in `_per_word_prelude`), so the sentence reduce and the
reconstruction loss after the word loop read the empty seed; an in-place
copy is tracked and keeps the gradient. Eager execution keeps the plain
assignment. Anything an eager consumer reads after a compiled call is an
explicit output of `_forward_with_compiled_sentence_state`, never an
attribute escape.

## Thought and query reads

What thought and the query operators read from these stores is specified in
their own documents; the memory side is this.

- The interaction memory admits ordinary `ThoughtRecord` values with explicit
  level and termination transitions beside the What slots, and the one
  thought controller records its nested questions and typed returns there.
  Its attended context uses row-owned STM and history, the recent discourse
  chain and frames brought into STM by cued `what`, under one work allowance.
  It never reads a recent slice of the LTM store, and there is no per-role
  leaf-code index (Section 10, "Retrieval"). Capacity retains active contexts
  and referenced occurrences, and the structural sidecar persists detached
  copies and validates replay on restore. See
  [Thought history](ThoughtHistory.md) and
  [SelectedMeaning](SelectedMeaning.md).
- Durable `Ideas` occurrence reads detach their content; row-owned thought
  references preserve live episode meanings. A query operand that is a
  complete description references existing occurrences, and forming a
  candidate cannot create one ([Query contracts](QueryContracts.md)).
- Conceptual-taxonomy queries capture a bounded view of the native reference
  records. The view owns no durable state and is rebuilt after restore
  ([TaxonomyQueries](TaxonomyQueries.md)).
- Permission to run a checked query on a row derives from the requested
  `Understanding`'s owned sentence programs, not from mutable STM staging
  ([Query phases](QueryPhases.md)).
- No row is withdrawn. Forgetting keeps the rows the ordinary thought
  history reaches, and a retained row keeps its time, content and trust
  ([nested retention](NestedRetention.md)).

## Trust and addressing in the chunks

The chunk field `chunk_truth [B, C, 2]` holds the for and against lanes of
each chunk's content: a recalled entry's trust on the lane of its sign, the registered sentence's own
ideas at `(1, 0)`, a derivation's pair, a question chunk at `(0, 0)`. Thought
operands and results name a chunk by its `.when` stamp through
`STMChunks.locate(..., band=WHEN)` (exact match, $-1$ when absent; a duplicate
occupied stamp raises in `ThoughtChunks`); a thought chunk has no place, its
`.where` band being $-1$. The episode's focus is a node pushed at the end of
the vine, and it stays on the tree until the tree is cleared. The chunk's pair is the working copy the operators
read; the thought record keeps the pair in the history
(`ThoughtRecord.support_true`, `support_false`), and its address is the chunk's
stamp, which replay resolves the same way. A derivation's pair is the path
minimum over premise $p$, match support $m^+$ (1 for a direct identity) and
rule $r$, $(\min(p^+, m^+, r^+), \min(p^+, m^+, r^-))$, recomputed on replay.
A new thought idea is pushed at the end of the vine like any arrival, and a
thought that finds every node of the tree held raises. A snapshot's restore (`ThoughtSnapshot.restore`) restores the active stream count
with the fixed buffers. See [Architecture](Architecture.md), "Retained
grammatical occurrences".

## Memory module and thought stamps

The live `ShortTermMemory` owner lives in [Memory.py](../bin/Memory.py),
beside the `STMChunks` namespace, `MediumTermMemory`, `LongTermMemory` (`Ideas`), and `Relations`;
`MemoryStore` shares only tensor snapshot copying, and Layers.py owns the
other layers and `Ops`. The kept close retains STM, commits MTM and writes
LTM. The short-lived working stores reuse the canonical classes: working `Ideas` (`address_domain='stm-v1', working=True`)
keeps its values live, names its rows locally and expires instead of persisting, and its `.parts` is a `Relations` stratum whose rows
expire. A working `Ideas` store belongs to one stream. Its owner indexes the stores by
stream and path (each path's `IdeaStack`, beside its tree), by stream (the
recent store) or by stream and chunk (thought stores).

A new thought idea takes a tick of the one model clock that sentences use
("One clock"), on the same ladder; reads and updates keep
its stamp, and a snapshot's restore puts the clock back. Nothing else puts it back:
each tick also passes the last row's time in `Ideas`, so a stamp is unique
across epochs as well as within one. Clearing STM at the epoch reset still
expires each thought store together with its view records, and an old
external view raises. See
[Architecture](Architecture.md), "When" under "One where, one when, many
whats".

### Thought content growth within the sentence bound

The number of focus chunks stays fixed. A chunk's shared working `Ideas`/`Relations` content
store begins with `4 * stmCapacity` rows and grows only when its full typed
meaning needs more. The exact row requirement is the sum of one
head plus the occupied roles of each constituent; its pair links need one
fewer seat. The maximum, fixed at model construction, is `4 * (W + O)`, using
the sentence's existing W leaves and O operator seats; overflow beyond that
ceiling is an error. The bound holds because every input meaning is a leaf or
an operator and needs one head and at most three occupied role rows; O is the
sentence's operation bound, $3W + 2\,\mathit{stmCapacity}$. Allocating the
maximum in every stream and chunk up front would cost far more memory than
thoughts use, so a store grows only to the exact count its current thought
needs, and its contents are never truncated. Reconstructing these transient
buffers preserves the store owner; replacing a thought invalidates its old
view, and a snapshot's restore restores the saved owner generation and content
size. Standalone stores without a sentence owner retain their original
construction bound.
