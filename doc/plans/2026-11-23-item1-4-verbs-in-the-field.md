# Item 1.4: verbs in the field of concepts, and episodic memory as percepts

*Claude, 2026-11-23. A design for Alec, begun at his word. It has no text
for Codex: nothing here is built before items 1.6 and 1.5, and the open
questions of §9 come first. Sections 1 and 4 are Alec's; the rest is
Claude's reading and proposal, and says so.*

## 1. Alec's words

Opening it (2026-11-23):

> I would like to revisit verbs, specifically with respect to how nouns and
> verbs might manifest in extension. We currently have them as matrix
> operators that do modification, but I am wondering about an earlier model
> that we had, where they were basically learned on temporal differences
> between nouns. So after we learn a set of nouns as an extension, and we
> have an intension for those which is the types over them, we learn verbs
> in both cases. The intension is currently the matrix multiply, but there
> is no extension: the verbs are not learned from direct observation, and I
> think that is the failing that we need to address, because it would take
> care of the extension of a verb.
>
> So if verbs were the categorization of differences on nouns, i.e. a set of
> learned operations over all transformations of objects, how best to
> shoehorn that into the current architecture? and if we solve that, then is
> our current intension the correct one, or should we just run a single noun
> through the learned algorithm over verbs to apply that transform, and that
> is its intension (applied to a point)?

Of Claude's first answer: "I think the direction is good also, although it
means collapsing the four forms of operators back to two, and building
higher-order verb classes." And:

> One thing that it points to is that just as LTM slots may reference a noun
> or verb in their epistemic memories, we can use indices those slots (or a
> content match) to determine which memories are collected into nouns; so
> perhaps we can store basic percepts on LTM to train the pi-not-sigma to
> recognize nouns even after the fact. Then training verbs would be
> analogous, because the differences are present there.

Then, deciding and setting the task:

> Episodic memory should be percepts: we can restimulate the concepts from
> them anyway.
>
> You can begin to write a spec 1.4, lets actually get things working as
> spec'd in 1.6 and quickly in 1.5 before we have more churn.
>
> Before you remove the four forms, we need to figure out how verbs map onto
> the existing field of concepts. So a point of knowing can be in an
> arbitrary location in conceptual space, but my thesis is that knowing in
> parallel is implemented by lighting up a set of existing concepts. For
> nouns, the parts of those nouns are lit to the same degree, and the whole
> to the fractional degree of participation. For verbs, we are now able to
> light up parts of verbs in the sense of events, and running has an
> extension on the set of observations of running.
>
> If we have that, then the parallel knowing becomes possible in the first
> "wisdom" pass, but we have the operators necessary to produce a
> representative point within that field that may not even be a part of that
> field.
>
> If you agree with this AND you think that we can implement it without
> causing lots of churn to the other operators, lets mark it as 1.65.
> Otherwise, please write it as 1.45, to be done after 1.6 and 1.5

## 2. Where it is placed, and why

**Item 1.4, after items 1.6 and 1.5.** Claude first numbered it 1.45, by
the rule at the end of §1; Alec then: "please rename 1.45 to 1.4". His
words in §1 and §5.8 keep the number they were said with.

Claude agrees with the thesis, and by the test Alec set the item passes:
the mapping of §5 changes no operator. It is placed after 1.6 all the same,
for a reason the test does not name:

- *A change can be observed only where an object has a state the model
  perceives.* With text alone, what stands before and after a verb is two
  sentences about one identity. Their percepts are the letters of two
  sentences, not two states of a thing. So before item 1.6 there is nothing
  to observe a change *of*: the extension of a verb would again be made of
  what was said, which is what `VerbLearning` reads today (§3). The felt
  world of item 1.6 (an object with an intensity at a place) is the first
  thing in the model that can be seen at one time and seen changed at the
  next.
- *It changes what LTM keeps and what the open field holds.* Both were
  rebuilt in item 1.7 (the looks, the chain in LTM, `ReadingMemory`, whose
  removal Codex is asked to explore, sigma-pi §23.8). Building on them
  before they have been used by 1.6 is the churn Alec means to avoid.
- *Replaying memory multiplies the passes*, which is item 1.5's matter.

Nothing of item 1.6 or 1.5 waits on this item. Item 1.6's documents
already hold moments in succession and frames of motion (its design
§14.1 and §14.2: `displaced`, `event`, `approaches`, `recedes`). What a
sentence there says of a movement is taught in 1.6 by the verb as it is
built today; this item is what lets the change between two of those
images be observed. So item 1.6 should keep its successive images as they
are designed, and nothing more is asked of it.

## 3. What exists (read in the source at `47b4192fe5`)

*The verb's intension.* A verb acts on a noun phrase coordinate by
coordinate in the chart, as a gain and a shift:
`Language.apply_verb` gives `unchart(e^w * chart(NP) + s)`, with `w` and `s`
read from the verb word's code by a learned readout (`_verb_spec`,
`_verb_shift`), in a basis per verb group (`MeaningKernels.VerbGroups`).
`unapply_verb` is its exact inverse given the verb. The modifier uses the
same transform (`_modifier_log_gain`, `_modifier_shift`).

*What teaches it.* `VerbLearning.observe` takes an identity's state before
the verb (`event.before`, an MTM event) and its next occurrence after, and
trains the readout on the error between the action's prediction and the
state after, in the chart (`MeaningAction.teacher`). Three limits:

- It runs only where a verb word is present (`event.verb_meaning`).
- The teacher skips every coordinate where the state before or the state
  after is zero (`defined = before.ne(0) & observed.ne(0)`). "The water
  froze. It became ice" with ice not there before teaches the gain nothing
  on ice.
- The difference is used once as a target and is kept nowhere. There is no
  concept of the change, no set of changes, no type over them.

The third is the missing extension Alec names.

*What LTM keeps of a moment.* An LTM0 row holds `episodicConcepts` (4)
references to concepts, each with one signed value
(`episodic_concepts`, `episodic_values`; `EpisodicMemory.select`: "the
strongest field readings, over all orders, in one fixed list"). It holds no
percept and no place. This is Alec's change of 2026-11-11 from percepts to
concepts.

*What the basic Pi reads.* Each occurrence in the bank is a row of
`.what`, `.where` and `.when` wires in two lanes
(`BasicPercepts`: `table [B, occurrences, width + where + when, 2]`). Each
row of the first Pi keeps its own entries on the `.where` and on the
`.when` wires (`where_entries`, `when_entries`, four wires each), and the
row's reading of an occurrence is the product of its match on both
(`field_factor(w, where) * field_factor(t, when)`). So the first Pi already
reads `.when` as it reads `.where`.

*How a row comes to be.* Nothing becomes a Pi row on its first reading; MTM
nominates rows on recurrence (`FamiliarTier.promote_candidates`, rules 20
to 22 of sigma-pi §19.10).

*How the field is lit.* `ConceptSpread.spread`: "up once by the fan, then
down once by the share, each joined as the product on complements".

*The clock.* One tick is one sentence; the present's code is the one
`.when` of everything read in that sentence.

## 4. Decided by Alec

1. **Episodic memory holds percepts.** "Episodic memory should be percepts:
   we can restimulate the concepts from them anyway." This replaces the
   change of 2026-11-11 (an entry of order-zero concepts).
2. **The four forms of the operators stay** until it is worked out how
   verbs map onto the existing field of concepts. Nothing in this item
   removes or merges an operator.
3. **The thesis.** Knowing in parallel is lighting a set of existing
   concepts. For a noun, its parts are lit to the same degree and its whole
   to the fractional degree of participation. For a verb, its parts are
   events: "running has an extension on the set of observations of
   running". The first pass, with attention wide open, then knows verbs in
   parallel as it knows nouns. The operators produce a representative point
   in that field, which need not be a part of the field.
4. **Order of work.** Items 1.6 and 1.5 first, working as specified.

## 5. The mapping proposed (Claude)

### 5.1 A noun in the field, as built

A noun's concept is a row whose members are its parts. Lit from below, the
whole receives from each part by the fan (its fractional participation);
lit from above, the parts receive by the share. This is §4's point 3 for
nouns, and it is what `ConceptSpread.spread` computes. Nothing is proposed
here.

### 5.2 An event is a whole over `.when`, by the same layers

A word is a whole whose parts lie at several places: the first Pi joins
them across `.where`. An event is a whole whose parts lie at two times: the
same Pi can join them across `.when`. Nothing is subtracted.

- *Gained:* the Pi of what is there after and the Not of it before.
- *Lost:* the Pi of what was there before and the Not of it after.
- *Kept:* the Pi of it before and after.
- *A verb class:* the Sigma over events that share what is gained and lost,
  whatever the thing that changed.

This is the Pi-Not-Sigma of every order (rule 29), read across time where a
noun's is read across place. It answers the case the gain cannot: ice that
was not there before is "ice after, and not ice before", which needs no
state before to scale.

Claude's first answer proposed keeping the change as a difference taken in
the chart. That is withdrawn in favour of this: the difference would have
been a new operation and a new kind of code, and this is neither.

### 5.3 Where the state before comes from

From episodic memory, as percepts (§4, 1; §6). At the opening of a
presentation, the percepts last stored for what is present are recalled
into the open field beside the present ones, each with its own `.when`. The
field then holds one thing at two times, and the one pass with attention
wide open reads both.

### 5.4 How a verb is lit

- *By observation:* an event's row is lit by its members, the states before
  and after, as a word's row is lit by its letters. The verb class is lit
  from below by the fan, to the degree the event is one of its kind.
- *By the word:* a verb word names its class as a noun names its object
  (item 1.6's tie of word to object). Lit from above, the class lights its
  events by the share: "running" lights the observations of running.

Both are `ConceptSpread.spread` as built. The first pass therefore knows a
verb in parallel in the same sense as a noun, which is the thesis.

### 5.5 The representative point

Unchanged. `verb` and `change` go on producing the phrase's point from the
verb word's code and the noun phrase's point, and that point may lie
outside the field. Whether the readout (`_verb_spec`, `_verb_shift`) can
then be read off the verb class's own row, and whether the four forms
reduce to two, is asked only after §5.2 to §5.4 are measured. It is not in
this item's build.

### 5.6 Higher-order verb classes

A verb class is one order above the events it collects, as a kind is above
its members; classes of classes (motion, change of state) are one order
above that. They are rows nominated on recurrence like any other. They
would take the place of the separately fitted bases of
`MeaningKernels.VerbGroups`, but only when §5.5's question is taken up.

### 5.7 Alec: supply the change in conceptual activity as an input (raised 2026-11-23, not decided)

Alec, after reading §5: "Another point on the temporal difference thing: we
do not have good exposure of that difference to the conceptual hierarchy. I
wonder if we and supply "the change in conceptual activity over two
observations" as input to the network, and allow that to train verbs more
directly?"

Claude's reading: this is better than §5.2 and should replace it if Alec
decides for it. §5.2 takes the difference among percepts, by rows of the
first Pi that span two times. His takes it among concepts and hands it to
the hierarchy as an input.

*What it would be.* Beside each concept's activity, a second input: how
that activity changed since the last observation of the same thing. A
concept is one signed value kept as two lanes, and so is its change: what
rose on the for lane (gained), what fell on the against lane (lost). The
Pi above then reads twice as many inputs, activity and change. A row over
the change inputs is a verb class; a row over activity is a kind, as now; a
row over both is a thing doing something.

*Why it is better than §5.2.*

- It is a difference "between nouns", which is what §1 asks for. Ice
  gained and water lost is the same change whatever percepts showed it, so
  the class is general across objects from the start. A conjunction of
  percepts across two times is tied to those percepts.
- Earlier and later are in the sign. §9's question 2 (an event independent
  of the tick) goes away, and no row need span two times.
- The exposure is direct, and the gradient of a verb's row reaches the
  concept activities it is a change of, so teaching verbs also teaches the
  recognition of what changed.
- A verb class's row then lists what the verb gains and loses. That list is
  the transform itself: applied to a noun's point it gives the point after.
  So the extension (the row over observed changes) and the intension (the
  row applied to a point) are one object. This is the bridge §5.5 leaves
  for later, and it is the answer to §1's last question in Alec's own
  terms; it stays for later all the same (§4, 2).

*What it costs.* One computed input. It is not learned and no rule reads
it; it is of the kind an eye supplies (cells that answer a change beside
cells that answer what is there). Pi rows are nominated and sparse, so the
doubling is of indices, not of a dense matrix.

*Three things it needs settled.*

1. *The change of what.* Of one thing between its two observations, not of
   the whole field between two sentences: otherwise every new sentence
   reads as everything lost and everything gained. In the felt world the
   concepts of order zero hold their place, so the change is taken place by
   place, and a thing that moved is lost at one place and gained at
   another. With text it is the change of an identity's state as MTM holds
   it.
2. *Not said is not lost.* With text, a sentence that does not mention a
   property has not removed it. Lost must be evidence against that rose,
   not evidence for that is absent, which is what the two lanes are for. In
   the felt world an absence is perceived, so there the difference is plain.
3. *The form of the difference.* The product "now and not before" is what
   the layers compute elsewhere, but for a value that stays at 0.6 it gives
   0.24 gained and 0.24 lost, a change where there is none. The difference
   cut off at zero (what rose, and separately what fell) is zero when
   nothing changed. Claude proposes the second, for values of degree.

### 5.8 Alec: the last activation's basic percepts as a second field (2026-11-23; his direction, Claude agrees)

Alec: "I think this TD proposal (1.45) is important for animal cognition in
particular; sequence learning will get baked in without trouble or
artificial mechanism." And of §5.7's first point (the change of what):

> We can also just present "basic percepts from the last activation", so a
> lag-1 over basic percepts (do we need it at symbols?). Then we wouldn't
> have to compute a difference, and if we do it at/after the not layer,
> concepts can weight the delayed version appropriately. But I guess the
> problem with that is that we want (for animal cognition) the full
> pi-not-sigma to operate on the current and delayed perceptual fields so
> that it can focus on one or the other or both of them. Agree?

Of §5.7's second point (not said is not lost): "OK". Of its third (the form
of the difference): "I think this changes based on 1."

**Claude agrees: the delayed field goes in at the bottom, before the Pi,
and the whole Pi-Not-Sigma reads both fields.** This takes the place of
§5.2's rows over two `.when` and of §5.7's computed difference; nothing is
subtracted by us and no new operation is made.

*Why before the Pi and not at or after the Not.*

- Put in after the Not, the delayed values reach only the Sigma. The Sigma
  can then weigh "now" against "before" as values, and no row can join a
  thing now with another thing before. A sequence ("A, then B") and a
  movement (lost here, gained there) are such joins.
- Put in before the Pi, every part of the structure has both fields: the Pi
  joins across them, the Not denies either, the Sigma weighs both. What the
  other placement offers is still there, as the Sigma's part.
- Attention then has the two fields to choose between, which is "focus on
  one or the other or both".

*What the layers can then form, with nothing told to them.*

- "A before, and B now": a sequence of two. This is the sequence learning
  that comes with it, and it needs no grammar, so an animal model has it.
- "There now, and not there before": gained. The reverse: lost. Both: kept.
- For a value of degree, the Sigma's signed sum of now and the denied
  before: how much it rose or fell. So §5.7's third point (which form of
  difference) is no longer ours to choose: the product serves kinds and the
  signed sum serves degree, and each is learned where it is of use.
- §5.7's first point is met place by place: the two fields share `.where`,
  so a row joins what is at one place now with what was there before.

*"do we need it at symbols?"* Not for change, and not for a sequence of
two; the basic percepts are enough, and that is the animal case. A lag at
the symbols as well would give each order its own step of memory, so that a
sequence of three is told from another that shares its middle (A B C from
D B E) without going to LTM. Claude proposes the basic percepts alone
first, and the symbols only if a measure asks for them; the LTM1 chain
(sigma-pi §19.146) already links longer runs.

*What it ties together.*

- *Episodic memory as percepts* (§4, 1; §6). The delayed field is the
  newest such memory, kept present. A recalled memory is presented in the
  same field, so a change or a sequence can be learned from two recalled
  moments, which is "after the fact" (§7).
- *The last look.* In item 1.7 the request is given the place of the last
  look by a side input (`Memory.ModelState`, `RequestRead.state_weight`).
  If one activation is one look, the last look's percepts with their
  `.where` are in the delayed field, where the request can read them as it
  reads anything else. Whether the side input can then go is to be measured,
  not assumed.

*Two cautions, both to measure before anything is built on it.*

1. No Not entry has yet been formed in a corpus run: Codex's counts in
   sigma-pi §23.7 are zero at every order. "Now and not before" rests on
   the one part of the structure that has not been seen to learn.
2. The bank doubles. The Pi's rows are sparse and nominated, so the cost is
   in the looks and the salience, which is item 1.5's matter.

### 5.9 Alec: one activation is a sentence (2026-11-23, decided)

Asked whether one activation is a look (a scene in the felt world) or a
whole sentence, Alec: "A sentence".

What follows, Claude's reading:

- The delayed field is the basic percepts of the sentence before. This is
  the model's clock as built: one tick is one sentence (§3), so the delayed
  field is one tick back.
- In the felt world a sentence comes with its scene, so the two fields are
  the scene before and the scene now, and a change of a thing is read
  between them place by place.
- With text, the two fields are the letters of two sentences. What is
  learned across them is what follows what from sentence to sentence, and
  the change of a thing said in one and then in the next ("the cat runs.
  the cat is tired."), which is the lesson `doc/Training.md` already gives
  for verbs.
- The order of words within a sentence is not learned by this. It stays
  with the looks. So the tie to the last look in §5.8 does not hold: the
  side input of item 1.7 (`Memory.ModelState`) is untouched by this item.
- "A sequence of two" in §5.8 is of two sentences, or two scenes.

## 6. Episodic memory as percepts (Claude's proposal for Alec's decision)

- *The entry.* A fixed number of the open field's basic percepts, each as
  its row in the percept store, its `.where` and one signed value. The
  `.when` is the row's own stamp. A percept is a row number, not a code, so
  the entry stays small. The number is a key of `data/model.xml` beside
  `episodicConcepts`, which it replaces.
- *Restimulation.* Recalling an entry presents its percepts as an open
  field and runs the one pass up. The concepts are what that pass lights
  now, not what it lit then: a noun learned since is recognized in an old
  memory. That is "even after the fact".
- *What changes for recall.* Today a cue is matched against an entry's
  concept references (`EpisodicMemory.matches`). With percepts in the
  entry, either the cue is carried down to percepts and matched there, or
  the candidates are restimulated and matched as concepts. The first is one
  matrix product over LTM0, which is what LTM0 was shaped for; the second
  is a pass per candidate. Claude proposes the first, and restimulation
  only of what is recalled.
- *What it costs.* Every reader of `episodic_concepts` and
  `episodic_values` changes (`EpisodicMemory.select`, `stage`, `write`,
  `matches`, `query`, `for_meaning`, `tree_entry`, `entry_set`,
  `held_rows`, `stm_key`, and the looks of a model with no grammar). No
  operator does.

## 7. Collecting memories into a noun, and into a verb, after the fact

- *By index.* The entries that reference one identity are that identity's
  occurrences. Offered again to MTM's count of recurrence, they nominate
  rows over a longer span than MTM holds. No new cost.
- *By content.* A match finds memories that were not tied at the time. As
  built the match decides by a bar, and the corpus count of sigma-pi §23.7
  shows the trouble with a bar: at 0.7 it joined 110 unequal collections,
  and at 1.0 it identified nothing beyond exact matches. So content is used
  only to nominate, by graded evidence summed over recurrences, and never
  to identify on one match.
- *Verbs.* Two entries of one identity at successive times, recalled
  together, are an event's two states. The LTM1 chain gives "next"
  (sigma-pi §19.146). What must be durable is the identity's state at each
  occurrence, as percepts; an entry of a sentence's strongest readings is
  not that, since a reading that drops out of a short list would be read as
  a loss.

## 8. What would show it (to be measured from input to output)

Each on the felt world of item 1.6, whose documents hold successive images:

1. *A change is observed with no verb word.* The same object in two scenes
   with one intensity changed, presented without a sentence, several times:
   a row for the event is nominated.
2. *A verb names its events.* The verb word presented with those scenes:
   asked of a new object that changes the same way, the model answers with
   the verb.
3. *A verb lights its events.* The verb word presented alone: the field
   holds the event rows, read through an answer and not by inspection.
4. *What was not there.* An object that gains what it did not have: the
   event is learned, where the gain learns nothing.
5. *After the fact.* Scenes stored before the noun is taught; the noun is
   then taught; the stored scenes, recalled, are answered with the noun.
6. *No operator moved.* The tests of `verb`, `change`, `modifier`,
   `adverb` and the event cases of `compound` pass unchanged.

## 9. Open, for Alec

Question 1 is decided (Alec, 2026-11-27): "I think we can just have a unit
delay on percepts (i.e. basic percepts and symbols ...) where we store
their activations, so that the delayed versions are available for
conceptual input at subsequent orders." So: neither a second field of
occurrences nor a relative `.when`. The activations of the basic percepts
and of the symbols are stored at the end of a step and offered at the next
as further inputs to the order above ([Glossary](../Glossary.md), *unit
delay*). Longer runs are LTM's: "LTM for linear and concepts for branching
is a good dividing line, at least for now" ([Orders](../Orders.md), §13).
What the trace of 2026-11-27 found for the build: the order-zero Sigma
reads each row number once, so a delayed activation needs an input of its
own beside the present one.

1. *How the delayed field is told from the present one.* Either it is its
   own block of the Pi's inputs (a delay on the wires, nothing computed),
   or it lies in the same field one step back on `.when`, with `.when`
   read in relation to the present. The second makes time a further axis of
   the one perceptual space and lets attention choose a time as it chooses
   a place; it needs `.when` to be relative, which it is not today (§3).
   Claude leans to the second and has not traced what it changes.
2. *How many percepts an episodic entry holds* (§6).
3. *"The four forms".* Claude reads them as an operator's use on a point
   (compose, generate) and its two uses on the field (2026-11-12). If Alec
   means another four, §4 point 2 and §5.5 are to be reworded.
4. *Whether `VerbLearning` stays as it is until then.* Claude proposes yes:
   it is the only teacher the verb's point has.

Settled since first written: one activation is a sentence (§5.9); how the change reaches the hierarchy (§5.8,
in place of §5.2 and §5.7); not said is not lost (§5.7, 2: "OK"); the form
of the difference (learned, §5.8).

### 9.1 The unit delay, first part: basic percepts (Claude, 2026-11-27)

Built, behind `architecture.perceptDelay` (false by default until the
combined tree has been run with it):

- `ConceptualSpace.delayed_percepts` keeps each basic percept's greatest
  activation in a step and gives it at the next step as a second input of
  the order-zero Sigma (`delayed_input`: the row's number plus the percept
  capacity), the same at every reading. The Sigma is twice as wide.
- A step is a tick of the clock at which percepts are read. The clock also
  ticks for an answer or a thought, so "one step back" is the last tick
  that read any, not the tick before.
- `bring_concept` links a concept to its own row one step back, at zero.
- `test/test_item14_unit_delay.py`: gained, lost and kept are each learned
  by the ordinary Sigma on a row and its delayed input (weights +1/-1,
  -1/+1, +.5/+.5); on the naming model the Sigma has the second inputs, the
  links stand at zero, and what one step held is given at the next and not
  at the one after.

Not built yet: the delay on symbols (the orders above zero); the numeric
stem, which calls `order_zero_field` itself and so has no delay; a link
from a concept to another row one step back (a sequence of two different
things), which MTM would have to offer; what is kept of a step is one
activation for a row, so where it was is not kept; the measures of §8; and
anything for the other parts of speech.

Second part, the same day (built by an Opus subagent, read and run by
Claude): the numeric stem gives the order-zero Sigma the same delayed
inputs, and the delay reaches the orders above zero. "Concept r one step
back" is a column of the concept store of its own, beside the symbols and
the bias; an entry on it is an ordinary signed weight read by the same
Sigma, a kind may hold one only on a concept of a lower order, and both
stores step at the same tick. Certified in `test/test_item14_unit_delay.py`
(8 certificates): a kind with an entry on a concept and a Not entry on the
same concept one step back reads "gained", and the two entries are learned
from zero.

Open, for Alec: (1) who writes a link from a kind to a concept one step
back (`link_delayed_concept` exists; MTM does not call it yet); (2) a kind
whose only entries are on concepts one step back is never seated in a real
model's field, since seating follows what is active now; (3) which reads
count toward a step (only the main read of each order keeps activations);
(4) whether the source must be exactly one order below; (5) a checkpoint
saved with the key on cannot be loaded with it off, and the load's remap of
columns does not yet move the delayed ones.

### 9.2 The sequence links (Alec, 2026-11-27)

> MTM can hold the sequence links. Basically, I think they are M1
> relations over M0 ideas. So we can build some simple markoff algorithm
> over the transition probabilities, and when we see repeats often enough,
> we can store that chain. The question is where: conceptual memory is not
> a bad place, but if it interferes with the conceptual hierarchy, then it
> would be problematic. Perhaps it can exist over the basic level, or be a
> part of the matrix of spreading activation that has dug a deep groove,
> and provokes a behavior which leads to the next state (since a behavior
> (or thought) is saved in STM, which allows the recursion just like
> storing the last location of attention allows a linear read).

Claude's reading, for his decision:

- *What is counted.* A transition is one idea followed by the next at the
  following step. MTM keeps a count for each pair it has met, and a
  probability is a pair's count over the counts of all pairs with that
  first idea. This is the unit delay's own subject one tier up: the delay
  gives what was there one step back, and the count says how often this
  followed that.
- *When it is kept.* On the count that nominates anything else in MTM
  (rule 20). A chain is then pairs that each passed, joined end to end.
- *Where.* Claude proposes the relations of the idea store, `LTM0`'s own
  `LTM1` (`ltm_store.parts`), and not the concept taxonomy
  (`_concept_allocator.parts`). They are two stores of one kind already.
  The first holds nothing today in the models measured (§15.2), and it is
  where the chain of sigma-pi §19.146 belongs: "LTM1 has a pointer to its
  LTM0 and a pointer to the next LTM1". Kept there a chain is linear,
  cannot be read as a part or a kind, and cannot disturb the orders. This
  is "LTM for linear and concepts for branching".
- *The groove.* His second thought (a part of the matrix of spreading
  activation) is how a kept chain would *act*: an idea in STM spreads to
  its successor by the chain's link and so provokes it. That is a reader of
  the chain and can come after it is stored; it need not be where it is
  stored.
- *What an idea is, for counting.* Two occurrences must be the same idea to
  be counted together. Today an idea of an intensity alone names no concept
  in its slots (§15.2), so it could not be recognised again. Episodic
  memory as percepts (§6) is what gives every idea something to be matched
  by, and has to come first.

Decided (Alec, 2026-11-27): "Idea store would be fine." And: spreading
activation "can be a client of M1 sequencing". The Markov count is not
wanted yet: "links without this are not a behavior because they branch
arbitrarily", and it waits until the chain is consolidated somewhere,
probably together with the concepts of temporal difference ("I lack clarity
in that area"). "The sequencing and Meta-concepts are not in final form: So
for now, the idea store has a graph of transitions which is not yet mined,
and we will see how sequence learning looks after TD concepts." So what is
to be built now is only the graph: each idea's link to the idea that
followed it, in the idea store's relations, neither counted nor read.

Correction (2026-11-27, found in building it): the idea store has no
relations of its own. `ClauseRow.attach_clause_index` replaces the store's
`LTM1` with the concept allocator's, so `ltm_store.parts` and
`_concept_allocator.parts` are one object, and "two stores of one kind
already" above is wrong. The graph of transitions is built
(`architecture.ideaTransitions`, false; `LTM0.keep_transitions`,
`LTM1.add_transition`; `test/test_item14_idea_transitions.py`), and its
links are right (each kept idea to the next in its stream, none across
streams, dropped with a forgotten row), but they are written into the
taxonomy's store and each takes a concept id as its handle. The
certificate that the taxonomy is untouched fails and is left failing. For
Alec: a relation store of the idea store's own (a change to `ClauseRow`
and to checkpoints), or the one store with the links marked apart.

Decided (Alec, 2026-11-27): "relations in LTM1 should not be a part of a
different store." So there is one `LTM1`, and the links between ideas are
in it beside the relations of parts and kinds, marked as transitions
(`LTM1.add_transition`, `transition_rows`). The certificate that asked for
the taxonomy's store to be untouched asked for the wrong thing and is
restated: the links are in the one store, are told apart from the others
by their mark, and are read as neither a part nor a kind.

### 9.3 Behaviour from LTM by way of the basic level (Alec, 2026-11-27; Claude agrees)

> My guess is that LTM can be used to train the basic level network, and
> that recursive application (with some measure of previous state from
> output or thought) will yield the behavioral chains that we are hoping
> for.

Claude agrees, for these reasons, and with one condition.

- *It needs no new learner.* With the unit delay the basic level already
  reads what was there one step back beside what is there now, so "after
  this, that" is something its ordinary layers can hold. What it lacks is
  enough examples in order. LTM has them: the ideas as they were kept, and
  now the link from each to the next. Presenting those again, in their
  order, is training data for the same layers. Episodic memory as percepts
  (§6) is what makes a kept idea presentable again.
- *It keeps the dividing line.* LTM stays linear and unmined: a record of
  what followed what. The basic level is where a sequence becomes a
  disposition. Nothing has to be consolidated in LTM itself, which is why
  the Markov count can wait.
- *A chain is then a recursion, not a stored list.* One step of the basic
  level gives the next state from the present one and the one before. Fed
  its own result, it gives the step after. A chain of any length is that
  one step applied again, which is the linear depth that the conceptual
  orders (depth log n) cannot give.
- *The condition: the result must come back in.* "Some measure of previous
  state from output or thought" is what closes the loop, and today nothing
  does. The delay holds what was *perceived* one step back, not what was
  *answered* or *thought*. Claude first wrote that this is the same
  missing wire as the first requirement for submission (the state after
  the reduce fed to the next `attend`). Alec, 2026-11-27: "It is not
  really 'the same missing wire as requirement 1', since that updates
  multi-step over the course of the sentence, and LTM updates only at the
  end of the sentence." So they are two wires at two rates. Within a
  sentence, each shift's reduce informs the next `attend`: many steps to a
  sentence. Across sentences, what was output or thought at one sentence's
  end is an input at the next: one step to a sentence, which is the step
  of LTM and of the unit delay.
- *What the literature adds.* Replaying stored sequences to train a slower
  learner is the complementary-systems account of memory, and it is the
  best-supported part of the review. Its caution is the one already
  recorded: two things that predict each other form a loop, which is a
  composite and not a kind, so chains trained this way are behaviour and
  will not of themselves yield classes.

Not built. What it would take, in order: episodic memory as percepts (§6);
a replay that presents kept ideas in the order of their links; the result
of a sentence (its output or its thought) as an input at the next sentence.

### 9.4 Where state is kept (Alec, 2026-11-27)

> So all state has to be in one of the memories: STM, MTM, LTM. We
> generally treat LTM as a cold storage, pulling it into STM before use. So
> within sentence updates are generally happening in one STM slot as a
> tree, my guess is that the STM tree should be updated with every attend
> operation, which allows us to use the 8 STM entries as a stack to build
> the tree on (it gets reduced to 1 or 2 slots as determined by the grammar
> for absolute and relative sentences).

Decided, with his two corrections of the same day:

- *The rule.* State is in STM, MTM or LTM, and nowhere else. One
  exception: "the state rule should make an exception for delayed
  activation". The unit delay's kept activations stay on the conceptual
  space, as a delay on the wires and not a memory.
- *Within a sentence: STM.* STM is the state of `attend` and of everything
  that changes from word to word. Its eight entries are a stack on which
  the tree is built, a shift at each `attend` and the grammar's reduces
  after it, down to the one or two roots the grammar allows.
- *Between sentences: LTM.* LTM is written at a sentence's end and is cold:
  what is wanted from it is brought into STM before it is used. (His first
  wording had the two the other way about; he confirmed this reading.)

What this means for the first requirement for submission (Claude): as
built, each word is already pushed on the STM stack and reduced there, and
where the last look landed is already kept on the STM's state. What is
missing is only that the request of `attend` does not read the stack. So
the change is to give the request the top of the stack beside what it reads
now, and to end the walk at the grammar's close.

### 9.5 One update of the conceptual field, at each look (Alec, 2026-11-27)

> I think the differencing should update once per look: it makes attend()
> easier, since it just looks at the conceptual field. But Im considering
> the effect of a lack of-sentence level update, and Im also wondering how
> it interacts with priming (which is also an update step of the conceptual
> field, and it makes sense to have a single update cycle).

Decided: the delay steps once a look, and "the opening is look zero: that
is good." This replaces §5.9's step of one sentence for the delay (one
activation is still a sentence for the clock and for LTM). What follows,
as Claude put it to him:

- *One cycle.* At each look the field is read, kept as what is one step
  back for the next look, and spread once, which is the priming. What
  `attend` reads today as the last look's field spread once is this same
  kept field, so the two become one mechanism and `attend` reads the
  present field beside the kept one.
- *Across sentences.* What is kept is not cleared between sentences, so the
  first look of a sentence has the last look of the sentence before one
  step back. A hard reset clears it.
- *The opening is look zero, and openings are compared with openings.* The
  wide-open read of a sentence sees the whole scene, and a look after it
  sees one word. So the opening's field is kept apart and is what is one
  step back at the next sentence's opening. A change from one scene to the
  next (the measures of §8) is read there, a whole field against a whole
  field.

Amended the same day. Alec: "the idea of priming, from the connectionist
literature, is that it is an AR(1) filter. the delay is an MA(1). So it
makes sense to combine the two, writing from the delayed version some small
activation spread, in the hopes that a few iterations will triangulate on
relevant information several hops away." So the one update at a look keeps
two things:

- *the delay* (MA(1)): the field as it was observed, unchanged. It is what
  the layers' delayed inputs read, so "there now and not before" stays a
  comparison of two observations;
- *the trace* (AR(1)): the field updated by the model's own expectation,
  not by a linear filter. Alec: "We had been using a better model of
  non-linear expectation to do that update, and we should still do that."
  What is expected from the trace one look back is the vertical spread
  (`ConceptSpread.expected`), and the new observation is weighed against it
  by `Expectation.gain_field`: what was expected is damped and what is new
  keeps its weight. Over a few looks the expected part carries forward and
  reaches concepts several hops away. It is what `attend` reads. It uses the
  existing expectation keys and adds none.

The cycle of one look, as Alec specified it (2026-11-27, three messages):

> The current set of symbols is delayed, and that set is used to update the
> current activation; in general there will be a decay of activation, a
> bump related to new bottom-up activation (which is met with expectation),
> and top-down activation, and some spread (which can propagate along
> structural lines).

> By top-down I meant the prediction from attend itself.

> Structural spread is already a part of up/down traversal, isn't it? ...
> So it is modified by expect() on the way up, and modified by attend() on
> the way down (unless attention is fully open, since attention is a mask).
> Then delayed (assuming that priming spread was achieved during the
> up-down propagation).

It is (Claude): the spread is the up-and-down traversal of the structure's
own matrices (`ConceptSpread`: a fan up and a share down over the Pi, the
Not and the Sigma of every order). Movement within conceptual space by
similarity is part of it, by the Pi: a row of a Pi is a region of sameness
(a cone), so going up to it and back down reaches its other members, which
are the concept's neighbours (Alec: "Pi should be doing that"; Claude had
first written that nothing moves activation sideways by similarity, which
was wrong). As built, the spread carries a symbol's Pi at one for each
member, so it reaches every member of a region alike and not by how near
each is; whether the traversal should read the cone's graded weights there
is open. Alec, the same day: "The pi limitation that propagates each at one
feels like an error, but it may have been designed to produce an
elementwise mask on saliency. It should not be binary." So the traversal is
to carry each member by its graded weight in the symbol's Pi, and a reader
that needs a mask derives it from the graded values. And: "if saliency does need to be a
binary mask at the perceptual level, filled by perceptual content, we can
binarize it at the input." So the traversal stays graded at every order,
and a binary salience, where one is needed, is made at the perceptual input
where it is applied. So the spread is not a fourth term beside the others; it is the
traversal in which the others act. One look, in order:

1. *The delayed set, decayed.* What was kept at the last look (at the
   opening, the last opening's) is the start, reduced by the decay.
2. *Up, met by expectation.* The new bottom-up activation of this look
   rises through the structure, and at each order it is weighed against
   what was expected there (`Expectation.gain_field`): what was expected
   is damped and what is new keeps its weight.
3. *Down, masked by attention.* The result descends through the structure,
   and `attend`'s own prediction for this look acts as a mask on the way
   down. With attention fully open (the opening, look zero) the mask
   passes everything.
4. *Delayed.* What the up-and-down traversal leaves is kept as the delayed
   set for the next look. The priming is what that traversal spread; it
   is not a further step.

Beside it the observed field of the look is kept unchanged (the delay,
MA(1)), for the layers' inputs one step back, so that a change is still a
comparison of two observations.

To build: the step at the look in place of the tick; the opening's kept
field apart from the looks'; the request of `attend` reading the kept field
in place of its `memory` input.

### 9.6 Alec's answers to the open questions (2026-11-27)

1. *What `attend` gets from the parse:* "just pass the whole stack."
2. *What ends the walk:* "the walk over operators is already ended when the
   thinking loop ends."
3. *Verbs and the other parts of speech.* "verbs will generalize an
   operation, presumably into 24 verb classes or so, and be capable of
   transforming their noun. So the word is placed on the stack, but the
   operation specified by the verb is performed (the verb can be in
   principle similar to the current form, but the training of it will come
   from the corpus)." On whether verbs have an extension: "Sort of. Each
   verb acts on a class of noun phrases; only things with legs can run. So
   the extension of running is the map of running() to the extension of
   'things that run'."
4. *The delay on symbols.* "We propagate percepts to concepts to symbols
   and so on all the way up and then down again. Those links are created
   by STM." (Claude's two questions there were unclear; restated below.)
5. *How many percepts an episodic entry holds:* the existing key,
   `episodicConcepts` (4).
6. *How replay works:* "when a concept is stimulated by an input stimulus
   that it generalizes, it will select an output() (which is an action just
   like attention). That action will produce a change in the environment,
   so it will get stored in STM (or perhaps the output will just be a
   concept before it is even enacted, so it will show up in the temporal
   differences and condition a next action)."
7. *What a sentence leaves for the next:* "I think we write to LTM and
   clear STM."
8. *The meta-concept's link:* "the meta concept is a result of identity,
   when a implies b and b implies a (where that implication is a link)."
   So the link of §15.1 is an implication, a relation (M1).
9. *An intensity as an answer:* "we have intensity output in XOR already".
   (It is the text model of the testpoint that refuses one; the output is
   to be made available there.)
10. *The class:* "the concept isn't lowered per se; both just get a parent
    at an greater then the maximum over both their orders." This replaces
    §15's "the concept is lowered to a symbol".
11. *The pinned banks:* the question was unclear; restated below.
12. *What is saved:* "Delayed conceptual state should be preserved ...
    because it is still conceptual state." So the delay's buffers are saved
    with a checkpoint, as is LTM's state (the marks of the transitions
    with it).
13. *The decay:* "we should have a look at psych literature, and also
    decide if we want a two-parameter gamma memory." Open.

### 9.7 Built after §9.6 (Claude, 2026-11-27)

- *`attend` reads the whole STM stack* (answer 1). `RequestRead.units`
  reads every entry, top first (its value, whether the place is held, its
  order and grammar order, its two references' kinds) and the depth,
  through a weight that starts at zero; each path reads its own STM.
  `test/test_item14_attend_reads_the_stack.py`.
- *The delay and the marks of the transitions are saved with a checkpoint*
  (answer 12). A checkpoint restores the delay at the batch size it was
  saved at; at another, the delay starts empty.
- *The Pi carried at one, not built.* A symbol's Pi weighs each member at
  one by construction (`SymbolTable._append`), saves only the members, and
  is learned by nothing, so the spread's ones pass it on faithfully. Graded
  weights would have to be given to the symbols' Pi first, learned or
  written by MTM: for Alec.
- *What "a word identified with a single look" measures.* With
  `hardwireReading` 0 a sentence has one look, taken before anything is on
  the stack, so the stack reads nothing there and its weight learns
  nothing; the seven certificates that fail at 0 fail because a sentence of
  several words cannot be read in one word. Claude proposes as the measure
  instead: each look of a sentence lands on the next word the parse needs,
  with no look that finds nothing, so that the looks are as many as the
  words. Not yet confirmed by Alec.

### 9.8 Alec's answers to the restated questions (2026-11-27)

*Who writes a link for a kind on a concept one step back, and the Pi's
weights.* His words, which hold for every link and not only this one:

> Pi creates equivalence classes over conceptual space one order down.
> Sigma creates equivalence classes over percepts and all symbols. But
> sigma raises the order, and pi does not. So these things are learned
> implicitly using dense pi and sigma networks inside of MTM where links
> are added easily and forgotten often, or explicitly as type relations "x
> is similar to existing percept/symbol y" "x is a concept y". If we can
> leverage the actual pi and sigma for these with a small actively managed
> pool, things will go faster, but we can leave that as a future
> integration.

And of the symbols' Pi being at one for every member: "we need to rewrite
this to use some small set of actively managed connections. But each
connection from one concept or percept to another is just a way to talk
about the sparsity of the weight matrix of a sigma or pi with respect to
some input." So a link is an entry of a sparse Pi or Sigma, and nothing
more. Links are made in two ways: implicitly, in MTM's candidate pools,
where they are added easily and forgotten often; and explicitly, by a
stated relation of type (similar to, for the Pi; is a, for the Sigma). The
entry of a kind on a concept one step back is made the same two ways, and
no rule of its own writes it. (Where the ones are, for the record: in the
symbol table's Pi, `SymbolTable._append`, not in MTM's pools. Giving that
Pi graded entries from a small managed pool is the rewrite he names; it is
left as the future integration.)

*Seating.* "What is active now includes the delayed symbolic activation if
it is based on symbols, so let's do that." Activity one step back counts
toward what is reached at a look, so a kind whose entries are on concepts
one step back is computed, and "lost" can be read in a model.

*The pinned banks:* "Raise it." The bound is 0.3 GiB.

*The meta-concept's class.* Both get a parent above the greater of their
orders; "but if one was a superset of the other, then it is lowered with
respect to its element when they are both placed into the same class."

*Intensity as input and as output.* "This is a 1.4 requirement. We need
two kinds of input, and two kinds of output, and parameters on the model
to specify which to enable." Text and intensity, each as an input and as
an output, each enabled by a key.

*The looks.* "Regarding one look per sentence, that is not what we want.
We want one look at the whole sentence, one look at every attend() call,
and attend() should be called multiple times during the thought process."
This is the loop as built: the opening is the one look at the whole
sentence, each pass of the loop is one `attend` and one look, and the
passes are the several calls. So `hardwireReading` 0 (one pass a sentence)
is no target, and the seven certificates that fail there measure nothing
that is wanted. What remains of the first two requirements for submission
is that each `attend` is informed by the parse (built, §9.7, and to be
trained) and that the walk ends with the thinking loop and not at a budget.

### 9.9 Two things to rework (Alec, 2026-11-27)

*The symbols' Pi.* "the symbol table should not get a 1 to denote its
inclusion in the PI that reads it: the spares PI matrix that operates on
the symbols at every turn should have its weight matrix adjusted so that
its weights are not sparse for that input." So membership is not a one
written in a table of the symbol's own. A symbol is an input of the sparse
Pi that reads the symbols at every turn, and being read by a row is an
entry of that Pi's weight matrix made present for that input, with a
weight that is learned. The symbol table's own Pi at one
(`SymbolTable._append`) is to go.

*The Sigma's members, the same.* "SIgma membership should follow the same
pattern: we dont have a member list independent of the weights, we just add
an edge to the sparse matrix (in this case the LDU) that corresponds to the
child being added." So for the Pi and for the Sigma alike, to be a member
is to have an entry in the sparse matrix, and there is no list of members
kept apart from the weights. As built there are such lists: the symbol
table's members beside its Pi, and the order-zero members
(`order_zero_members`) beside the Sigma's entries. Both are to be read off
the matrices instead.

*One loop.* Told that `attend` is called once a word in a reading loop and
that thinking has an attention of its own: "This is unfortunate: I am
intending that attend() is one of thoughts operations, as is output, and it
can decide to read as many words as it likes. We should not have a reading
loop independent of the thinking loop. I guess this will take some
re-work." So there is one loop, the thinking loop. `attend` is one of its
operations, as `output` is, and each call is one look that reads one word.
How many words are read is thought's decision, and the walk of §9.6,
answer 2, ends with that loop because it is that loop. The loop of
`Looks.run`, `attentionBudget` and `hardwireReading` are what the rework
removes. This is the form of the first two requirements for submission.

*The order of teaching it (Alec, 2026-11-27, an aside).* "attend() and
output() are so necessary to learning that I am wondering if we can leave
it to explore/exploit to find them and call them repeatedly to do the
reading task, since calling those operators in that order might be a needle
in a haystack, so we might want to do single-word reading until we get that
reliable, then move on to reading longer sentences in word order." So the
one loop is taught by a curriculum: one word first (`attend`, then
`output`, the echo of item 1.7), until that is reliable; then longer
sentences in the order of their words. Claude agrees, and adds: the chance
of finding `attend` then `output` by exploration alone falls with the
number of operations and the length of the run, so the one-word lesson is
where that pair is found at all; a sentence of n words then needs only the
repetition of what is known. A prior on the choice of operation that
favours `attend` while words are unread (a bias that is learned away, not
a rule) is the alternative where the curriculum is not enough.

### 9.10 Three grammar loops, and the answers on the one loop (Alec, 2026-11-27)

Asked five things about the rework of §9.9 after the reading and the
thinking loops were read in the source (thinking opens only at the close,
on the composed field; `attend` is not among thought's operations; the echo
of item 1.7 says its word back through the output walk, not through
thought's `output`). His answers, in his words.

*How many loops.* "We want only three grammar loops; compose, think, and
generate." And: "we have a compose grammar with attend(), a thinking
grammar, and a generate grammar with output()." This restates §9.9's "one
loop": the reading loop that is to go is the loop of looks that runs apart
from any grammar (`Looks.run`, and the second one in `ReadingMemory._read`).
`attend` is an operation of the compose grammar, chosen as its other
operations are, and each call is one look. `output` is an operation of the
generate grammar.

*What a walk starts from before any word is read:* "the opening's wide
look".

*Whether `output` may be chosen before the sentence closes:* "yes: if we
wanted to be analogous to reading, which we probably do, we want a grammar
with multiple calls to name (to turn objects back into words) and output to
speak a word at a time (or emit an intensity). To teach that process we had
been unwinding the tree, but my current feeling is that we should just
leave it up to the generate grammar."

*Whether the learned stop and the choice to interpret go.* The stop
(`RequestRead.stopping`) goes: Claude proposed that stopping is the grammar
not choosing `attend` again, and he did not object. Interpretation stays:
"Interpretation needs to stay, as does naming, because otherwise how do we
do the word as reference step instead of just attending to an object?" So
`attend` finds an object, `interpret` takes it as a word that refers, and
`name` is its converse in generation.

*`ReadingMemory._read`, and what replaces `attentionBudget` 0 as the switch
for no reading:* the three loops, as above. Claude's reading, not his words:
there is no switch of its own; a model reads by looks where its compose
grammar has `attend`, and `attentionBudget` is left as the work budget of a
walk.

*Compiling a sentence whole when the number of looks is chosen as it runs:*
"there are PyTorch while loops". So the compose loop is a
`torch.while_loop` over a fixed-shape state, as the reconstruction and the
prepended symbols already are (`Models._reconstruction_while_loop`), and
not an eager loop over compiled regions.

*The first part, begun the same day:* the body of `Looks.run` as one step,
its carried state on the path, with no change of behaviour.

### 9.11 No bias on `attend`: the grammar that runs grows with the model (Alec, 2026-11-27)

Claude asked whether `attend`, once it is a choice of the compose grammar,
may carry an `attendBias` as `interpret` carries `interpretBias`, so that an
untaught model still reads. Alec:

> the solution is not a bias: the solution is incremental learning. There is
> an assessment tool which we might use to bring a model up to speed. As for
> attention in particular, I think it is OK to vary the grammar that we run a
> model with over time; so all models have all operators, but only some of
> them run. So the assessment tool should make sure that attention works
> before allowing other operators.
>
> My guess on the best way to do that is same word input-output. The output
> will eventually be spotted in the input, and attention will be advantageous
> to getting detail from that area to use in reconstruction. If that works,
> different-word input output, but a consistent mapping accross different
> locations, perhaps with small detail variation that require zoom.
>
> I know this is training heavy, but it beats overdesigning the model.

Decided by this: no `attendBias`; every model holds every operator; which
operators run is set for the model and widens as the assessment passes it;
`attend` is the first, and no other operator runs until the assessment finds
that attention works; the first lesson is the same word in and out, the
second a different word out by a mapping that holds at every place, with
small differences of detail that need a narrower look.

Claude's reading, not his words:

- The first lesson is the chart's echo test (`doc/ModelAge.md`, age 1.00),
  and "a rule is available to the model only once it has been taught" is
  already written there. What is new is that the set of running operators is
  a property of the model that the assessment widens, and that `attend`
  comes before every other operator.
- While `attend` is the only operator that runs, the chooser has nothing to
  choose between, so a fresh model reads. What the echo lesson teaches is
  where the look goes (`RequestRead`), by the reconstruction's error.
- Open: how a test that builds an untaught model and needs it to read is to
  run, now that `hardwireReading` goes (§9.10).

### 9.12 A single output while only `attend` runs (Alec, 2026-11-27)

Claude proposed that a test's fresh model run a grammar in which `attend`
is the only operator, so that it reads with no bias and no taught
checkpoint. Alec:

> attend-only grammar is OK as long as we force a single output, similar to
> the open-attention pass on the input. That would mean taking away the
> option for multiple output, and letting an adventitious attend() work its
> magic by bettering the output fidelity.

Decided by this: while `attend` is the only operator that runs, the model
makes one output, forced, as the opening's wide look is forced on the
input; it has no choice of several outputs; an `attend` that happens to be
taken is kept by learning because the one output is the better for it.

### 9.13 What the code has for §9.11 and §9.12, and a proposed pass (Claude, 2026-11-27; not decided)

Found by a read of the source, before any text for an implementer.

*The stop does nothing today.* `RequestRead.stop` starts at zero, is
detached wherever it is read (`SentenceAttends.py`, `ReadingMemory.py`) and
has no loss, so `stop > 0` never holds. With `hardwireReading` on, a model
reads until nothing is left; with it off, it makes one look for a sentence.
Reading is wholly hard-wired today.

*Which operators run already has a holder, half used.*
`LanguageLayer.rule_available` (`Language.py`) is one saved flag for each
compose and generate rule, set from `SymbolSpace.language.rulesAvailable`
and raised by `make_available`. Nothing in `bin/` calls `make_available`;
`interpret` does not consult it; the thought operators are fixed by the
grammar's `<thought>` section and have no flag. The model's `age` is saved
and written by `Assessment.assess_age`, and nothing in the model's
behaviour reads it.

*Every answer in words is several outputs.* The generate walk
(`_output_generate_walk`) says one word at each STOP up to `generateBudget`;
with no thought rule the answer is one meaning for each word read
(`Output.perceived_meanings`); the `output` thought is chosen as many times
as its chooser likes. The only output made once for a whole sentence is
the reversal of the opening's field (`SentenceField.reconstruction`), and
that is scored as reconstruction, not given as the answer.

*The answer's error does not reach the look by gradient.* The answer side
detaches what it reads (`Output.py`, `Models.reverseOutput`), and the
look's request is detached where the choice is kept. The one path from the
answer's cost to the request is the score-function term
`attention.outcome` (`WholePaths.credit`), on an explore path, for a look
that had more than one word to take.

Proposed, in the code's names:

1. `rule_available` becomes the running operators: one saved flag for
   every operator the model holds, `attend`, `interpret` and each thought
   operator with the compose and generate rules. `interpret`'s choice and
   the thought candidates consult it. `Assessment` is its one writer after
   construction (`make_available`), as it is of `age`.
2. `attend` is declared in the compose grammar as `interpret` is, and one
   call is one `Looks.step`. An operator can be taken where it runs and is
   legal; `attend` is legal while a word is left. Where it is the only one
   that can be taken it is taken, so a model with only `attend` running
   reads to the end, as it does today, and a fixture needs nothing forced.
   `RequestRead.stop`, `hardwireReading` and `attentionBudget` as the
   bound of the reading go; `ReadingMemory._read` takes the same step.
3. While no generate rule and no thought operator runs, the answer is one
   pass: the sentence's field reversed once through the percept pyramid to
   its bytes, in place of one meaning for each word read and the generate
   walk. This is the forced single output of §9.12.
4. The lesson is the echo test with something to look away from: a word
   at varying places among others, the answer that word. Its measure is
   the 1.00 row of the chart.

To be decided by Alec before the text is written:

- **(a)** Whether item 2's rule is his meaning: `attend` taken wherever it
  is the only operator that can be, so that what is learned first is where
  the look goes and how narrow; or `attend` chosen against closing from
  the first, taken by chance and kept by its use, with tests forcing their
  looks from outside (`_attention_supplied_reading`).
- **(b)** How the one output's error is to reach the look: by gradient,
  the request and the field it narrows left attached through the single
  reverse pass; or by the score-function term that exists, widened to
  every look.

### 9.14 `attend` or `done`, one operator at each round (Alec, 2026-11-27)

To (a) of §9.13, Alec:

> either attend() is chosen, or done() or something to close the sentence.
> is some operator always chosen per round? yes.

Decided by this: the compose loop chooses one operator at every round;
`attend` is one and `done`, which closes the sentence, is another; closing
is an operator's choice and not a separate stop.

On three failing tests, Alec:

> * `test_cert_a`: change the certificate.
> * `test_batched_sigma`: Convert none to zero if we find it. Comment the code
> * `test_text_uses_the_same_percept_collection_reader`: the test should make
>   its data supervised. This may work soon since we require one
>   open-attention output per trial.

The last confirms §9.12: one output for each trial, made as the opening's
wide look is made.

Claude's reading, not his words:

- `done` has a running flag as every operator has. With §9.11 (`attend`
  alone runs first) this gives: where `done` does not run it is taken only
  when no running operator can be, which is how a fixture with `attend`
  alone reads to the end; where it runs it is chosen against `attend` at
  every round, and that choice is what the lesson teaches.
- (b) of §9.13 was not answered. The second pass is written for the
  gradient, to be corrected if he says otherwise.

**First pass (text for the implementer).**

1. *The running operators.* `LanguageSpace.rule_available`
   (`_configure_rule_availability`) covers every operator the model holds:
   the compose and generate rules as now, `attend`, `done`, `interpret`,
   and each executable thought operator (`Queries.executable_operation_ids`).
   `interpret_at_look` / `choose_interpret` and the thought candidates
   (`ThoughtStream`, `run_selected_thought`) take only operators that run.
   `rulesAvailable` accepts `-name` after `*` to leave one out; the default
   in `data/model.xml` is `* -done`. `make_available` stays the one way a
   flag is raised.
2. *`attend` and `done`.* Declared in the compose section of
   `data/complete.grammar` as `interpret` is. Every model that reads by
   looks holds both, whatever its grammar file declares. One call of
   `attend` is one `Looks.step`. At each round one operator is taken:
   `attend` can be taken while a word is left (`left` in `Looks.step`);
   `done` can always be taken. Where both run, the compose chooser scores
   the two as it scores `interpret`'s two options (`choose_interpret`,
   `chooser.score_unary`, `select_logits`), the choice and its probability
   recorded with the look's decision so the paths' credit can reach it
   (`WholePaths.credit`), and replayed on an exploit path as the look's
   other choices are. Where `done` does not run, `attend` is taken while it
   can be, then `done`.
3. *What goes.* `RequestRead.stop`, `stopping`, `Looks.stops` and the
   `stop` passed on from the look; `architecture.hardwireReading`
   (`model.xml`, the xsd, `doc/Params.md`, `Models.hardwire_reading`); the
   `range(attention_budget)` bound in `Looks.run`. `attentionBudget` stays
   as the walk's work budget (`state.limit`), the thought budget and the
   preallocation sizes. `ReadingMemory._read` takes the same step by the
   same rule, with no loop bound of its own beyond the store's capacity.
   A saved model's `stop` weights are ignored on load, with no other
   compatibility path.
4. *Under a forward compiled whole* the loop keeps today's fixed number of
   rounds with rows masked; `torch.while_loop` is the pass after.
5. *Tests.* `test/test_item14_one_step.py` extended: with `* -done` a
   sentence of three words is read to its end and closed by `done`; with
   `done` running the round's choice is drawn, recorded and replayed; a
   flag raised by `make_available` is saved and loaded; `interpret` and a
   thought operator not running are not taken. Tests that read
   `hardwireReading` or `stopping` are brought up to date.

The first pass is built (`77be043b5f`). Neither `attend` nor `done` pays
an operator cost: a cost on `attend` would tilt an untaught choice to
`done`, and §9.11 refuses a bias.

### 9.15 The single output, and the echo lesson (Claude, 2026-11-27; text for the implementer)

Two points here are Claude's reading and wait on Alec's word (asked
2026-11-27): that the output's error reaches the look by gradient, and
that the field reversed is the field as it stands at `done`. The pass is
built on both and corrected if he says otherwise.

1. *When the single output is made.* While no generate rule and no
   thought operator runs (`LanguageSpace.runs`, `rule_available`), a
   sentence's answer is one output. The generate walk
   (`_output_generate_walk`), the answer of one meaning for each word read
   (`Output.perceived_meanings`) and the `output` thought are not taken
   then. Where any of them runs, the answer is made as it is today.
2. *What it is.* The conceptual field as it stands when `done` is taken
   (the opening's wide look where no `attend` was taken; after the looks,
   what the look cycle of §9.5 has left), reversed once through the
   percept pyramid to the answer's own form: bytes for a text answer, as
   `SentenceField.reconstruction` reverses the opening's field and
   `FieldReverse.answer_pyramid_cost` scores bytes. No chooser and no
   budget is in it, as none is in the opening's wide look
   (`FamiliarTier.open_sentence`).
3. *Its cost and where it reaches.* The answer's cost is the one that
   exists (`_output_target_cost`), on this output. The field it reverses
   and the request that narrowed it (`RequestRead.request`, the look's
   `narrow`) stay attached through the reversal, so the cost's gradient
   reaches the request's weights. The round's choice of `attend` or
   `done` is discrete: it is reached by the paths' credit that exists
   (`WholePaths.credit`, the closings menu), with this cost in it.
4. *The echo lesson.* A lesson of one-word answers in which the word to
   be said is in the input at a varying place among other words, the
   answer that word alone, so that the wide look gives it only coarsely
   and a look on it gives it better. Data beside the existing lessons
   (`data/lessons`), words from the first lesson's own. The measure is the
   chart's 1.00 row (`data/lessons/age-chart.json`,
   `Assessment.assess_age`) on a model whose running operators are
   `attend` and `done` alone.
5. *The assessment widens the running operators.* `Assessment` raises
   `done` (`make_available`) for the lesson, and after the 1.00 row is
   passed raises the next operators; which ones and in what order follows
   the chart's stages in `doc/ModelAge.md` ("How the tasks are taught").
   In this pass only the step from `attend` alone to `attend` and `done`,
   and the reading of the 1.00 row on such a model, are built.
6. *Tests.* The single output is made once and no generate step or
   `output` thought runs when none is running; with a generate rule
   running the answer is made as before; the answer's cost gives the
   request's weights a gradient that is not zero on a sentence where a
   look was taken; one short training run of the echo lesson is recorded
   (cost before and after, how often `attend` is taken on the word), as a
   measurement and not as a gate.

### 9.16 The single output is built; the lesson with other words teaches `done` (measured, Claude, 2026-11-27)

Built as §9.15: `LanguageSpace.answers_once`, `Output.single_output` (one
`model.reverse` of `Looks.field_at_done`), `Assessment.begin_echo_lesson`
raising `done`, the data `data/lessons/echo-among-words.json`, and
`test/test_item14_single_output.py`. With the default running operators
nothing changes.

Measured on a model with `attend` and `done` alone:

- *One word in, the same word out* (the chart's 1.00 row): 19 of 19. The
  opening's wide look reversed once is the word; no look is needed.
- *The word among two others, at a varying place* (18 cases, 6 rounds):
  the answer's cost fell from 0.921 to 0.683 by the model ceasing to look.
  Before, `done` was taken first in 0 of 18 and 320 of 576 looks were on
  the word; after, `done` first in 18 of 18 and no look. The answer was
  the word in 0 of 18 before and after. In the first round a kept path
  that looked cost 0.919 against 0.677 for one that did not.
- *The gradient* reaches `RequestRead`'s `ask` and `where` weights from the
  last look (norms 0.003 to 0.03); nothing reaches earlier looks, whose
  trace and memory are carried detached.

Why a look costs more, as found:

1. An untaught request is uniform (`requestReadStart`), so a look's field
   is every reading of the sentence again, only weaker than the opening.
   A look gives nothing the opening did not, at a lower strength.
2. The reversal puts each reading back at its own place in the input. The
   answer's bytes start at place zero. Nothing carries the word from its
   place in the input to the answer's frame, so a look on the right word
   at place two is scored as wrong wherever the bytes differ.

So Alec's first stage (the same word in and out) holds with no look, and
the stage with other words fails on place, not on attention. Open, for
Alec: where the answer's place comes from.

### 9.17 Alec's answers on the rest of item 1.4, and a symbol for every concept (2026-11-27)

*The answer's place* (the open point of §9.16):

> I think the place of the output should vary, since it will force the
> concept we are producing to be placeless; presumably that is what you
> want.

*1. How the output's error reaches the look:* "the output is output from a
NN with percept input, so by gradient".

*2. Which field the single output reverses:*

> Output does not affect cognitive state, it is a function on cognitive
> state to an output. Thinking alters that cognitive state, so that the
> output is not merely a map of the state derived from the input, but a
> function of that state as reacted to by thought.

*3. Whether thought's own attention is the same `attend`:*

> one attend, but I see the compose loop as building input, a thinking loop
> that effects some transformation of cognitive structure, and then an
> output process. So I think perceptual attention is not necessary in the
> thinking grammar, and since it complicates the story, let's keep it in
> compose as a dual to output() in generate.

*4. What `name` is:* "interpret.reverse is fine."

*5. The keys for text and intensity:*

> four in data/model.xml, one for each kind on each side (text in,
> intensity in, text out, intensity out), any combination allowed. Input
> covers one .where space, so let's divide output the same way, read and
> written by attend() and output()

*6. The weight a new member edge starts at, and what teaches it:*

> MTM should just manage a pool of implicit links on the real sigmas and
> pi's, so they get exposure to live input automatically. Starting at zero
> is fine. explicit can start at one, but it will be modified by the trust
> of the channel; we do not want to immediately add it to sigma and pi.

*7. What a verb's operation is:*

> I gave "24 verb classes or so" because that's how many verb groups there
> are in one account. Since we now have temporal differences in symbolic
> space, would the Not operator on that pair produce the exact change that
> we would want to create on a cluster of concepts, and could we wire that
> in somehow?

*8. The meta-concept, by degree and the entries:*

> I think if we create the temporary link immediately in the sparse, we can
> make the keep/reject soon after based on its usefulness (gradient?), as
> for all other classes. When we then get evidence the other way, that the
> set is a part of its subset, we have to make them both members of a new
> set (sigma). So all we are doing is insertion logic; perhaps we can just
> allow mutual containment of each concept by the other, and look for that
> condition.

*A symbol for every concept* (his further thought):

> we previously had one symbol for every concept. That does not make a lot
> of sense if the PI covers only its own concept since the element-wise
> product becomes idempotent. However, perhaps there can be one Pi for
> every Sigma, and yet the pi still has coverage over neighboring sigmas.
> So every pi has a principle concept which remains connected with it, and
> the hypercone can then be used to distribute similar concept vectors
> within the same order.
>
> In the present context, this is useful because it makes it possible for
> concepts to contain one another; concept b contains the symbol for a and
> concept a contains the symbol for b.
>
> This would also give a principled reason for addition to existing PIs
> (location in the hypersphere), wherein distribution could then be via
> SOM defined by the PI edges. That would give us vertical (Across order)
> and horizontal connections (within a conceptual space) that covered all
> concepts, so it becomes a principled traversal on both.

*The decay of the trace:* "The decay of the trace can be exponential."
It is exponential as built (`primingDecay`); the question is closed.

Decided by these:

- The single output's error reaches the look by gradient, as built.
- The output is a function of the cognitive state and changes none of it;
  what it reverses is the state after thought has acted on it. With no
  thought operator running that is the field at `done`, as built.
- `attend` is in the compose grammar only, the dual of `output` in the
  generate grammar. The thinking grammar has no perceptual attention.
- `name` is `interpret.reverse`.
- Four keys in `data/model.xml`: text in, intensity in, text out,
  intensity out, in any combination. The output has one `.where` space,
  divided as the input's is; `attend` reads the input's and `output`
  writes the output's.
- A link is made at once as a temporary entry of the real sparse Sigma or
  Pi, in a pool MTM manages, at zero; it is kept or rejected soon after by
  its use. A stated relation starts at one, weighed by the trust of its
  channel, and is not added to the Sigma and Pi at once.
- The meta-concept is insertion: each concept may contain the other, and
  the condition looked for is that mutual containment; both then become
  members of a new Sigma.
- In the lesson the answer's place varies, so that what is produced has
  no place.

Claude's reading, not his words:

- *The answer's place.* If the place of the answer varies and nothing
  tells the model where, no output can match it at a fixed place. Read
  as: the cost is taken at the place where the output best matches the
  answer, so no place is rewarded. Asked of Alec the same day.
- *Verbs (7).* With the concepts one step back as columns (§9.1), the
  change between the two is two products: gained, what is now and was
  not (now and Not before); lost, what was and is not now (before and
  Not now). A verb class is a concept over the gained and the lost; to
  perform the verb on a noun is to add the gained and remove the lost on
  the noun's cluster. The Not is one order up, where §10 leaves it, on
  the pair of columns that already exists. To be tried on a toy before
  any text.
- *A symbol for every concept.* The store already has a column for each
  concept row one step back (§9.1), so a column for each concept now is
  the same layout once more, and "concept b contains the symbol for a" is
  an entry of b's row on a's column. With it the meta-concept's condition
  is two entries, a on b and b on a. It replaces step 3's question of
  where a member list lives: there is none, only the entries. Not
  decided; raised by Alec as a thought.

### 9.17.1 A verb is a learned Pi, Not and Sigma over its nouns (Alec, 2026-11-27)

To Claude's reading of 7 above (the gained and the lost as two products),
Alec:

> performing the verb on the noun adds the gained and removes the lost, but
> it should do so by learning a transformation. My guess is that the
> delayed version can sit one order up, so the transformation becomes the
> pi-not-sigma that is learned on the set of nouns that the verb operates
> on. That tracks well with the delay being a transmission delay also, and
> gives the verbs definition as a partition of the existing network.

Decided by this: the change is not computed by a fixed rule; it is a
transformation that is learned. The concept one step back is read one
order up. A verb is the Pi, the Not and the Sigma learned over the set of
nouns it operates on, and so a part of the network that exists and no
machinery of its own.

Claude's reading, not his words:

- The Pi is the verb's extension: its entries are on the nouns the verb
  operates on ("the map of running() to the extension of 'things that
  run'", §9.6). The Not exchanges the lanes of now and one step back. The
  Sigma, one order up, gathers the result. What is learned is the
  entries of that Pi and that Sigma, by the means every link is learned
  (§9.17, 6).
- The delay as a transmission delay: a concept's activity reaches the
  order above one step late, so the order above holds now and before
  together with no store of its own beyond the unit delay's.
- As built, the concept one step back is a column of the concept store
  that a row of any order may read (§9.1). Whether "one order up" needs
  those columns moved, or only that the reader is one order up, is to be
  found on the toy.

To be tried on a toy before any text: a few nouns, one intensity each
that a verb changes the same way; whether a Pi, Not and Sigma over the
pair learns the change and gives it for a noun not in the lesson.

### 9.17.2 The output is scored as the input's reconstruction is (Alec, 2026-11-27)

To the question of how the answer is scored when its place varies, Alec:

> we already have a perceptual algorithm that we can use for the output,
> trained by the input reconstruction, and which uses a content/location
> error function to do training; I recommend to leverage that
> infrastructure exactly, and probably use the same reverse() path and
> weights.

Decided by this: the output is made by the reversal the input's
reconstruction uses, with its weights, and scored by the reconstruction's
own error of content at places. No alignment or other scoring is added.

What exists (read in the source): the single output is already one
`model.reverse` of the field (`Output.single_output`), the path and
weights of `SentenceField.reconstruction`. The reconstruction is charged
by `SentenceField.charge`: the content of the bytes put back against the
content of the input's bytes, by the spatial pyramid match
(`Layers.Error.pyramid_match`), whose coarse levels credit content at any
place and whose fine levels credit it at its place. The answer is charged
by a second function, `FieldReverse.answer_pyramid_cost`, with the same
`content` and the same match. To be built: the answer charged by
`SentenceField.charge` itself, its target the answer's bytes at the
answer's place, and `answer_pyramid_cost` removed where the single output
is made; the lesson's answers at varying places.

Claude's note, not his words: since the match already credits content at
any place at its coarse levels, the first cause found in §9.16 is the
greater one. The opening's wide look reversed once already gives a short
input whole (19 of 19), so a look has no detail to add. For `attend` to
be kept by its use, the wide look has to lose something a narrower look
recovers. To be measured before the lesson is changed: the single
output's fidelity from the wide look alone as the input grows in length,
and where it falls.

### 9.17.3 Distributing the concept vectors by activation (Alec, 2026-11-27)

> So we had an algorithm to distribute concepts in conceptual space, which
> was basically BOW, and we will now be doing BOW in virtue of activation,
> which will draw the conceptual vectors closer in their respective
> spaces. We had been doing this with the priming surface; perhaps there
> is a way to instrument it on the delayed concepts also? But if not, we
> can at least make it a local function of the PIs (that are now
> guaranteed to span all concept vectors, with the 1:1 change).

Taken from this: the symbol for every concept of §9.17 ("the 1:1 change")
is spoken of as made, so each concept has its Pi and the Pis span every
concept vector. Concepts that are active together are drawn together in
their space, by activation and not by a list of a sentence's words.

What exists (read in the source): the sentence bag of words is
`sbow_step` / `sbow_loss` in `bin/embed.py`, which predicts each word of
a sentence from the mean of the others, with negative samples to push
apart. It works on a list of the sentence's words.

Claude's answer, not decided:

- *On the delayed concepts, yes, and they give what a bag loses.* A
  concept active now with a concept active one step back is a pair in
  order, a window of one. Drawing the two together is the bag's
  attraction with the order kept in which column was read.
- *The bag itself is the trace.* The look cycle keeps a trace of the
  field decayed by `primingDecay` at each look (§9.5). It is by concept,
  and it is a bag of what was lately active with weights that fall off
  exponentially. The mean the bag of words computes from a list is that
  trace, already there.
- *Applied as a local function of the Pis.* With a Pi for every concept,
  each with its principal concept and its coverage of neighbours, the
  step is local: where a Pi's principal concept is active, the vectors of
  the concepts it covers that are in the trace move toward it, by their
  weight in the trace. The neighbourhood of the self-organizing map is
  the Pi's entries. What pushes apart has still to be chosen, since the
  bag of words used negative samples.

So the three are one mechanism and not alternatives: the trace says what
was active together, the delayed columns say in what order, and the Pi
says whose vectors move.

### 9.17.3.1 What pushes the vectors apart; a symbol for every concept is decided (Alec, 2026-11-27)

To the open point of §9.17.3 (what pushes apart), Alec:

> What pushes vectors apart: the second symbol (negative) lane ?
> I think there may be a C-means EM algorithm here.
> but since we have a PI, we can probably put some kind of light
> orthogonalization on the hypercones so that they point in different
> directions except when pulled together by context.

And: "A symbol for every concept is decided."

Decided by this: every concept has its symbol, so each Sigma has its Pi,
the Pi keeps its principal concept and covers neighbours (§9.17). The
member list of step 3 and the meta-concept of step 5 are built on it.

Not decided, his three candidates for what pushes apart, with Claude's
reading of how they fit together:

- *A light orthogonalization of the hypercones* is the standing push:
  each Pi's direction is kept apart from the others' where nothing draws
  them together, a small penalty on the overlap of two Pis' directions
  that the pull of the trace overcomes. It is local to the Pis and needs
  no samples.
- *C-means.* The Pi's graded coverage of concepts is the membership, and
  the step of §9.17.3 is its two halves: the memberships are read from
  the activation in the trace, and each Pi's principal vector moves to
  the mean of what it covers, weighed by membership. Memberships that sum
  to one across the Pis are themselves a push, since what one Pi takes
  another gives up.
- *The negative lane* is the push that has evidence behind it: where one
  concept tells against another (an entry below zero on another row at
  the same place, §10), their vectors are moved apart, as co-activity
  moves them together.

### 9.17.3.2 A symbol for every concept: what the code has, and what is open (Claude, 2026-11-27)

Read in the source, before any text for an implementer.

*It was built once and taken out.* `7354044dd5` made a symbol for every
concept the store reads; `e7ec00d7cb` (2026-11-20) removed it, by Alec's
words then: "the rubric of 'the symbol of a concept' suggests a 1:1
correspondance that is no longer valid" (sigma-pi plan §19.101, rule 71).
`Models._SYMBOLS_MADE_FOR_A_CONCEPT` still drops such symbols from old
checkpoints, and `doc/Architecture.md`, `doc/Spaces.md` and
`doc/Glossary.md` say there is no symbol of a concept. The decision of
§9.17.3.1 reverses rule 71, with what was missing then: the Pi covers
neighbours and not its own concept alone.

*A symbol's Pi is not read as a matrix today.* `SymbolTable.pi`
(`bin/Symbols.py`, a `SparsePiLDU`) holds every member at one and is
learned by nothing: it is not a registered module. What runs at each turn
is a plain product of the members' lanes (`thing_lanes`,
`FieldProjection.seated_rung`). A symbol of one member, which is what
every word gets on first reading, passes its concept through unchanged:
the idempotent case Alec names.

*Room exists.* The table has room for one symbol for each concept row
already (`square(symbols=None)` sets it to the number of rows). Symbols
are made on demand, at most eight members each (`ENTRIES_PER_ROW`,
`MTM1.members`).

*Member lists kept beside the weights:* `SymbolTable.member_of`,
`concepts`, `brought`, `index`; `MTM1.members`; `ConceptMembers`
(`order_zero_members`) and `ConceptAllocator.brought`. About twenty
readers in `bin/` and thirty test files read `order_zero_members`.

*What refuses one concept containing another of its own order:*

1. A reader must be of higher order than what it reads
   (`_check_thing_order`, `things_reading`, and MTM's `legal` and
   `promote` in `CandidateGrowth.py`), for the columns one step back too.
2. A row of order zero may not read the store at all
   (`add_concept_edge`). The meta-concept test's word and intensity are
   both of order zero.
3. A row may not read a column whose sources include itself
   (`forbid_self_edges`): if a's Pi covers b, b cannot read a's symbol.
4. Two concepts that each contain the other are a cycle:
   `definition_depth` and `order_of` give no order for one.
5. The forward computes one order after another. A row reading a symbol
   of its own order would read lanes not yet written.

Proposed, for Alec's decision:

- **(a) Containment within an order is read one step back.** The column
  for a concept one step back exists; a concept's symbol is read from it
  where the reader is not of higher order. The transmission delay then
  breaks the cycle of 4 and gives 5 a value to read, and 1 and 3 hold as
  they are for what is read now. Mutual containment is two entries, a's
  row on b one step back and b's row on a one step back, and that is the
  condition the meta-concept looks for.
- **(b) Rows of order zero may read concepts one step back**, since the
  word and the intensity of the meta-concept are of order zero.
- **(c) The Pi is read by its weights.** The symbol of row r is symbol r,
  its principal concept at one; its coverage of neighbours is further
  entries, learned, starting at zero in MTM's pool (§9.17, 6). The read
  is the weighted product a `SparsePiLDU` computes, in place of the
  plain product, and the Pi is a registered module.
- **(d) What becomes of the other symbols**: the two-member symbol of a
  stated identity (`same_thing`) and the symbols MTM nominates for
  constituents that occur together. Either they are entries of coverage
  on a principal's Pi, and there are no symbols but the principals; or
  they are kept beside the principals with room for them.
- **(e) The lists go** in a later pass of their own (step 3), once the
  entries are read: `order_zero_members` first, then the table's.

### 9.17.3.3 Alec's answers to (a) to (d) (2026-11-27)

> a is right.
> b just needs that basic concepts can combine basic percepts across
> modalities.
> c can continue to multiply the percepts elementwise, but each percept's
> contribution is weighted. that may look like a single matrix op or two.
> d) there are no other symbols, we have two for each concept representing
> pos and neg and delayed versions of those.

And of the intensity answer made by the projection to an intensity
percept in place of the separate readout: "Question 3: yes."

Decided by these:

- (a) Containment within an order is read one step back.
- (b) Rows of order zero do not read the concept store. What is needed
  is that a concept of order zero may combine basic percepts of more
  than one modality (a word's and an intensity's in one row).
- (c) The Pi stays an elementwise product of what it reads, each
  contribution weighted.
- (d) The symbols are two for each concept, its positive and its
  negative, and the same two one step back. There are no others.
- An intensity is answered by the concepts' projection to an intensity
  percept, and the separate readout goes for it.

Claude's reading, not his words:

- By (d) the symbol of a stated identity (`same_thing`, "Felix is my
  cat") and the symbols MTM nominates for constituents that occur
  together are not made. A stated identity is the two entries of mutual
  containment, each concept on the other one step back, which is the
  meta-concept's condition (§9.17, 8). Constituents that occur together
  become the weighted entries of a principal's Pi.
- By (c) the weighted product is the one a `SparsePiLDU` computes, the
  exponent of each lane its weight; with every weight at one it is
  today's plain product.

### 9.17.4 Measured: the wide look loses nothing, and a look on the word gains nothing (Claude, 2026-11-27)

Built for §9.17.2: `SentenceField.contents` is the one content read, and
both `SentenceField.charge` (the reconstruction) and
`SentenceField.answer_charge` (the single output's text answer) score it
with `Layers.Error.pyramid`. The generate walk's answers keep
`FieldReverse.answer_pyramid_cost`, which is a different computation: it
also charges content put back that was not wanted.

Measured (`test_f_the_wide_look_and_one_look_as_the_input_grows`, slow),
on a model with `attend` and `done` alone and no training, inputs of 1 to
16 words:

- *The wide look loses nothing with length.* Every byte of every word is
  decoded right at every length. The whole input's charge is 0.35 at one
  word and 0.55 to 0.65 from two to sixteen; the floor is the strength of
  what is put back (the right byte at about 0.76, not 1), not a loss of
  content or place.
- *A look forced on the chosen word gives that word no better.* Its bytes
  come back at the same strength as from the wide look (0.762 against
  0.762). What the look does is drop every other word (their field falls
  to 0).
- *An untaught look is uniform and weak.* `RequestRead.install` starts
  `ask` at `requestReadStart` (−4), so every concept is asked at 0.018;
  the field on the word is 0.09 to 0.52 against 0.71 to 0.91 in the
  opening, and the look lands on another word in half the cases.
- *The reconstruction's charge does not charge what is extra.* It is one
  less the match over the wanted content. So a wide look that puts back
  the whole input is charged the same for the answer's word as a look
  that puts back the word alone; and an answer of nothing costs nothing
  whatever is said.
- *Nothing carries an answer's place.* A supervised answer is a string
  (`Data.text_answers`, `WhatAnswer.what`); the charge is taken at place
  zero.

So as built a look can only lose: it gives the word at the same strength
and removes the rest, and neither is charged for. For `attend` to be kept
by its use, one of these has to hold: what is said beyond the answer is
charged (so that dropping the other words pays); or a wide look gives a
word more weakly or coarsely than a narrow one (so that a look adds
detail). Open, for Alec.

### 9.17.5 How a look pays, the output's places, and the arrangement of the vectors (Alec, 2026-11-27)

*How a look is made to pay* (the open point of §9.17.4):

> percepts are returned top-k after the top-down salience projection, so
> detail is left out that an attend() will be able to gather and store in
> STM in a limited fashion. The more attention, the better the world is
> known, the better the reconstruction.

*Whether the output gets its own registry of places:* "yes, concepts
project to perceptual .what and .where codebooks/parameters."

*Whether the intensity answer should come from the reversal instead of
the readout:* "I don't understand this." (Restated to him the same day.)

*What arranges the vectors in conceptual space:*

> I had forgotten that conceptual space is signed, so the push is just a
> pull to the negative vector. So on the set of signed vectors, we have an
> orthogonalizing push and a contextual pull. I think what is most useful
> about the PI is the spread of activation, not the localization, so
> localization can be done purely by the array of activation after it has
> been spread horizontally by PI and vertically by Sigma. So that is our
> priming surface, defined structurally; we do not need a predictor for
> that part.

Decided by these:

- The wide look returns the k most salient percepts, after the salience
  projected from above; what it leaves out is the detail a look gathers.
  A look's detail is kept in STM, which is limited. The output is the
  better the more has been looked at. What is extra in an answer is not
  charged; the lesson pays for looking by what the wide look leaves out.
- The output has its own registry of places; concepts project to
  perceptual `.what` and `.where`.
- The concept vectors are signed. What pushes two apart is a pull toward
  the other's negative; with it, an orthogonalizing push and a pull from
  context. The Pi's use is the spread of activation. Where a concept is
  placed is decided by the activation as it stands after the Pi has
  spread it within an order and the Sigma across orders: that array is
  the priming surface, and no predictor is needed for it.

What exists for the first (read in the source): top-k is there in two
places and binds in neither. `Space.materialize(k)` keeps the k rows of
greatest presence. The concept field keeps `min(caps[k], count)` rows of
each order by rank and priority (`Spaces.py`, the rung loop), where
`caps` is the order's whole block of the inventory (`_order_caps`), so
all are kept. The measurement of §9.17.4 found nothing lost at sixteen
words for that reason. No key sets how many percepts a wide look
returns.

Text for the implementer (the pass after the sweep):

1. *The wide look returns k percepts.* The opening's field keeps the k
   readings of greatest salience after the priority projected from above
   (the rank and `p_rel` that exist), k a key of `data/model.xml`, a
   power of two, its default large enough that no existing model loses a
   reading. A look made by `attend` is not cut: it returns the readings
   its request narrows to.
2. *What a look gathers is kept in STM.* The readings a look returns stay
   with the STM entry the look's word makes, within STM's eight entries;
   when an entry leaves STM its readings leave with it.
3. *The single output reverses what is known.* The field reversed at
   `done` is the union of the opening's k readings and the readings held
   in STM (one row for a reading held by both), in place of the last
   look's field alone (`Looks.field_at_done`).
4. *The lesson and its measure.* The same input in and out (Alec's first
   stage, §9.11), the input longer than k readings. Measured, with no
   gate: the answer's charge with no look, with one, two, four and eight
   looks forced on words the wide look left out
   (`_attention_supplied_reading`, in the test only), and after a short
   training run with `attend` and `done` running: does the charge fall
   with looks, and does training come to take them.
5. *The output's places.* A registry of places for the output, divided
   as the input's is (`WhereRegistry`), which the reversal writes and an
   answer's place is given in. A supervised answer may carry a place.
   The lesson's answers stay at the input's own places in this pass.

### 9.17.5.1 Built and measured: looks on what was left out pay; a short training does not settle (Claude, 2026-11-27)

Built: `architecture.openReadings` (default 65,536, so nothing existing
is cut) and `ConceptualSpace.open_top_readings`, the opening's k readings
of greatest salience; `Looks.field_at_done` as what is known, the greater
of the opening and each held look at every reading (`Looks._known`); a
look held while among the path's newest eight and, where its word was
interpreted, while that word's entry is in STM (`Looks.held_in_stm`).
Not built as written: a look's readings are kept on the path
(`Looks.fields`) and not beside the STM entry, which would carry a new
field through every STM operation. In the lesson model `interpret` does
not run, so no word reaches STM and only the eight-look limit holds.

Measured (`test_g`, slow), the same input in and out, k = 4, three seeds,
the answer's charge and the share of bytes right:

| words | left out | 0 looks | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| 8 | 4 | 0.76, 0.71 | 0.70, 0.88 | 0.68, 0.92 | 0.65, 1.00 | |
| 16 | 12 | 0.78, 0.33 | 0.76, 0.35 | 0.76, 0.36 | 0.76, 0.42 | 0.67, 0.73 |

Looks forced on the words the wide look left out lower the charge at
every step. With nothing cut a look neither helps nor harms (the bytes
are the same to the last digit). The answer's cost gives the request's
weights a gradient on a cut opening.

One untaught look, unforced: it lands on a word the opening kept. Its
field is 0.36 to 0.39 on that word and 0.07 to 0.09 on the left-out ones,
against 0.84 to 0.91 for the opening on a kept word. The charge is lower
than with no look on 8 words (0.72 against 0.76) and higher on 16 (0.81
against 0.78), though every byte is then decoded right; why it rises is
not yet found.

Training, three rounds, nothing forced, three seeds: one moved from no
look to looking (the paths that looked cost less), one from looking to
none, one did not move. Too short to say whether looking is learned.

### 9.17.5.2 Each look returns its own percepts, about 256; nothing is merged (Alec, 2026-11-27)

On §9.17.5.1, Alec:

> looks return more like 256, so the model sees mostly large percepts at
> first, that tile the whole .where and require attention to see details.
>
> "Where a look and the opening both held a reading, the implementer let
> the look's value replace the opening's." is not correct. Since every
> look is a new STM slot, the returned percepts differ in location. So
> attention has both overview and fine detail, if both slots percept
> tensors are used as input. I am not clear if we should keep 256 for
> each look, thats a lot for words and a little for an image.

And of the arrangement of the concept vectors (§9.17.6, 1): "yes, the
arrangement is part of 1.4".

Decided by these:

- A look returns about 256 percepts, the opening's wide look and each
  later look alike. The wide look's are mostly large percepts that tile
  the whole `.where`; detail needs attention.
- Every look is a new STM slot holding the percepts it returned. Looks
  differ in place, so their percepts differ. Nothing replaces anything
  and nothing is merged: the overview and the detail are both there
  because both slots' percept tensors are used as input.
- The arrangement of the concept vectors (§9.17.3, §9.17.5) is part of
  item 1.4.

Open, his: whether 256 is kept for each look, "a lot for words and a
little for an image".

What this corrects in §9.17.5 and §9.17.5.1 as built: the cut is on
percepts and not on the word brackets' readings; a look is cut as the
opening is; `openReadings` at 65,536 is not the wanted default; and
`Looks._known`, which keeps the greater of the opening and the looks at
each reading, goes: what is reversed is the percepts of every slot held
in STM, side by side.

Claude's reading, not his words: why the wide look returns the large
percepts. A request has a place and an extent (`RequestRead`'s `where`
and `where_end`, `spatial_match(choose_extent=)`). A percept is matched
by how well its own extent fits the request's, so a request as wide as
the whole `.where` takes the percepts that are as large as it can find
and a narrow one the small percepts inside it; the k of greatest match
are returned. To be checked against what the bank holds before the text
is written.

### 9.17.5.3 Which 256: filtered by salience, centred on the window's width (Alec, 2026-11-27)

To Claude's reading of why a wide look returns large percepts, Alec:

> Regarding the size of the percepts, we filter on the salience map, which
> gives us location and content filtering. Within the location and
> content, the middle of the 256 should be a percept that approximately
> fills the width of the window. Parts of that are the bottom 128, wholes
> are the top 128.

Decided by this: the salience map filters by place and by content. Of
what passes, the 256 returned are ordered by size about the window: the
middle one is a percept that about fills the window's width, the 128
below it are its parts and the 128 above it are wholes that hold it.

This replaces Claude's reading in §9.17.5.2 (the k of greatest match of
extent). Asked whether, within each half, those nearest the window's
size are taken first, Alec: "yes, nearest the windows size." So within each
half the percepts taken are those nearest the window's size first, the
parts from the largest down and the wholes from the smallest up, among
those the salience map passes; a half with fewer than 128 is left short
and its places empty. A look as wide as the whole `.where` has few
wholes above it, so nearly all it returns is parts, largest first: the
large percepts that tile the `.where`.

### 9.17.5.4 What the code has for the 256, and what the pass needs (Claude, 2026-11-27)

Read in the source.

- *The 256 exists.* `architecture.attendedPercepts` is 256
  (`BasicPercepts.attended`): a look reads at most that many occurrences
  of the sentence's bank, ranked by their share of salience. The opening
  has no share, so above 256 occurrences it takes 256 at random. There is
  "no order by extent". `openReadings` (§9.17.5.1) is a second cut on the
  wrong thing and goes.
- *What an occurrence is, for text:* each byte, runs of several parts,
  each spelled form found, the whole spans of the analysis, and each word
  bracket. The bracket of the whole input is made and discarded
  (`FamiliarTier.open_sentence`). About 25 to 40 occurrences for 4 words,
  100 to 150 for 16, 400 to 600 for 64 (estimated from the code, not
  counted), so 256 binds for text only above some 45 words. *For an
  image:* one occurrence for each place above zero, and one for each
  connected run as its box; a scene of 8 by 8 by 8 is 512 places, so 256
  binds.
- *The request has no window.* `RequestRead` gives which concepts are
  asked and two linear directions over place (`where`, `where_end`). No
  width is expressed, and "as wide as the whole `.where`" cannot be said.
  An occurrence's extent does not enter what a look reads.
- *What a look returns is a field over word brackets.* The occurrences
  read are folded into their word's reading before the field is made
  (`read_bank`, `PerceptField`), so nothing larger or smaller than a word
  stands in it for text.
- *An STM slot has no percepts.* `STMChunks` has fifteen fields for a
  slot, none of them what a look read; a slot is made only when a look's
  word is interpreted and shifted.
- *The reversal* takes a field over readings with their wires and pastes
  each back at its place, adding where places overlap.
- *The opening is not made as a look:* `open_sentence` reads the bank
  with no request.

What the pass needs, in order:

1. The request gives a window: a place and a width. The opening's
   window is the whole `.where`.
2. An occurrence's size is its span's length. Of the occurrences the
   salience map passes, those returned are ordered about the window's
   width as §9.17.5.3 says, 128 parts and 128 wholes, in place of the
   order by share alone and of the random draw. The bracket of the whole
   input is kept as an occurrence, since it is what fills the widest
   window.
3. What a look returns is its occurrences, each a reading at its own
   span, beside the field over word brackets that the grammar's word
   choice uses.
4. Every look makes an STM slot holding the occurrences it returned (a
   sixteenth field of `STMChunks`: their indices into the sentence's bank
   and their activity), whether or not its word is interpreted.
5. The single output reverses the readings of every slot held, side by
   side; where two paste at one place the stronger stands, as the
   decoding of bytes already takes the greater.
6. The lesson is on an input where 256 binds: a scene, or text beyond
   some 45 words.

Asked whether the window of item 1 is to be two more outputs of the
request's network, Alec (2026-11-27):

> the saliency map is done by reverse() from the activated concepts: it is
> already implemented.

So item 1 is not built as written: the request gets no outputs for a
place or a width. The window is the salience map, which exists
(`Salience.salience`, `SalienceMap.events`: the concepts asked, taken
back through the Sigma and the Not to the occurrences of the bank). It
filters by place and content as it stands. Claude's reading, not his
words: the window's width, about which the 256 are ordered, is read off
that map as the extent over place of what it passes.

Claude then proposed giving the opening "the map of attention fully
open". Alec: "What does that mean? the salience map depends on conceptual
activation, and if there is no attention, where are you getting that
activation from?" It meant nothing that exists, and is withdrawn. At the
opening no concept of the sentence is active yet, so there is no map from
this sentence to filter by. What there is: no mask (attention is a mask,
§9.5, and open is the mask absent), the whole `.where` as the window, and
so the choice of the 256 by size alone, the largest first; and whatever
activity was there before the sentence (the priority the priming surface
carries, `p_rel`), where there is any. The first map of the sentence is
made from the concepts those percepts light, and filters the look after.

### 9.17.5.5 The percepts of a look: text for the implementer (Claude, 2026-11-27)

By §9.17.5 (how a look pays), §9.17.5.2 (each look its own percepts,
nothing merged), §9.17.5.3 (which 256) and §9.17.5.4 (what the code has;
the window is the salience map; the opening has no map).

1. *What goes.* `architecture.openReadings`,
   `ConceptualSpace.open_top_readings`, `Looks._known` and
   `Looks.held_in_stm` (§9.17.5.1). The count is the one that exists,
   `architecture.attendedPercepts` (256).
2. *Size.* An occurrence of the sentence's bank has a size, the length
   of its span (`PerceptBank.span`). The bracket of the whole input,
   which `FamiliarTier.open_sentence` discards, is kept as an occurrence.
3. *Which occurrences a look returns* (`BasicPercepts.attended`). Of the
   occurrences the salience map passes (`SalienceMap.events`, a share
   above zero), the window's width is the extent over place of what
   passes. Half of the count are parts and half wholes: the parts are
   the occurrences no larger than the width, taken from the nearest the
   width down; the wholes are those larger than it, taken from the
   nearest up. A half with fewer is short and its places are empty. This
   replaces the order by share alone.
4. *The opening.* It has no map of this sentence. Its window is the
   whole `.where`, and its occurrences are chosen by size alone by the
   rule of item 3 (so the largest first), weighed by whatever priority
   was there before the sentence (`p_rel`) where there is any. This
   replaces the random draw above the count.
5. *What a look returns.* Beside the field over word brackets, which the
   grammar's choice of a word reads as now, the look's occurrences as
   readings, each at its own span with its own wires (from the bank's
   table), their evidence as `read_bank` computes it before it folds
   them into words.
6. *Every look is an STM slot.* `STMChunks` holds, for each slot, the
   occurrences its look returned: their indices into the sentence's bank
   and their activity, the count wide, preallocated with the rest of
   STM. A slot is made at every look, the opening's included, whether or
   not the look's word is interpreted; where the word is interpreted and
   shifted, it is that word's slot. STM's capacity (eight) and its rule
   of what leaves hold.
7. *The single output* reverses the readings of every slot held, side by
   side on the reading axis, each at its own place; where two paste at
   one place the stronger stands. This is `Looks.field_at_done`.
8. *Measured, no gate* (in place of `test_g`): on a scene of 8 by 8 by 8
   and on text of 64 words, the count of occurrences in the bank; what
   the opening returns (how many, of what sizes); the answer's charge
   and the share put back right with 0, 1, 2, 4 and 7 looks, each look's
   window forced in the test onto a part the looks before did not cover;
   how many of a look's 256 are filled when it is on one word; and a
   short training with `attend` and `done` running.

### 9.17.5.6 Built and measured: the slots are there; a look gathers almost nothing (Claude, 2026-11-27)

Built as §9.17.5.5: `BasicPercepts.chosen` and `about_the_window` (the
choice by size about the window), the whole input's bracket kept, the
opening chosen by size with `Salience.before_the_sentence` for ties,
`read_bank(each=True)` and `SentenceAttends.occurrence_readings` (a look's
occurrences as readings, `Understanding.HeldField`), two fields of
`STMChunks` for a slot's percepts with `hold` and `held_percepts` and the
kind `LOOK` for a slot a look alone made, and `Looks.field_at_done` as
every slot held side by side, pasted with the stronger standing.
`openReadings` and the merging of §9.17.5.1 are gone.

Two things are wrong, both in Claude's text and not in the building:

1. *The wholes' half is always empty.* The text took the window's width
   as the extent of everything the map passes, so nothing that passes is
   larger than the window. Every look returns parts only, 128 of the
   256.
2. *A look on a word returns 3 of 256.* Only occurrences the asked
   concepts read get a share (`min(share, own)`), and a word's own bytes
   get none. So a look does not gather the detail inside its place.

Measured (`test_g`, slow). Text of 64 words: 351 occurrences; the opening
returns 128, the whole input first, leaving out 223 of the 264 single
bytes. Forced looks: the charge stays at 0.49 to 0.50 from none to seven
looks, and the bytes put back right at 0.91, rising to 0.94 only at
seven. A scene of 8 by 8 by 8: 513 occurrences, the opening returns the
box and the first 127 places; no look reads a scene. Training, three
rounds: not learned; a run that takes all 32 looks fills STM and puts the
opening's slot out, and its charge is 0.93.

Open, for Alec: what is taken as a look's window, and which occurrences
are candidates for its 256 (below, asked the same day).

### 9.17.5.7 The frame of a look, the two towers' names, and what drives attention (Alec, 2026-11-28)

His words, in the order given.

On the frame: "The window is the salient place: that much seems easy to define. In our case, the
middle part should continue to be the one best approximating the width, while being fully
contained. Larger parts would be trimmed above if displayed representationally, but the display is
encoded, so they can still be displayed by code, as long as their locations (.where ) are
appended. Since the model is mostly looking for words and our parts generally stop becoming larger
parts there, the space for larger entities will have to be filled with properties."

"Also, our view may not now have a full tiling above (we can zero-fill), but let's persist in
keeping the requested content in the middle of the returned frame for consistency."

On the names: "Bottom-up and top-down should apply to the whole conceptual stack, not just
percepts, so better to say part-rooted particles and whole-rooted properties to convey the
differences between the two towers."

On the code: "Negative evidence lanes were removed, and in any case, were the negative signal of
presence for a basic percept, not constitutive of its code (This is hopefully a doc issue, not a
an architectural issue)."

On both: "if we run all of these percepts through the conceptual orders, and set symbol lanes to
take the max of all values they take on, do we end up with a heterogenous conceptual read that
shows both over the perceptual field?" and then: "So a broad attention will display
heterogeneity, and a tight attention will scope a single concept and eliminate both. This is the
driving mechanism for attention."

My reading (Claude), each to be corrected by him:

- The frame is `attendedPercepts` wide. The middle is the largest particle that lies wholly inside
  the window. Below it, the smaller particles inside the window, largest next to the middle. Above
  it, first the particles that contain the window, smallest first, each given whole by its code
  with its own `.where`; then the properties of the middle percept, narrowest first; then zeros.
  A position in the frame means the same in every look.
- *Particle* and *property* name the two kinds; *part* and *whole* name the relation only;
  *inside* and *contains* are said of places.
- A code is 64 coordinates in the tower of particles and 64 in the tower of properties, then
  `.where` and `.when`. It has no against lane. Measured in the source (2026-11-28): no code holds
  one; three readings still write against values at percepts (`read_word`, `thing_events`,
  `read_points`), and several tensors keep an empty second lane. Whether those go is his to say.
- Each concept's positive symbol takes the greatest of its values for over the percepts, its
  negative symbol the greatest of its values against. Both lit is "both" across the field. At
  order zero the field is already computed per occurrence (`order_zero_both`).
- What a look is for: a wide look reads a concept both for and against; a look narrowed to one
  place reads it one way. Open, mine: a particle that contains the window stays in the upper half
  of the frame, so a both across sizes (`archery` over `archer`) is not removed by narrowing the
  place alone.

### 9.17.5.8 What and where unmuxed; the salience map does the binding (Alec, 2026-11-28)

This replaces the frame of §9.17.5.7 and the table of 256 muxed rows of §9.17.5.2 to §9.17.5.5.
His words, in the order given.

On the three readings that still write against values at percepts: "that sounds correct, since
that negation can still enter in but only at the symbolic level; animals remain grounded in
whatIs."

"I wonder if we can let attention operate on the symbolic activations (now seen as superior to
conceptual activations because of their ability to aggregate and their approximate 1:1
representations of them). Then we don't need a window of any particular size, and the percepts are
known to whatever degree the perceptual/symbolic wires get lit. This is another move where
wires/activations are informative, rather than the transmission of codes themselves."

"What the frame provides that is otherwise lost is the muxing of .what activation and .where
activation. I do not know how to do that with just wires."

"So the read of heterogenous symbols should go ahead. The replacement of percept-by-content with
percept-by-activation is more efficient, but pi's operating over the percepts offers a benefit
that operating on their activations cannot recover; namely, the weighted product of the
perceptual space (which does not exist for symbols). But the data copies are a result of muxing
.what .where .when If we let PI operate on those domains independently and let attention "figure
out" what is where by narrowing to determine, we save data copy at the expense of more
attendings."

"The third option is what I had done a while ago within a Subspace. Hopefully that still exists;
the demuxed channels exist there, and we can have an .active or .index that ranges over them.
What you are suggesting is that we never call materialize() to get the muxed vector (although at
that time, perceptual and conceptual spaces were bound tightly). But I guess I want to disagree
that binding on what and where happens. Faces are a good example; features are turned upside down
and we don't even notice."

"So at a given attended location, we see what and where, but these two are not muxed; but the
conjunction of what's and where's will trigger frequently occurring collections, such as a smile
or a word that can exist within that soup without needing a one:one binding. Practically, I see
PIs as being able to operate on the unmuxed spaces, then, as driven by attention. Those form basic
percepts *in each modality*, which are combined at the sigma that forms basic concepts."

"This is great, but preserve the complexity of attention; it is a salience map, not a single
.where, and that complexity is what solves the binding."

My reading (Claude), each to be corrected by him:

- `.what`, `.where` and `.when` are read as separate channels, never muxed into one row
  (`SubSpace` in `bin/Spaces.py` still has `demux`, `mux` and `materialize`; the percept bank
  builds its own muxed table today). A Pi over each channel makes basic percepts of that
  modality; the Sigma of order zero joins them into basic concepts (§9.17.3.3 b).
- Attention is the salience map made by reverse from the lit symbols: graded, of any shape,
  over both the what and the where. It multiplies the located input. Above that point nothing
  holds a what bound to a where. The map's shape is what selects one thing's whats and wheres
  together, so narrowing the map is what binds.
- No single window, no middle percept, no ordering by size. What I wrote of a where "relative to
  the attended place" is withdrawn with it.
- Order inside a form rides in the what: a form is its two parts one shorter, so `dog` and `god`
  differ in their runs. A known form supplies its own order; an unknown string is taken in by
  narrowing.
- The Sigma sums, so under a wide map a basic concept may be lit by a what and a where that
  belong to different things. That and "both" on a symbol are the same condition, and one
  narrowing settles each.
- Open, mine: what makes a where-percept placeless (a smile anywhere). His earlier answer was to
  vary the place in training.
- A toy before a pass (known and unknown words, separate channels, looks counted).

### 9.17.5.9 The toy for the unmuxed read (Claude, 2026-11-28)

Alec: "Go!" A toy in logic only: places on a line, every value 0 or 1, nothing learned. The
located input is the only thing that holds a what at a where. A look multiplies it by a map over
places and gives two channels with nothing bound between them: the set of particles lit (no
counts, no places) and the set of places lit. Particles are the bytes, the runs of two met in
4,096 known words, and those words. The map from a symbol is every place its particle occupies.
Two draws of words; the two agreed to the second figure.

| Question | Result |
|---|---|
| Known words under the whole field, 2, 4 and 8 of them | The set of words is found every time. Their order is not: chance is 1/2, 1/24, 1/40,320. |
| The same, then one look a lit word, the map made from its symbol | The order is right every time, in 2.4, 4.7 and 9.4 looks. The looks above the word count are words lit inside longer ones (0.4, 0.7 and 1.4 a scene). |
| An unknown word alone, read as bytes and stored runs of two | One string fits with no look for 100% of words of three letters, falling to 78% at eight. Mean looks to settle it: 0.0 to 0.3. |
| An unknown word alone, read as bytes only | No word is settled with no look. Mean looks 1.9 at three letters, 5.8 at eight: a look a distinct byte, less one. |
| A word known only as a collection of runs, no stored form, under the whole field | Words lit though nowhere in the scene: 1 to 2 a scene of 4 words, 8 of 8, 45 of 16. |
| The same, after one look with the map from the collection's own runs | 2% to 5% of those still pass, on the where channel alone (one unbroken run of the word's length). Every word that is there passes. |

What it shows. The what channel alone carries a known form, and the runs carry nearly all of the
order of an unknown string, so looks follow unfamiliarity and not length. A collection with no
stored form is lit falsely under a wide map, more with every word added, and one look shaped by
its own symbol removes nearly all of that with the where channel only. That is the binding done
by the shape of the map.

What it does not show. Nothing is graded and nothing is learned; the map is given by a lookup, not
by reverse through weights; places are absolute, so nothing is said of a where-percept being
placeless; the when is left out.

### 9.17.5.10 The unmuxed read: text for the implementer (Claude, 2026-11-28)

Decided in §9.17.5.8; the toy is §9.17.5.9. This text replaces §9.17.5.5. Names are the source's
(surveyed 2026-11-28). Where a fact stated here is not what the code does, report it and build
nothing around it.

**What stays.** The bank (`PerceptBank`, `BasicPercepts.lookup`, `value_bank`, `with_things`) is
the located input and is the one place a what stands at a where. A word's reading keeps its
bracket; that is a map handed over by the lexer and is not changed here. `read_bank` still reads
each row at each occurrence as `part * whole * at`.

**Part 1. A row of the first Pi has one modality.** A row reads the what (a form's row, a value's
row, a conjunction of such), or the where (a place row), or the when. None reads two.

- `where_entries` and `when_entries` are learned on place rows only. On every other row they are
  held at zero and take no gradient.
- A place row holds no what. Where `Places.meet` finds a what shared under a cone
  (`PlaceRows` `(plus, minus, what)`), the place row is made with `what = None`, and the concept
  that `Places.bring` makes reads the place row and the row of that what, two entries of its
  Sigma, each begun as `bring_concept` begins an entry. If no row holds that what, report it.
- A conjunction (`reserve_conjunction`) takes members of one modality. What joins a what to a
  where is a concept's Sigma.

*Amended 2026-11-28, after the first build.* Alec: "Basic percepts are formed at order zero as
the result of pi matrices operating on different modalities. Outputs of the pi's from all
modalities are available to the shared sigma." And: "The pi's coming out of the separate
modalities are included as edges in a sigma by the MTM, as before."

And: "Modality only exists at the first pi. After that it is ignored by the architecture,
although it will be separated by the gradient."

My reading (Claude). A row of the first Pi reads the wires of one modality; that is the only
place the code knows a modality. A basic percept, once made, is an output like any other: MTM
adds it as an edge of a concept's Sigma without regard to where it came from, and nothing above
the first Pi tests, groups or separates by modality (`one_modality` is asked only where a
first-Pi row is written over wires). How a conjunction of two concepts is written is open below.

**Part 2. The map is over places, and its shape is all that binds.** In `Salience.salience`:

- The request is over symbols. It goes down by the Pi that made them, read in reverse on the
  entries it has and no others: a member's share of a symbol's ask is the ask times the member's
  weight times the product of the other members' values, each raised to its weight, at the
  current field (`_concepts_asked` with `field=`, which no caller passes today). It is written as
  that product, with no division by the member's value. Then to rows by `rows_asked` as now. A
  request over concepts with no symbol table reads as now.
- A place row's share goes down to the where wires by the first Pi in the same way
  (`BasicPercepts.where_share`, which has no caller today).
- Nothing is multiplied across modalities in the map. An occurrence's share is the sum over the
  rows asked of `asked * read`, as now.
- A what is joined to a where in two places, and the request goes down through each as it is.
  A concept's Sigma over basic percepts of each modality: a sum, so the concept's ask reaches its
  what row and its where row each on its own, and an occurrence that holds either takes a share
  (`rows_asked`, as now). A symbol's Pi over concepts: a product, so each member's share carries
  the other's value, and most passes where both hold. Alec, 2026-11-28: "the pi applies to the
  modalities of perceptual space or to conceptual space, to create the symbols... on those
  entries where MTM has made the eight matrix non-sparse" ("eight" read as "weight", mine), and,
  correcting me: "In fact, they can be joined by a sigma over basic percepts of each modality."
- The MTM manages which entries exist on every implicit matrix, the first Pi of each modality
  among them ("I think it needs to manage sparsity on all sigma/pi implicit matrices"). That is
  step 3 and is not in this pass; the request goes down by the entries that exist.
- The share then spreads by containment: an occurrence takes the greatest share of any occurrence
  that contains it, itself among them. Use the bank's own containment (`bank.scope`, and
  `parthood` for an image's bank); add no second arithmetic on spans. An occurrence that contains
  a lit one takes nothing from it. So the map from one word's symbol passes that word, its runs
  and its bytes, and no longer form that holds it.
- `SalienceMap.events` loses its second lane (it is always zero); `rows_read` likewise.
- The opening is as decided in §9.17.5.4: no map, every occurrence at its own activity.
- The location rows that `RequestRead.forward` appends, and `spatial_match`, are left as they are.

**Part 3. A look returns the rows it lit, not occurrences.**

- A look reads the bank once under its map: each row's value is the greatest over occurrences of
  `part * whole * at`, with `at` carrying the occurrence's share. What rows and where rows are read
  the same way and come back in one list.
- `Looks.returned` gives the `attendedPercepts` rows of greatest value, `index [B, A]` (a row of
  the first Pi, -1 for none) and `activity [B, A]`. The value keeps its gradient to the request
  that made the map.
- `STMChunks.hold` writes them to `chunk_percepts` and `chunk_percept_activity`, the latter now
  `[B, C, A]`. A LOOK slot's `chunk_where` is the where wires of the least place its map passed,
  each place weighed by its share (differentiable, as `table_of` makes them), and its
  `chunk_when` the present tick.
- `chosen`, `about_the_window`, the halves by size, `occurrence_readings`, and `table_of` as
  called from a look are removed. `attended` stays where `prepare` uses it.
- An image's and a number's look go the same way (`ImagePercepts.py:125`).

**Part 4. At `done`, each held slot is one reading.**

- `Looks.field_at_done` builds the `HeldField` from the slots alone, with no read of the bank: for
  slot `e`, the first Pi's rows at their held values; the order-zero Sigma over them
  (`order_zero_field`); the orders above by `cs_forward_content`; `wires` from `chunk_where`.
- Symbols over the slots are the greatest on each lane (`ConceptEvidence.union`, already used by
  `symbol_lanes`). Nothing is netted between slots. A concept for in one slot and against in
  another shows both lanes.
- `FieldReverse._reverse_core` pastes a `HeldField` as now. A form unfolds its own bytes from the
  slot's place (`_spelling_definition`, `codebook`).

**Tests** (targeted; one sweep follows the pass). No seed is set to pass, none is skipped.

1. After a training step on a sentence, `where_entries` and `when_entries` are zero on every row
   that is not a place row, and no place row holds a what.
2. A request of one word's symbol alone, on a sentence of four known words: the look returns that
   word's row and the rows of its runs and bytes; it returns no row of a form found only in
   another word, and no row of a longer form that holds the word.
3. A symbol whose Pi holds a what's concept and a place's concept, asked alone, gives each member
   the share stated in Part 2 (checked against the product computed by hand), and passes most
   where both hold. The two concepts' own symbols asked together pass each on its own.
4. A LOOK slot holds rows of the first Pi and a single lane; `hold` and `held_percepts` agree.
5. `field_at_done` on two held slots reads no table of the bank (count the calls of `table_of`
   and `read_bank`).
6. Two slots, a concept for in one and against in the other: its symbol's two lanes are both
   above nothing at `done`.
7. The gradient of the answer's charge reaches the request of a look.
8. Slow, measured and reported, not asserted: the measure of §9.17.5.6 again (`test_g`): the
   answer's charge on 16 words with no look, with one untaught look, and with one look whose
   request is one word's symbol.

**Left for the pass after this one.** The three readings that write against values at percepts
(`read_word`, `thing_events`, `read_points`) and the empty second lanes on a code
(`PerceptBank.codes`, the what columns of `table`, `SparsePiLayer3.value`,
`PerceptBank.activity`), agreed on 2026-11-28.

**Open, for Alec.** A word's bracket stays a map
handed over by the lexer. What makes a where-percept placeless is left to teaching.

### 9.17.5.11 Full matrices at the basic level, and the three things held back (2026-11-28)

Alec, on a first-Pi row: "Not 'two', just some number. Pi's weight parts and wholes in the
mereological space of the item it is intended to identify. And those mereological spaces are
modal, so the pi's are modal also. Sigmas happen on top of the pi output." And: "To make things
easier, I wonder if we can temporarily have full matrices at the basic level for both pi's and
sigma's, so we don't have to worry about getting the sparsity right [during] the implementation."
And, on going ahead: "hopefully we can implement the other things in the list like heterogenous
attention, which will probably be blockers for this refactor."

The rest of this section is text for the implementer (Claude). It continues the uncommitted
build of §9.17.5.10 in the same checkout.

**Part 1. Full matrices at the basic level, behind one setting.** A new setting in
`data/model.xml` (suggested name `basicFullMatrices`, default off; on in the small
configurations whose `basicPerceptCapacity` is 256). When it is on:

- The first Pi of each modality holds every entry: percept rows by that modality's wires (the
  what columns for a what row, the where wires for a place row, the when wires likewise). A row
  still reads one modality; that is the only place a modality is known.
- The order-zero Sigma holds every entry: concept rows by basic percepts.
- An entry begins where it changes nothing (a Pi weight that contributes a factor of one, a
  Sigma entry of zero), so an untaught model answers as it does with the entry absent. The
  gradient alone moves them. Nothing is written by rule.
- MTM still reserves a percept's row and a concept's row. It no longer chooses their entries:
  with the setting on, `FamiliarTier.promote_candidates` writes no conjunction row and tests
  no modality or member count (`one_modality`, `len(p) == 1`), and `link_holders` /
  `bring_concept` begin nothing that the full matrix already holds.
- If the setting is on and the Sigma would exceed 2^24 entries, raise at construction with the
  two sizes. With the setting off the code is as it stands.

Tests that check a written structure (the XOR table's exact error, a conjunction's row at
weight 1, a holder's entry at -1) become tests of what is learned under the setting. Report each
one changed and how many steps it needs. No test is skipped, expected to fail, or given a seed.

**Part 2. No against value at a percept's reading.** Agreed 2026-11-28: "negation can still
enter in but only at the symbolic level; animals remain grounded in whatIs". Remove the against
value written by `read_word` (the "Absence is negative evidence" passage in `Spaces.py`),
`thing_events` and `read_points` (`ScalarPercepts.holds`) in `BasicPercepts.py`, and then the
second lanes that are left empty: `PerceptBank.codes`, the what columns of `table`,
`SparsePiLayer3.value`, the duplicate lane of `PerceptBank.activity`, and comments that speak
of them. Evidence against a concept is an order-zero Sigma entry learned below zero, and the
negative lane of a symbol.

**Part 3. The heterogeneous read drives attention.** A symbol has a positive and a negative
lane; read over the whole field by the greatest per lane (`ConceptEvidence.union`), a symbol lit
on both lanes is *both*. Alec: "a broad attention will display heterogeneity, and a tight
attention will scope a single concept and eliminate both. This is the driving mechanism for
attention."

- After the opening and after each look, each symbol's both (the lesser of its two lanes) is
  read from the symbols as they stand.
- That value is one more term of the request over symbols in `Salience.salience`, added to the
  terms already there. It goes down by the symbols' Pi as the rest of the request does and
  makes the map. Nothing else is added: no threshold, no forced look, no chosen symbol.
- Whether a look is taken, and where, is still the model's output. Report, on the test 8 scene
  and on a scene made to hold one concept for and against, the both of each symbol before and
  after one look so directed.

**Part 4. Tests and report.** The eight tests of §9.17.5.10 still pass. Add: an untaught model
answers alike with the setting on and off; a concept's what and where, taught together, each
come to hold an entry in its Sigma with the setting on, with no rule writing either; the XOR
lesson is learned with the setting on; no reading returns an against value for a percept; a
symbol shown for in one place and against in another is both under the whole field and not both
under a map on one of them. Then run the ten tests that failed after §9.17.5.10 and report each.

**After the build (6fa75a37e6).** Asked whether the full order-zero Sigma learns from the answer
or from reconstruction, Alec: "Yes, from the answer". Built so
(`Models.objective_parameter_groups`).

Text for the implementer, the pass that follows (Claude):

1. *The Sigma's way back is full too.* Alec: "'should be made full both ways.', also under the
   model parameter." With the setting on, the way back of `SparseSigmaLDU`
   reads the full entries as its way up does, so a request and a reconstruction go down by the
   same matrix. `rows_asked` then needs no separate transpose of its own.
2. *The second lanes that remain.* The what columns of `PerceptBank.table` and the duplicate
   lane of `PerceptBank.activity` become one lane; the where and when wires keep theirs. Every
   reader of the table is changed with it.
3. *Three tests, each traced to its cause before anything is changed.*
   `test_the_answer_depends_on_the_spoken_request` (answers empty);
   `test_a_place_concept_asked_lights_its_own_readings_band` (two place rows tie on salience);
   `TestXorExactCliReconstruction::test_output_mse_is_crisp` (the command line's Adam stops at
   0.17 where LBFGS learns it). A cause that is a design choice is reported, not decided.

**Static review of 6fa75a37e6 (an Opus reader, 2026-11-28; no test run).** Clean: the full
Sigma's shapes and indices, the 2^24 limit, the removal of the against value at the three
readings, the modality mask on where and when entries, the slots and the field at `done`. To
repair, in the pass after the one above unless marked:

1. The spread by containment of §9.17.5.10 Part 2 is not in `Salience.salience`. Open: where
   one occurrence's containing another is read from.
2. `order_zero_both`, `ConceptSpread.structure` and `FieldReverse`'s `sigma.reverse` read only
   the sparse entries under the setting (given to the running pass).
3. `Salience._down` multiplies the other members' raw values; `_through_symbols` raises each to
   its weight, so an entry of weight zero must give a factor of one going down too.
4. `Salience.both_of` reads a concept's row of the field; a symbol's both is to be read from the
   symbol's two lanes after the symbols' Pi.
5. `SentenceAttends` `present_band` calls `int(model.present())` at every look: a host read.
6. Under the setting `bring_concept` still writes a sparse entry at one beside the full entry,
   so that entry is held twice and learns at twice the rate; and a promoted conjunction reads
   one with the setting off and zero with it on.
7. `SentenceAttends.request_occurrences` and `LookForecast` call the map without the field, so
   the forecast is graded against a different map from the look's.
8. `test_item17_table.py:194` asserts the two-lane shape of `codes` (given to the running pass).
9. `Places.what_rows` returns `None` silently where no row holds a place's what, and matches
   codes by exact equality.
10. `BasicPercepts` still adds the whole-input bracket as an occurrence above
    `attended_capacity()`; `_refresh_basic_selectors` still writes entries by rule under the
    setting; `kept_percept` and `FeatureTable` do not read `what_entries`, and `what_entries` is
    not in the answer's parameter group; `PositiveEvidence.py:218` counts a lane now always
    zero; `test_v5` returns early under the setting.

**Built (aa39dc4900), and the sweep of 6fa75a37e6.** The Sigma is read both ways by the full
entries (`back_rows`, `entries_read`); the table's what columns are one lane. A full sweep of
6fa75a37e6 on a copy stopped for memory at 4,432 of 7,896 cases
(`test_one_backward_standing.py::test_native_packing_after_training_with_selected_backward[True-0.0]`,
8.42 GiB against a limit of 8) with 44 cases failing in 27 tests.

Text for the implementer, the repair pass (Claude):

1. The repairs 3 to 7, 9 and 10 of the static review above. For 6: under the setting a
   concept's own entry is held once, in the full matrix, begun at one there; no sparse entry
   is written beside it.
2. The duplicate lane of `PerceptBank.activity` becomes one lane, with every reader.
3. Every case the sweep found failing, each traced to its cause and repaired where the cause is
   a defect of these builds against this section and §9.17.5.10; and the memory of the test
   that stopped the sweep, compared with 65b3daccf7.
4. Left as they are, for Alec: the spread by containment; the place concept's readings band
   (a place where no reading starts); the command line's optimizer for XOR; the spoken
   request, which fails since 778e41ce78 because every output candidate's request roles are
   zero.

**Alec on the review's findings (2026-11-28), in his words.**

- On the spread by containment: "The values are multiplying each other, so it's a perfect basis
  for correlation analysis, or a multiple inner product that determines a location in
  mereological space, which should mean 'same parts and same wholes'. Its parts are just the
  smaller codes."
- On the full Sigma: "If we can't keep the full matrix, perhaps we can figure out a better way
  to make it sparse at the end of the range."
- On the symbols' Pi going down: "'the way up raises each to its weight' does not sound like the
  pi matrix... I think there was a problem with not building admissibility into the weight
  matrix. The pi weights should determine the receptive field, not a separate members list."
- On a symbol's both: "The symbols both should be read from the pi, and the hypercone should be
  kept narrow."
- On the forecast's map lacking the both term: "This sounds like a mistake, we want reasoning to
  take account of all four logical possibilities."

My readings (Claude). Containment is read from the codes, not from spans of places: one
occurrence's parts are the occurrences whose codes are parts of its code, by the same graded
product of parts and wholes that reads a row at an occurrence (`held_at`). The symbols' Pi has
one matrix of weights and no member list beside it (to-do 3 of the item); a weight of zero is
"not in the receptive field" and counts as one going up and going down alike.

**The spread is the cone's own weights (Alec, 2026-11-28).** "I'd like to let the cone decide
what to cover based on what parts tend to be present when the whole is also, which gives
necessity and measure instead of a strict list." My reading (Claude): there is no separate
spread by containment and no list of an occurrence's parts. A row's learned weights over the
what columns (`what_entries`, full under the setting) are what it covers; a request that
reaches the row goes down by those weights to its parts, as the first Pi's way back. The
"spread by containment" of §9.17.5.10 Part 2 is withdrawn.

Raised, not built: "the presence of a mereological vector is the max over the presence of the
parts (or rather, one minus the distance between itself and that". "Might be used where we
currently use 1 or 0 for presence or absence."

**Three answers after the repair pass (Alec, 2026-11-28; 802c9e8a74).**

- The sparse and the full matrix: "If you mean that we now have sparse and full matrices Side
  by side, that is a problem we need to fix. If you are saying that parts can be parts in
  different wholes, I don't see a problem."
- XOR trained by the command line: "Adam".
- The place of a space, where no reading starts: "a space should have a part code, since it is
  ascii. If we are eliminating it by asking for letters only, we need to let attention learn to
  specify the property that specifies 'letters' as ORd runs on the ascii character set."

Text for the implementer, the pass that follows (Claude):

1. *One matrix at the basic level.* With `basicFullMatrices` on, the order-zero Sigma is the
   full matrix alone: no sparse entry is written or read there, `SparseSigmaLDU` adds nothing
   to it, and every reader (`entry`, `entries_read`, `rows_reading`, `back_rows`,
   `StructureRead.readers`) reads the full matrix only. Literals declared over a boundary
   write their entries into it. The first Pi likewise holds its what, where and when weights
   in one place each. With the setting off the sparse matrices stand alone as before.
2. *A space is read.* A byte that is no letter has its code and its occurrence like any other,
   and a reading at its place; nothing leaves it out by rule. Find where a reading is not made
   at a space (the lexer's brackets, `by_reading` in `BasicPercepts.read_bank`) and report what
   a reading there needs before building it, if it reaches beyond the bank.
   `test_a_place_concept_asked_lights_its_own_readings_band` is unchanged and should then pass
   at the space. Choosing letters is left to attention: no property for "letters" is written.
3. *XOR by the command line stays with Adam.* Find why Adam stops at 0.1675 on
   `data/XOR_exact.xml` where LBFGS learns it (an earlier run stopped there at 256 and 1,024
   epochs too), and report the number of epochs, a power of two, at which
   `test_output_mse_is_crisp` passes, or the reason none does. No learning rate is tuned to
   pass.

**Alec on the implementer's four choices (2026-11-28).**

- The what weights kept beside the code: "Are these the membership weights? I think we agreed
  they should be a part of the LDU matrix entry management, otherwise they are duplicate."
- Matching a place's what to a row: "The percepts go in to the Pi matrix, the basic percepts
  come out."
- A place's entry on its what left to the gradient: "Great. If we keep them full, we will need
  regularization (instead of managed admission into the sparse matrix by M[T]M)."
- Literals over a boundary: "If attention cuts a percept in half, it does not participate in
  the retained perceptive field."

Added to the pass above (Claude):

4. *A row of the first Pi has one set of weights.* Under the setting a row's weights on the
   what columns are the matrix's entries and nothing else: the row's stored code and
   `what_entries` are not two things combined (`what_kept`'s greater-of-two goes). A row begins
   at the code it was reserved with, as a concept begins at its own entry, and the gradient
   moves it from there. The way up and the way back read the same weights.
   Alec, on a row beginning at its code: "The beginning of the row is principled. Eventually
   the perceptual space should probably be covered by the all PI using some EM algorithm, but
   I think what you have stated is a specific case of that more general algorithm."
5. *No lookup of a row for a place's what.* Under the setting `Places.what_rows` is not asked:
   the concept holds an entry on every basic percept and the gradient finds the one.
6. *Regularization of the full entries.* One setting in `data/model.xml` (suggested
   `basicFullL1`, default 0) adds the sum of the absolute full entries of the first Pi and the
   order-zero Sigma, away from where each began, to the objective that owns them. Report XOR
   and the eight unmuxed-read tests at 0 and at 2^-12, 2^-10, 2^-8, and how many entries stay
   within 2^-10 of where they began at each.
7. *A percept the map covers in part is not read.* Report first what "literals over a
   boundary" (`ps`/`ws`) are in the code and whether the boundary is the map's. If it is, a
   percept lying across it writes and reads nothing; its presence under a map is the least of
   the map over its places.

**Pi full, Sigma sparse, and admission to the Sigma (Alec, 2026-11-28).** "OK, let's keep Pi
full, and Sigma as sparse. Presumably that will be the case at all orders. So for sigma
admissibility, it would be good to have an automatic admission instead of relying on MTM
management exclusively. This is probably solved in the literature. Maybe randomly admit some
edges in a conditional way, and remove them if they are not helpful? Then MTM promotions also
become relatively easy and have a shared deletion schedule."

Proposed (Claude), not decided. The literature is sparse training with rewiring: SET (Mocanu
et al. 2018; drop the smallest entries, admit at random), RigL (Evci et al. 2020; drop the
smallest, admit where the gradient on an absent entry is greatest), DeepR (Bellec et al. 2018;
admit at random, drop an entry when it crosses zero). For a Sigma the gradient on an absent
entry is the concept's error times the percept's activity, so it is known for every pair lit
in the sentence at no cost of storage. Admission would be drawn among those pairs in
proportion to it, each new entry beginning at zero; removal by smallness after a time held, on
the schedule MTM's own entries share. A toy comes before any text for an implementer. Until it
is built, the full Sigma of the small configurations stands.

**Admission decided; promotion and permanence (Alec, 2026-11-28).** "Your proposal for sigma
admission is great. Please make promotions enabled from MTM also, and the matrix itself can
take care of forgetting members which are not registered as permanent (we want to have some
long-term resiliency to forgetting). Permanence can probably be triggered by some threshold of
long-term usefulness. Is there also a documented metric for that associated with SET?"

SET has none; it drops by smallness alone. The documented measures of an entry's long-term
worth come from work on forgetting: synaptic intelligence (Zenke et al. 2017; the running sum
of minus gradient times step, how far the entry's own movement lowered the loss), and Fisher
information (Kirkpatrick et al. 2017). Both protect in proportion to worth, not by a switch.

**The toy (Claude, 2026-11-28; three seeds).** 64 concepts over 256 percepts, a teacher of 4
entries a row on each half of the percepts, taught one half and then the other; the learner
holds 12 entries a row, drops the smallest eighth each 64 steps and admits as many at zero;
what is not permanent decays.

| Admission | True entries found, first half | Error, first half |
|---|---|---|
| The full matrix | all | 0.0000 |
| Any absent pair (SET) | 23% | 0.17 |
| A pair lit in the period | 38% | 0.14 |
| In proportion to error times activity | 95% | 0.016 |

Answering nothing scores 0.23. With no permanence, the first half is wholly forgotten after the
second in every case, the full matrix included (error 0.23). With permanence at a fixed level
of the running sum (2^-5), the first half is kept (72% of its entries, error 0.066) but 716 of
768 entries become permanent, junk among them, and the second half is then barely learned
(27% found, error 0.17); at 2^-3 nothing becomes permanent. The running sum grows with the
time an entry is held, so a fixed level on it does not tell worth from age. At the end of the
first half, without permanence, a true entry's size is 0.75 to 0.94 and a junk entry's 0 to
0.055: size, or the sum taken as a rate, separates them cleanly. Not decided: which measure.

**Two pools, not kept values (Alec, 2026-11-28).** "Usefulness is fine for forgetting, error
times activity seems good for admission as opposed to randomness, as well as explicit MTM
teaching. We probably want explicit teaching to be able to be marked as unforgettable (in terms
of sparsity, not determination of the present weights). If conceptual activation is itself
sparse, then presumably forgetting is mitigated by concepts only being present when they are
active (as indicated by top-down relevance). Does that sound like it would preserve weights? In
which case, we don't need to preserve weights at specific values, we just need candidate pools
and permanently accepted pools."

Measured in the toy (Claude; three seeds, admission by error times activity). An entry's
gradient is its concept's error times its percept's activity, so an entry whose percept is
silent, or whose concept is not active, is not moved at all. What forgot the first half was
the decay and the dropping, never the gradient. With a candidate pool (decayed, dropped by
smallness) and an accepted pool (neither), and no value held in place:

| Accepted after a trial of | Level of usefulness | First half kept after the second | Second half found | Accepted, of 768 |
|---|---|---|---|---|
| none accepted | | 0% (error 0.23) | 91% | 0 |
| 256 steps | 2^-6 | 88% (error 0.031, from 0.029) | 43% | 574 |
| 512 steps | 2^-5 | 74% (0.066) | 63% | 398 |
| 256 steps | 2^-5 | 54% (0.11) | 76% | 240 |

So the accepted pool preserves the weights as he reasons. The test for acceptance is the
delicate part: a low level accepts junk and crowds out what is taught later, a high one lets
true entries go. The toy has 12 entries a row for 8 true ones and no explicit teaching.

**XOR, and no lexer (Alec, 2026-11-28; after c465306920).**

- "XOR: no, delay is the wrong solve for this. We should have pi's doing ors, and sigmas doing
  ands over that. Why would[n't] that solve xor?"
- "There should not be a lexer: just properties and parts over all ascii characters... so of
  course non-letters would be admitted until selected against by attention."

My reading of the first (Claude). It does solve XOR, given one row of the first Pi over the two
places: the Sigma over that row and the two places' own rows, with signed entries, is XOR.
What is missing is the row. §9.17.5.11 Part 1 said that under the setting
`promote_candidates` "writes no conjunction row"; that removed the row itself, where only its
entries were to be left to the gradient. Without it the Sigma has the two places alone, which
is why every optimizer on the command line settles at an error of 1/6.

Text for the implementer (Claude): under `basicFullMatrices`, when MTM promotes a conjunction
of order-zero concepts it reserves the conjunction's row in the first Pi
(`reserve_conjunction`), the row beginning at its members' weights as any row begins at its
code, and its concept with its own entry. No entry is written from the members' concepts to
that row; those are learned. `data/XOR_exact.xml` keeps Adam and its epochs;
`test_output_mse_is_crisp` is unchanged. Report whether MTM nominates the pair on the command
line's XOR run, and if it does not, why.

**Where the text path cuts by rule (a read-only survey, 2026-11-28; not decided).** There is no
one lexer; four layers cut the bytes. (A) `Meronomy.py`: `_letter`, `word_spans`,
`percept_spans`, `sentence_unit_spans`, `pin_word_spans`, fixed classes of ASCII; whitespace is
dropped or only delimits. (B) the live cut in `Spaces.py` (`stage_analysis_spans`,
`_type_run_spans`) by learned property rows seeded from fixed ones (`_CANONICAL_PROPERTY_ROWS`,
`define_word` fixing "word" to the letters); whitespace and pad are always discarded. (C)
`WordSurfaces` (`trimmed_spans`, `reading_forms`, `grammar_leaves`, `is_lexical_form`) strips
whitespace and drops a unit left empty; `ModelAttention.stage_input` makes the brackets from
it. (D) the regular expression in `util.parse`, still called by `Assessment`, `Models`,
`embed.py`, the corpus tools. Going out, `OutputOccurrences.py:150` writes a space after each
word by rule.

The readings of a sentence are those brackets: `FamiliarTier.open_sentence` hands them to
`BasicPercepts.lookup`, an occurrence in no bracket has `token` -1 and `read_bank` drops it.
Sized by their count: `PerceptField`, `PerceptBank.where/when`, `SentenceAttends`,
`Attention.SentenceReading`, `WordForecast`, `LookForecast`, `ReadingMemory`,
`FieldReverse._reverse_core`. STM is not. A bank with no cut exists already for numbers and
images (`BasicPercepts.value_bank`, `ImagePercepts`): each place is a reading and one bracket
lies over the whole.

**The cut is learned over properties (Alec, 2026-11-28; after bfac1c7f7e).** "WRT the lexer, it
would be best if we learned whitespace over properties, learned character classes over
properties, instead of special casing them. Lets go that route: we certainly learn chunking
over particles, lets make sure we are learning analysis over the set of all properties, and
then we can remove any explicit handling of characters."

On a conjunction's row being reserved for each modality: "PIs at order zero operate in modal
spaces, so it sounds like you are doing the right thing if you are preventing cross-modal
promotion."

Text for the implementer (Claude): *a conjunction's row is full and learned as any row is.*
Under `basicFullMatrices` the row that `reserve_conjunction` makes holds its weights where
every row of its modality holds them (`what_entries` for a what row, `where_entries` and
`when_entries` for a place row), begun at its members' weights and moved by the gradient, read
the same on the way up and the way back; it holds no fixed value in `SparsePiLayer3.value`.
`basicFullL1` then has weights that move: report the table of §9.17.5.11 item 6 again on XOR.

**What analysis learns today (a read-only survey, 2026-11-28).** A property is a row of
`PrimitiveProperties.members`, a learned membership over the 256 bytes. Nine rows are begun by
rule from `Layers._CHAR_CLASS_RANGES` (letter, digit, whitespace, punctuation, capital,
control, high byte, pad) and one, `word`, is fixed to the letters and cannot learn. Rows are
split by LBG at a reset; memberships take a gradient. A unit is cut where a column that begins
or ends units changes (`begins_weight`, `ends_weight`, `atom_level`, over the 256 bytes and the
property rows); those weights are learned by a score of recurrence less density, but only when
`boundaryLearningRate` is above zero, and no configuration sets it so. One slow test does, from
a cold start, and finds the space as the boundary. Fixed by rule regardless: `pin_word_table`
(a run of letters is one unit, overriding every cut inside it), the discarding of whitespace
by a list of bytes and of byte 0, the `canonical` start that turns cuts on at whitespace,
punctuation and pad, `_analysis_type_lut` (everything else is a letter), `word_tiling` gating
the radix layer, and the trimming in `WordSurfaces`. Chunking (`FormLinks`: every substring of
a unit counted, promoted at three readings) has no rule about characters, but it runs inside
units only, so it inherits the cut.

**From one whole and from atoms, by need (Alec, 2026-11-28).** "The toy should start from one
whole. probably parts should start from atoms. If both are driven by attention, can we skip
over unneeded parts and wholes? that most resembles the human mind mereologically, which learns
in virtue of needing to learn and starting from the 'basic level'."

**The toys (Claude, 2026-11-28; `doc/Philosophy.md`, 172,224 bytes, nothing seeded).**

*Dividing the one whole by what it foretells* (a property is split where that most lowers the
uncertainty of the next byte). The first division is not letters from the rest: it is vowels
(with the space and the digits) from consonants, saving 0.25 bits a byte. The space is its own
property (with a few others) at the fourth division, the digits at the ninth, kinds of
punctuation at the fifth and eleventh. After twelve divisions the cost has gone from 4.72 to
3.89 bits a byte against 3.66 for a property to each byte. No property is "letter"; the letters
are several properties (vowels in three, consonants in four). Units cut at the first division
are not words (39% agree with runs of letters).

*Boundaries chosen by the recurrence of the units they make* (a byte becomes a boundary while
that most raises the share of text covered by units read three times or more). In order:
space (40.2%), newline (48.3%), `-`, `.`, `,`, `*`, `:`, `(`, `;`, `"`, `)`, `'` (60.2%). No
letter is ever chosen. 94.2% of the units are runs of letters by the rule.

*Chunking.* For the 616 units read three times or more: every run inside them is 1,416 parts;
each held directly over its bytes is 616; 91 runs are found inside eight or more different
units.

So the cut and the classes come from two needs. Recurrence finds the boundary bytes, and with
them the words, with no class of letter given. Substitution finds the classes, and its classes
are not the rule's. A "letter" is then what is left between boundaries, or a union of learned
properties, as he said of attention: "the property that specifies 'letters' as ORd runs".

### 9.17.5.12 The cut learned by recurrence, from nothing given (2026-11-28)

Alec: "Please do write the pass that learns the cut by recurrence. The less A Priori the
better."

On my saying need cannot drive the first step: "this is not true, we need to return parts and
properties enough to fill the basic open attention step at the very least. IOW, a mandate to
return some number of features per look will end up dividing the perceptual space at the basic
level."

On parts built from attended wholes, against a form being its two parts one shorter: "yes, this
hurts a bit, I like the algorithm that has a nice deterministic L/R part composition. But It
was mostly done for efficiency, so if building up parts in terms of attended wholes is better,
we have opacity on both sides of the basic level, which is more humanistic."

So three things are decided: the cut is learned by recurrence with nothing given; what first
divides the perceptual space is the look's own quota of rows to return; and a recurrent unit
may be held directly over its bytes, its inner runs made by need. This section is the text for
the first (Claude). The second and third get their own text after it.

**Part 1. Nothing about the cut is given.** In `data/model.xml`: `boundaryTypes` is `none`
(every begins, ends and atom weight starts off, so at first each byte is a unit), and
`boundaryLearningRate` is above zero. Its value, a power of two, and `boundaryUpdateEvery`
are the smallest at which `test_cold_start_learns_space_as_the_basic_boundary` passes without
its own overrides; report what was tried. The `canonical` start and the setting's other values
are removed.

**Part 2. No rule overrides the learned cut.** Removed from the analysis path:
`Meronomy.pin_word_table` and `pin_word_spans` (a run of letters is no longer one unit by
rule); the discarding of whitespace by a list of bytes in `_predicate_masks` and
`_device_unit_tiling`, and `whitespaceUnits` with it; `digitWholes`; the `word` row fixed to
the letters (`define_word`); `_analysis_type_lut`'s "everything else is a letter" and the
fixed `_LUT_ANALYSIS_TYPE`. Byte 0 is still no unit: it is the absence of input, not a
character. A byte that is a boundary is a unit of its own.

**Part 3. Every unit is a reading.** `WordSurfaces.trimmed_spans`, `reading_forms`,
`grammar_leaves` and `is_lexical_form` no longer strip whitespace or drop a unit made of it;
`ModelAttention.stage_input` makes a bracket for every unit, so an occurrence at a space has
its reading. `test_a_place_concept_asked_lights_its_own_readings_band` is not edited. Going
out, `OutputOccurrences` writes no space by rule: a space is said because it was read.

**Part 4. The score is recurrence.** The learner's score stays as it is (the share of unit
occurrences whose surface recurs, less the cost of density and of distinct wholes). Report, on
`doc/Philosophy.md` read as a corpus, the boundary columns that are on after one pass and the
share of units that are runs of letters, beside the toy's: space, newline, then punctuation; no
letter; 94.2%.

**Not in this pass.** The nine property rows begun by rule and their names
(`_CANONICAL_PROPERTY_ROWS`, `well_known_atoms`); `FormLinks` counting every run inside a unit;
the regular expression in `util.parse` and the corpus tools. Where a part above needs one of
them changed to work, report it and stop that part.

**Order and report.** Parts 1 and 2 first, with the tests whose subject is the cut
(`test_meronomy.py`, `test_meronomy_ladder.py`, `test_type_run_spans.py`,
`test_within_whole_division.py`, `test_predicate_storage.py`, `test_stem_word_intervals.py`,
`test_where_run_structure.py`). A test that asserts a rule now removed (a letter run pinned,
whitespace discarded, the fixed table) is changed to assert what is learned, or removed with
the rule, and listed. Then Part 3, which enlarges the reading axis for every sentence: run
`test_item14_unmuxed_read.py`, `test_item14_single_output.py`, `test_item17_places.py`,
`test_item17_looks.py`, `test_grammar_separator.py`, `test_word_admission.py`,
`test_reading_pretraining.py`, and report every failure with its cause; do not repair beyond
the reading path. A model that has not yet learned the cut reads bytes: say which tests assume
words from the first sentence and what each would need (a taught checkpoint, or teaching
first).

**The where Pi as the what Pi; XOR by percepts is trivial (Alec, 2026-11-28; after
960711e039).** On a row of the first Pi over two places: "the point of the PI is to define the
neighborhood for that concept, and that neighborhood is necessary to structure conceptual
space." And: "the what pi and where pi should be treated similarly. The problem with XOR in
particular is that if we let percepts combine the inputs, the solution becomes trivial (so we
have a model variable to prevent that from happening, which should only be used for testing)."

My reading (Claude), not built. The where Pi reads its channel as the what Pi reads its own: a
row is learned weights over where, its neighbourhood, begun at the place it was reserved for; a
row over two places is weights on both, and no row holds "one cone per member". Found in the
code: `attentionPromotion` (default false) gates MTM's promotion; `XOR_exact.xml`,
`XOR_symbols.xml`, `MM_xor.xml` and `MM_xor_fixture.xml` all set it true, so every XOR test
today is solved by the conjunction at the percepts. Whether that is the variable he means, and
whether XOR is tested with it off, is open.

Alec, on the variable: "it might have been scoped to the intensity modality, since thats where
we ported one of the XOR tests from a WORD-based one that prevented words from being combined
in the input." Found (Claude): `intensityPartSigma`, the aperture about a part's centre; 0 sets
no limit and 1 "makes every part one place". `XOR_exact.xml` sets it to 1, so no part made from
the input spans the two places. The row that carries XOR is not such a part: MTM promotes it
after the pair of concepts is seen together three times, and it is written as a row of the
first Pi over the two places.

Decided (Alec): "allowing XOR to use PI and SIGMA seems valid: I think the use of that variable
was to prevent mereological parts from combining the two inputs, which is the cheat we are
trying to prevent." So the promoted row stands where it is, and the XOR tests are honest with
`intensityPartSigma` at 1.

**Built on a branch, and not working yet (`item1-4-learned-cut`, fc2a403ebd; main is
unchanged).** The rules are removed as listed and every unit is a reading. Measured:

- *The learner does not find the space on prose.* One pass over `doc/Philosophy.md` in rows of
  256 bytes turns on only `*` (6.9% of units are runs of letters); at other rates a backtick,
  a digit, `M`, `;`, or the letter `i`; with rows of 64 bytes, newline. The toy found space,
  newline, punctuation, no letter, 94.2%. The difference is the score: the learner's cost of
  density counts units a row, so a long row punishes every fine cut; the toy's score was the
  share of text covered by units of two bytes or more read three times or more, with no cost
  of density.
- *On the cold-start test's own small corpus* the space is learned (at a rate of 0.5 or 1, at
  the first update), and the run then stops because LTM0's 1,024 rows fill.
- *A model that has not learned the cut reads bytes.* Every bucket and capacity sized for
  words overflows (`SentenceTooLong` at the 8-unit bucket): all 7 of
  `test_item14_unmuxed_read`, 3 of `test_item14_single_output`, 3 of `test_item17_places`, 8
  of `test_item17_looks`, 3 of `test_reading_pretraining`, 6 of `test_meronomy_ladder`.

Open, for Alec: the score; and what a model reads before it has learned the cut.

**A learned unit may be more than a word (Alec, 2026-11-28).** "since we are getting rid of
the fixed properties and lexer, attention will be necessary to prevent words from growing into
multi-word units, which the grammar will not be able to deal with. That is not necessarily a
bad thing, as the basic level may have a learned understanding of sentence fragments, but it
will have to be treated syntacticly as an internal node rather than a leaf node, and that may
mandate that we allow 'words' to correspond to those internal nodes. So please mention this in
the doc, and make sure that the grammar that we are using allows it."

What the grammar has (Claude, read in `doc/Language.md`, "A multi-word read", and
`Language.py`): `FragmentRead`. A look whose extent holds two or more words gives one idea,
and the grammar may take that idea as the meaning of one constituent, an internal node, in
place of the operations that would compose it; the constituent's part of speech is read from
the same field. It is off by default (`fragmentBias` 0, a probability that starts at zero) and
is taught by System 2 composing the same words one by one. So an internal node standing for
what was read at once is allowed. Two things do not yet fit a learned cut: the option is
stated over a count of words, which a learned unit does not carry (a unit that recurrence has
grown across a space is one unit); and it is off. To be specified with the cut: a unit is a
leaf or an internal node by what it holds, not by a count of words, and what keeps a unit from
growing across words is attention narrowing to its parts.

**Fragments by part of speech; single words first; the space at the output (Alec, 2026-11-28).**

- "Fragment read should probably be turned on, but it must be specialized. There must be as
  many *Fragment as there are different parts of speech that are internal nodes not appearing
  as leaf nodes."
- "The three problems may not be problems if single-word learning is learned first. Have we
  tried that?"
- "Im worried that we may not find the space because we are not reproducing it at output: our
  syntax is not space delimited. So we need to add spaces to the syntax as a delimiter, and
  have that reproduce spaces at the output."

Not tried (Claude). And as built it could not work: with every weight off the learner's units
are the single bytes ("if no weight is on, every byte is a unit"), so a word alone is read as
its bytes, and chunking runs inside a unit only. His words were "The toy should start from one
whole", and the toy did: with no boundary the text was one unit, and boundaries were added
while they made the units recur. Read so, a word alone is one unit from its first reading and
recurs as itself.

Text for the implementer, on the branch `item1-4-learned-cut` (Claude):

1. *With nothing learned the input is one whole.* With every begins, ends and atom weight off,
   a row of input is one unit from its first byte to its last (byte 0 apart), not a unit to
   each byte. A cut divides it.
2. *The score is what the toy's was.* The share of the bytes read that lie in units of two
   bytes or more whose surface has been read three times or more (the three is
   `chunkPromotionThreshold`). The costs of density and of distinct wholes go, with
   `boundaryDensityWeight` and `boundaryTypeWeight`. A candidate is still "turn on begins,
   ends or atom for one column"; it is taken while it raises the score.
3. *Single words first.* A lesson of single words, one word a row, then rows of two words, then
   sentences, from a model with nothing learned. Report at each stage: the units a row is cut
   into, the columns that are on, whether any capacity overflows, and
   `test_cold_start_learns_space_as_the_basic_boundary` and the 30 tests that failed for bytes
   (`test_item14_unmuxed_read`, `test_item14_single_output`, `test_item17_places`,
   `test_item17_looks`, `test_reading_pretraining`, `test_meronomy_ladder`): which pass once a
   word alone is one unit, and which still assume a cut already learned.
4. *The measurement of §9.17.5.12 Part 4 again* on `doc/Philosophy.md`, beside the toy's.

Not in this pass: the delimiter in the syntax; the fragments by part of speech.

**The delimiter is whatever was read (Alec, 2026-11-28).** Asked whether the syntax's delimiter
is the space itself or whatever unit was read there: "Whatever was read". So the syntax has a
place between constituents that holds the unit read there (a space, a newline, a comma) and
says it again at the output; no character is named, and the error of reconstruction teaches it.
To be specified after the pass above reports.

**Built and measured on the branch (Claude, 2026-11-28).** With nothing learned a row is one
unit, and the score is the share of bytes in units of two bytes or more read three times.

| Stage of the lesson | How a row is cut | Columns on | Overflow |
|---|---|---|---|
| single words | `the` is one unit | none | none |
| rows of two words | words, each space a unit of its own | atom, on the whitespace property | none |
| sentences | words and spaces | the same | `candidateThings` (64) in 15 of 24 batches; then "ambiguous definition" for the space unit |

The cold-start test passes on the defaults (rate 1, every 4). Of the 30 tests that failed for
bytes, 14 pass; 16 assume a cut already learned, and 3 more that asserted the byte start now
need one. On `doc/Philosophy.md` the defaults turn on the whitespace property alone; faster
rates turn on letters too, because a begins or ends cut keeps the byte inside a unit and so
costs nothing, where the toy's boundary byte was its own and cost its coverage. A whole row as
one unit runs to 44 bytes; from 45 the decoder overflows (it is sized at `wordSurfaceCapacity`
64 and the atom's name adds 20 bytes to the spelling), and over 64 the surface does. What is
still given: the whitespace property is one of the nine rows begun by rule, and a tie prefers a
property's column to a byte's.

Text for the implementer, the next pass on the branch (Claude):

1. *A boundary is a unit of its own, and that is the only move.* A candidate is "the bytes of
   one column stand as units of their own" (the atom move). The begins and ends moves go, with
   `begins_weight` and `ends_weight`. Then the measurement on `doc/Philosophy.md` again, at the
   default rate and at 4 and 32.
2. *A unit's name is not its spelling.* The atom a unit is stored under is named by its row,
   so the decoder holds a spelling of `wordSurfaceCapacity` bytes and no prefix. Report what a
   row longer than that meets, with the options; raise nothing.
3. *The sentence stage.* Trace why sentences of words and spaces overflow `candidateThings`,
   and why the space's unit is given two meanings at a reset; repair what is a defect, report
   what is a choice.
4. *Tests that assume a learned cut.* One shared fixture that teaches the cut by the lesson of
   words first, used by the 19 tests named above in place of an untaught model; none is
   skipped and no weight is set by hand.

**A long percept with a few parts, its spelling learned by loss (Alec, 2026-11-28).** "Its
tempting to give the percept some limited number of known parts, even though that doesn't
ground it invertably in letters, so we learn that it has a few parts. Hopefully the incorrect
spelling will incur a loss that will cause attention to learn the spelling, and thus compose
the percept completely over its parts. Can you see if that is currently happening?"

Traced in the source (a read-only trace, 2026-11-28; nothing run). Partly, partly, and no.

- *A few parts, yes.* `FormLinks.cover` tiles a unit left to right by the longest promoted
  form, else by bytes, and keeps the first `formLongest` (32); the rest are dropped and
  nothing is raised. The unit's percept is the greatest, coordinate by coordinate, of the kept
  parts' codes (`synthesize_word_parts`), under no gradient. The flag `word_truncated` is read
  by no training code. Beside that, the whole unit is its own row of the form table, spelled
  in full.
- *A loss for a wrong spelling, partly.* The target is the unit's whole surface
  (`WordSurfaces.bytes_at`), not the kept parts. But `_byte_word_cost` on a model with
  identities is 0 or 1 a word, read back exactly or not, and carries no gradient. The charge
  at the opening (`SentenceField.charge`) does compare every byte and is differentiable.
- *Reaching attention, no.* The cover takes no input from attention, so a look cannot change
  a unit's parts. The opening's charge is made before any look. No differentiable path from
  spelling to where a look goes was found; whether the byte cost enters the walk's credit
  (`SentenceCredit`) was not determined.
- *Composed over its parts later, slowly.* The cover is made afresh at each reading, so a
  form inside the unit is used once it is promoted and has its row. But a form's count rises
  only when it is read as a whole unit; a run inside a long unit never counts.

Alec, on that: "you might be right that it does not reach attention, but there is an error
from reconstruction on every step, and that might warrant attention (which triggers the
algorithm to identify parts). Again, I don't want to go too far into making this algorithm work
since we had the powerset of parts algorithm working well, but its worth exploration since it
is more humanistic." So the counting of every run inside a unit (`FormLinks`) stays as it is.
Parts identified by need, where reconstruction errs and attention goes, is an exploration, by
a toy first, and changes no source until he says so.

**Splitting a percept by its error (Alec, 2026-11-28).** "so if we turn on the percept
gradient, what algorithm might split that percept based on its error? Because this also solves
the initial single-percept presentation: that single percept would get broken down into two
parts, and so on, until there was no error. Which would not necessarily drive all the way to
individual characters."

Proposed (Claude), an exploration; no source changes. The known forms of this are the splitting
of a codeword whose error is high (Linde, Buzo and Gray 1980, already used here for
properties), the insertion of a unit where accumulated error is greatest (Fritzke's growing
networks, 1994-95), and the recursive splitting of a word in two where that lowers its cost,
stopping where it does not (Creutz and Lagus 2002). Here: a row is read by the percepts
already known inside it; the bytes they do not account for are the error; an unbroken stretch
of error is a candidate part, a percept once read three times; a stretch that does not recur
whole gives up what it shares with the stretches lately in error. Two signals, not one: a
steady gradient moves a percept's weights, while a gradient that disagrees from one reading
to the next says one percept is serving two things and is to be split. A split needs a cost
for a new row, or every new row is simply remembered whole and nothing errs.

**The toy** (`doc/Philosophy.md` in rows of 48 bytes, nothing known at the start, four passes).
Bytes in error: 29.7%, 5.2%, 4.1%, 3.5%. Percepts made: 1,037, against 38,659 runs of two
bytes or more inside every word. With single words first: 3.3% and 1,086. It does not go to
single characters (a row of 48 bytes is read in about 17 pieces), but it does not rest at the
word either: 428 of the 1,037 are runs of letters and many lie across a boundary (`ing `,
`. The`). A short part, once known, is taken before a longer one can form, and nothing joins
parts upward. So splitting by error is half: it needs chunking by recurrence above it to reach
the word.

**Built on the branch (Claude, 2026-11-28).** Only the atom move is left. On
`doc/Philosophy.md` at the default rate the whitespace property turns on (76.6% of units of two
bytes or more are runs of letters); at 4 and 32 the punctuation property too and then a letter
(97%), because the learner counts recurrence within a window of four rows where the toy
counted over the whole text. A part is named by its row and a whole row reads to 64 bytes.
`test/taught_cut.py` teaches the cut once, words first, and of the 19 tests 9 pass; 5 expect
digits cut apart by the rule that is gone, and 5 fail because the space is read as a word. The
same cause aborts sentences and the cold-start test: the space's concept stands between every
pair of words, 66 things are present at a look against `candidateThings` 64, and the space
enters an equality as a word and is given a second meaning (`PartClosing._admit_member`).

**The UNKNOWN: one part and one whole (Alec, 2026-11-28).** "I think this is valid. We can
split either by particles or properties. My feeling is that we should represent all characters
as parts and the whole as one property. Depending on the attention window, we should either
try to build up the erroneous part with parts or identify it as an intersection of the larger
whole. All we have to do is find one part and one whole for each opaque thing, and that will
serve to break apart the opaque thing (lets call it the UNKNOWN) into two parts or two wholes."

My reading (Claude), an exploration, no source changes. The start is every byte as a part and
one property that holds everything. An UNKNOWN is a stretch that reconstructs badly. Under a
narrow map, inside it, a part already known is found there: the UNKNOWN is that part and the
rest, two parts. Under a wide map, around it, a whole it lies in is found: that whole is the
UNKNOWN and the rest of the whole, two wholes. One of each gives the UNKNOWN a place in both
towers, a part it holds from below and a whole it falls under from above, which is what a
percept's code is. The toy above did the first only.

**Ignoto (Alec, 2026-11-28).** "lets call the unknown percept as 'ignoto'. So in the
beginning we see one of those. Then we see something: perhaps the letter A, perhaps a cup of
coffee. So we then see the world as ignoto-coffee (property) and coffee (particle)."

My reading (Claude). The whole is not looked for apart from the part: it is what is left.
Each thing made out is a pair, a particle (the thing, rooted in parts) and a property (the
ignoto without it, rooted in the whole), figure and ground. What is left is itself an ignoto
and is divided again when something is made out in it. The name replaces UNKNOWN above.

Alec: "This is mereologically 'open above and below', and was Whitehead's dream." Where the
build is not yet true to it (Claude): the bytes are a floor, the sensor's grain; and a code has
a fixed width in each tower.

Alec: "If this works, it is the path to follow. But it does reverse Boole on starting from 0
and 1 as least and greatest. So I think we need the corners (nothing, everything) in addition
to ignoto, and we need to start in the middle." My reading (Claude): the corners are the two
bounds a code already has, its parts at all zeros and its properties at all ones; the ignoto
is the code that is those two bounds and nothing more; to make a thing out is to raise its
lower bound and lower its upper one. In `doc/Mereology.md` and `doc/Glossary.md` on main
(46c02c0481 and the commit after it).

Alec, correcting my "the whole is a corner and the ignoto is the start": "This is not quite
correct. the ignoto is the start, but we cannot take a whole of it without also characterizing
a part of it. So starting from the whole is a good emphasis for people who tend to be
reductionistic, like physicists. But reality as given is not inherently a union of parts or an
intersection of wholes, and can always be described as both."

**Scope, fragments and the permanent pool (Alec, 2026-11-28).** "the scope is 1.4, the
fragments plan is approved, and we can skip the permanent pool idea on the basis that unused
concepts will not be trained. We can add that as future work if concepts start shifting around
too much, but I think it will be not so much a problem."

So: the learned cut, the delimiter, the classes learned from one whole and the ignoto are all
within item 1.4. The fragments by part of speech are to be drafted from the grammar and built.
The Sigma has one pool: an entry is admitted in proportion to error times activity or by MTM's
teaching, begins at zero, and is dropped by smallness; none is marked permanent, and no weight
is held in place. A permanent pool is recorded in `doc/FutureWork.md`.

### 9.17.5.13 The delimiter: what the cut turned on is said again, and is no leaf (2026-11-28)

Alec: "we need to add spaces to the syntax as a delimiter, and have that reproduce spaces at
the output", and, asked which: "Whatever was read".

Text for the implementer, on the branch (Claude).

1. *Which units are delimiters is what the cut learned.* A unit is a delimiter when it stands
   as a unit of its own because its bytes' column was turned on by the cut (the atom move). No
   character and no property is named: with nothing learned there is no delimiter, and a row is
   one unit.
2. *A delimiter is no leaf.* It is read, it has its percept, its place and its reading (so
   `test_a_place_concept_asked_lights_its_own_readings_band` holds at a space), and attention
   may look at it. It is not offered to the grammar as a word: it is not interpreted, enters
   no equality or definition, raises no concept over words, and is not among the things
   counted at a look.
3. *The syntax keeps it.* Between two constituents the syntax holds the delimiter read there,
   the unit itself, and none where none was read. Going out, what is said after a constituent
   is the delimiter held after it; the output is scored on those bytes as on any others, so
   its error teaches them.
4. *Tests.* The five that fail because the space is read as a word, `test_grammar_separator`
   and `test_word_admission` are brought to this. The five that expect a number cut into its
   digits asserted a rule that is removed: each is changed to what is learned or removed with
   the rule, and listed. The cold-start test and the lesson of sentences
   (`lesson_words_first.py`) are run again.

Report first how leaves are handed to the grammar (`WordSurfaces.grammar_leaves`,
`ModelAttention.stage_input`, `FamiliarTier.open_sentence`) and where the output is assembled
(`OutputOccurrences`), and build on what is there; what `test_grammar_separator` already calls
a separator ("perceived but not pushed to the grammar") is likely the place.

**Built (Claude, 2026-11-28): items 1, 2 and 4.** Which unit is a delimiter is what the cut
turned on (`WholeSpace.delimiter_values`, `unit_delimiters`); it is read, has its place and
reading, names no word, and is not offered to the grammar. The second meaning is gone. The
lesson of sentences overflows in 2 of 24 batches where it was 15: 65 things are present at a
look against `candidateThings` 64, and none is the delimiter (22 place concepts, 26 classes of
formal arguments, 10 classes of operators, 6 words, 1 declared class). The cold-start test
learns the space and stops on the same limit. Item 3 is not built; the readback of two words
is `helloworld`.

Text for the implementer, the pass that follows on the branch (Claude):

1. *Item 3 above.* `ParseForest` and the pairs held in STM carry, between two children, the
   delimiter read between them (the unit's row, or none). Composing keeps it; the generate
   walk says it between a node's children; where the model generates with nothing read, the
   delimiter is chosen as any terminal is, from what it has learned stands there. The reverse
   says a percept that has no concept row. The output is scored on the delimiter's bytes as on
   any others. `test_grammar_separator`'s readback then expects the delimiter between the two
   words, not "with or without".
2. *`candidateThings` is 128.* The classes of formal arguments and of operators alone are 36
   of the 64. The cold-start test and the lesson of sentences are run again.

### 9.17.5.14 Fragments by part of speech (2026-11-28)

Alec: "Fragment read should probably be turned on, but it must be specialized. There must be as
many *Fragment as there are different parts of speech that are internal nodes not appearing as
leaf nodes." And: "the fragments plan is approved".

What the grammar has (a read-only survey, 2026-11-28). The grammar names no category: a part of
speech is a seat of an operation, `<op>_argin<n>` or `<op>_argout1`, an order-one concept whose
members are learned from the parses kept (`PartsOfSpeech`), and names such as NP are refused.
A word may fill any operand seat, so no seat is a leaf's alone. A result seat is internal; its
words are carried up into it for some operations and not for others
(`PartsOfSpeech.flow_mask`). The results into which no word is carried, so that no word read
alone is ever a member, in `complete.grammar`: `change` (a clause), `part`, `whole` and
`implies` (a relation between two things), `ask` (a question). Every other result (`verb`,
`preposition`, `lower`, `intersection`, `compound`, `modifier`, `not`, `non`, `surface`,
`marker`) keeps its words, and a word alone may be a member of the same class.

Today a multi-word read (`FragmentRead`) is one option outside the chooser, drawn with the
probability `fragmentBias` where `interpret` was taken, over a run of two or three words in the
look; its idea replaces the leaf (`as_leaf`) and its class is read from the field over every
seat.

Text for the implementer (Claude).

1. *A fragment kind for each result that is never a leaf.* One operator of the compose loop
   for each of `change`, `part`, `whole`, `implies` and `ask`, named for its operation
   (`changeFragment` and so on, no category name). Taking it reads what the look returned at
   one time as one idea and stands it as that operation's result: an internal node of the
   parse whose seat is the operation's `argout1`, in place of the operations that would have
   composed it.
2. *Chosen, not drawn.* Each is in `rule_names` and under `rulesAvailable` as every operator
   is, and is taken by the chooser. `fragmentBias` and its draw go. Nothing favours a fragment
   in a model that has not been taught: its logit starts where the others' do.
3. *What is read whole and is of a class a word may have* (a phrase whose result keeps its
   words) stays as it is built: the idea stands as a leaf and its class is read from the
   field. It too is chosen and not drawn.
4. *No count of words.* A fragment is over what the look returned, whatever the cut made of
   it: one unit that recurrence grew across a delimiter, or several units. The bounds of two
   and three words go.
5. *Taught as now.* Where System 2 composes the same span one operation at a time, the kept
   constituent's idea is the target of the read, and the operation that made it is the target
   of which fragment kind is taken.
6. Tests: `test_item17_fragments.py` brought to this; each kind taken on a sentence of its
   kind after teaching and not before; an untaught model takes none more often than any other
   operator; a saved model with the old flags loads.

**Alec on the five (2026-11-28).** "'implies' is basically 'part', so lets leave it out of the
grammar for now. The result of 'ask' is a sentence. 'change' is the surface re-write? I think
it can operate on any word or fragment, not just a clause. part and whole are the basis of
querying the knowledge structure. Rather than returning a Boolean value, they return the
difference on the field: so a table leg has a set of parts and wholes that are its pratitya
samutpada, its extensional definition, and so does the table itself, so the question of
parthood identifies those parts and wholes of the part which are also in the larger whole: it
is a set-difference. If we limit that to mereological truth within a space, then we need also
the operator 'kind' which is a direct query of the abstract fact, if it is known: is there a
path from a token to a higher-order type along known edges? And that can return the edge set
that makes the traversal on M1 and M0 entities."

What the code has, for his question (Claude): `change` is not the surface rewrite; that is
`surface`. `change` is the rule marked `clause="S"`, a subject and a verb phrase, "the verb
phrase's gain applied to its subject" (`doc/Language.md`); its operands are seats that any word
or fragment may fill, and its result is the sentence. So the results that are never a leaf
come to: the sentence (of `change`, and of `ask`), the relation of `part` and `whole` (one
family in the grammar), and `kind` when it exists.

Changes to item 1 of the text above, and added to the pass:

- The fragment kinds are three, not five: one whose result is the sentence, one whose result
  is the relation of `part`/`whole`, and one for `kind` once it is an operation.
- `implies` leaves the grammar: its rules in compose, thought and generate and its start.
- `part` and `whole` return a field and no truth value. Not specified yet: see the question to
  Alec on what the field holds.
- `kind`, a new operation of thought: whether a path of known edges runs from a token to a
  type of higher order, returning the edges of that path over the things of M0 and M1. Not
  specified yet.

**A fragment has a part of speech (Alec, 2026-11-28).** "But this is a digression. WRT speech
fragments that compose over multiple words, I meant 'the cat', DET + N = NP, so we need to have
a NP_Fragment that can take the place of those two terminals and function like an internal
node in the syntax (and this is critical if the internal node never appeared as a leaf). so Im
saying that fragments need a part-of-speech."

So I had the list wrong (Claude): it is not only the results that are never a leaf. Every
fragment stands for an internal node and carries that node's part of speech. In this grammar a
part of speech is a seat, so the part of speech of an internal node is the result seat of the
operation that would have made it: `lower_argout1` for a determiner and a noun (his NP),
`verb_argout1` for a verb phrase, `preposition_argout1`, `modifier_argout1`,
`compound_argout1`, `change_argout1` for the sentence, and so on. This replaces items 1 and 3
of the text above:

1. *One fragment kind for each composing operation that has a result.* Taking the fragment of
   an operation reads what the look returned at one time as one idea and stands it in the
   syntax as that operation's result, an internal node whose seat is the operation's
   `argout1`, in place of the terminals and of the operation. Its part of speech is that seat;
   it is not read off the field over every seat, and it does not stand as a leaf. Named for
   its operation (`lowerFragment`, `verbFragment`, `changeFragment`), since the grammar admits
   no category names.
3. (withdrawn: no fragment stands as a leaf.)

The operations of thought and the field rules get none. `part`, `whole`, `kind` and `implies`
are his digression above and are not part of this pass; `implies` stays in the grammar until
that is taken up.

Alec, correcting "The result of 'ask' is a sentence": "sorry, the result of ASK(sentence) is
the parsed sentence in STM, as a cognitive structure such as an M0 or M1 over known M0's". So
`ask` takes a sentence and what it gives is the sentence as parsed and held in STM, a
structure of M0, or of M1 over known things of M0; it is not a sentence of text. Recorded with
the digression; not part of this pass.

**The comma (Alec, 2026-11-28).** Measured: the cut does learn the comma as a delimiter, after
188 rows at the default rate, the score preferring it at every update (0.656 against 0.571).
Alec: "WRT the comma, it looks like we learn it eventually, so lets just have a good training
corpus." So the learner is left as it is, and the corpus is to carry what the cut must learn.

**Fragments are off until switched on (Alec, 2026-11-28).** Built (cd275ce1c9): in
`rulesAvailable`, `*` names every operator that is not a fragment; `*Fragment`, or a
fragment's name, turns its flag on. Asked whether they are off until switched on, on but
counted as one choice, or on as eighteen equals: "off until switched on. The model needs to
learn what order of the hierarchy to place them at, anyway."

### 9.17.5.15 The order from here, and the two passes on the matrices (2026-11-28)

Alec, on the order: "That order is fine, go ahead". The order: the syntax keeps and says the
delimiter; fragments by part of speech (§9.17.5.14); the branch merged into main with a full
sweep; the where Pi as the what Pi; the Sigma sparse with one pool, then the symbols' Pi
without its member list; the lesson that teaches attention, the rest of the one loop, text and
intensity, verbs; the docs.

**The where Pi as the what Pi (text for the implementer, Claude).** Alec: "the what pi and where
pi should be treated similarly", and of a Pi: "the point of the PI is to define the
neighborhood for that concept".

1. A row of the where Pi is learned weights over the where channel, its neighbourhood, begun
   at the place it was reserved for, as a what row is weights over the what columns begun at
   its code. The same for when.
2. The where Pi reads its channel as a field, as the what Pi reads its own: the places lit in
   what the look returned, all at once. A row's read is the weighted product over that field;
   it is not a region tested against one occurrence's address.
3. A row over two places is weights on both. `BasicPercepts.by_members` and what a conjunction
   of places still keeps in `SparsePiLayer3.value` go; with `basicFullMatrices` on, nothing
   of the first Pi is read from fixed values.
4. Where the gradient reaches a place row (the threshold test that passes none today), it
   moves the weights. Then `basicFullL1` on XOR again.
5. XOR on the command line, the place lesson and the readings band still pass; report what the
   where channel as a field costs in memory at `placeCapacity` 1,024.

**The Sigma sparse, with one pool (text for the implementer, Claude).** Alec: "let's keep Pi
full, and Sigma as sparse. Presumably that will be the case at all orders"; "Your proposal for
sigma admission is great. Please make promotions enabled from MTM also"; "we can skip the
permanent pool idea on the basis that unused concepts will not be trained."

1. The order-zero Sigma is the sparse matrix alone. Its full matrix (`SparseSigmaLDU.full`,
   `_full_sum`, `back_rows`' full branch, `entries_read`'s full branch) is removed, and
   `basicFullMatrices` then speaks of the first Pi only.
2. Admission. For every pair of a concept and a percept lit in the sentence, the gradient on
   the absent entry is the concept's error times the percept's activity; it is accumulated
   over a period. At the end of a period as many absent entries are admitted as were dropped,
   drawn in proportion to that sum, each at zero. MTM's teaching admits an entry the same
   way, at zero, where today it begins one by rule; a concept's own entry is still begun at
   one.
3. Dropping. At the end of a period the smallest entries are dropped: a share of those held,
   by size. An entry admitted in the period just ended is not dropped in it.
4. No entry is permanent and no weight is held in place. An entry whose percept is silent or
   whose concept is not active takes no gradient and no decay, so it keeps its size.
5. Settings in `data/model.xml`: the period, the share dropped, and the entries a concept may
   hold, each a power of two; the toy used 64 steps, an eighth, and 12 entries a row for 8
   true ones.
6. Measured and reported: the entries found against the full matrix's on XOR and on the place
   lesson; after a second lesson, how many of the first lesson's entries are still held and
   the first lesson's error (the toy forgot the first wholly when it also decayed what was
   silent, which item 4 forbids); `test_definition_integrity` and the pretraining checkpoint
   test, which failed for the full matrix's way back.
7. The same admission and dropping for the Sigmas of the higher orders, if they are built on
   the same layer; if not, report what each uses.

Then, as its own pass: the symbols' Pi holds weights and no member list
(`SymbolTable.cover`, `order_zero_members` go); a weight of zero is "not in the receptive
field" and counts as one going up and going down.

### 9.17.5.16 A value at its bound hears its error (2026-11-28)

Found in the where Pi pass and checked (torch 2.15): `x.clamp(-1, 1)` and `x.clamp_max(1.)`
give a gradient of zero at exactly the bound. So a weight that begins at one never moves, and
the answer's gradient is stopped at every lit lane that is exactly one (`NotLayer3.value`).
Tanh in their place would cost little (6.6 ms against 4.2 ms for 16.8 million values) but a
lit value would be 0.76 and never one, and parthood, the lanes and an untaught row's read all
rest on exactly one.

Alec, asked whether to add a pass that keeps the forward value and repairs how the gradient is
passed at the bound: "Yes, add that pass after the repair pass, and please set it by global
'clampWeights' and 'clampActivations' model parameters."

Text for the implementer (Claude).

1. *Two settings of the whole model* in `data/model.xml` and `model.xsd`, read once at
   construction: `clampWeights` and `clampActivations`. Each names how a bound is kept.
   - `clampWeights`: `forward` (a weight is clamped where it is read, as now) or `project` (a
     weight is read as it is stored, and after each optimizer step the stored weight is put back
     inside its range). Under `project` a weight at its bound takes its gradient, moves inward
     if that is where the gradient sends it, and cannot leave the range.
   - `clampActivations`: `hard` (as now) or `inward` (the forward value is the same clamp; going
     back, a value inside the range passes its gradient, and a value at or beyond a bound passes
     the gradient only where a step along it would bring the value back inside).
2. *One function for each*, used wherever a bounded weight or a clamped activation is on the
   learning path: the first Pi's what and where weights (`what_weights`, the field weights of
   the where Pi, which the last pass repaired by hand and now uses this), the Not's value
   (`NotLayer3.value`), and the others found by a search for `clamp` on values that take a
   gradient. A clamp that guards a domain (the `atanh` charts' `clamp(-1 + eps, 1 - eps)`, a
   division) is not one of these and is left; list the ones left and why.
3. *The forward values do not change under either setting*: an untaught model is bitwise what
   it was, on the small configurations and on a text model.
4. *Measured*, with each setting at each of its values (four runs): XOR on the command line
   (its error, and how many first-Pi weights stay within 2^-10 of where they began), the place
   lesson, the lesson of words first and the echo of one word; and whether any value is seen to
   go back and forth across a bound from step to step.
5. *The defaults* are `project` and `inward` if the measurements show no harm, and are reported
   with the numbers either way.

Alec, on the tanh and inverse-tanh in Sigma and Pi: "Since that is set, we might also remove a
tanh or atanh guard that are present in Sigma or Pi. Please check." And of the basic Sigma's
tanh: "I think sigma already has a 'Nonlinear' parameter, that would be the one to switch for
#3 (if it still exists)."

Checked (Claude). It exists: `<nonlinear>` is a setting of each space in `data/model.xml`
(true for the part, concept and whole spaces), read by `ConceptualSpace`, and the grammar's
`SigmaLayer` takes `nonlinear` (true: inverse tanh in, tanh out; false: the map's own result).
The order-zero Sigma (`SparseSigmaLDU`) does not read it: its tanh of the sum is written in.
The clamps before an inverse tanh guard its domain and stay; most have a capped slope going
back (`_BoundedAtanh`), and the callers that ask for the plain one (`bounded=False`) stop the
gradient at the bound.

6. *The plain guards.* A clamp before an inverse tanh that is asked for without the bounded
   backward takes its gradient by `clampActivations` as any clamped activation does.
7. *The order-zero Sigma obeys its space's `nonlinear`.* True, as now: the tanh of the sum, and
   the inverse tanh on the way back. False: the sum itself, kept within plus and minus one by
   the clamp of `clampActivations`, with no chart on the way back. The default is unchanged.
   Measured with `nonlinear` false in the concept space, under `inward`: XOR on the command
   line, the place lesson, the lesson of words first and the echo of one word, and what a
   concept reads when its own percept is fully lit (0.76 today).

### 9.17.5.17 Verbs as operations move to item 1.3 (Alec, 2026-11-29)

Alec: "The 'verbs as operations' part of this item should move to 1.3, as its work may change the
way that verbs work. Can you split that section and merge with 1.3 in the queue as something to
consider before implementation?"

Step 4 of §9.17.5.15's order (verbs as operations, after its toy, with the measures of §8 and what
follows for the other parts of speech; §9.6, 3) is no longer part of item 1.4. It is the first
thing item 1.3 considers before the shared `extend()` is built (`todo.md`, item 1.3). Nothing of
it was built here.

### 9.17.5.18 Rulings of 2026-11-29: the L1 term, declared members, delimiters as operators

**The sparse Sigma's sparsity term.** The pass that made the Sigma sparse added, by the
implementer's choice, a shrink after each optimizer step (`sigmaDecay`, a read entry giving back
1/16 of its step). Alec: "lets try L1, I am not familiar with the others." On what is penalized,
an entry's distance from where it began (as `basicFullL1` on the first Pi): "distance from where it
began is fine." So `sigmaDecay` and its shrink go; an L1 term on the order-zero Sigma's entries is
added to the loss under a setting in `data/model.xml`, default 0; dropping stays by smallness.
To measure on the real layer: the share of true entries found, and XOR without promotion against
the 1e-6 its test asked before that pass.

**A declared member is an edge, not a value.** Alec: "I think what MTM is best at is adding edges
to the membership graph, not setting those values. This is an example of explicit vs implicit
(potential) disagreement. 'A cat is an animal' will create an edge, but it does not say to what
degree the token is constitutive of the type. Since we don't have an excellent calculation for the
value, perhaps admission is sufficient, and value is whatever would indicate ignorance in that
content (presumably zero)." And: "I guess this differentiates adding concepts and adding LTM;
concepts are implicitly known truth, LTM has a trust value that we set explicitly based on the
source of that information. And the two can differ; we may know a thing with system1 differently
than we know it with system2."

Claude's reading, for the build: a declared member is admitted to the Sigma at zero, by the same
route as an entry admitted by error times activity and as an MTM link, and its size is learned.
`add_concept_feature` takes no weight. What a source said, and how far it is trusted, is a record
in LTM with its trust value; it is not written into the Sigma's entry, and the two may disagree.
Not settled by Alec: a concept's own entry (on the percept that brought it) and MTM's literal
entries for a promoted conjunction begin at one today; Claude's reading is that they stay so,
the first being the concept's identity and not a claim of membership. If they are to begin at
zero, XOR and single-word reading are measured first.

**Punctuation.** Alec: "My understanding of punctuation is that it acts as syntactic sugar,
delimiting phrases and sentences, sometimes differentiating questions from regular statements. So
it can be a single-character delimiter(), whose mere detection should help the parse. That said
there are several kinds of punctuation, and each would need a different operator to evidence to
the NN its particular role". So `.` is a delimiter and no word. And: "I guess we need 16
Delimiter* or so, \"()[]{},.<>?!;:\\'\\\"\", but we should call them as Delimiter1, Delimiter2,
and the grammar will have to learn how to use them and which of those characters to bind them
to." To build with the lesson that teaches attention: about 16 operators `Delimiter1` to
`Delimiter16` in the grammar, none bound to a character by rule; which delimiter each answers to,
and its use in the parse, are learned.

**No weight is taught; and no rule gives a percept its concept (Alec, later the same day).** On
the two entries Claude's reading above left at one, Alec: "we have implicit and explicit promotion.
you have a rule for implicit promotion that every token has a type; in fact, every token probably
as many types, and if we have to learn by manual introduction of an edge we are in trouble. So for
the implicit case, rely on SET algorithm that we discussed before (?) to do random edges in a temp
pool (actually, the algorithm might have been error times activation brings the percept into one or
multiple categories, via a temporary edge pool). In those cases, the edge weights are idempotent.
For the explicit case, a link is created when the parse indicates the relation in question." And
on the word: "idempotent means: evidence for the conceptual strength must be learned by experience.
We can manufacture that experience, but we cannot didactically teach its value. Thats the system1
MO that I am proposing". On the symbol's link to the concept it stands for: "that should be one."

So Claude's reading above is withdrawn: no entry of the Sigma begins at a value given by rule or by
a statement, the first entry of a concept and a promoted conjunction's entries included. Implicit
edges come by error times activity through the one pool; explicit edges when the parse shows the
relation; both begin at zero. Open, and to be tried on a toy before any pass is written: what
gives a free concept row its error once no rule makes a concept for each percept (Claude's two
candidates: what the concepts fail to reconstruct of the percepts; demand from a symbol, word or
answer), and what replaces the record of the percept a concept was brought by (`brought`), which
place, the way back and a concept's order read today.

**The toy (Claude, 2026-11-29; `toy_concepts_by_experience.py` in the session scratchpad).** 128
percepts; 32 hidden types of 4 percepts each (a percept in 1.56 types on average); a presentation
lights two types; 48 free concept rows with no entries; forward `tanh(W x)`; way back through the
same entries, an entry at zero counting as one; the error is what is not reconstructed; L1 on the
entries; an entry below 1/16 after four periods is dropped; no weight is ever written. Three seeds.

| | error (of 7.88 with nothing learned) | rows in use | entries | types matched (Jaccard above .74) | mean best Jaccard | concepts a percept is in |
|---|---|---|---|---|---|---|
| a free row is given its first entry, at zero, on the percept with the most residual; further entries by error times activity | 0.39 | 48 of 48 | 120 | 20% | 0.50 | 1.52 |
| no first entry at all | 7.88 | 0 | 0 | 0% | 0 | 0 |

Read: with nothing given a row its error, nothing forms, since a row with no entry has no error and
so admits nothing. With the residual giving a free row one entry at zero, 95% of the input is
reconstructed with no weight written, and a percept lands in about as many concepts as it has types.
But the rows are pieces of types (two or three of a type's four percepts): reconstruction is
satisfied by pieces, and nothing here asks a row to be a whole type. What asks that (a word, a
symbol, an answer) is the demand from above, which this toy does not have. The toy's first run
learned nothing for another reason, a hard clamp at exactly its bound passing no gradient, which
is the finding of §9.17.5.16 again.

**The entry that starts a row (Alec, 2026-11-29).** Asked whether the residual should give a free
concept row its first entry at zero, as in the toy: "I guess i prefer a small random amount. But
this highlights why we should be using ergodic weights.. Please make sure that is in the future
work, random initialization is incorrect." So the first entry of a free row begins at a small
random amount, a stopgap until the weights are ergodic
([FutureWork](../FutureWork.md#ergodic-exploration-everywhere-future-work-alec-2026-10-02)).
Claude's reading: this is the entry that starts a row; an entry admitted to a row that already
reads something, and a declared member, begin at zero as ruled above, their row having an error
already. To confirm on the toy before the pass: that a small random start does as well as the
zero start counted as one on the way back.

**Everywhere, and from one utility (Alec, 2026-11-29).** On Claude's reading just above, that only
the entry starting a row is random: "Beginning at zero should be a small random amount, everywhere,
until ergodic. that value should come from a weight-management utility in shared util.py file or
so, so that we can easily locate instances later." So every entry that was to begin at zero
(admitted by error times activity, an MTM link, a declared member, the entry that starts a free
row) begins at a small random amount drawn by one function of `bin/util.py`, its scale one setting
of `data/model.xml`; the literal is written nowhere else. The toy, three seeds: error 0.39 with the
zero start counted as one on the way back, 0.55 with a first entry of 1/16 to 1/8, 0.49 with 1/64
to 1/32, all 48 rows in use in each.

On where the function lives, Alec, a moment later: "maybe in Layer()". So it is a method of the
base class `Layer` (`bin/Layers.py`), beside `ErgodicLayer`, which replaces it later; not
`bin/util.py`.

**The meta-concept stays per pair (Alec, 2026-11-29).** Alec asked whether it is needed, "given
that the word and object are isomorphic in virtue of being mutual parts? an equivalence class above
them adds little except perhaps fast lookup, but we might get that also with a single META class
over all concepts that imply or are parts or one another." Then: "I have some concern about mutual
parthood in the order relation, because it really is parthood. Especially if the word is concrete
and its referent is abstract, we have an identity which holds between entities at different orders.
That might damage the graph in a way that the META concept would not." Claude's reading: order
comes from parthood, so mutual parts put each above the other and the order graph is no longer
well-founded; a parent above the greater of the two orders keeps every link upward; one META class
over all such concepts does not say which goes with which. Ruling: "Keep the per-pair meta-concept,
as originally defined." So §15 and step 4 of the item stand; the one made by rule on a word's first
reading still goes. Had it been mutual links with no parent, Alec asked that it be flagged as
inconsistent with his work in *The Whole Part*; it is not, so nothing is flagged.

**`useMetaConcepts` (Alec, 2026-11-29).** "Lets add the useMetaConcepts=true parameter to the model
file, so that we can investigate the mind of a schizophrenic person as a later experiment by
setting this to false". The setting is in `data/model.xml` and `model.xsd`, default true. It is
read when step 4 of the item (the meta-concept from mutual implication) is built: true makes the
parent, false makes a link each way and no parent. Until then nothing reads it. The hypothesis,
its sources and the experiment are in
[Philosophy](../Philosophy.md#psychiatric-disorders-as-faults-of-structure-alec-2026-11-29).

**The start is zero (Alec, 2026-11-29, later the same day).** This replaces "a small random
amount, everywhere" above. Measured with the random start (`ignorantWeight` 2^-6): the numeric way
back returned 0.11 to 0.26 at places whose value is 0, from untrained entries on other rows, and 21
XOR cases failed their reconstruction check; with the start at zero the way back is exact. Alec:
"L1 isn't pulling toward the wrong place, the non-zero weights are, which adds support for
zero-init, not even small random jitter. I think we were confused anyway: a zero weight can still
learn, because there is a gradient from the loss and an error." And: "The zero-assuming tests can
stay"; "if we solve the error, training on zero will work and the L1 can stay." On adding the
reconstruction error to the XOR test's fit: "reconstruction error should already be affecting the
basic level, which propagates up and down before thinking happens, right?" It does in the model's
training (`runBatch` returns the output loss and the reconstruction loss); only the test's own fit
in `test/numeric_xor.py` trains on the answer alone, and with a zero start that leaves nothing to
correct, so the fit is unchanged. Built: `ignorantWeight` is 0 in `data/model.xml`;
`Layer.ignorant_weight` stays as the one place a start is drawn. `sigmaL1` stays, measured from
where an entry began, which is now zero. Claude's note: a zero entry learns wherever its concept
has an error; a concept row with no entry at all has none, which is the case the pass removing the
per-percept rule must answer (the residual of reconstruction gives the row its first entry, at
zero).

**How reconstruction is emitted today (traced by running, 2026-11-29).** On `data/MM_text.xml`,
each sentence: (1) opening reads the percepts up through the order-zero Sigma (`open_sentence` →
`order_zero_field`); (2) the sentence's reconstruction runs the Sigma's way back
(`_run_sentence_word_bricks` → `reconstruction` → `_reverse_field`); (3) then the look (`narrow` →
`look` → `perceive`) and the publishing of symbols. The way back's output takes a gradient at
backward, and an entry begun at exactly zero moved (0 → 0.0007 → 0.0013). The numeric path scores
its reconstruction once at the batch's end (`runBatch`, weight `reconstructionScale`). The look's
request is over symbols and goes down by the symbols' Pi (`Salience._through_symbols`).

**Reconstruction and attention from concepts; the open pass (Alec, 2026-11-29).** "we need an open
attention pass in System2 anyway. Why dont we read the sentence up to the top of the hierarchy, and
then reconstruct it? I think it would combine the reconstruction step with the first open attention
step." On where the way back starts: "concepts, since that is the understanding." On the tension:
"Conceptual space is the space of understanding, and at the highest order pi-not-sigma has no
followup pi. However, the animal S1 model has to work without symbols, so reconstruction would have
to proceed from its conceptual layer. I guess those are congruent: it might mean, though, that
attention should not start from symbols, and it currently does. So the same logic should apply
throughout the architecture." Ruling: "Make attention start from concepts, then, and the first
reconstruction pass should illuminate the entire network." And: "Make sure that the open attention
pass is integrated (so leave the STM traces that an open attention would make, or even better, just
call attend() and force the open attention as the top-down mechanism after bottom-up propagation)."
Claude had proposed that a symbol light its concepts for a directed look, and withdrew it: a
concept is lit only by input or output, so a symbol directs a look only by what it causes to be
said, which is read back as input. To build: the request is over concepts and descends by the
model's reverse (Alec, correcting Claude's "no pass through the symbols' Pi": "The request is over
concepts, BUT IT WILL pass through the symbols' Pi becuase it calls reverse."); a sentence is read up through every
order; the first look is `attend` with attention forced fully open (nothing masked), its descent
is the reconstruction, it lights every concept the reading reaches, and it leaves in STM and in
the trace what any look leaves. Alec ties this to the Gelug account of the first moment of
perception; the sources are in Philosophy.

**L1 on every entry (Alec, 2026-11-29).** "'Only entries read in the step are pulled' seems like a
problem, and Id prefer to keep with the literature." The term is `sigmaL1` times the sum of the
sizes of all the Sigma's entries; with the start at zero that is the distance from where each
began, so `entry_begun` and the marking of entries read go. Consequence: an entry no longer used
shrinks and is dropped.

**A fraction of the symbols pass (Alec, 2026-11-29).** "if we want the LSTM-type gating effects, we
actually want to lasso the symbolic activation at every round"; then "I mean only that maybe
symbolic activation should only pass some fraction of its activations and set the rest to zero";
then "The k-sparse autoencoder with a fraction seems good." (Makhzani and Frey, 2013: the largest
are kept, the rest set to zero.) Claude's notes: rank by size over both lanes together; only what
passes takes a gradient; the fraction is a setting in `data/model.xml`; no toy first
(Alec: "You dont need to make a toy first, just see if it works in the real version."), so it is
built in this item.

**Built 2026-11-29: the one reverse, the open look, L1 on every entry.** `Salience.reverse` is the
single way down: attention reaches it through `asked_rows` and `salience`, the reconstruction
through `FieldReverse._reverse_core`. It runs `_down` on the structure above order zero (a kind's
Sigma by its weights, a Not entry to the other lane, and the symbols' Pi, each member taking its
weight times the product of the other members' values), then the order-zero Sigma's way back.
`_through_symbols` is gone: no request starts at a symbol. `cs_forward_content` reads every order
the structure holds. `attend(model, units, open=True)` returns the open request (every concept
asked for at one, nothing against, no place) without running the request's network;
`SentenceAttends.open_look` is called once a sentence where the reconstruction was, and what it
returns is the sentence's one reconstruction. Open, for Alec:
- the descent starts from the concepts that nothing *the reading reached* reads (`Salience.tops`,
  each stream and reading apart), not from those nothing reads in the structure at all; with the
  second, order-zero concepts were overwritten by kinds that were not lit. With nothing above order
  zero reached it is the order-zero reconstruction exactly;
- the open look chooses no occurrence, so it observes none; its trace is the unmasked one;
- an entry above order zero that stands at exactly zero takes no gradient from the reconstruction,
  since `ConceptSpread.structure` passes the size of a weight and its derivative at zero is nothing;
  giving it one broke learning through expectation (`test_item17_looks` test_30). With every start
  at zero such an entry learns only through the forward read.

**Alec on the three open points (2026-11-29).** Where the descent starts: "I think there can be a
way to activate all concepts and propagate downwards. If not, then just the upper leaves." The zero
entry above order zero: "This is not the case if we do forward up and reverse down... then the
whole graph is involved in the reconstruction." The open look observing no occurrence: "It is a
call to attend(), so it should leave whatever a such a call would leave, right?" Claude's readings:
(1) every concept the reading lit takes part in the descent, a concept that is lit and is also
reached from above keeping one value from the two (to be found by trial: the greater, or their
union), with the upper leaves (`Salience.tops`, as built) the fallback; (2) the error of the
reconstruction reaches an upper entry at zero through the way up wherever its concept has another
entry that is not zero, and only a concept whose entries are all zero takes nothing, to be shown
by a test; (3) the open look runs the ordinary path of a look with nothing special but the forced
request, and leaves what that path leaves.

**Measured 2026-11-29: the open look's three points, and the fraction of symbols.**
(1) Descent from every lit concept: over about 2,880 reconstructions a variant, with nothing above
order zero lit the greater of own and descended value and the upper leaves both equal the
order-zero reconstruction (0 of 1802, 0 of 1810 differ) and the union does not (38 of 1811); with
a kind lit none is exact (exact in 26 of 1082, 5 of 1073, 0 of 1074; largest overshoot 9.3, 9.2,
8.5; largest undershoot 1.0, 1.0, 7.4), since above order zero the way down is the transpose of
the way up and not its inverse. The upper leaves stay built until Alec chooses.
(2) A kind's entry at exactly zero takes a gradient of 0.561 from the reconstruction's error where
the kind has another entry at .5, through the way up, and nothing where every entry of the kind
is zero (`test/test_open_attend.py`).
(3) The open look run through the path after `attend` observed the first word, interpreted it and
handed it to the grammar, so that no later look could read it, and took one round of
`attentionBudget`; it was withdrawn, and what the open look leaves waits on Alec.
(4) `symbolPassFraction` (default 1, the old code unchanged) is applied at the symbols' Pi on the
way up (`FieldProjection.seated_rung`), each stream and place ranked apart, at each order. In the
fixtures 19 to 25 symbols are lit at a place in the lesson-trained cases and 2.5 to 9 in the
others; at 0.5, 0.25 and 0.125 the share passing is as set, and of 95 cases one that passes at 1
fails (`test_cert_c_an_operator_class_reads_its_arguments_through_symbols`: an operator class
learned an entry on a symbol that is no formal argument). No reading or answer changed.

**Alec on the measurements (2026-11-29).** The descent: "'It will try the greater of the two, and
their union, and keep whichever leaves the reconstruction exact.' Is not principled. Propagating
back from the leaf nodes would at least reconstruct with the inverse, let's do that (check the
literature, my guess is mean() of incoming activations)." The literature agrees with the mean:
where overlapping parts each give an estimate of the same element, the reconstruction is their
average (patch-based sparse coding: Elad and Aharon 2006, each pixel the mean of the estimates of
every patch that holds it), and a transposed read that sums uneven overlaps is the known cause of
artefacts (Odena, Dumoulin and Olah 2016). Claude's reading, to build: the descent starts at the
upper leaves; each concept gives each of its members an estimate by the inverse of its own read
(for one row of a Sigma the minimum-norm inverse, the weight times the row's value before its
chart over the sum of the squares of the row's weights, so that a concept with one member gives
it back whole at any weight; the transpose gives it back times the weight squared); a member
reached from several concepts takes the mean of their estimates. The fraction of symbols: "if it
permanently stops the gradient it may get stuck in a bad place. Perhaps the L1 on concept weights
achieves the same thing in a more principled way." So `symbolPassFraction` stays at 1. The open
look: "The open look should not be able to call interpret, it does not have a grammar or chooser
at that point. If that makes us share a routine between attend() and the open pass, ok." So the
open look and a look share the routine up to and not including interpretation: the request
carried down, the read up, the place observed, the slot and the trace; no word is interpreted or
handed to the grammar, and no round of the loop is taken.

**Alec, later the same day (2026-11-29): no cut on symbols; the whole field back; inverses.**
"I think setting symbols to zero is not a good thing, based on your evidence, so let's rely on
regularization of concept weights for our sparsity. Also, the entire conceptual field should
probably be run backwards, and on that basis, max activation is possibly the best solution;
activations at lower orders will be reinforced by their role in conceptual space. So remove
conceptual pass fraction." `symbolPassFraction` and its code are removed. "So no interpret() for
the open attention pass": built (`Looks.begin`; the open look calls `look`, `_seen`, `_trace` and
`_keep_look`, which an ordinary look calls too, and nothing after them). On the way down: "pi, not,
and sigma should all have inverses, using LDU, so please use them." On a zero diagonal:
"ultimately, the zero diagonal entries in the LDU are signals for the to remove those entries in
the sparse matrix. But while present, we can at least form the pseudo inverse at lower rank by
ignoring those entries right?" On a concept whose entries are all zero: "Maybe try smaller random
numbers? The long term solution is ergodic weights". On the Sigma above order zero: "that should
be the same Sigma as the LDU version at order zero. I don't know how this second version appeared.
It might have been because we had a set of relations from LTM becoming edges in higher-order
sigma. Let's discuss the ramifications of changing that." Found: the order-zero Sigma
(`SparseSigmaLDU`) and the symbols' Pi (`SparsePiLDU`, `bin/Symbols.py`) are LDU and have a way
back, the Not is its own; the concepts above order zero are `ConceptualAttentionLayer`, a sparse
layer with no way back, written by `add_part` and `add_whole` from stated definitions; the descent
(`ConceptSpread.structure`) reads all of them as edges and multiplies by weights. The descent is
not rebuilt until this is settled ("Wait until we resolve the spec"). Withdrawn and not built:
the minimum-norm inverse with the mean from the upper leaves (measured: a kind reading two members
gives both back at their mean; one member comes back whole at any weight).

**The meta-concept: discussion of 2026-11-29, for step 4.** Alec: the circular alternative "would
make propagation circular (which also has benefits, because it avoids the interpretation step; a
word just primes its object)"; "We could consider lifting the order of the word to the same level";
"One nice thing about META classes is that they serve as a queue to interpret() that the word
actually can be decrypted." The count-noun policy: "first learns cat as an event, then as a noun,
then as a count noun. It leaves a concept at the previous orders, which is also cat, although
linguistic use seems to prefer the highest order." And: "I think interpret needs to activate a
meta-concept in order to do its work?" Claude's readings, not yet ruled: the form keeps its own
order and is paired with each of the referent's concepts by a meta-concept of its own; the
preference for the highest is learned by the request, and the rule in `Interpret.preferred_ids`
goes; interpret is a look whose request asks for the word's meta-concept, the descent lighting the
object, in place of today's lookup in the definitions; a word with no meta-concept is read as a
form only. To trace first: how a parent reads its two members (whether the form alone lights it). Alec, on
whether this rewrite of interpret is in this item: "Don't assume. But to have concepts activated
instead of copied is the only biological possibility. So maybe with a later item, we should include
an audit over data structures to insure that we are not doing copies, or at least doing as few as
possible." So activation, not a copy, is the principle; which item holds the rewrite and which the
audit is not yet said.

**Alec, 2026-11-29, evening: stated relations, one Sigma per order, and what is settled before the
branches.** On a stated relation once the store above order zero is the LDU Sigma: "It would be nice
if 'a cat is an animal' can go into concepts at a weight equal to the average trust level when it is
promoted from LTM. That would mean a bit of work for all sigmas; if their weights are fuzzy
memberships in 0..1, then they need some kind of adjustment so that their sum does not have unbounded
growth when passing through the network. But let's assume that we do not do this, and leave it as an
implicit memory which is not modified by explicit memory. The a stated relation could still work at
once by being answered from LTM, explicitly. But that would also be an indicator that implicit
learning should be possible, by expanding the receptive field of the type to include the token." So
a statement admits the entry at zero and LTM answers at once. On trust and weight: "learned weights
are set by the gradient. Setting values explicitly interferes with that subtle computation, and I'm
not sure if we can combine the two (I.e. trust and weight). Trust may be better for determining
certainty of relation, but we don't represent that by a vector. It might dovetail with allowing an
edge set between token and type, instead of making them grandmother neurons, in which case the trust
could be the norm of that edge set. You are welcome to run a toy, but I think that gets very
complicated (unless we treat the symbol as determining that edge set, in which case trust is a
multiplier on the symbol)." No toy is run in this item.

His answers to the open points:

- The diagonal of a kind: "I would assume the rank is the output, since it is many:one".
- Layers: "I'm expecting concepts to read symbols from all lower orders, and that means separate
  sigmas for every order." One LDU Sigma for each order, its inputs the rows of every lower order.
- The greater value and the inverse: "I leave this to the mathematical literature. I like the
  inverse, but that would seem to be well defined only on the leaves of the conceptual tree."
- The tests that expect a stated relation to work at once: "those tests wait for the combination"
  (answering from LTM is step 5, in 1.4b).
- The change of the store lands "before the branches are cut."
- A concept whose entries are all zero: small random starts are measured against zero ("Ok").
- "Integrate with main": the queued item 1.1 and 1.3 branches are merged first, then the push.
- The audit for copies goes in item 1.2 ("Sure").
- Interpret as a look is built in 1.4a with the meta-concept ("Ok").
- One meta-concept for each pair, so up to three for "cat": "Yes, becuase the objects are different
  also."

Traced the same evening (mine). Each Sigma's sum is bounded by its chart: `SparseSigmaLDU` gives
`tanh` of the sum, or the sum kept within -1 to 1 where the space is not `nonlinear`. The rank is
the outputs, as he assumed: a slot pairs one input with one output, and that entry is the diagonal.
The way back (`SparseLDULayer.back`) returns a concept's whole value to its diagonal's input and
nothing to its other inputs. Measured, a concept reading two rows at .4 and .2 with weights .5 and
.5 (sum .3): both written, or one written and one admitted, returns .6 and 0; both admitted returns
0 and 0. An entry admitted at zero is never the diagonal (`admit` places it apart), so once the rule
that gives each percept a concept at weight one is removed, no concept has a diagonal and the way
back returns nothing until some rule chooses one.

**Alec, 2026-11-29, night: the open pass primes before it reconstructs; each row keeps its own
concept.** On the one-input result he first supposed the L1 ("probably a result of the L1
regularization doing something bad"); it is not (the probe trained nothing and `sigmaL1` was 0), so
the L1 stays. On the rule that gives each percept its own concept, which I had slated for removal on
my reading of "every token probably has many types": "Why are we removing it? I thought it was a way
to ensure conceptual representation at higher orders." It stays, at every order: "This is fine, it
guarantees that symbols are available for concepts at all higher orders. But how that (dense?)
matrix grows to define similar concepts... I think its necessary so that we dont have a
grandmother-neuron doing all the work." A row's own concept is its slot's diagonal, so the way back
is exact with no pivoting; further links are entries of U.

On what the open pass is for: "reconstruction can happen on the basis of all active concepts, not
just the leaves. What I was looking for was why '24', and 'gold' influence an open question 'name a
vegetable' to name carrot. The reason does not have to be reconstruction; it can be the result of
spreading activation, which is a known part of system one. So that spreading activation should
happen at the top of the open attention pass, where it will triangulate on carrot, and influence the
reconstruction. So recreate from the values, after doing priming for every concept. So that's not
just what the input activates, that's also what's activated by what the input activates. That
priming round is also responsible for any location adjustment to the perceptual and conceptual
spaces. The rule here is that if system2 does not operate, we still have a working mind." The
priming round "also includes the conceptual delay, as discussed previously". Order: "priming first,
then reconstruction, because the higher-order conceptual structure is expected to reinforce the
regular/repeated aspects of the input." The location adjustment: "the basic percept and concept
vectors are adjusted relative to one another after activation, ang adjust the vectros just like a
BOW algorithm would."

On the diagonal as a measure of trust, which he asked about and then set aside because the way back
divides by it: "Diagonal is not good for certainty, in light of your comment about the inverse, so
lets not worry about that: we solved it with implicit/explicit." The diagonal is "learned, not set".
"Weights begin at small random values, as for MLP in general." On reading a weight as a membership:
"One principled way to read it as a membership is to set the value relative to the norm over all
weights, so that it is a member only in relation to other members. That might suggest an initial
setting, also. Perhaps symbols can better support a fuzzy-membership read?"

**Alec, 2026-11-29, night, continued: zero stays; membership is the symbol's, not a weight's.** On
the start: "zero is fine. Im remembering that weight matrices cannot get off the ground with
identical values and receptive fields becuase they share a common gradient over the input space."
(My reading: the tie he recalls needs both identical values and identical receptive fields; each
concept's own row gives it a different field, and an admitted link's gradient is its concept's error
times its row's activity.) On membership: "We need the network to have interpretability, but we also
don't want grandmother neurons. My feeling is that the small receptive field within a semantic area
is done by the symbol's hypercone. So 'a single symbol' corresponds to a word iff we treat percepts
as non-distributed representations. Otherwise speaking about membersip functions as individual
weights is also pointless." The adjustment of percept and concept vectors like a bag-of-words
algorithm: "trace it, its 1.4x for sure." Traced: a bag-of-words step exists (`trainEmbedding`,
`NONE` in `data/model.xml`; `Embedding.sbow_step`, `perceptualSpace.train_embeddings`,
`Models.perceptual_sbow_loss`), but it moves the word vectors of one sentence toward one another, is
off by default, and takes no part in the open pass; nothing moves a percept's vector and a concept's
relative to one another after priming.

**Alec, 2026-11-29, last of the night.** "stop calling Sigma weights memberships in the docs." "If
we have to keep sibling cones apart, we can do an on-center-off-surround grid, lets watch for that
condition if possible." "trainEmbedding should be set to on, and it should move vectors after the
priming from the conceptual activations, which is the 'deep context' as opposed to the context set
by the sentence (percept vectors are mereological, concept vectors are contextual and
similarity-based)." "diagonals can start at 1".

**The build these rulings give (2026-11-29), in three parts, in this order, before the branches.**

*Part 1, the store.* The concepts above order zero are held by `SparseSigmaLDU`, one for each
order, its inputs the rows of every lower order; `ConceptualAttentionLayer` goes, with no second
path. A row read at an order has a concept of its own there, its slot's diagonal, begun at one and
learned (my reading: made when the row is first read at that order, as order zero's is made when the
row is nominated; not one for every row at every order ahead of use). Every other link is admitted
at zero (`admit`): a stated relation (`add_part`, `add_whole`) admits its entry and gives it no
value. Admission and dropping, and `sigmaL1`, are each order's as they are order zero's. The tests
that expect a stated relation to work at once fail until 1.4b answers from LTM; they are listed, not
changed.

*Part 2, the open pass.* Read up through every order; then one priming round at the top, spreading
activation from every lit concept (`ConceptSpread.spread`) with the conceptual delay; then the
reconstruction from the values of every active concept after priming, each layer undone by its own
inverse (`SparseSigmaLDU.back_rows`, the Not's exchange, `SparsePiLDU.reverse`), no transpose. The
reconstruction loss is on that reconstruction. Attention's request goes down by the same inverses;
the members of a kind are lit by the priming, not by the inverse. Nothing here needs System 2.

*Part 3, the vectors.* `trainEmbedding` is on in `data/model.xml`, and its step runs after the
priming, its context the concepts active after priming and not the sentence's words. My reading,
to be confirmed: it moves the concepts' vectors toward those active with them; the percepts' vectors
stay with their parthood codes.

To watch for, not built: sibling cones that cannot be kept apart (then an on-centre, off-surround
grid). For the docs pass: a Sigma's weight is not called a membership; the graded membership is the
symbol's value.

Alec, as part 1 began: "(note: you may want to renormalize the diagonal after addition/removal)".
My reading: when a link is admitted to a concept or dropped from it, the concept's diagonal is set
again relative to the norm of its weights (his earlier "set the value relative to the norm over all
weights"). Not built in part 1; the implementer reports where it would go, and it is measured before
it is built.

Alec, following: "renormalizing the diagonal is probably necessary to keep the vector in the unit
hyperball." And on part 3: "percept vectors have a mereological sort with optional SOM weighting, so
dont need any sorting beyond that." So the embedding step of part 3 moves the concepts' vectors
only.

Alec, closing it: "I dont need the weight vector in the unit ball: the activation needs to be between
-1..1, otherwise it gets clipped. If that is not achieved by normalizing the eigenvalues, then dont
worry about it." The chart already keeps the activation there, and the diagonals alone would not
(the sum also holds the entries of U), so no renormalizing is built.

Alec, the bottom line on the weights of the LDU: "do tanh and dont try to manage the LDU weights
except for the nonzero eigenvalue criterion". The chart bounds the activation; no weight is
rescaled or bounded; a diagonal at zero is left out of the way back and is the signal to drop.

**Alec, 2026-11-29: how links are admitted and removed.** "No budget." "at most one link per period,
some max number of parts per whole"; "storage should not overfill, since we have a max number of
parts per whole"; "links are removed if inactive, thats why we were using the L1"; "L1 on every
entry does not serve a purpose; the point of the regularization was to find which edges to drop."
His picture: concepts "are admitted when error times input value is strong (or randomly), which grow
a membership connection. They can also be added by MDM, to augment its explicit knowing" (I read MDM
as MTM; not confirmed). He first asked for the L1 on the diagonal alone, taking each link to have a
diagonal; a link is an entry of U and has none, so the L1 is on the links. The rules, built with
part 2:

- `sigmaL1` is on the stored links only. A row's own diagonal is exempt (my recommendation, which he
  did not contradict: the penalty wore an own diagonal from one to 0.284 in 30 steps).
- A link near zero for a sustained time is removed (I proposed below 2^-10 for one whole period,
  counted from the period after its admission).
- At most one link is admitted to a whole in a period, the strongest candidate by its concept's
  error times its row's activity.
- A whole holds at most `held` links and admits nothing while full.
- The rule that drops the smallest share at each period's end is removed.

Fixed blocks of wholes by `held` for the links are left for future work ("Leave for future work",
after the measurement in `doc/FutureWork.md`). The binary diagonal is there too.

Alec, on the branches and the push: "You need not create the two branches." "You can merge and
push after finishing the 1.4 (less a and b)." My reading: when the build above is finished (the
store, the link rules, the open pass, the vectors, and the tests reconciled), the queued item 1.1
and 1.3 branches are merged into `main` and `main` is pushed; what remains of 1.4a and 1.4b is not
part of that and no branch is made for either.

**Withdrawn the same night: the five rules above. RigL as published, with its decay (Alec,
2026-11-29).** Built, the five rules failed the lesson that a Sigma finds its true entries (about
0.5 of them in the first half and 0.06 in the second, where 0.9 is asked): a whole filled its places
with wrong links that nothing cleared, and with `sigmaL1` on, links were removed while their rows
were silent. Alec: "this is a solved problem in the literature, we shoud not need to design so
hard." The rule removed that evening was the literature's (RigL, Evci et al. 2020): at each period's
end the smallest share of the links by size is dropped and as many are grown where the gradient is
largest, each begun at zero, the count of links constant; the share falls to zero over training by a
cosine. Alec: "Yes, restore RigL as published, with the decay added." So: the drop of the smallest
share and the equal growth are restored; the share decays by the cosine to nothing at a set step,
after which nothing is dropped or grown; the removal of quiet links and its two settings go; the
limit of one link to a whole in a period goes; `sigmaConceptEntries` is the constant count of links
for each whole. `sigmaL1` stays as it is (off, on links only); the method does not use it. This sets
aside "No budget" and "at most one link per period", which answered questions I had framed around a
design not checked against the paper.

Alec, on the step at which the decay would end (I had set 65,536): "65536 is arbitrary. Lets just
make the sigmaDrop happen whan training is happening." So there is no end step and no decay: the
share is constant, and links are dropped and grown only while the model trains.

**Part 2 as it is built (2026-11-29, mine, from the rulings above).** (a) The read above order zero
goes through each order's `SparseSigmaLDU.forward`, so each order taps its concepts' error and
grows links by gradient as order zero does. (b) After the read up, one priming round:
`ConceptSpread.spread` from every lit concept, with the conceptual delay; the values after it are
the concepts' values. (c) The way down starts from every active concept, the top order first. At
each order the rows below are given their own value after priming, plus what the order's inverse
(`back_rows`, the chart undone) returns of the difference between each concept's value after
priming and what it reads of those rows as they stand; the Not is undone by its exchange and the
symbols' Pi by `SparsePiLDU.reverse`. Where priming changed nothing the difference is nothing and
every row keeps its own value. No transpose, and no start from the upper leaves. (d) The
reconstruction, and its loss, are of the values after priming; attention's request goes down the
same way. The form in (c), own value plus the inverse of the difference, is my recommendation of
2026-11-29, to which he answered that the reconstruction is from all active concepts after priming.

**Alec, 2026-11-30: production sizes, and Sigma and Pi by geometry (Metal Baby, V1).** This
supersedes, for the store and for link management, "Part 1", the RigL paragraphs and the own-concept
rule above; the open pass keeps its three steps (read up, prime, go down).

*Sizes.* "64+64 pDim, 1024 cDim, 1 sDim; 2^10 nPercepts, 2^16 nConcepts, 2^24 nSymbols. We would
want at least 1 symbol per word in a large vocabulary, and probably twice that amount for unnamed
concepts." At 16-bit floats: percept vectors 256 KB, concept vectors 128 MB; a full Sigma from
percepts to concepts 128 MB (kept full); a full Sigma from symbols to concepts 2 TB, 128 GB at one
bit an entry (not possible).

*Symbols.* "the symbol corresponds to the vector of an existing percept/concept, so it need not
store anything." "lots of symbols because they are cheap without a space." "256 symbols don't share
one vector. 1 symbols is wired to the concept as a pass through, the others can float as sharing
dictates." "we have a stack of symbols in that spaces and a stack of concepts in that space."

*The exact way back is given up.* "yes. if we want a precise object construed top-down, it must by
highly conceptually specified."

*Sigma.* "Maybe one way to determine the permutation/selection matrix is to let each of outputs be
associated by a vector which claims its K-nearest neighbors in the input as the index values that it
selects. This would forces symbols and concepts to take a small dimensionality in a shared space
(4D?) which is relevant only to creating the proper sparse selection. This need not do pooling,
which is the important part; we are just using the shared space to determine which entries are
selected for the sigma." Match "By co-activity over time (inputs that fire together share a bucket),
since on symbols there is no vector space, just an activation." The horizon: "Just the ADAM learn
rate?" No grid: "I don't see that we need a grid for the SIGMA." Against collapse: "negative
sampling". Dimension: "Lets try 4. Lets also isolate the algorithm that computes the matrix in the
wiring space, so that we can swap it out if we want." One space for every order: "Since Sigma needs
to reference all lower symbols, it should be a common wiring space (?)". Churn (a slot changes
meaning when a list changes): "good point about the churn". K: "K=16 is ok, but unless we can let
two sigmas compose without being named (and thus represent 16^2), let's make it 32." No toy: "no.
Lets infer from psychological evidence." (About 13 features listed for a concept, McRae et al.
2005; shallow, narrow folk taxonomies, Berlin 1992; low-dimensional similarity within a domain,
Rips, Shoben and Smith 1973.) Timing: "We must build now so that downstream work has a steady
target."

*Pi.* "PI operates on perceptual space at the first level and conceptual space at subsequent
levels. If it operates on pDim x 1 or cDim x 1, then it produces a scalar output for each input
which is just the hypercone defined by the center of the vectors, computing an inner product with
each. If we have one of these per percept or concept as a moveable center, then is it just an inner
product distance against its top-K neighbors. The maximal value will always be the vector which it
represents, assuming that we normalize... the sparsity of that is just K... we can recompute the K
every so often because the vectors will be pulled around in space... it does not require admission
or dropping (although we might wish to have an adjustable count K between 1 and several up to some
angle)." The towers: "Parts form an increasing tower, and the greatest parts that are present at a
given location determine the lower mereological boundary. The properties are wholes that form a
decreasing tower, and the greatest parts that are present determine the upper mereological
boundary. So the Pi will maximize those values by a product to produce BasicPercepts that recognize
that object... they towers should be separate domains, becuase we do not want to pre-determine
which lower boundary should be associated with which upper boundary... So they will need separate
modalities, and should be treated as two towers with individual PI matrices." Above order zero:
"concepts are not present as conceptual vectors, but as conceptual vectors multiplied by the
activation of that vector. As a result, the hypercone is not determined by similarity, but by
similarity and correlation over time."

*Parts and properties.* "Has-property is mostly defined extensionally, so leaves are a subset of
green I'm not sure there is anywhere that we have the property green applying to leaves in the
high-level architecture." On a separate Pi list for properties: "then we need to maintain a list of
where they get applied, and I think that gets complicated." Settled with him: one Pi list; a
concept's parts are what its Pi reads, its properties are the Sigmas that list it; the two towers
are separate at order zero only; nothing enforces that a property is stored once.

*The build, in code names (mine, from the above).*

(S1) `WiringSpace` (new, `bin/Layers.py`): one for the model. Two tables of positions of
`wiringDim` (4) numbers, learned parameters: one row for each symbol (each input a Sigma above order
zero can read: the store's columns) and one for each concept row. Its loss is skip-gram with
negative sampling (Mikolov et al. 2013), the score of a pair the negative of its squared distance:
a pair is positive in proportion to the product of the sizes of the symbol's and the concept's
values in a read, and each positive is given `wiringNegatives` (4) symbols drawn at random. The
positions are moved by the model's optimizer, so their horizon is its rate. A stated relation is a
standing positive pair.

(S2) `WiringSelector` (new, one class behind one method, named by `sigmaSelector`, default
`nearest`): from the positions, the orders of the rows, and the stated pairs, the table
`[concepts, sigmaInputs]` of symbol indices each concept reads (`-1`: none). `nearest`: the stated
pairs first (more than `sigmaInputs` on one concept is refused), then the nearest symbols of lower
orders. It runs every `wiringPeriod` (1024) optimizer steps and when a pair is stated, never
outside training otherwise.

(S3) `SelectedSigma` (new) replaces `SparseSigmaLDU`: weights `[concepts, K]` and the table of S2.
`y_c = tanh(sum_k W_ck s_k)` through the Not as now (a weight below zero reads the not-value). When
the table changes, an index a concept keeps keeps its weight and a new index begins anew. The way
down: each concept returns its value, the chart undone, times its weights over the sum of their
squares (the pseudoinverse of its row alone), summed over the concepts that read a symbol. Order
zero's Sigma is the same layer with every row of the first Pi selected (full), no wiring.

(S4) `ConceptStore` holds one `SelectedSigma` for each order above zero and the one `WiringSpace`.
Gone: `SparseSigmaLDU`, its tap, periods, admission and dropping; `own` and the own-concept rule;
`sigmaAdmissionPeriod`, `sigmaDropShare`, `sigmaConceptEntries`, `sigmaL1` and the L1 term;
`definition_sparsity_penalty` and `definitionSparsityScale`. New in `data/model.xml` and
`model.xsd`: `wiringDim` 4, `sigmaInputs` 32, `piNeighbours` 32, `wiringPeriod` 1024,
`wiringNegatives` 4, `sigmaSelector` nearest. Checkpoints save the positions, the tables and the
weights; an older checkpoint is refused.

(P1) Pi by nearest centres replaces `SparsePiLDU`: a unit's value is the normalised inner product of
its input with its centre; each centre keeps the `piNeighbours` nearest centres, recomputed with the
wiring period. At order zero two Pis, one over the parts' half and one over the properties' half of
perceptual space, and a basic percept is the product of the two. Above order zero the input is each
concept's vector times its activation.

(V) The concept-vector step (`trainEmbedding` on): after priming, the concepts' vectors are moved
toward the vectors of the concepts active with them.

*My readings, not yet confirmed.* (1) Weights begin at small random values, not zero: with no
diagonal at one, a store of zeros gives every concept nothing and every weight no gradient. His
words for it: "Weights begin at small random values, as for MLP in general." (2) The way down by
each row's own pseudoinverse. (3) A stated relation is included in the concept's list at once, on
his "They can also be added by MDM, to augment its explicit knowing." (4) `wiringPeriod` 1024 and
`wiringNegatives` 4. (5) The production sizes are recorded here and are not the defaults of
`data/model.xml`, which the tests build from.

*Open.* How a floating symbol comes to point at an owner ("as sharing dictates"): until ruled, each
owner has its pass-through symbol and no other. Whether 2^10 percepts is the count of each tower or
of the pairs. Whether the product stands above order zero or only between the two towers.

**Alec, 2026-11-30, continued: floating symbols and the towers.** "Floating symbols can start off
randomly distributed. Just to be clear, they will participate in the EM algorithm, not the pass
throughs." "2^percepts per tower." (My reading: 2^10 percepts in each tower.) "the towers contain
illuminated smaller parts and larger properties. They are separate spaces, which allows two pi's to
express parts and wholes separately (which is useful to express small or large wholes even in a
single set of activations, as opposed to tying parts and wholes together). I think they can probably
be incorporated below the modality level; so for intensity and letters, we can have two sets of
basic percepts, each drawn from one modality." In code names (mine): the symbols with positions in
`WiringSpace`, which a `SelectedSigma` selects, are a table of `nSymbols` floating symbols, each a
position begun at random and a pointer at its owner (a store column), whose value it takes; the
pass-through symbols (`SymbolTable`'s principals) have no position and are never selected. Each
modality has two sets of basic percepts, one for the parts' tower and one for the properties', each
with its own Pi. Open: by what evidence the EM step sets and changes a floating symbol's owner.

**Alec, 2026-11-30: the E step.** "The E step cannot go by nearest owner, because it needs to see
the nearest owner multiplied by its activation. So it is collecting neighbors in space that are
active at the same time, not just neighbors." In code names (mine): every owner (a store column) has
a position in `WiringSpace`; each period a floating symbol's candidates are the `sigmaInputs` owners
nearest it; on each read in training it sums, for each candidate, the size of the candidate's value
times the summed sizes of the values of the concepts that read the symbol; at the period's end its
owner is the candidate greatest in that sum times 1/(1 + squared distance), and the lists are
selected again. A symbol pointed by a stated relation keeps its owner. Not confirmed: that "at the
same time" is with the symbol's readers, and the form of the nearness factor.

**Alec, 2026-11-30: three rulings on the Sigma as built (`SelectedSigma`, 5e0d04de2b).** (1) On a
new concept reading every row of order zero weakly and its bringing row no more than the others: "So
all vectors are equally weighted within the receptive field. I would have thought that the center of
the cone had a stronger response?" (My reading: the percept that brought a concept is the centre of
its field, and its weight begins at one; the others begin at the small random start.) (2) On a
stated "not": "we still need 2 symbols for concept to accommodate sightedness, even though we do not
have negation for basic level (on purpose)." (My reading: each owner has two lanes, for and against,
and a symbol points at one of them; a floating symbol's pointer is an owner and a side, a stated
"not" points its symbol at the against side, and the E step's candidates are the lanes of the nearby
owners. A weight is one signed number and does not choose the lane. Basic percepts have no against
side to point at.) (3) On a class with more stated members than `sigmaInputs`: "either build a
higher order class for words, or make a new concept that is entailed by and entails words (since
that will be isomorphic). I lean toward the second, since we can create it at the same order and
therefore it won't break the graph." (My reading: when a concept's list is full, a further row of
the same order is made that continues it: its sum is added to the concept's before the chart, and it
has the concept's value, so each entails the other and neither reads the other.)

**Alec, 2026-11-30: symbols are unsigned pairs; no sign at any level.** This corrects my reading
(2) in the paragraph above. "symbols are unsigned, so two symbols represent a single concept, one
for each sign. Only one will be active for a single conceptual activation, but some concepts are not
specifically characterized entities, so will accumulate heterogenous evidence even as attention
wanders over a single perceptual field." "symbols should float in pairs (except at basic level)."
"Regarding NotLayer, swap channels as usual on the pair." "Not on basic level is nonexistent. Sign
is not allowed on any level, which is what makes the pi-not-sigma linguistically interpretable". In
code names (mine): a floating symbol is a pair of unsigned lanes, for and against, pointing at one
owner; a symbol whose owner is a basic percept has the one lane. A `SelectedSigma` entry has a
weight at or above zero and a mark of whether it reads its pair through the Not (the lanes
exchanged); a concept's two lanes are the two weighted sums. A stated "not" sets the mark. For an
entry no statement made, the E step's candidates are each nearby owner plain and through the Not,
and the evidence for each uses the lanes as that candidate would give them (this last is my
proposal, not his words).

**Alec, 2026-11-30: the Not combines its poles; the basic level has a signed Sigma and no Not.**
This withdraws "In code names (mine)" of the paragraph above (an unsigned weight and a mark). "Oh,
sorry. Not-layer combines its two poles, so concepts process a signed number. That means that
concepts also can be signed; I think that's what we were doing." Verified in the code: `NotLayer3`
gives each row's value, for less against, and its not-value, the negative; a `SelectedSigma` entry's
one learned number reads the value at or above zero and the not-value below, its size the weight; a
concept's value is signed; a symbol above the basic level is two unsigned lanes
(`ConceptStore.column_lanes`). "The basic level does not have 'not-layer' it does have signed
sigma." In code names (mine): order zero's `SelectedSigma` reads each basic percept's presence (its
one lane, `BasicPercepts.lanes`: for, and nothing against) by a signed weight, with no `NotLayer3`
between; an absent percept gives nothing to any entry. A floating symbol is a pair pointing at one
owner. A stated "not" begins its entry at the random start's size below zero (mine: a statement
gives the side and no value).

**Alec, 2026-11-30: no explicit weight in the implicit network, but the name.** He first allowed a
zero start off the centre at order zero ("The zero weighting can be done as you said"), then
withdrew it the same hour: "We diverged a bit. Sigma at order zero should have small random weights
if introduced implicitly, I think we are leaving high trust values to be created in LTM (although
LTM can be used to train the implicit architecture, which will cause them to correspond). As far as
the one doing the centering, I thought you were talking about the PI matrices." On my proposal that
a weight above order zero begin by its nearness in the wiring space: "'a concept's field is
centre-weighted as the cone is' is not what I am going for, concepts are lists of arbitrary things.
I think we need to back out any explicit weight assignment in the implicit network." On a token and
its type: "we should be able to establish both of those classes on extension, and take their names
as a fact of language, and then the relation of their extensions can be used to determine the truth
of the edge relating them taxonomically. That may even happen implicitly in virtue of slow network
propagation as long as we set the original word-object association to 1 (which plays into mutual
parthood...)". So: every Sigma weight begins at the random start, at order zero as above it; the
one value given is the one of a word and what it names (mine: `bring_concept`'s weight on the
bringing row, as built in 08da34e57b); the cone, strongest on its axis, is the Pi's (P1). Withdrawn:
the zero start and the start by nearness. Not confirmed: that `bring_concept` is the word-object
association he means; and whether a stated "not" may still give its entry's side.

**Alec, 2026-11-30: the word and its object without a meta-concept; the Not as a degree of swap.**
Asked whether the weight on the bringing percept is the word-object association: "No. the
word-concept and the object-concept that are currently linked with a META concept, and whose test is
failing. we decided not to have mutual parthood references since it would break the graph if the
concepts were at different orders. However, I think if we let mutual entailment raise the order of
the lower-order concept to the same order (though a column existing at multiple orders), then mutual
parthood *at the same order* would have a mutually-reinforcing effect such that netowrk priming
would drive the mutual weights to one automatically. In this way, we could learn the word-object
association without artificially creating a meta-concept. We still might be able to create a meta
concept with training, but we have not done so in current tests or training." On the sign a stated
"not" gives: "negation on the NotLayer should be positive by default, with a single trainable value
determining the degree of swap." Not yet in code names: whether the weight of one on the bringing
percept stays (he has said both "back out any explicit weight assignment in the implicit network"
and that the centre's stronger response is the Pi's); what unit holds the Not's value (an entry, a
row or the layer); and what a stated "not" does to it.

**Alec, 2026-11-30: no bringing concept; the Not is one value for each pair.** "Lets get rid of the
notion of a bringing concept except for the case of a pass-through symbols, which exists for every
symbol and has only the one edge, ever." "every Not is a single learned parameter per pair, over the
entire NotLayer, ranging from -1 .. 1". "it can be set explicitly by the architecture, in which case
it does not learn (needed for the personalities)". In code names (mine): `bring_concept` gives no
weight, and nothing records which percept brought a concept; every weight of every `SelectedSigma`
begins at `Layer.random_start`. A pass-through symbol has the one edge to its concept and no other.
`NotLayer3` holds one parameter for each symbol pair it reads (the pass-through and the floating
ones alike), in -1 to 1, begun at one: the value it gives is that parameter times (for less
against), so one passes the pair as it is and minus one exchanges it. A concept that reads a thing
and another that reads its denial read two floating symbols of the same owner. A setting fixes
every Not at a given value and takes it out of learning (Erasmus: one). Not confirmed: that the sign
of a Sigma's weight no longer chooses the option; and that a stated "not" sets nothing and only
states the pair.

**Alec, 2026-11-30: the sign, the stated "not", and the reading of the implicit network.** On "The
sign of a Sigma weight no longer chooses the lane": "This is correct." On a stated "not": "in the
sentence? that is the Not() operator, which is about explicit verbal comprehension, not learning
implicitly over a boolean (pi/not/sigma) algebra. But we want to be able to read the implicit
architecture, so we are making it easy to do so (in CNF, right?)." In code names (mine): a stated
relation states its pair and gives neither a weight nor a side (`negated` leaves the statements
again); the grammar's Not() is the explicit one and writes nothing to a `SelectedSigma` or to
`NotLayer3`. Above order zero a Sigma's weights are at or above zero (the Glossary's Sigma: "Its
weights are zero or above"), and every denial is a Not parameter on a pair; order zero's Sigma is
signed and has no Not. Read upward from a Sigma into the Pi above it the network is in conjunctive
normal form: a concept is a weighted "or" of pairs, each plain or denied, and a symbol's Pi is the
"and" of such concepts. Also ruled: "conceptual columns ... are the way 'cat' can exists as a proper
noun, noun, and count noun (i.e. at three orders)" (Glossary), and of Basho: "can use nouns and
verbs, since they unite for form an order-0 sentence. but he cannot state relations over abstract
(order 0+) entities, since they would not be reducible to order 0."

**Alec, 2026-11-30: blank objects, and the LDU.** On the blanks that take every free row of an
order in a small model: "the result of calling interpret on a word that does not yet have an
associated object ... if we see an unfamiliar word, to assume there is an object that it corresponds
to is not unreasonable. Perhaps, though, it does not need to be defined until it is at least
partially characterized. We could also make sure that we are actually calling interpret() only on
words." Ruled, "Yes to both 2 and 3rd ideas": (a) `Interpret.blank` makes no concept and takes no
row until something is said of the word's object; (b) `interpret()` is called on words only (to be
checked in the code); and the word and its object are then joined by mutual parthood at one order,
with no meta-concept made. On the LDU: "'when LDU went', it never should have gone." It was removed
for the Sigmas by my specification of this date, (S3) and (S4) above, built in 5e0d04de2b, on my
reading of his "yes" to "Is losing the exact inverse acceptable"; `SparseLDULayer` and `SparsePiLDU`
remain, and `SparseSigmaLDU` is in the history at 13a21049b3. How it returns under lists chosen by
the wiring space is not yet ruled.

**Alec, 2026-11-30: the Sigma is the LDU, full on the indices the wiring space gives; the Pi is
unchanged.** This withdraws (S3)'s `SelectedSigma` as a store of plain weights with each row's own
pseudoinverse, and withdraws (P1). "we are still using the matrix wiring space to select some small
number of entries (32?) for the sigma to operate on. But that makes it a 16 x nConcepts full LDU
matrix for Sigma, written exactly as it was previously". "Your reading of how to treat the sigma
differently is related to when we were making the LDU sparse. The point of the wiring space is to
keep the LDU as an full matrix with a peudoinverse on a sparse number of indices managed by that
wiring matrix. So initialize the diagonal as before (small random init, I think)." "And PI remains
full, so should have no changes there either. Although the multiplication of the input vectors by
the activation may have to be undone since they are in the positive unit hypercube." In code names
(mine): each order's Sigma is W = L D U as `SparseSigmaLDU` had it at 13a21049b3 (a slot pairs an
input with an output; a concept's first entry is its slot's diagonal, every later one an entry of U,
of L where U would close a cycle; the way back is the triangular solves, with nothing returned
through a diagonal of zero), held as `sigmaInputs` entries for each concept, the entries the
`WiringSelector` gives. No entry is special but by being first; every entry begins at
`Layer.random_start`. RigL, the tap, the periods and the L1 term do not return. `SparsePiLDU`,
`SparsePiLayer3` and `SymbolTable` are not changed. Mine, not confirmed: `sigmaInputs` stays 32;
order zero is held the same way.

**Alec, 2026-11-30: the diagonal near one; K of 8; mutual parthood for room; alternation.** "random
diagonal was actually 1 +- small , I think?" "K=8 with proof of concept for tying kind percepts
together when more space is necessary by mutual parthood seems like a good thing to test." "word-
object equivalence might be ably to be taught by alternation; I have some suspicion that the delayed
versions of conceptual activation might play a role there, and in sequence learning in general." In
code names (mine): a slot's diagonal begins at one plus `Layer.random_start`, every other entry at
`Layer.random_start`; `sigmaInputs` is 8. A concept whose list is full is given room by a second
concept of the same order, each reading the other (one entry in U and the one that closes the cycle
in L), in place of the continuing row whose sum is joined; nothing gives the two entries a value,
and the test is whether priming drives them toward one and the second concept's members then light
the first. To test afterwards, not built with this: a lesson that alternates a word and its object,
so that each concept one step back (the store's delayed column) is active with the other, and
whether the two come to read each other.

**Alec, 2026-11-30: sequences are kept in LTM and rehearsed into the concepts.** "Sequence learning
needs to be supported by storing the sequences over time in LTM, but the rehersal loop in Concepts
should build in the links one by one." (My reading: a sequence is first an explicit record in LTM,
its steps in order. Rehearsal replays it through conceptual space a step at a time, and at each
step the concept one step back, the store's delayed column, is active with the present one, so the
gradient grows that one link. The implicit network comes to hold the sequence link by link, from
experience that memory supplies, and nothing writes a link. This is the complementary-learning-
systems account, McClelland, McNaughton and O'Reilly 1995. Not built with the present work; it goes
with the alternation test above.)

**Alec, 2026-11-30: raising a concept in its column; partial ramification.** "mutual parthood with
'each reading the other' should raise a concept in its column, I dont know how to do that. such a
mechanism might be able to raise a cat. (smile). Note that this mutual entailment at the same level
does break the ramsification in a total sense: it is only a partial ramsification, becuase a concept
can read the (pass-through) symbol of another concept at the same order in order for the mutual
parthood to work." A proposal (mine, not ruled): to raise a concept is to give its column a row at
the higher order whose slot's diagonal is the column's own pass-through symbol from the order below,
begun near one as every diagonal is; the raised row and the concept it met there may then read each
other's pass-through symbols, one entry in U and one in L. The occasion: at a wiring period the
`WiringSelector` finds, among the symbols nearest a concept, one whose owner is of the concept's own
order or above, which it skips today; that is the co-activity that only one of the two could act on,
and the lower column is raised to the other's order where a row is free. A same-order cycle is read
in one pass, since W = L D U is a product and not an iteration. To watch and measure, not to forbid:
a cycle that passes through a Not below zero is the liar's form.

**Alec, 2026-11-30: a member is raised to one order below its reader.** "Maybe what we want is even
simpler: a concept which has as a member a symbol at a lower order should try to raise it to its own
order less one, which would trigger the raising one by one for even a single part relation. That
might mean that the higher order member would need a column." What follows from it (mine, not
ruled): every entry of an order's Sigma then reads the order just below, so an order's inputs are
the symbols of one order and not of all lower ones, and a slot's diagonal (a row's own symbol one
order down) is the column. With one further rule, that a concept which would read something of its
own order or above is itself raised to one order above it, mutual parthood needs no reading within
an order: b at order n reads a at n-1, and a at n+1 reads b at n, the column of a joining its three
rows by their diagonals. The ramification is then whole, and the L entry for a same-order cycle is
not needed. The cost is rows: a member far below its reader takes a row at every order between.

**Alec, 2026-11-30: both raising rules, at once.** To "Do you accept the companion rule (the reader
is raised above what it would read), so that nothing reads within its own order?": "yes". To when:
"raise as soon as the entry exists." So ruled: (1) a concept's member of a lower order is raised, a
row at a time, to one order below the concept; (2) a concept that would read something of its own
order or above is raised to one order above it; (3) each as soon as the entry exists; (4) nothing
reads within its own order, the ramification is whole, and mutual parthood is the spiral through a
column. The reading of a full list's second concept in the paragraph on K of 8 is by this spiral,
not by an entry in L.

**Alec, 2026-11-30: what the raising is for.** "Note that this architecture SHOULD get us to learn
word-object associations (the failing meta tests may have to be re-written to check for cycles)."
"Also, the call to interpret() can now be limited to mutually-entailed objects." In code names
(mine): a word and its object are associated when each reads the other through the spiral of a
column; the tests of the meta-concept are rewritten to find that mutual reading (the word's row
reads the object's and the object's raised row reads the word's) and no meta-concept;
`interpret()` runs only for a word whose concept and some object's are so joined, and so makes no
blank.

**Alec, 2026-11-30: the Not, as a class.** "the Not's number lives literally in a nn.param on a class
called NotLayer(Layer) in Layer.py. It is a fuzzy negation in a clipped range from -1..1. The
previous PI passes in nSymbols pairs, and this class emits nSymbols in the signed unit interval."
Earlier the same hour, on an entry as weight times Not: "if the input is .6, the Not contributes .1
or -.1 , the output is .06 or -0.06. I think you have one more entry than you need: the weight is
the not, acting on the sum of both lanes, before it gets passed to Sigma. You can write that as a
swap, multipled by Not, and then summed if that has any advantage." In code names: `NotLayer3` in
`bin/Layers.py` is renamed `NotLayer` (the grammar's explicit one is `Language.NotLayer`); it holds
one number for each symbol pair and gives each pair's for less against times that number. Open, put
to him: built so, with a Sigma's weight above order zero at or above zero and begun near zero, the
gradient cannot carry a Not from one through zero (evidence against drives the weight to zero
first), so a denial is not learned by the gradient alone.

**Alec, 2026-11-30: the Not stays explicit, is learned, and is not an amplitude.** Asked whether the
Sigma may be unsigned, the Not binary, and the denial read from a signed Sigma's weight instead: "I
want to keep the Not as an explicit thing, so that we can see if negation is involved. And I
disagree it cannot be learned, but I feel it should not be treated as an amplitude; so its value
when the following concept is 0 is inconsequential (there is no conjunction there)." A proposal
(mine, not ruled): `NotLayer` keeps its one number for each symbol pair in -1 to 1; the value it
gives is the pair's for less against times the SIGN of that number, so the number is a direction
and never a size; the gradient reaches the number as if the sign were the number itself (the
straight-through estimator, Bengio et al. 2013; Courbariaux et al. 2015), scaled as it is by the
weights of the entries that read the symbol, so a symbol read at nothing gets none; and the number
begins a small amount above zero, so it is plain by default and is turned by little evidence. The
Sigma's weights above order zero stay at or above zero and carry every size.

**Checked at Alec's request, 2026-11-30: the network is not exactly in conjunctive normal form.**
"Please also verify that this is exactly CNF, I dont want to make a mistake in that." This corrects
my sentence above ("Read upward from a Sigma into the Pi above it the network is in conjunctive
normal form"). Three things stand between the layers and the form. (1) A Sigma is a weighted sum of
signed values, not an "or": where a literal with evidence against it gives a value below zero, two
such outvote one for, and an "or" would be true; it is an "or" only over what is present (values at
or above zero), which is all there is at order zero. (2) Above order zero every symbol has one
owner (a pass-through symbol has its one edge; a floating symbol points at one owner), so the Pi
there conjoins nothing: a concept is one clause, and an "and" of clauses is reached only across two
orders, as the denial of an "or" of denials. (3) The Not stands after the Pi, so where a symbol has
several members what is denied is the conjunction, not its members. What is exact, taking a Pi as
"and" and a Sigma as "or": with the symbols one order down as the atoms, a Not and the Sigma above
it are one clause; and a Pi, its Not and the Sigma above are a disjunctive normal form over the
concepts one order down (a denied conjunction is a clause of denials, which a disjunction absorbs).

**Alec, 2026-11-30: disjunctive normal form; the straight-through Not; vectorized.** "DNF is fine,
STE for NOT, and please vectorize the NotLayer". "Our layers, Pi then Not then Sigma, should be:
OR( NOT(AND(a, b))), NOT(AND(c, d), ... )". So ruled: one order reads as an "or" of conjunctions,
each through its Not, plain or denying by the sign of its number; opened by De Morgan it is a
disjunctive normal form over the concepts one order down. The proposal of the paragraph "the Not
stays explicit, is learned, and is not an amplitude" is ruled as written: `NotLayer` emits for less
against times the sign of its number, the gradient reaches the number by the straight-through
estimator, the number begins a small amount above zero, and its forward and way down are single
tensor operations over all the pairs. The Sigma stays a signed sum (he did not take up a clause in
two lanes).

**Alec, 2026-11-30: a NotLayer at the basic level too.** "What the animal (basic) cognition holds
can still be pi-not-sigma if the sigma is not signed. the real difference is that percepts are an
unsigned domain for the basic order, and concepts are a signed domain for higher orders. Is that
correct? If so, we should add a NotLayer to the basic level for better consistency." Checked
(mine): it is correct. A basic percept is a presence from 0 to 1 with nothing against it, so its
for less against is never below zero, and a Not on it gives the presence or its negative: it can
take away from a concept and can light nothing, and an absent percept gives nothing either way. The
three values of an order-zero concept are unchanged. Above order zero the Not's input is a pair
with a lane against, so a denial can be above zero. The difference between the basic order and the
higher ones is then the domain the Not reads and not whether there is one. This withdraws "order
zero has a signed Sigma and no Not". What follows in code: order zero's Sigma is unsigned as the
others are and reads through `NotLayer`; since a Not is one for each symbol, two concepts that read
one basic percept in opposite directions (the spoon's presence telling for the spoon and against
the fork) read two floating symbols of that row, so order zero reads floating symbols as the other
orders do. Open: whether `notValue` (Erasmus) fixes the Nots of the basic level as well.

**Alec, 2026-11-30: no NotLayer at the basic level after all; sign in the codebook is not denial.**
"Lets not add it. I think it would change things." So the paragraph above is withdrawn in its
consequence: order zero keeps its signed Sigma and has no Not, and reads the rows of the first Pi
directly. "The sign of the conceptual hyperball codebook can include negative numbers as long as
the definition of that vector is regarded as the positive pole at the subsequent negation." (My
reading: a concept's vector in conceptual space may have coordinates below zero; they are
directions in that space and deny nothing. The concept as its vector defines it is the for pole of
its symbol, and denial is only what the Not does to that pair. So a vector opposite to a concept's
is another concept, also a positive pole, and not the concept's denial.)

**Alec, 2026-11-30: one unsigned Sigma at every order.** He first proposed "a scaling in place of
the Not at the basic level, to take it into the range of -1 .. 1 from its 0..1"; I answered that an
absent percept would then read -1, against the three values he approved, and he did not take it up.
Then: "We cant do a signed sigma in one location and unsigned in another, since that would rule out
physiological recursion as the mechanism. So I think we have to make it an unsigned sigma. As far
as reinterpreting a signed output as two lanes, that would be redundant. so unsigned output from
basic concepts also, with the first-order negation that does not need to do a
subtraction/combination over two lanes (although it will produce signed quantities for the
first-order sigma)." In code names (mine, put to him): order zero's Sigma has weights at or above
zero like every other; a concept of order zero has a value from 0 to 1 and one lane; the `NotLayer`
read by order one takes that one value (nothing against, so nothing is subtracted) and gives it
plain or negative by its number's sign; from order one up a concept's value is signed. This
withdraws "order zero's Sigma is signed". What moves with it: a present thing telling against a
concept is first possible at order one, not zero; a concept lit by a denial with nothing present,
at order two; the exclusive-or of two percepts needs order one.

**Alec, 2026-11-30: Animus has orders zero and one.** Asked whether animals perceive the lack of
something, and shown that the evidence places absence in judgment and expectation and not in
perception, he ruled on "Animus should include order one and stop there": "Lets do that, and
mention in the doc that its a bit of an open issue whether animals can negate ideas. But this seems
to give us one more layer of flexibility and parameterization, so lets do it." His silence on the
shift of this morning's three values up one order I take as assent, since Animus so defined depends
on it; not confirmed in words. Written in [FutureWork](../FutureWork.md), the Animus entry.

**The one-step-back inputs are left out of the reconstruction (Alec, 2026-11-30).** His words: "the one-step-back inputs should be left out of the reconstruction, but they will be useful in producing temporal behavior like singing songs." They stay in the read on the way up. Mine, as the reading built: their contribution is known (it is the past), so it is taken out of the value before the LDU's solves on the way back; they are given no slot and are not reconstructed; one pass.

**Small models that run out of rows (Alec, 2026-11-30).** His words: "we can resize". The fixtures and the lesson file's blocks are enlarged; the mechanism is unchanged.

**The test of learning a denial (Alec, 2026-11-30).** His words: "The test of learning a denial should be fixed." The test is `test_item14_unit_delay::test_an_entry_on_a_concept_one_step_back_is_learned_by_the_sigma`, where the straight-through Not turns the concept's own entry negative early and does not return. Mine: the cause is found first, and the repair is in the mechanism or in the lesson's manufactured experience, with no pinned seed, skip, loosened tolerance or hand-written value; a repair that needs a design choice goes to him.

**Valence and sign; two senses of "bad" (Alec, 2026-11-30).** His words: "Animus could say 'I feel sad', where sadness correspond to a positive feeling of pain.. But they could not say 'I see bad thing', because a thing is bad only in relation to a good thing? So percepts can be painful, but concepts cannot be negative?" and, of adding it to the docs, "Please do add the valence and sign distinction, and the two senses of 'bad', to the section on the language of feeling". Written in doc/Philosophy.md under "Valence is not sign". Mine: the table of the two axes, and the placing of the long-term-memory trust sign on the side of the comparison.

**A signed Sigma at every order; the TernaryLayer; Animus at order zero (Alec, 2026-11-30, late).** This replaces "one unsigned Sigma at every order", the Not as a learned number with a straight-through sign, and "Animus has orders zero and one". What was found first: with a weight at or above zero and a Not beside it, a denial is two numbers for one product; the weight reaches zero before the Not crosses, the Not's gradient is scaled by the weight, and neither moves again (the exclusive-or through order one stalled at a mean squared error of 1/6). His words: "Im thinking we should just use a signed Sigma and write a query utility for the Not, and replace the NotLayer with a DifferenceLayer that would subtract the pos and neg channels for the subsequent sigma." Then: "Order zero is not signed. Order one still uses the unsigned result of order zero, so no two channels to combine, but it can still perform the Boolean negation, 1-x , and I think that flexibility is essential. Im concerned that we are unnecessarily limiting behavior by not having negation at these orders." Then: "order one is symbols, so Animus does not have that." Then, to my proposal of signed weights at order zero with its output held at or above zero (inhibition without negation): "OK, animus at order zero, signed Sigma at all levels, replace NotLayer at higher orders with a TernaryLayer that will turn the two truth lanes from symbols into a signed output for Sigma". In code names (mine): every `SelectedSigma` has signed weights, order zero's included; order zero's output is a presence held at or above zero, so a present percept can lower a basic concept to nothing and no further; `TernaryLayer(Layer)` in `bin/Layers.py` replaces `NotLayer`, has no learned number, and emits for less against for each symbol pair within -1 to 1; order one reads order zero's single presence unchanged; a utility reports which entries of which concepts are negative; `notValue` goes. Mine, not confirmed: the TernaryLayer's output is graded and not rounded to three values; Erasmus becomes "weights held at or above zero above order zero" in place of "every Not fixed"; the Boolean `1 - x` is not built (I advised that if wanted it be a second input a concept may list, not a switch on an entry; he did not take it up); where order zero's sum is below nothing the way back returns what the held value gives.

**Order zero's Sigma stays full, and is slimmed (Alec, 2026-11-30, late).** Found: the default model's order-zero `SelectedSigma` has 269,287,424 entries (every concept reads every row) and one lesson test took 21 GB resident where it took 1.1 GB at 71441ceec9; the growth began at 5e0d04de2b. Asked whether order zero should hold `sigmaInputs` entries from the wiring space like every other order (my recommendation) or stay full with its index tables removed, his words: "Keep full, slim it". So my earlier unconfirmed reading "order zero is held the same way" is wrong: order zero reads every row. In code names (mine): a `full` Sigma stores no index table, no entry-row table and no other per-entry buffer, since entry k of a concept is row k; the wired Sigmas keep theirs.

**Built, and what it leaves open (2026-12-01).** Built at commit
0a9c8cca92: signed weights in every `SelectedSigma`; order zero's output
held at 0..1; `TernaryLayer` (for less against, within -1..1, graded, no
learned number) in place of `NotLayer`; `ConceptStore.denials`, which
returns `(order, concept, input, weight)` for every entry below zero; and a
full Sigma that stores no table and no per-entry buffer (the lesson test
went from 17.9 GB resident to 5.5 GB). Exclusive-or is learned at order
zero from the Sigma's own starts, to an error near 1e-20. The questions
below are open, and each is Alec's.

1. *The exclusive-or certificates and exact reconstruction.* A concept
   whose order-zero sum is below zero is held at zero, so the sum is not
   recovered on the way back; the certificates miss by 3e-4 to 6e-3 at the
   absent place of a one-place case and ask for 1e-6. Either the
   certificate asks for exactness only where the sum is at or above zero,
   or it stays and fails. A residual step is excluded by the ruling that
   the way back takes the held value.
2. *A word's object without a meta-concept.* To trace the mutual reading
   through the column: which rows count as the object, what becomes of the
   trust index of `Definitions`, and what `interpret()` returns when no
   object is found (its nine callers all pass word ids, and the grammar's
   `interpret` operation would have to carry "no object").
3. *A room concept's member lights the raised row.* It follows from
   raising rule (2): A cannot read B of its own order, so A's reading of B
   is at A's raised row. Accept it (the class is the column, read at its
   top row), or have readers take a column at its highest lit row, or rule
   differently for room concepts.
4. *Raised rows that nothing reads.* In one lesson 17 of a store's raised
   rows were read by no concept one order up. The field and the readout
   read every seated row.
5. *The concept-vector step.* Which value of `trainEmbedding` turns it on,
   whether it is a step or a loss term and at what rate, whether it is
   weighted by activation, and how it stands to the `conceptualSimilarityScale`
   term already on the concepts' vectors.
6. *The `percept_entries` of `FieldProjection`.* Written only by two tests;
   nothing in `bin/` creates one. As an ordinary entry it would skip order
   zero, against raising rule (1).
7. *The seen-row buffer* is now sized by the number of concept rows, which
   ends the capacity error; `Models.py` loops over that width in Python,
   so large models pay for it.

**Alec, 2026-12-01, on the open questions above.** On the exclusive-or
certificates: "We should know why it fails. If it is the delayed
concepts/symbols, we need a reset mothd for those, and we need to expose
that in that model (perhaps resetting it for every round as a setting, if
that what it would take to make both synchronic and diachronic tests
work)". On a word's object (question 2): "If you have a word, then the
object is the only mutually-referring concept. Interpret() has been
rewritten to look for an interpretation when the graph allows, per out
previous conversation. The trust index is presumably not necessary, if you
mean the one between word and object, because they become the same thing in
the graph." As the source stands, `InterpretLayer` (`bin/Interpret.py`)
still makes meta concepts and blank objects under `createMetaConcepts`; the
rewrite he describes is the one to build. On failures reported without a
cause: "I regard you as the implementer at this point."

**Alec, 2026-12-01: embedding, tied concepts, ladders, and the sum below
zero.** "the common wording for 'concept-vector step' is embedding, it is
just a method like BOW to train the topography (?) of conceptual space. co
the conceptual space topography should be trained from the activation over
concepts, instead of the surface context. Proximity is learned from
activation distances, such that concepts that fire together, collocate."
"We already talked about its situation in the open-attention pass, after
priming that follows PI and SIGMA edges. It should happen before the
expectation round because that would set up an AR prediction loop that
could be unstable, in case the expectation is expressed directly on the
activation of the incoming concepts (which seems like a biological way of
implementing habituation)." So the embedding runs in the open pass, after
the priming and before the expectation round.

"Room just means 'mutual parthood can create sufficient room [to hold the
child indices beyond 8,16, etc]'. those concepts are better known as tied
concepts. I still have some concern that tying word and objects will cause
confusion based on their relative priming of one another, but this is a
psychological feature; one triggers the other almost automatically, and
interpret() is just a way to understand and mange that situation which
would otherwise cause confusion. we may want to decrease the mutual
reinforcement of those two, presumably we could do that in expectation
phase as a means of habituation." Not built: lowering the mutual
reinforcement of a tied word and object in the expectation phase.

"Lets use the term ladder to replace column." A concept present at more
than one order is a conceptual ladder.

On the exclusive-or certificates: "'A basic concept whose sum is below
zero' is problematic; we should not have a negative there if we have done
the inversion correctly. where is that coming from?" It comes from the way
up, not the way back: order zero's weights are signed, so the weighted sum
of presences is below zero wherever the inhibiting inputs outweigh the
others, and the hold at zero that follows has no inverse there.

**Alec, 2026-12-01: the ranges.** "the output of a basic concept should not
be clamped." "percepts are 0 .. 1, always. concepts are -1 .. 1 , always."
So the hold of order zero's output at 0..1 goes: a basic concept is
`tanh` of its sum and may be below zero. His preference as he stated it:
"to use 2x-1 to make the symbols negative from one channel before adding to
an unsigned sigma on order 0, and x1-x2 everywhere else", which "would allow
NOT on all orders where it is supposed to be: 1+". His question, open:
"Is it possible the only change we need at this point is the sign-extension
on percepts, to put them in a good range for the signed sigma?"

**Alec, 2026-12-01: no sign extension; the clamp removed.** On an absent
thing: "'Cat' reads as denied in every sentence without a cat. That sounds
reasonable, we expect to see a cat if it is there. but we do not see the
not-cat: we simply not-(see the cat)." The ruling: "no sign extension.
Percepts enter the Sigma at 0..1, weights are signed, the clamp is removed,
concepts run −1..1. That continues to mean no Not at other levels, replaced
by the signed sigma, but we do have an unsigned split of signed concepts and
a signed combination (ternary conversion) of two unsigned symbols." So an
absent percept contributes nothing and a concept it would have lit reads
zero; a concept is below zero only where something present tells against
it; and a basic concept is read by a symbol as any concept is, split into
its two unsigned lanes. This withdraws the hold of order zero's output at
0..1 ruled on 2026-11-30.

**Alec, 2026-12-01: inferred absence and non-presence.** Of Animus being
able to hold a basic concept below zero when something present tells
against it: "sounds right. We infer the absence of a thing by a negative
weight on another things presence, the thing itself has at most a
non-presence, not an asserted absence. This ties in a bit with non-affirming
negation."

**Alec, 2026-12-01: order zero wired; one start for every order; the a priori
classes; dropping.** On the full Sigma of order zero: "Please check, but I
think this is not feasible at production sizes, so we need a wiring space
there as at higher orders." Checked: its rows are the basic percepts (and
their one-step-back copies) and order zero has room for as many concepts as
basic percepts, so at 2^16 of each it is 2^33 entries, 32 GB at four bytes
before the gradient and the optimizer's moments. The 128 MB of the sizes
paragraph above counted 2^10 percepts. This withdraws "Keep full, slim it".
On the random starts: "with evidence against coming from the presence of
other percepts, this should not be a problem, should it?" and "I would think
we need random perterbation off of those values, and I would think the same
initialization should work for all orders." On the declared classes:
"'objects' and 'words' were a priori concepts that we created, we should be
able to remove them now that we don't use meta concepts. If we still use it,
why?" and, of a full list at the top order, "I think we can rely on tied
concepts and ladders from implicit promotions." On dropping: "Dropping
happens in the wiring space, since the full matrix is not changing size. If
an input 'neuron' is dropped and not replaced, the input value should be set
to zero."

**Alec, 2026-12-01: reading what was learned from the tied concepts.** "the
test harness may want to introspect what words are learned, and we can look
for tied concepts, which are evidence of large concepts (that needed a large
extension, more that one concept could provide) or word-object pairings." To
build with the wiring of order zero: a query, beside `ConceptStore.denials`,
that lists the tied concepts and says of each whether it ties a word to its
object or extends a concept whose list was full.

**Alec, 2026-12-01: ties come from training, not from MTM.** Of "Two
concepts are tied as soon as the entries exist": it "is not something we
want MTM to do explicitly. MTM can help with writing LTM, and conceptual
training on LTM should create order relations over indexed concepts. (e.g.
relation(concept#5, MTM0#7) will end up creating concept#11 eventually at
its higher order, in virtue of training."

**Alec, 2026-12-01: no explicit network operations, from item 1.3.** "We
are moving all explicit network operations to implicit learning and
test-design." And when: "leave the current LTM explicit behavior, remove in
1.3". So item 1.4 keeps what states an entry at the moment of a statement
(`define` and the mutual reading, a stated kind, the tied concept made for a
full list). Item 1.3 removes them together with building the training on
LTM: then an entry exists only where the wiring admitted it, its weight is
learned, and a test teaches and then observes (`ConceptStore.tied_pairs`,
`denials`, `interpret`).

**Alec, 2026-12-01: three decisions.** "the XOR certificates must hold from
every random start". "a concept may not gain an input between a read and its
backward pass, that is intersentence work in conjunction with LTM
consolidation (learning)". Of how the where match is normalized
(`SentenceAttends.where_match`; `test_item17_looks.py` test_32): "I dont know
the options for where-match normalization"; open.

**Alec, 2026-12-01: the where match is not to be a score.** Of "When
attention asks for a word, each reading gets a score": it "is not neural.
Words are known by their entropy; a long run length is preferred because it
explains more letters as a unit. but ultimately, words are known as units
because they are taught that way, in tests where units that are multi-word
or subword will incurr a hgiher loss." So no normalization is chosen by
hand: which reading of a run of letters is the unit is learned from the
loss, and a longer run is preferred where nothing has taught otherwise.

**Alec, 2026-12-01: four answers to the questions the todo held open.**
How the lesson's answer is scored when its place varies: "We already have
the what/where content/location error function." What pushes the concept
vectors apart: "We can pull random vectors toward the negation of the
concept to compensate for oulling toward its positive pole (see previous
work related to podes and antipodes on the unit sphere)." How a look is made
to pay in the lesson: "We should already have this: there is a budget for
the amount of thinking that can happen, and looks are just one operator
within the thinking grammar." The slow map's two rates and the Sigma links
between neighbouring intensity levels: "I think we had intensities as
percepts in a codebook; but since the introduction of ignoto, that codebook
will start with 0,ignoto,1 only, and new percepts can be added. To keep the
links, there is a part structure (and lookups adjust neaighboring parts, so
that the partial-order topology manifests in mereological space)."

**Alec, 2026-12-01: answers on the docs' marked readings.** Animus, one
present percept telling against one basic concept being enough for
conditioned inhibition and negative patterning: "Sure, it depends on the
weight". Erasmus, whether order zero's weights are held at or above zero
too: "Yes. I still want to do this with negation and an unsigned Sigma,
which would make that work easier. There ought to be an easy way to do that,
STE and gradient manipulation need not be involved: we are just treating
signed input weights as a sign and magnitude. It would be nice to modularize
the negation." The feelings: "this runs into 'is unhappy a pain or a
negation of a pleasure?': the first is absolute, the second is relative, and
to some degree that should be encoded in the words (except that human
language has become confuzzled)." A stated definition's trust: "That is kept
in the LTM, which is used to train cognition (in accordance of that trust;
it should never build a certainty greater than that trust)." The two-way
loop of sequences: "No need to use the word khorlo; we can also speak of a
(stable?) fixed point that creates a graph isomorphism." The code of a
place: "two-rung ladder should be multiphasic, no mention of a ladder in
that context." The embedding: "the docs should talk about the topology of
conceptual space; that is the embedding of concepts in conceptual space."

**Alec, 2026-12-01: Pi, Not, Sigma; the Not self-contained and the Sigma
unsigned.** "Strict DNF is necessary; we are looking for formality in this
layer in particular, and non-redundancy in weights, so capturing the
redundancy in sign is a huge win." "NOT() can apply only to symbols, since
they are zero-D, which is why it does not exist on the basic level." Of a
Not ahead of the Pi: "That does not preserve the rationale ... So we need
pi-not-sigma (OR(NOT(AND))) as our logic, which is DNF with DeMorgans? that
is still formally correct, just not quite DNF, and it allows less negation
than what we currently have, which is better computationally. I still object
to NOT having to reach into SIGMA; we ought to be able to do this with an
unsigned sigma and self-contained NOT. But we were not able to do so, so
this remains future work unless you can get it to work that way, cleanly and
simply."

A toy of it (editor, the same day): the Not has no learned number. From each
symbol's value it gives the value and the not-value (its sign changed), as
two inputs; the Sigma is unsigned and holds an ordinary weight at or above
zero on either. Order zero has no Not and an unsigned Sigma. Exclusive-or
through order one, from 32 unseeded-style starts: 32 of 32 learned, worst
error 6.3e-6, against 32 of 32 and 6.7e-6 with one signed weight a symbol;
in no run did a symbol end with weight on both its value and its not-value.
What failed before was one learned Not number multiplying one learned
weight; here no two learned numbers multiply.

**Alec, 2026-12-01: Animus and the Not.** "Animus continues to need not: it
has positive percepts, but it must conform to the psychological observations
in practice."

**Alec, 2026-12-01: Pi, Not, Sigma at every order.** Asked whether the one
structure holds at order zero too, with basic percepts counted as things the
Not may apply to: "and by pi-not-sigma sahll ye know me". So, to build:
every order, order zero among them, is a Pi, a Not and a Sigma. The Not has
no learned number and reaches into nothing: from each thing a Pi makes (a
basic percept at order zero, a symbol above) it gives the value and the
not-value, the value with its sign changed. Every Sigma is unsigned and
holds a weight at or above zero on a value or on a not-value. Percepts are 0
to 1 and are never negated as points of a space; an absent thing's not-value
is nothing; a concept runs -1 to 1 and is below zero only where something
present is read by its not-value. Exclusive-or stays at order zero. Erasmus
is the Not turned off at every order, and the scale on negation is the same
setting between nothing and all. `ConceptStore.denials` lists the not-values
read. This replaces the signed Sigma and the `TernaryLayer`'s place between
Pi and Sigma (its for less against is the Not's value).

**Alec, 2026-12-01: a negation at the top order; another place for order
zero's Not (not for this round).** "in order for Erasamus to do the same
things an animal can, we need 'top-order negation'. Would you agree? that is
not to be implemented in this round, but the rationale is that positivity
throughout all network levels is able to be unobserved, which needs a
negation at the final round. In terms of zeroth-order consciousness, we
reconstruct the event, and then we get to negate it (meaning, for that
level, that it did not occur). We may find a better location for that
negation, such as on behavior, at which point we remove the negation from
Animus and Erasamus, and put it somewhere else so that the animal can still
exhibit negative patterning." "Do you see an alternate place for the
zero-order Not that will yield negative patterning?"

Editor's answer, reasoned and not tested. (1) Order zero as built is not the
Boolean OR(NOT(AND)): in that form, over inputs that are not negated, a
negated term is true when everything is absent, so a function false there
has none and is monotone, and exclusive-or is neither; order zero learns
exclusive-or because its Sigma sums, so a not-value takes away from a value,
and because the not-value of an absent thing is nothing and not true.
Neither form contains the other. (2) A network with no negation is
monotone, and negative patterning is not, so one negation is needed; but a
negation that is the last operation gives only a falling function, so it
must be followed by one combination with something positive. (3) A place
that does this: carry evidence for and evidence against on two unsigned
lanes through every order, the against lane taught by the expectation
round's omission (the expected thing that did not come), and take for less
against once, where behaviour is chosen. For negative patterning the for
lane holds A or B and the against lane holds A and B together.

**Alec, 2026-12-01: contradictions carried upward.** Of two unsigned lanes
kept through every order: "That is basically allowing quaternary logic
(priest would call it paraconsistent logic, but it really belongs to
Nagarjuna). I'm not sure what the network gains by not doing ternary
conversion at every order, other than a proliferation of symbols." And of
the editor's listing, as a cost, "contradictions carried upward instead of
being settled where they arise": that "is necessary for higher-order
heterogenous understanding." Open: whether what is built carries them far
enough. As built, a symbol holds both on its two lanes, the Not's value
brings both and neither to the same nothing, and the refinement
(`refine_over_collected`) reads how far a concept is both and raises a kind
from it.

**Alec, 2026-12-01: the Not as a swap, and no negative weights anywhere.**
"The mind that know a pun lives in high-order cognition. we cannot reduce to
ternary except by negation, so even if we remove Not, our current
ternaryConversion involves an implicit negation which would not occur in
Erasamus' mind. And without that, we cannot combine lanes. So, Pi-Not-Sigma
can continue with Not as a swap, but not a negation (no subtraction). and no
negative weights anywhere. Im not sure how to merge the two: If we go this
way of erasamus, then how do we encode the subtraction of negative people?"

**Alec, 2026-12-01: quaternary, in the positive orthant; for item 1.35.**
"I think quaternary works in conjunction with non-affirming negation. It
never does a sign flip or multiply. So even concepts become positive
orthant. Which is the mathematics that Erasamus could understand, anyway."
"that would also reduce the bifurcation that was a result of signed
concepts." And on when: "no, please do not redesigne the build, yet. this is
a conversation for 1.35". So item 1.4 is built as ruled above, Pi, Not,
Sigma at every order with the not-value a sign changed, and what follows is
for item 1.35 to settle and is not built: a concept as two unsigned lanes,
for and against, at every order, never brought to one signed value between
orders, so that both and neither stay apart all the way up; the Not as an
exchange of a thing's two lanes and nothing else; every Sigma summing each
lane apart; no weight and no activation below zero; and where, if anywhere,
for less against is read.

**Alec, 2026-12-01: affirming negation as the affirmation of the complement;
for item 1.35.** "So not-A becomes the affirmation of the complement of A
(B,C,D) instead of a negation of the value of A. We might be able to write
affirming negation in that way, even within a positive network, in order to
give a read to sentences with negation." Not built.

**Alec, 2026-12-01: three forms of negation; for item 1.35.** "but the swap
is two-lane only when the output from SIGMA is signed. in the current case,
it is unsigned, there is only one lane, and there is no swap possible (the
swap on two lanes becomes the swap under the parent, distributed (presumably
equally) to all of the siblings). So under this model, we can have a
negation on every channel after the symbol, that would be used only for
confused people. So the signal *could* be signed with that understanding.
Would have the opportunity to make that negation a non-affirming negation
also, which just attenuates (I used the word NON for this elsewhere). But
the affirming negation continues to exist as an increase to the positive
values on the siblings, until there is no value left on the negated child.
So we have three forms of negation (not, distributed not (dnot), and non) on
a network that has only unsigned weights and tolerates (but does not
require) the processing of negative numbers. Turning off not gives us a
language without negation, but perhaps an incomplete logic. Allowing dnot as
a replacement might give us a complete logic, and might solve paradoxes like
the accumulation of negative evidence (please run this by hempel's non-black
non-ravens). Allowing non is a nice way to understand the position that
makes no assertions about strengthening the siblings, which entails an
assumption that the posterior is known (and embodied in those siblings)."
Not built.

**Alec, 2026-12-01: a complement concept; for item 1.35.** "dnot algorithm
is mistake, we cannot assume that parent holds complement. So perhaps every
concept has a complement concept, or such a field can be computed, and that
is where the value is added." Not built.

**Alec, 2026-12-01: two poles under one roof; for item 1.35.** Of a
complement concept for each concept: "This gets quite close to a positive
and negative pole on every concept, and its a nice way to keep the pair
together under one roof. But the negation of one is not the other (or at
least, the logic is richer if we allow that)." Not built.

**Alec, 2026-12-01: two contraries, and Not() as a limitation on them; for
item 1.35.** "no, we dont want a complement concept, becuase an exact
complement would binarize the domain into evidence for and evidence against.
So this is the most flexible model, and it enables the mind of Erasamus
while also giving a meaning to negation; it is the understanding that is
different. The Not() operator is a limitation which can be applied to the
contraries: (1+(x1-x2))/2 for one channel, (1+(x2-x1))/2 for the other would
give us a less expressive logic that refuses to see things in different
ways." Editor's check: the two outputs sum to one, so each is the other's
complement; applying it twice gives the same pair, so it is a projection;
both poles lit and neither lit both become a half on each channel; with
exactly one pole fully lit it gives one and nothing, the two-valued case.
Not built.

**Alec, 2026-12-01: the soccer ball; which mind each personality has; for
item 1.35.** "Im not convinced we need to make the decision when we act,
please create the test case to illustrate what we cannot do as a part of
1.35". "It is difficult to understand; I would add to the doc my example of
the soccer ball, and the question of whether it is white or black. It is
both; in logic, the subject of a predicate is always atomic, singular. In
the logic we are developing, the subject of a concept is mereological and
composite (non-singular): so the predicate may partially pervade its
object." "I would like to have [Basic] use the mind with Not. Erasmus would
use the mind without not, permitting him to use heterogenous reasoning,
which is perhaps closer to the wisdom that realizes emptiness. Animus will
use a mind without not, but with only zero-order concepts. that needs to go
in the personalities doc." Done: the example is in Philosophy, the three
minds in Personalities, the test case in
`test/test_item135_negative_patterning.py`. What the test found (editor):
with each pole squashed to 0..1 before Not() compares them, negative
patterning is not learned exactly even with Not() at the answer, the error
staying at a sixth or more; the model as built compares inside the sum,
before the one squash, and learns it exactly.

**Alec, 2026-12-01: decided for item 1.35.** "It does double the number of
channels, but it lets heterogenous input be processed throughout cognition,
which is necessary for an enlightened mind. So lets move to this in 1.35,
and make sure that we have a switch for Not() that turns the model into a
classical-logic model." And of the editor's caution that with Not() applied
an untaught concept reads a half: "I think you are making too much of 'an
untaught model is no longer silent'."

**Alec, 2026-12-01: the untaught model; and what item 1.4 is submitted
with.** "yeah, untaught models have to emit random behavior, otherwise they
become unteachable." Of submitting now or after the build of the Not with
an unsigned Sigma: "I like option B, I know the negation code may be
replaced, but at least we have a solid foundation if the heterogenous logic
does not work out well." So item 1.4 is submitted with Pi, Not, Sigma at
every order, the Not giving a value and a not-value and every Sigma
unsigned, and item 1.35 begins from that.

**The wiring choosing between a value and its not-value: a toy (editor,
2026-12-01, at Alec's "That is exactly what I asked you to prove out before
implementation. can you please try that now?").** Sixteen basic percepts,
four that matter (either place, each place, both together) and twelve that
do not, so thirty-two inputs counting each one's not-value; one concept with
eight unsigned inputs, to learn exclusive-or; the wiring acts every 64
steps. Twenty-four starts each.

| How the wiring acts | Learned | Median steps | Most steps |
| --- | --- | --- | --- |
| One signed weight a thing; the weakest input replaced by a thing at random | 24 of 24 | 813 | 1,553 |
| Unsigned; an input at zero replaced by a thing at random, value or not-value at random | 24 of 24 | 886 | 2,694 |
| Unsigned; an input at zero whose gradient pushed below zero exchanged for the same thing's other input, else replaced at random | 24 of 24 | 1,053 | 11,569 |
| Unsigned; replaced by the thing that varies most with the concept's error, value or not-value at random | 24 of 24 | 693 | 1,039 |

So a value and a not-value are two candidates for the wiring like any two,
and an input at zero is dropped like any other; no rule of exchange is
needed, and the one tried is slower at its worst because inputs that do not
matter are exchanged back and forth and kept. Not shown: the model's own
wiring, which proposes by activity together in the wiring space; that is the
same for a thing's value and its not-value, so the proposal draws between
the two.

**The XOR fit uses Adam (Alec, 2026-12-01).** His words: "Adam, please. Advising not LBGFS, please". Measured before the change, with LBFGS in `test/numeric_xor.py`: the fit without a conjunction percept failed about one time in sixteen, by weights grown past about 10 and nearly dependent (float32 rounding on the way back above 1e-6) or by a start that stuck near an error of 0.1; a line search made it worse (12 of 48). With Adam at a constant step of 2**-6, a boundary every 64 steps and the stop at 2**-22: 0 failures of 48 without a conjunction, 0 of 24 with one (`XOR_exact.xml`), 0 of 16 on `MM_xor.xml`; about 310 steps, largest weight about 2. (My reading: his word covers the test's fit; it says nothing of the model's own training.)

**Two lanes always, and the Not as the reduction (Alec, 2026-12-01; for item 1.35).** His words, in order:

> "With respect to pole comparison, I do not understand the difference between 'compare by each reader' vs 'only at the answer'. I think we need to look for inverse correlations, which is where negation comes in, and Im not sure we will be able to do that with only positive values."

> "The two-pole design is good: it is what we need for heterogenous input. That said, it is not implementable as written. Negation within that model is not worked out, and it may be that we should accept signed concepts that produce two lanes for every concept, and produce twice as many unsigned percepts as a result. Suppose that we allow negative evidence as a positive pole, and then combine those in a signed sigma. The weights of the sigma are counted as positive and negative evidence. Coming out of the sigma are then two values instead of one, the positive and the negative. The standard move is to sum those to a signed value, which is a hypersphere. we plan to keep those separate and represent them both as positive values at symbols, so we will need twice as many. But because one set was produced by negative values, we can represent negative correlations. In terms of the vectors in the Sigma, they will be positive and negative orthant, but none of them will be mixed vectors."

> "so compared to what we have, we could continue to pass value x into the unsigned Sigma for the evidence for, and another -x into a different unsigned sigma for the evidence against and negate the result, and that would presumably give us both lanes."

> "But I am asking how we can produce the 4-value logic and then reduce it cleanly to the 3-value logic."

> "We will have more channels than we need." Then: "OK, one layout is fine. I guess my formula tried to avoid the zero that we are going to get with 'v splits into (max(0, v), max(0, −v))'".

What is settled (my wording of it):

- *Four values.* A concept has two sums over its inputs, F of those counted for it and A of those counted against it; the sign of a Sigma weight names the pile and subtracts nothing, and no input is on both piles of one concept. The concept gives two unsigned lanes, `f = tanh(F)` and `a = tanh(A)`: for, against, neither `(0, 0)`, both.
- *Three values, by the Not.* `v = (f - a) / (1 - f a)`, the subtraction rule of tanh, so `v = tanh(F - A)` exactly: the value the model submitted for item 1.4 computes. The reduced pair is `(max(0, v), max(0, -v))`, at most one lane above zero. The Not has no learned number. At `f = a = 1` it is 0/0 (certainty both ways has no three-valued reading), and near 1 it loses digits in float32, so where F and A are at hand `tanh(F - A)` is computed from them.
- *The Pi* reads every lane as a member of one space, so a symbol may join one thing's for with another's against; it gives one value.
- *One Sigma* reads both lanes of each thing; each weight's sign picks the pile. A reader may so read a thing's for or its against, onto its own for or its own against (four uses; "A speaks against R" is the inverse correlation).
- *The switch* is for the whole model. On: the classical mind (Basic), equal to the model as submitted. Off: both lanes travel upward unreduced (the heterogeneous mind).
- *One layout* for both minds; with the Not on, one of a concept's two lanes is empty.

Measured in a toy (two unsigned poles, unsigned weights, four concepts in the middle, twelve starts, solved = every answer within 0.05; `poles_toy.py` in the session's scratchpad): with his first formula `(1+(x1-x2))/2`, readers reading only its two channels, 0 of 12 on each of inverse, conditioned inhibition, negative patterning with an AB percept, and exclusive-or with no conjunction percept; two lanes compared only at the answer, 12 of 12 on conditioned inhibition and on negative patterning with an AB percept, 0 of 12 on the inverse and on exclusive-or with no conjunction percept. The identity `v = tanh(F - A)` holds on 100,000 random pairs of sums from 0 to 4: the largest difference is 7e-14 in float64, and in float32 it is 3e-5 (7e-7 where both sums are below 2), so the model computes `tanh(F - A)` from the sums wherever it has them. It is not yet run in the model. Not settled: a model that has the Not on at some orders and off at others.

**No replay of the thought history (Alec, 2026-12-01).** His words: "I think we shouldnt be doing replays at all. is it to make the explore match the exploit?"; "I dont understand the reason for that."; "We can accept the fix or not. Either in this thread or 1.35, we do the direct approach: the memory holds its current thinking state and updates it as each step is recorded." What it replaces: `Thoughts.replay_thoughts` walked a row's whole chronological list of thought records each time the current state was asked for (about twenty places in `Models.py`), so that no second copy of the state existed; item 1.75 added a module-level cache of the last sixteen walks to make that cheaper, and the cache kept finished models' tensors in memory (one test peaked at 17 GiB and stopped the full run). It is built in this thread (my choice, since it is independent of item 1.35's layers): `WhatInteractionMemory` holds each row's `ThoughtState`, each stored record advances it by one checked step, `thought_state` returns it, and nothing walks the history at run time.

**Naming stays in the default grammar (Alec, 2026-12-02).** After item 1.35 was fast-forwarded to `main` on his word ("please do FF to main"), the full test run stopped on memory at 2,593 of 8,030 cases with 71 failures, about 60 of them one error, `unresolved generate rule: P -> sigma.reverse(P)`: the naming operator and its rule, added to the default grammar of `data/model.xml`, made every model that inherits that grammar stop counting as default-only, and the generate loop then looked for Sigma and Pi rules a small model has not registered. I asked whether naming should stay in the defaults. His words: "We can keep naming, it is slightly different that the inverse of Interpret()". Settled: naming is in the default grammar of every model, and it is an operator of its own, not the inverse of interpret; the default-only check does not count its rule.

**Item 1.4 submitted complete (Alec, 2026-12-02).** I listed four points still open. His words: on each concept's own weight held at one or above, "what does it mean 'own weight'?" (it is the number with which a concept reads the symbol it holds, the Sigma's diagonal; no ruling, left as built); on the mixed-streams test, "start the entry at a random size."; on `test_32a` and `test_32b`, "I'm unclear about this; if reading a unit involves a grammar operation, if should figure into the loss. If it is not, we should not be able to call it repeatedly."; on the native packing cases, "You can add this as an xfail, so that we can submit a completed 1.4"; and "So with these clarifications, please complete and submit 1.4". On what was then found of the short word read inside a longer one (it is made within one look; a token is taken once; a look pays no cost, and a cost on looks would charge both readings alike; the where match adding up nested forms decides; `test_32b` never teaches a longer word), his words: "Mark expected failures, move to 1.35, push". Done so: a promoted entry is made between sentences through `kind_entry` and drawn there by the start rule of the Sigma it enters (`sigmaStartScale`; my implementer's choice over a second setting, and mine to accept), and a growth trial holds no entry of its own; the three tests are expected failures with his words beside them; the two of the looks are item 1.35's, with the finding.

**The atoms of intensity are intervals, and when one is split (Alec, 2026-12-02).** My feedback, at his invitation, marked as mine: a value has two readings; as a magnitude it is the segment from zero to itself, every value a part of every greater, which leaves one atom, 0.0; as a place it falls in one interval of the line and in no other, and intervals are not parts of one another. So the atoms of intensity, for the Whole, are the intervals between neighbouring admitted levels: with only the two anchors there is one interval, which is the ignoto, and each level admitted splits the interval it falls in; the parts tower keeps the magnitude (the intervals at or below the value, ordered), the wholes tower the place (the one interval, unordered), which `value_code` and `value_whole` already do over a fixed grid of bins; over a span of places intensities are then a set of atoms as bytes are. Unlike a character an interval can be split later, so its two halves inherit its code, its place in the tree and its memberships. I asked when an interval is split. His words: "When is an interval split? When its containers N (its accumulated count of categorizations) 'far exceeds' the other counts." Settled: an interval is split when the count of what has been categorised into it far exceeds the counts of the others, so that the intervals come to hold about equal shares of what is met. I proposed that "far exceeds" be a power of two times the others' count, and that the interval be cut at the running mean of the values that fell in it, by the same 1/n law as the tree's centroids. His words: "your two suggestions are accepted." Settled so; which power of two is a default in `data/model.xml`, chosen by a toy when it is built. Not built; it waits on item 1.35's integration with the rest of perception from the ignoto.

**The centroids keep moving, as a running mean; and the atoms of intensity (Alec, 2026-12-02).** I asked two things: whether a divided property's centroid should keep moving, and whether a dichotomy of intensities should be a threshold on the line. His words: "1. the centroids in the tree keep moving, but they are decayed in order to make a histogram of the data. So the first point snaps to the number, the second point weights the incoming point by 1/n (where n is the number of samples so far), so it is a running mean. 2. the order of atoms is not relevant to the Whole, which is doing an OR over properties. but for this to be useful, we need atoms that are not parts of one another: >0.5 and <0.6 would define such an atom (which makes it similar to a character). I think we will get that from the part codebook as it grows: 'ab' will be a part after a while. I actually had not considered how intensity properties collapse with only one atom (0.0) in a mereology sorted over single locations. Your feedback is welcome." Settled: (1) a centroid in the tree is the running mean of the points it has won, the first point taken whole and the n-th weighted 1/n, and it goes on moving after its property has divided; this replaces the fixed step of four times `propertyPullDecay` and the stopping of a divided property's mean and centroid; what keeps perception stable is that the step shrinks as 1/n and that a member, once given to a child, stays there. (2) The order of atoms plays no part in the Whole, which is an OR over properties; what the Whole needs is atoms that are not parts of one another. Open, and he asked for feedback: where intensity gets such atoms, since values read as segments from zero are all nested and leave one atom, 0.0.

**Attention partitions the ignoto; one feature is enough; the atoms head the tree (Alec, 2026-12-02).** His words, entire: "the partition of the ignoto is done by attention. attention will divide into an attended and an unattended. The attended becomes known through repeated presentation, and thus defines the unattended. But how do we characterize the attended? Do we know it in its entirety? No. We know only one feature of it, sufficient to distinguish it from the unknown. So if we are building up from parts, it can be one number at one location: that happens to be an atom, but anything that separates is sufficient. So now we have a letter in the 'atom' codebook over one place. That can be used by a particle (is this character that atom?) or a part (does this span consist only of that atom?). So now we have a codebook with a differentiator that can be used to chunk parts or divide wholes. If we are dividing from wholes, we know that the top level consists of an ORd combination of parts and the unknown. But for wholes, it is better to dichotomize the codebook of atoms which form the top level, the everything, because then we have runlengths that divide the whole approximately equally, instead of chipping away at it atom by atom. That doesn't matter when we have only one feature (the atomic letter), but when we have many, we want a tree (or in fact a forest) that divides the whole nicely. So all of the features (atoms) in the one-position codebook should be at the top level of the tree. The difference between characters and intensities is that characters form an unordered set, and intensities have an order (less than, or parthood). practically that means that characters do not have a sort: so their codes will not be greater or less than one another, while scalar intensities must participate in the sort." Settled, and it corrects the paragraph below where it says both codebooks are sorted: (1) attention divides what is given into the attended and the unattended; the attended becomes known by repeated presentation and so defines the unattended; (2) the attended is known by one feature only, enough to tell it from the unknown; the least such feature is one value at one place, an atom, and anything that separates would serve; (3) an atom in the one-place codebook is a differentiator with two uses, of a particle (is this character that atom?) and of a part (does this span consist only of that atom?), so it serves both to chunk parts and to divide wholes; (4) the top, everything, is the OR of the parts and the unknown; wholes are divided by dichotomizing the codebook of atoms that forms the top, so that the runs each half holds divide the whole about equally, and not by taking one atom away at a time; with many atoms this is a tree, in fact a forest, and every atom of the one-place codebook is at its top level; (5) characters are an unordered set, with no sort and no code greater or less than another; intensities are ordered (less than, which is parthood) and their codes take part in the sort. The reader's version is [Mereology](../Mereology.md#from-the-ignoto). My reading, marked as mine: the tree of `MemberCut` is the tree he means, its root the property that holds every atom met, its divisions the dichotomies.

**The atoms are not given: a codebook begins as two anchors and the ignoto (Alec, 2026-12-02).** I had put six questions to him about admitting characters from the ignoto; several were already answered by the spec ([Mereology](../Mereology.md#why-this-design), "Open above and below"; [Glossary](../Glossary.md), Ignoto), and he said so. His words, by my question. On the property rows given over bytes at the start: "The purpose of 'starting from ignorance (ignoto)' within a perceptual space is that we cannot presume what things are there a priori." On what counts as meeting a byte: "We have a spec that finds parts and introduces them to the codebook. I assumed that could be the basis of properties also; it does mandate that the codebook vectors in the tree are not fixed." On which are admitted from the start: "0, ignoto, 1. The ignoto is divided. This should all be in the spec already, so I am concerned that you are asking." On a unit that mixes met and unmet bytes: "This does not make sense to me." On the grain: "um... this indicates confusion on your part, I think. characters divide perceptual space into parts that cannot be subdivided. Just as for intensities we discover an intensity (floating point) and then insert it into the codebook, we discover and insert a character (byte) into the codebook. Both codebooks are sorted, except that characters are atoms in one, and values (starting with 0) are in the other." On a level's neighbours: "atoms within a scalar are chunked to create larger parts, which are codes." And: "We seem to be struggling with the definition of atoms. We don't, a priori, know what the atoms will be. There might be intensities or characters that we never see, and we should not initialize them. We decided on rules for that division: working up from atoms and down from the universe. But we begin with a code in the codebook called ignoto, the unknown, and two anchors that define the lower and upper limits." Settled: a perceptual codebook, of characters as of intensities, begins with three codes, the lower anchor, the ignoto and the upper anchor, and nothing else is initialised; an atom (a byte, a value) is discovered in the input and inserted, in sorted order, by the rule that finds parts; no property is given over atoms beforehand, properties come from dividing the ignoto and from the same finding of parts; a character or value never seen has no slot written for it. My readings, marked as mine: the nine property rows given at construction go; nothing sized by the 256 possible bytes holds an initial value (a table may be allocated at that size and left unwritten, as the preallocation rule asks); my questions 4 and 5 fall away, since an unmet byte is not a thing that can be in a unit beside met ones: the unit is the ignoto until a part is made out of it. One conflict with what is built, for him to rule on: I fixed a divided property's mean and centroid at its division to keep the cut stable, and he says the finding of parts "does mandate that the codebook vectors in the tree are not fixed".

**The division as a tree: the whole stays, with two children (Alec, 2026-12-02).** His words: "Have you in fact implemented the algorithm as a binary tree decomposition?" (it was not: a division made one row for one side, the divided row kept every member, and no row recorded where it came from); "Whole stays, with two new children. We probably want to fix the parent membership when it splits. But now I'm wondering how this will interact when parts are created from the ignoto, and the wholes are defined as run lengths composed of those parts? It would seem to best divide existing collections of vectors, so I'm not sure what happens when the vectors are introduced one at a time. This work may be in 1.3 if it hasn't integrated yet."; "Based on what you said about the whole needing to remain flexible in light of adding new parts, let's let it vary (although I did mean fix it to prevent resegmentation). Somehow perception needs to be made relatively stable, since it is the ground for the conceptual apparatus,". Settled: a division keeps the divided property as the parent and makes two new properties, one for each side, each recording its parent; the parent's members may still grow. My reading of how the two wishes are both met, marked as mine: what is held fixed at a division is the cut, not the membership. The parent's mean and centroid stop moving when it divides and it does not divide again; a member is given to a child once, by the fixed hyperplane, when it has been used enough for its code to have a side, and is never moved to the other child afterwards; a member that joins the parent later goes down the same fixed hyperplane. The children have their own centroids and may divide in turn. Not built here: members admitted over time from the ignoto (for text, every byte is a member from the start); that join belongs with the intensity codebook.

**Two centroids, one stored (Alec, 2026-12-02).** His words: "Just to be clear, this is a space other than the actual mereological space in which the codes also live. And my favorite algorithm for this is actually just storing two vectors, WTA for each round by use as the cursor moves over the input window. gamma decay (per Jose principe) on the placement of those two vectors as pulled toward their constituents. Those become the centroids of a grouping that I believe approximate PCA, and it would probably be faster than OJAs rule. I'm not sure if the algorithm is original to me or not, please check if it exists. If the input distribution is demeaned (can be done via exponential decay), then only one of those two vectors is stored, and the other is its reflection through the origin. And the spreading hyperplane passes through the origin."; "Replace Oja. Describe as a potentially novel algorithm for binary hierarchical decomposition". Settled: this replaces Oja's rule in the paragraph below. Each property stores one centroid c in the small space of member codes, which is a space apart from the mereological space of the codebook's weights; with z a unit's point less the property's decayed mean, the winner is c when c·z ≥ 0 and its reflection −c otherwise, and the winner is drawn toward the point with decay: c ← c + step·(s·z − c), s the winner's sign. The hyperplane passes through the origin of the demeaned space, normal to c; a member's side is the sign of its own demeaned code along c; the squared length of c measures how far apart the two groups are and is what the division's threshold reads. What a search found (three searches, not a review): its parts are published (two centroids with a winner drawn toward each input is online k-means with two centres; for two clusters the k-means solution relaxes to the first principal component, Ding and He, ICML 2004; the batch step w ← Σ sign(w·xᵢ)·xᵢ, normalised, is L1-norm PCA, Kwak, IEEE TPAMI 2008, of which this is the online form with decay), and no paper was found that states it as two antipodal centroids with one stored and a hyperplane through the origin, used to decompose a hierarchy two ways at each step. Measured in a toy against Oja's rule (8 starts each): both exact on two kinds at about 256 uses per member, on two kinds of unequal size, on four kinds and on 1,024 members; at about 64 uses per member 5 of 8 exact (99.8% of members placed) against Oja's 4 of 8 (96.5%); on three kinds 7 of 8 against 8 of 8; the step took 2.5 microseconds against 3.9; the stored vector's length was 0.04 to 0.05 for one group and 0.6 to 1.0 for two.

**A code per percept and one direction per property (Alec, 2026-12-02).** His words: "'For each property and each byte' can be replaced with a small neural algorithm in a lower dimensional space that partitions the members with a hyperplane. This is important for intensity, which will need the same algorithm and might have more than 128 percepts."; "we should share as much code between different perceptual modalities as possible"; "maintaining a log of all codes and their distributions over many steps is less effective than creating a small vector space and storing a code for each percept. By letting their use determine their location in that low-D space, I hoped that a MLP hyperplane or sigma would be able to achieve what the code is doing more efficiently."; "If there is a fast way to do PCA neurally, we can do that."; "lets just do random placement. but does random placement and ojas rule outperform LBG?"; "random, and Ojas, shared acrross codebooks." Settled: each percept holds a code in a small space; each property holds one direction taught by Oja's rule at every observation (y = w·(x − mean); w ← w + rate·y·((x − mean) − y·w)); a member's side at a division is the sign of its own code, less the property's mean, along that direction; one implementation serves every codebook. My reading, marked as mine: "random" is where a code starts, and use then moves it (members of one unit draw together and away from a random other percept). Measured in a toy (256 percepts of two hidden kinds, 8 dimensions, units of four, 16,384 units, 8 starts): with codes moved by use the built rule and Oja's both place every percept correctly, 8 of 8; with codes left where they were put at random, both place 54% to 60%, 0 of 8. So Oja's rule does not cut better than the built rule here; it holds one short vector per property where the built rule holds a sum per member per property.

**Keep T-1 (Alec, 2026-12-02).** His words, on the record of the last 512 observations that each property kept so that a dividing property could vote its bytes onto two sides: "'the last 512 observations'? Why keep that record of property behavior?"; "Held running sum is fine. General rule: keep T-1, don't go back further unless you check with me." Settled: a mechanism holds its state as of the previous step and updates it with the current one; nothing keeps a window or a history of earlier steps without his word. For the pulls: each property holds, per byte, the running sum of the pulls of the units that contained the byte, and at a division a byte's side is the sign of that sum along the chosen direction. Each observation counts by how far it pulled; this replaces one vote per observation. On my first reading that the sum should have no decay, his words: "If you were using 512, you will need a delay term, otherwise you have a guaranteed future issue." (I read "delay" as decay.) Settled: each observation of a property first multiplies its byte sums by (1 − rate) and then adds its own; my choice of number, marked as mine: rate 2**-9, the old window of 512, a default in `data/model.xml`. The same rule took the last walk out of loading: the thought checkpoint saves each row's thinking state (version 7), and loading restores it without walking the records.

**The suite's questions answered (Alec, 2026-12-02).** With the test suite being brought to a complete run I put thirteen questions and two repairs to him. His words, by question. (1) The reading loop traced by `torch.while_loop` whenever a compile backend is set, with its plan (`_closure_plan`) prepared only for a compiled forward: "compiling always doesnt sound like a bad idea." (2) A thing's concept alone puts back almost nothing, because where a thing's and a pixel's both give a place back the lesser is kept: "I dont know where the rule is coming from. Are you saying the part and the property both determine the value for a particular reconstruction location? I think particles are exact, so we should use that if we have it. But sometime we only get the largest bounding part (otherwise we have to create too many parts). So for intensities, maybe take the centroid of the closest parts and wholes?" (3) A put-back compared exactly where the way back multiplies by a degree one float step below one: "if you are asking about an eps tolerance, we probably need at least that." (4) Tests that expect an untaught model to close a clause or reconstruct a sentence: "No, models have to be taught, that is the whole point of the Assessment tool". (5) A gradient asked for after the sentence has ended: "that gradient has caused a lot of difficulty because it was not dropped. If the tests want to hold it themselves, thats fine, but the model should not." (6) Whether naming spends query work: "naming an object is an expense." (7) Two order-zero concepts that deny each other's members give a concept an effective weight of two on its own percept, the Sigma being an LDU: "This is an interesting theoretical point that might be unique to 4-logic. Lets look at it in more detail." (8) Which objective owns the order-zero Sigma: "Please ask this question again." (9) A later forward admits a percept whose entries change the reconstruction of an earlier understanding: "Within a sentence, we should not reconfigure our mind. After the sentence, it is possible that memories guided by a historical understanding will reconstruct in a non-congruent way. I dont have a principaled way to remedy that except forgetting and seeing things freshly from time to time." (10) Two configurations that declare `sceneShape`: "I dont know what sceneShape is". (11) The ladder test's expected units: "what? is one of those erroneous?" (12) The refinement test at order zero: "I dont know what is being asked. To restate the principle of heterogenous reasoning, the subject of a predicate is not singular, it does not have a self (of phenomena), and so parts of it may satisfy a predicate and parts of it may falsify that same predicate." (13) An expected value computed in a test from the weights the model holds: "in the test, independently of the model, you can do what you like." On the repair of `test_89`, which expected the higher-order object only where its entry was drawn on the for side: "test_89 should probably not be treating For and Against differentially." On the tests that raised the naming operator's bias: "the naming operators bias... If they are testing naming and they want to force that, they may want to tie the word-and-object together beforehand with training, so that it doe not need to be forced. In fact, just as interpret() will only interpret tied concepts, we probably want naming to name tied concepts." Settled by these: the plan of the traced loop is prepared whenever a compile backend is set; put-backs are compared to float precision; a test of behaviour teaches its model first; the model holds no graph past the sentence and a test that wants one holds it itself; naming counts against the allowance of query work; a held understanding is not protected from what later sentences admit. Open with him: 2, 7, 8, 10, 11, 12, the two lanes in the reader of `test_89`, and naming only tied concepts.

**The order-zero Sigma's two trainings; all content parsed; lanes for percepts; both or neither in the factoring (Alec, 2026-12-02).** His answers to four of the questions left open above, entire. On which error moves the order-zero Sigma (8): "The order-0 sigma is a part of the bottom-up forward path, that is shared between reconstruction and output. That path is used for output, and it is also used for reconstruction. The top-down (reverse) reconstruction was (historically) the inverse of the bottom up, and Im not sure what it means to train a matrix by both forward and inverse paths at once (presumably it should be trained by the overdetermine path in the case of non-square matrices). Please offer a more theoretical analysis of how this operation and inverse-operation might shape matrix weights, and how we might combine the gradients analytically instead of applying them in both directions." On the comma apart from its word (11): "all content should be parsed and returned by the parser. space is not nothing." On what gives a place back (2): "we used to have parts and holes bounding the basic percept, we now place a hypercone on the mereological field. That means that the wholes in the part (particle) space do not tell against the membership. Would it make sense for percepts to have for and against lanes also, where the Parts tell for and the Wholes tell against? And also for properties, For and Against lanes based on the property holding or not holding?" On the two concepts that deny each other's members (7): "the factored form of the sparse matrix should include both positive and negative evidence for a concept, or neither form of evidence. Let me know if that would work to resolve the issue; the basic idea is that we dont want the factoring to admit only a subset of the logical possibilities, ever, and that should apply to all computations involving 4-logic". Settled: every unit of the content is a unit of the reading, a mark and a space among them. Open, with my analysis asked for: 8, 2 and 7.

**A Sigma of two lanes; the inverse over the wiring; partial presence (Alec, 2026-12-02).** I gave him an analysis, marked as mine and checked on a numeric toy: an exact round trip through a matrix and its inverse gives the matrix no gradient, so reconstruction trains it only through what the middle discards; where the way back is underdetermined the reconstruction gradient is `-2 (W W^T)^-1 y r^T`, which moves the subspace and not the mixing; in every case it is an error on the concept side times a value on the input side, so it can be added to the answer's error and applied once on the forward path, with no graph through the inverse. On the two concepts that deny each other's members I said the extra weight is a product of two entries through a shared slot, that an exact contrary cannot be written with a diagonal at one or above (the signed matrix is singular), and that a contrary is the other lane of one concept and not a second concept. His words. On the first: "This is good in theory, but the reason that Sigma is square is that there is a wiring space in front of it. It would be even better if the matrix W included that matrix before its attempted inversion, so that the inverse was a pseudoinverse instead of a perfect inverse and a lossy inverse over the wiring matrix." On the second: "Your solution here is the correct one. Instead of an unsigned W for sigma, we need a signed sigma where the positive and negative terms are kept apart. So we need a Sigma4 version with two lanes build in." On for and against lanes for percepts and properties: "We do not have a negation without a presence. However we may have a partial presence. So if "there" is present in "the" to some degree, then a hypercone reading that partial presence should be able to more tightly bound the reconstruction. yes?" Settled: a Sigma with its for and against terms kept apart in the factored form (Sigma4) is to be built, and a percept has no against lane, its presence being graded. To consider: the Sigma and the wiring before it inverted as one matrix, by a pseudoinverse. As built, the way back inverts the square factors exactly and then takes, for each input, the mean of the symbols that point at it (`SelectedSigma.to_inputs`); what those symbols disagree by is not read.

**The wiring in a factor; Sigma4 and the traced loop to item 1.3; a larger cap for marked tests (Alec, 2026-12-02).** His words. On the Sigma and its wiring inverted together: "The wiring matrix should be expressible in either L or U. Then we would have better reconstruction." On the Sigma of two lanes: "please provide the spec and write the doc for sigma4 as something to be completed in partial fulfillment of 1.3"; the spec is [the Sigma4 plan](2026-12-02-item1-3-sigma4.md), with its toy in `doc/plans/2026-12-02-item1-3-sigma4-toy.py`. On the test whose model needs 15 GiB where `make test` ends a run at 8, I gave three options (a higher cap for the cases marked `large_memory`, run one to a worker; a smaller model in the test; the weekly run): "memory_stop: 1". On the reading loop traced by the compiler where one of its steps is host code: "compiling always: please add the removal of the python to item 1.3". In the session that started this work he said of the same options: "Raise the cap". Done so: the `large_memory` phase has a cap of 32 GiB or the whole allowance where that is less (28 GiB on the 36 GiB machine), the power of two above the 14.8 to 15.1 GiB measured, 16 leaving no margin, and the test is marked; `todo.md` item 1.3 holds Sigma4, the wiring inside the factors, and the removal of host code from the traced loop.

**Whether attention is spatial across the modalities (Alec, 2026-12-03; checked in the code).** His words: "Please verify that intensity and letter modalities have a shared 3D .where. If they further share the PI that projects over that .where, then attend() is spatial and not per-modality (which is how it is, I think: we attend to space, and whatever the different modalities offer us within that attended space (possibly nothing, as the case for sound from behind us which has no visual component))." What the code does. The where is one code of three axes, four wires an axis, through one grid (`whereAxes` 3; `Spaces.encode_place`, `WhereRegistry`). Text and intensity are in separate boxes of it that may not share a place (`WhereRegistry.py`, "share a place"): a byte is at (i, 0, 0), text lying on the first axis alone; a pixel of the numeric stem is at (the end of text + column, row, 0); a scene's box begins after the ranges of parts, wholes and concepts. The first Pi has one table of place rows for every bank (`PlaceEntries.where_entries`), a "modality" of that Pi being what against where, not text against intensity; pixel values are read by a Pi of their own (`value_pi`). A look reads the sentence's text bank only: its window is a span of bytes (`extent_members`), its place is encoded through the text range (`look_place`, `RequestRead.spatial_match`), and the image is read once, at the opening, by `ImagePercepts`, beside the sentence's readings and not at their places; text and image meet above order zero, in concepts whose members are of both. So attention as built is over text, not over space. For it to be over space: one bank of every occurrence, a window that is a region of the three axes, a look's place encoded through the occurrence's own range, and words and pixels laid where they can be at or near one place.

**The body at the origin; text on x, subjectivity on z, intensities off both (Alec, 2026-12-03).** His words: "The location of percepts, concepts, symbols, STM, MTM, and LTM in a common 3D .where space is currently underspecified."; "In a human there is a body at the origin, percepts on the outside, everything else on the inside. Lets arbitrarily define the body as the signed unit cube. Intensities can occur anywhere; best if they are kept outside the body, because otherwise we will confuse our will with the will of others. Letters... for our purposes we are always looking at images in a book at Y=2"; then "A simple solution. If intensities are situated in 3-space, percepts and concepts based on that will happen without need for management. We can also hope that text will be accomodated if we are consistent about it, so lets make text the positive x axis. Lets make subjectivity the positive z axis. That might make some images get weird at these locations, which is an interesting psychological confound. The human mind solves this by creating a blind spot of feeling in the brain, so that there is no ambiguity. Please document this, the change should be straightforward." Done so: text from (1, 0, 0) along x; the part rows, the whole rows and the conceptual slots from (0, 0, 1) along z; the numeric input, the scalar and a scene in boxes at x, y and z of one or more, one after another along y; the registry's refusal of shared places is the blind spot. Every address is as it was; only places moved. Symbols, MTM and LTM have no range, as before.

**A look that finds nothing; symbols for ladder and tied rows; keep training (Alec, 2026-12-03).** Four failures of the complete run came and went with the model's random start, and three of them turned on a question. (1) A look that finds no word above zero ends the row's reading (`SentenceAttends`, `step()` returning False), so `test_native_training_keeps_one_word_per_read` reads one word of two where the untaught request misses. I asked whether a miss should end the reading while words remain, or the walk should look again. His words: "the walk should look again until its budget runs out, IF that is what minimizes the loss (we should not have to teach that explicitly)." (2) A tied concept's row and a ladder step's row have no symbol of their own (`own_column`), and `test_71` expects a symbol for every concept. I asked whether they should stay without one. His words: "ladder rows should probably get a different symbol becuase they have different orders. Tied concepts probably should not, because then they are identical only isomorphically, but lets give them both symbols to make it architecturally in-model, and see if that lack of identity breaks things (probably we should have an identity-check for tied concepts that are referenced by LTM)." (3) The lesson of `test_54` reads its word a fixed 32 times and can end having lost it. I asked whether finding and then losing a word at this learning rate is acceptable. His words: "If the problem is too little training, keep training." Settled: a miss does not end a row's reading by rule; a ladder row and a tied row each get a symbol of their own, as a trial, with a check of identity for a tied concept that LTM refers to; a lesson is read until what it teaches is learned. My reading of (1), marked as mine: while words remain and the budget is not spent the walk looks again, and what ends a reading early is the walk's own learned choice, moved by the loss, with no rule and no lesson for it.

**A sentence with no word read; pass-through symbols for every row (Alec, 2026-12-03).** With a missed look spending its round, a walk can end with no word read, and the forming of the sentence's understanding failed on it (`Extension.reading`, a leaf with no value). I asked whether such a sentence is silent or the walk should hand no empty sentence on. His words: "The thinking derivation can still call output() whenever it likes. If it does not, there is no output. We should probably give points for trying, otherwise there is no behavior to reinforce." On the symbols I had written that a symbol stands for a concept identity, one symbol an identity, and that a ladder row and a tied row have no identity of their own. His words: "This is not correct: pass-through symbols represent one concept exactly, and ladder and tied concepts should also have pass-through symbols. If you are asking how other symbols are formed... I thought PI was dense, so they are formed from the start (although unitialized)." Settled: a sentence with no word read goes on to thinking, which outputs or does not; a ladder row and a tied row each have a pass-through symbol in the table, as every other row has. What the code holds, for his second sentence: the symbols' Pi is sparse (`SparsePiLDU`, eight entries a row), symbol `r` is made when row `r` is made, and there is no symbol other than a row's pass-through, coverage being further entries of that symbol's Pi row. Open: what "points for trying" is in the cost. Told that the Pi is sparse, his words: "OK, if PI is sparse, then the solution is the same as for Concepts: put a square wiring matrix in front, all allow the LUD of the PI to do an inversion." As built the symbols' Pi is factored with a way back (`SparsePiLDU.back`, `SymbolTable.back`) and has no wiring in front of it; the wiring is in `todo.md` item 1.3, with the Pi's factoring.

**The cost of not trying (Alec, 2026-12-03).** What the cost holds as built: a walk that takes `done` at once and a walk whose every look misses each pay the one silence (`compose.silence`), and the second pays a forecast error for every look besides, so nothing favours trying. His words: "Given operator cost C(O) and MAX_O as the maximal number of operators. The maximal sentence cost is MAX_O * C(O) And the cost for not guessing anything: MAX_N And a target T and answer A We need something like the following: MAX_N > MAX_O * C(O)) ERR = (T-A)^2 + numOperators * C(O) + MAX_N * (numOperators < 1) The first term is the regular error on output The second is production cost The third is stated as binary error for not trying, that should be gradual (so that it increases with error surface)." Settled: a sentence's error is the error of its answer, a cost for each operator taken, and a cost for taking none that is greater than the most the operators of a sentence can cost; the third is graded, not a step. Not built. In the code's terms: the second is the budget on thinking that each operator pays; the third stands where the silence stands, which is one a sentence and so is not above the most the operators can cost.

**Links from sequence learning; thought without words (Alec, 2026-12-03).** The meta-concept was built as the tie of two concepts that each imply the other, with a link learned from an answered sentence: each concept read in the field was offered a link to the concept the answer named, counted in a pool of MTM. Its test B still answered an intensity alone with nothing, a row with no word having no clause. His words: "'Learning a link' right now should come from sequence learning. Which is implicit (no MTM). There is no way we have the parse capability right now to reliably identify things not known that are not tied. So word-object association cannot depend on that, and explicit creation of part relationships should probably be deferred until it is actually possible (which means that objects must be identified and understood in the intensity field." And: "Regarding how we think when there is no output: some grammatical operators make or operate on words, and others do not require words. Things that do not require words, only concepts: * attend() * query() on LTM for a concept similar to that found with attend() * output() * next() is an undefined operator so far, but it would make sense to ask for the next input based on the basic transition, i.e. running one system1 intuit step. The end of the sequence would presumably be an exit() from the behavioral routine. * Next is probably an alias for whole(), which is a forward traversal in cognition. We might also want part() which would do an inverse step ( reverse() ), although that is not necessarily an operator in animal cognition." Done so: the pool and the offer are removed; a link is stated, and the tie is as built. Settled: a word and its object are associated by sequence learning (item 1.3), with no pool of MTM; a sentence with no word read thinks with the operators that need concepts alone. Not built: those operators on a row with no word, `next` and `part`.

**The compose loop is one while loop (Alec, 2026-12-03).** A walk runs its rounds one of two ways (`Looks.run`): as one `torch.while_loop` (`Looks._run_compose_loop`) where the model is canonical (`Models._tensor_peer_while_ready`, which hands the walk `compose_state`) and compiled (`TheCompileBackend` not `none`); otherwise as a Python loop of `Looks.step`, one round a call, the word handed to the grammar by `Models`' `arrival` one word column at a time. His words: "make the while loop the only path". Tried on branch `item14-one-loop-wip` (commit `51e4f58f1d`): `run` takes the rounds in `_run_compose_loop` alone, through `Models._reconstruction_while_loop` (the operator where the model compiles, the same body trip by trip where it does not); `step` and the Python loop's branches go; every walk gets the loop's arrival; the unit delay is given to `narrow` as `previous`; MTM is shown each look after the loop. Canonical models read as before (`test_item14_one_step`, `test_item135_sentence_loop` with its fullgraph capture, `test_item135_look_history`, `test_item14_single_output`, `test_item14_unmuxed_read` pass). Two things in `Models` take one word for every row, where the loop gives each row its own: (1) the numeric models' per-word body, `stage_cs_sub` → `_per_word_body_step(w, p)` and `_peer_stage_b(result, p)` with `p = int(index)` and the list `_per_word_contributions[p]` (`test_whole_paths` numeric tests: "only one element tensors can be converted"); (2) `compose_word`'s eager branch, `slots = (3 * index + torch.arange(3)).expand(B, -1)` and `fork.round_visits(index, …)`, where only its compiled branch (its own nested while loops) takes a word a row (`test_native_attention_field`, explore paths). Not merged; open, for Alec: (a) make both take a word a row (the per-word body's column as a tensor, `_per_word_contributions` a tensor `[W, B, …]`; `compose_word`'s compiled branch its only branch, run eagerly by `_reconstruction_while_loop`), a pass in `Models` beside item 1.2's; (b) require every model that reads by looks to be canonical, the numeric per-word body kept for models with no reading walk, with (2) still to do; (c) let the loop's arrival read the grammar one word column at a time, `for w in range(W)` with each column's rows masked, as the compiled Python loop did, at W times the work of a round.

**STM is one tree (Alec, 2026-12-03).** On the questions of the single-stage spec
(`doc/plans/2026-12-03-item1-4-single-stage-grammar.md`, where the answers are kept whole):
"STM needs to be one place. It can be a vine with 8 nodes, or a tree with depth 8. Traversal
is inorder, and new nodes go at the end (and are dropped at depth 8)" and "So, the change is,
stm is a single rooted tree structure, where the stack form as a vine on the right side". The
slot `querySTM` takes is found by content; the entries are joined by M1 links into a circular
list from a head node; there is one idea to generate from, "A tree composed of ideas and
relations lives at position 0"; swap is "on any pair within a binary operator"; a soft reset
clears it at a sentence's end as today.

#### 9.17.5.19 What an operator's arguments are for (Alec, 2026-12-04)

Asked: "May an operator class grow entries on things other than its formal arguments?"

> the answer here is twofold.
> In some sense, the only point of the arguments is to display the restricted scope of the operators function. We hope the compiler will optimize it away.
> SO, e.g., the operator should be reading from conceptual activation and writing to conceptual activation. that doesn't require an argument at all. but we want to restrict ourselves to a particular signature of what they can change.

Reading (Claude's, to be confirmed): the formal arguments are the operator's signature, and the signature bounds what the operator can change. An operator reads the conceptual activation, so an operator class may grow entries on symbols that are no formal argument. Certificate (c) of item 1.7 therefore holds for what a class states at its making, and for what its operator writes.

The test of certificate (c) (`test_item17_symbols.py::test_cert_c_an_operator_class_reads_its_arguments_through_symbols`) tells the two kinds of entry apart by the class's constituent records. An entry stated at the class's making comes from the seat's observation (`PartsOfSpeech.observe_seat` calls `ConceptHierarchy.observe_member`), which records the argument as a `('part', ('sym', argument))` constituent of the class. An entry grown by candidate growth (`CandidateGrowth.sigma_step` calls `kind_entry`) states the pair in the store and records no constituent. The test asserts that every entry made at the making is on a formal argument's own symbol. It counts and prints the grown entries and allows them; each must still be on its row's own symbol. No test checks what an operator writes; see the open item below.

*Open (for Alec):* checking what an operator writes needs a record of the concepts each operator's execution changes in the conceptual activation. That record could be the rows its kernel's output field lights, compared with its `_argout` arguments. No such record exists, and how a write is matched to the signature has not been decided (the `_argout` concepts alone, or their members too).

Alec, later the same day:

> It may be better to remove all arguments from the signature, and enforce the contract that they touch only certain datastructures by a unit test.

> that would ensure things were not copied around.

Asked whether this means the operators' own call arguments (`forward(left, right)`, `reverse(parent, ...)`), with the operator reading and writing the STM tree and the conceptual activation in place and a unit test pinning what each operator may write, built on the trial branch with the one loop:

> (a) yes, on the trial branch with the one loop

### 9.17.6 Four further answers (Alec, 2026-11-27)

Claude asked four things; Alec's answers in his words.

1. *Is the arrangement of the concept vectors part of item 1.4?* (Claude
   recommended after it.) "yes". Which of the two the yes answers is not
   clear; asked again the same day. Until he says, it is not begun.
2. *Does the learned predictor leave the look cycle?*

   > expectation and attention can both be outputs of the same network: we
   > can only attend in virtue of some useful expectation there, so lets
   > keep them both in the attend(). in fact, expectation is what we expect
   > to see, and attention is where we expect to see it.

   So nothing is removed. Expectation and the request are two outputs of
   one network inside `attend`: what is expected to be seen, and where.
3. *May saved checkpoints be invalidated?* "sure".
4. *The order of the remaining work* (the top-k pass and the lesson; the
   symbol for every concept; the member lists and the meta-concept on it;
   the verb toy and step 4; step 6): "as you wish".

Claude's reading of 2: `RequestRead` already has units shared by the
request and the word said. The forecast of what a look will see
(`Expectation`, `LookForecast`) becomes an output of those same units, so
that one network gives the place and the content expected there; to be
specified with the pass on the look cycle, after the top-k pass.

### 9.17.7 A symbol for every concept: text for the implementer (Claude, 2026-11-27)

By §9.17 (Alec's thought), §9.17.3.1 (decided), §9.17.3.2 (what the code
has) and §9.17.3.3 (his answers to (a) to (d)). Saved checkpoints may be
invalidated (§9.17.6, 3). This reverses rule 71 of the sigma-pi plan
("no symbol is made for a concept").

1. *Every concept row has its symbol.* The symbol of concept row r is
   symbol r, made when the row is made (`ConceptAllocator.new_concept`,
   `touch`, `ensure_row_key`), with r as its principal concept at weight
   one. It has the two lanes a symbol has, the concept's positive and its
   negative. The concept store's columns are then: one for each concept
   row's symbol, the bias, and one for each concept row's symbol one step
   back (`delayed_column`), as `square` already lays them out with
   `symbols` equal to the rows.
2. *No other symbols.* `SymbolTable.make`'s on-demand symbols go:
   the one-member `('kind', reader, concept)` symbol of `things_reading`
   (a kind reads its member's own symbol), the two-member symbol of
   `same_thing`, and the symbols `nominate_symbol` makes for MTM
   (`promote_identity`, `promote_candidates`). In their place:
   - a kind's entry on a member is an entry on that member's symbol;
   - constituents MTM finds occurring together become entries of
     coverage on a principal's Pi (item 3), each concept covered at its
     weight;
   - a stated identity (`same_thing`) is the two entries of item 4.
   `Models._SYMBOLS_MADE_FOR_A_CONCEPT` and its guard go.
3. *The Pi is read by its weights.* A symbol's lanes are the elementwise
   product of the lanes of the concepts its Pi has entries on, each
   raised to its weight (the product a `SparsePiLDU` computes; with every
   weight at one it is the plain product of `thing_lanes`,
   `FieldProjection.seated_rung` and `_close`). The principal's weight is
   one and is not learned; an entry of coverage starts at zero, where it
   contributes nothing, and is learned. The Pi is a registered module of
   the store, so its weights are parameters and are saved.
4. *Containment within an order is read one step back.* A row may have
   an entry on the symbol one step back of a concept of its own order or
   above (`_check_thing_order`, `things_reading`, and `legal` and
   `promote` in `CandidateGrowth.py` allow it for the delayed columns;
   what is read now keeps today's rule, the reader above what it reads).
   Two concepts that each contain the other are two such entries, a's
   row on b one step back and b's row on a one step back. An entry on a
   delayed column gives no order (`order_of`, `definition_depth` do not
   follow it), so the pair is not a cycle. Rows of order zero do not read
   the store, as now.
5. *A concept of order zero may combine basic percepts of more than one
   modality:* a word's and an intensity's in one row of `order_zero`
   (`bring_concept`, `add_concept_feature`). Found and tested; changed
   only if something refuses it.
6. *Not in this pass:* the member lists (`order_zero_members`,
   `SymbolTable.member_of` and `concepts`, `MTM1.members`), which go in
   step 3 once the entries are what is read, except where symbol r being
   row r makes one of the table's lists empty of use; the meta-concept's
   class (step 5); MTM's pool of temporary entries at zero on the real
   Sigma and Pi (§9.17, 6); the arrangement of the vectors.
7. *Tests.* Certificate A restated (`test_item17_symbols.py`): the
   columns are a symbol for each row, the bias, and each symbol one step
   back, and every row has its symbol from its making. The weighted read
   equals the plain product at weights of one, differs at another
   weight, and gives that weight a gradient. A kind reads its member's
   own symbol to the same field as before. Two concepts of one order
   each hold an entry on the other one step back, both keep their order,
   and each is seated from the other's activity at the look before. A
   row of order zero holds a word's percept and an intensity's. The
   certificate of rule 71 (`test_71`) is restated to the new rule. Tests
   that counted on-demand symbols are brought up to date.

### 9.18 Text and intensity, in and out (Claude, 2026-11-27; text for the implementer)

By §9.8 ("two kinds of input, and two kinds of output, and parameters on
the model to specify which to enable") and §9.17, 5.

1. *Four keys* under `architecture` in `data/model.xml` and the xsd:
   `inputText`, `inputIntensity`, `outputText`, `outputIntensity`, each 0
   or 1, in any combination. Their defaults give every model what it has
   today (a text model reads and answers text; the numeric stem reads and
   answers intensities), found from the configurations in `data/` and not
   guessed. A model reads a kind only where its key is on, and answers in
   a kind only where its key is on; a kind asked of a model whose key is
   off is refused at construction or at the first input, with a message
   that names the key.
2. *One `.where` space on each side.* The input has one `.where` space in
   which text and intensities both have places; the output is divided the
   same way. `attend` reads the input's; the output (`output` in the
   generate grammar, and the single output of §9.15) writes the output's.
   An answer may hold text at some places and intensities at others.
3. *An intensity as an answer on a text model.* With `outputIntensity` on,
   a model that reads text can be asked for an intensity and answers one,
   by the reversal that the numeric stem's answer uses, scored by the
   cost that exists for it. Today the text model refuses it.
4. *Both kinds in one model.* With `inputText` and `inputIntensity` on, a
   sentence may present a word and an intensity together, each at its
   place, and both reach the one field.
5. *Tests.* Each key alone and the four together on a small model;
   refusal where a key is off; `test/test_item14_meta_concept.py` B is
   run and its result reported (it waits on this and on the meta-concept,
   so it may still fail on the second).

**Second pass (superseded by §9.15).** The single output of §9.12:
while no generate rule and no thought operator runs, the answer is the
sentence's field reversed once to its bytes, its cost reaching the look's
request by gradient; then the echo lesson with something to look away
from, and `Assessment` raising `done` and the later operators.

## 10. Added from item 1.6: evidence at order zero is positive, and the Not is an exchange of lanes (Alec, 2026-11-24)

*Alec, while item 1.6 was being built: "Please add this work to 1.4. I am
not clear that the intensity XOR will work until it is completed." His
words are quoted whole; Claude's comments were given to him and are marked
as Claude's. The record of how it arose is the item 1.6 plan
(`2026-11-18-item1-6-felt-math-world.md`), §45 to §48.*

### 10.1 His words

> Again, a pi for every concept is not necessary as long as the sigma is
> free to range over all lower order's percepts and symbols (which is a
> better fix). But since NOTLayer combines those into signed values for
> sigma, perhaps it should go after that for symbols? (we have the
> difficulty that NOT occurs after PI at the basic level, so I'm not sure
> if basic percepts get to be negated by higher-order sigmas?)

> Two things I would like to propose, and have you comment on.
>
> One is that at order zero, there is no negative evidence.
> The other is that there is no negation at order zero.
> So percepts have only positive evidence, but can be represented by
> concepts with signed weights (thus positive evidence for one object may
> count as negative evidence for another).
>
> Perceptual space remains positive unit hypercube, conceptual space
> remains signed unit hyperball with certainty for magnitude.
>
> In relation to our discussion about xor, this allows first-order concepts
> to access all basic percepts without missing anything in virtue of not
> attaching post-not.
>
> I think it is mathematically equivalent.

> You mentioned. "The condition: someone has to put those negative weights
> there. ". That's alarming, those weights are learned in a sigma...
>
> Also, you mentioned earlier that the NOT had to "choose" a channel. NOT is
> a single weight in 0..1 that exchanges the two channels to the degree that
> it is present. So positive percepts map to a positive conceptual vector,
> the output of that is split over two positive symbols, one that
> represents positive concept activation and one that represents negative,
> NOT exchanges lanes, and the negative pole is subtracted from the
> positive.
>
> I think this design will give positive concepts a positive meaning,
> lacking any negation. Is that mathematically accurate?

### 10.2 What is to be built

1. *No evidence against at order zero.* The first Pi gives a basic percept
   one positive value. Perceptual space is the positive unit hypercube.
2. *No negation at order zero.* Nothing stands between the first Pi and
   the Sigma of order zero. A concept represents its percepts by signed
   weights, which the Sigma learns, so that evidence for one object may
   count against another.
3. *The Not is one weight from 0 to 1 that exchanges a concept's two lanes
   to the degree it is present.* A concept's positive activation and its
   negative are two positive lanes; the Not exchanges them; the negative is
   taken from the positive. Conceptual space is the signed unit hyperball,
   with certainty for magnitude.
4. *A Sigma of any order ranges over the basic percepts and the symbols of
   every order beneath it,* and reaches a basic percept directly, "without
   missing anything in virtue of not attaching post-not". No Pi is formed
   for a concept so that a Sigma may read it.
5. *A positive concept* is one with no exchange anywhere in it: its meaning
   is positive, lacking any negation.

### 10.3 Claude's comments, as given to him

- *The Not as an exchange is the source's signed entry.* With lanes P and N
  and a Not of weight n, the lanes become (1-n)P + nN and (1-n)N + nP, and
  their difference is (1-2n)(P-N). The source keeps one signed number v
  for an entry and reads v times the row's value (`_EntryRead`); that is
  his n with v = 1-2n. At n = 0 the evidence is for, at 1 against, at one
  half the entry says nothing. An entry's certainty is the size of 1-2n.
- *No negation at order zero changes no number,* since that is all the Not
  of order zero does.
- *No evidence against at order zero is equivalent where every "against"
  is another percept's presence,* which it is in the source in each of its
  three kinds: a longer form that holds this one, a value above this one's
  whole, the other member of a conjunction. A concept then says each by a
  weight below zero on that other percept. It is exact for evidence of 0
  and 1; where evidence is of degrees, several holders are joined today as
  a union and would be a sum. What changes is when it is known: today a
  row carries what tells against it from the first, and after this the
  Sigma learns it, so a certificate that reads "against" at a first
  presentation needs teaching first.
- *A positive concept is a monotone function of positive evidence:* never
  below nothing, and never lowered by more evidence. It can mean that one
  thing or another is present, and through a Pi that both are; it cannot
  mean "not this", "this and not that", a bound from above, or XOR. Each
  of those needs an exchange somewhere. So negation enters the model by
  the Not's weight alone.
- *Two things Claude would keep:* the two lanes at a concept, the evidence
  weighed for and the evidence weighed against, so that no evidence and
  evidence at odds stay apart, which MTM's promotion goes by; and wholes
  as positive percepts, a property that holds, so that a basic percept
  stays a region, the product of a part that is present and a whole that
  holds.
- *What it removes:* what tells against a row in the first Pi and what
  reads it (`BasicPercepts.against`, `against_keys`, `held`, `outside`, the
  second lane of `held_at` and of `read_values`), the Not of order zero
  (`order_zero_not`), and the readings of both for and against at order
  zero. Both stopping gates run through them.
- *Proof first (Claude's proposal):* on the two gates' models, show that
  signed weights on positive rows give every concept the value it has now,
  before anything is removed.

### 10.4 What waits on it

- *The XOR of intensities.* In item 1.6 its certificate, that XOR is not
  learned without its conjunction, holds by `intensityPartSigma` at one
  and by what the readout does under that aperture (item 1.6, §47). He is
  not sure it works until this is built; it is judged again then.
- *The entry of a Sigma above order zero on a basic percept's row*
  (item 1.6, step V) is built through the Not of order zero and is read
  on the numeric stem alone; point 4 above makes it an entry on the row.
- *The name formed by MTM* (item 1.6, §39): with a Sigma free to range
  over the orders beneath it, the list of a word and its object needs no
  symbol made for either.
- *The order of two words* (item 1.6, §44.3), which he placed here.
- *The amount of negation as a setting* (Alec, 2026-11-24, for Augustine:
  "by modulating the amount of negation, we can control to what degree the
  model operates in terms of counterfactuals. This can apply to speech
  analysis as well as synthesis"). Once the Not is one weight, a scale on
  it is that setting; it is recorded with the named variants in
  `doc/FutureWork.md`.

## 11. The proof of §10.3, measured (Claude, 2026-11-26)

*Begun at Alec's word ("Please begin work on item 1.4") while item 1.5's
exploration work is finished elsewhere. Nothing of the model is changed: one
new module that only records, `bin/PositiveEvidence.py`, and its
certificates, `test/test_item14_positive_evidence.py` (7 passed through the
bounded runner, one worker, 40 s, peak 1.7 GiB). Source `ffbed4fd5b`.*

### 11.1 What was asked and how it is measured

§10.3: "on the two gates' models, show that signed weights on positive rows
give every concept the value it has now, before anything is removed."

A concept of order zero is `v (f - a)` over its rows' for and against lanes.
If every against lane is a fixed weighting of the for lanes, `a = H f`, the
concept is `v (I - H) f`: signed weights on positive rows, and no number
changes. The module records every reading the order-zero Sigma is given and
fits `H`; and it records, at each attended occurrence, which of the four
ways a row was told against and whether another row was read *for* there to
carry it.

### 11.2 The two gates: it holds

| Model | Readings of order zero | Against lanes lit | Carried by | Greatest error |
|---|---|---|---|---|
| `test_mm_xor.py::TestMMXorConvergence::test_convergence` (`MM_xor.xml`) | 33 calls, 7 distinct | the two places' rows | the conjunction's row, weight 1 | 2e-16 on the lanes and on every concept |
| `test_item25_completion.py::test_a_previously_named_shared_concept_denotes_its_raised_class` | none | none | | |

On the XOR model each place's concept, read over positive rows, is its own
row at 1 and the conjunction's row at -1. The other gate is over symbols and
reads no basic percept, so the removal cannot reach it. **Both stopping
gates can pass with the against lane and the Not of order zero gone,
provided the two places' concepts are given, or learn, their entry of -1 on
the conjunction's row.** Today rule 53 gives it at nomination (`held`);
after §10.2 the Sigma must be taught it, or the entry written when the
conjunction is nominated. That choice is §11.4, 1.

### 11.3 Text: it does not hold

The reading lesson's first sixteen sentences (`MM_corpus_lessons.xml`, 14
rows, 204 distinct readings, 120 looks):

- Every one of the 14 rows has its against lane lit somewhere; the best
  fixed weighting of the for lanes misses the against lanes by up to 0.98,
  and a concept's value by up to 0.98.
- By the way a row was told against, at each attended occurrence, and
  whether another row was read for there to at least that degree
  (carried), to a lesser degree (partly) or not at all:

| Way told against | Carried | Partly | Not at all |
|---|---|---|---|
| The occurrence holds its parts and lies outside its whole (`1 - whole`) | 711 | 2,717 | 40 |
| Its whole is witnessed outside over the occurrence (`outside`) | 0 | 182 | 0 |
| A nearer holder adds a part (`added`, rule 51) | 521 | 0 | 9 |
| A conjunction holds it (rule 53) | 0 | 0 | 0 |

"Carried" is generous: it counts any row read for at the occurrence, and a
place's row is read for at most of them, whether or not it is what tells
against.

Claude's reading:

1. *The holder that adds a part is carried* (521 of 530). This is §10.3's
   first kind, and it is another percept's presence, as was said there.
2. *Lying outside a whole is not another percept's presence.* It is the
   complement of a property (`1 - whole`), read at an occurrence that has
   the row's parts. Nothing in the bank is positive there to that degree
   unless a row exists for "these parts under another whole", and on a
   first reading no such row exists (rule 20). §10.3 named this kind as "a
   value above this one's whole"; on values that is another level's row,
   which exists. On text it is the commonest way a row is told against and
   it has no carrier.
3. *So §10.2, 1 on text is a change of behaviour and not an equivalence.*
   With the against lane gone, a word's row read at an occurrence that has
   its letters and lacks its whole reads nothing, where today it reads
   against. Whether anything downstream needs that "against" (MTM's
   promotion goes by both lanes, §10.3's first thing to keep; `order_zero_both`;
   salience's `through_the_not`) is what has to be traced before removal.

### 11.4 For Alec, before anything is removed

1. *The conjunction's -1.* Written at nomination (the structure is known:
   the conjunction is a strict whole of its members), or left for the Sigma
   to learn? The first keeps both gates as they are today from the first
   presentation; the second is §10.2, 2 to the letter and makes the XOR
   gate depend on learning it.
2. *Outside a whole, on text.* Three ways, Claude's order of preference:
   (a) drop it, as §10.2, 1 says, and measure what changes in the reading
   lesson and in MTM's promotion; (b) let a property have a positive
   complement percept ("not capitalised", "not a sentence end"), which
   keeps perceptual space positive and gives the Sigma a row to weigh, at
   the cost of doubling the property half of the code; (c) keep the
   against lane for wholes alone. (c) is the present design with one kind
   removed and does not meet §10.2.
3. *Order of removal Claude proposes*, each step with both gates and the
   reading lesson: the holder's added part and the conjunction first (both
   carried, so numbers hold where the entries are written); then the Not of
   order zero (changes no number, §10.3); the wholes last, by the answer to
   2.

### 11.5 Where this meets item 1.5

Item 1.5's exploration work shares one prepared read of the opening bank
across a sentence's alternatives (`BasicPercepts.prepare`, `read_basis`:
part, whole, added, outside, and the place factors) and reads it in
`read_bank` and `Salience.rows_read`. The removal of §10.2 takes `added`
and `outside` out of that tuple and the second lane out of what `read_bank`
returns; it touches the same few functions and no other part of 1.5's work
(the lanes of exploration, the private parse and provisional memory, the
clock). So the removal is small to place under or over 1.5 if it lands as
one commit on those functions. The delayed field of §5.8 doubles the bank
that 1.5 shares, and is better built after 1.5's sharing is settled.
Nothing in this section's work touches a file 1.5 changes.

## 12. Alec's answers to §11.4, and the trace (2026-11-26)

### 12.1 Decided

1. *The conjunction's entry.* Alec: "I think the most important work of MTM
   is creating the link in the sparse matrix, the value will be learned once
   there and should be originally uncertain." So MTM writes the entry of
   each member's concept on the conjunction's row when it is nominated, at
   zero, and the Sigma learns its value. This is the candidate entry the
   source already has (`add_concept_feature` at weight zero; the gradient
   reaches an entry at zero, `_EntryRead`). The XOR gate then rests on
   learning the -1; that is to be measured when it is built.
2. *Outside a whole.* It goes, with nothing put in its place. Alec: "we do
   not perceive that it is 'not a letter' directly"; and "a thing is not a
   letter if, at that thing's location, something is present which is not a
   letter [...] we cannot negate that which does not exist unless we know
   exactly where it does not exist." `1 - whole` and `outside` are a
   complement read as a percept, which this rules out. The finding is
   written in [Philosophy](../Philosophy.md#negation-needs-a-place-alec-2026-11-26)
   and [Logic](../Logic.md).

### 12.2 What it requires of the build (Claude)

What tells against a concept must be read at the same place as the concept.
Today a reading wider than one occurrence takes the greatest for and the
greatest against separately over its occurrences, so a row can be for at
one word and against at another in one reading. The weight below zero has
its meaning only where the Sigma sums rows over one place's reading; this
is to be held to when the lanes are removed.

### 12.3 The trace: outside a whole removed, in a copy

`read_bank` and `Salience.rows_read` with `unheld` at nothing (the terms
`1 - whole` and `outside`; the holder's added part and the conjunction
kept), patched at test start and not in the source. Seventy-five tests in
one guarded process each way (peak 6.1 GiB): both stopping gates,
`test_item17_order_zero.py`, `test_item17_echo.py`, `test_item17_table.py`,
`test_item17_code.py`, `test_item17_sparse_ldu.py`,
`test_live_concepts_from_percepts.py` and this item's certificates.

- *No test changes its result.* Both gates pass either way. Six tests fail
  either way, with the same messages, on `ffbed4fd5b` as it stands (two of
  the echo tests at "2 of 19 echoed", `test_62_33b_what_is_where`,
  `test_48_the_lessons_concepts_told_apart` at 3 of 7,
  `test_the_first_pis_way_back_is_the_percept_each_row_keeps`, and the
  field lifecycle test of `test_live_concepts_from_percepts.py`). They are
  not this item's; whether they fail under the bounded runner's fresh
  workers was not checked.
- *With it removed, the proof of §11 nearly holds on text.* On the reading
  lesson the best fixed weighting of the for lanes then misses the against
  lanes that remain by 0.038 at most, against 0.98 before. This item's
  text certificate fails under the patch for that reason, as it was
  written to. What remains against is the holder's added part, which is
  another percept's presence (§11.3, 1).
- *Who reads the against of order zero downstream.* The mereology's
  refinement, through `order_zero_both` (`refinement_field`,
  `refine_over_collected`: a concept read both for and against is refined);
  the words' poles in `ModelAttention` (a word "is read both where its
  basic percepts are"); and salience (`through_the_not`). With positive
  rows a concept is read both only where it has an entry above zero and an
  entry below zero both lit, so refinement has nothing to go by until an
  entry below zero is learned. None of the seventy-five tests turned on it.

### 12.4 Raised and open: an empty place (Alec, 2026-11-26)

Alec: "If there is nothing in the location in which we assert that there is
no letter, we have no presence to imply that the letter is absent. [...] If
we can get a positive activation for a concept 'nothing' in an empty
location, then how?" Claude's answer, not decided: "nothing" is no percept
and is not to be made one; what can be lit is "an empty place", carried by
the place: the frame that holds it (a scene's box, a sentence's bracket) or
the look itself is present there, and occupants weigh against. Unattended
is neither; attended and empty is ground without figure; expected and
missing is the omission. Today a Sigma's bias is that ground with no place
(the XOR gate's answer to two zeros comes from it), and an empty place
gives no occurrence, so the frame is not read there. Whether the
"containing" scope of a reading already lets a frame be read at a place
inside it is to be traced.

Alec, the same day: "Leave this open in the doc, I think the architecture
can move ahead as speced." It is left open in
[Philosophy](../Philosophy.md#negation-needs-a-place-alec-2026-11-26) and
nothing of this item waits on it.

### 12.5 A weight below zero at order zero (Alec, 2026-11-26, decided)

Asked whether a weight below zero at order zero may deny a concept or only
weigh one percept against another, Alec, of a spoon and a fork: "the sigma
of the fork event has a negative weight on spoon. That means that the spoon
sighting is a not-fork sighting [...] but we do not ever have a
counterfactual in the sense of a missing ultimate nature, or a concept of a
not-fork (at order zero)." So: at order zero a weight below zero is one
percept, present at a place, telling against a concept at that place; no
row of order zero is the denial of a concept, which needs the Not above.
The Sigma's arithmetic does not enforce this by itself: the build keeps the
entries of an order-zero concept on basic percepts' rows alone, and makes
no Not entry there. Written in
[Philosophy](../Philosophy.md#the-spoon-and-the-fork-ultimate-and-relative-nature-alec-2026-11-26).

## 13. The removal, first part: nothing is read against (Claude, 2026-11-26)

*At Alec's word ("go ahead with the removal"). Local branch `item1-4`, cut
from `ffbed4fd5b`; nothing committed.*

### 13.1 What is built

1. *The first Pi reads for alone.* `BasicPercepts.read_bank`,
   `value_events` and `Salience.rows_read` give each row its for lane and
   nothing on the other. The four ways a row was told against are gone from
   what is read: outside its whole (`1 - whole`), its whole witnessed
   outside (`outside`), a nearer holder's added part (`added`, rule 51), a
   conjunction over it (`held`, rule 53, removed), and a value above its
   level.
2. *MTM writes the link* (§12.1). `ConceptualSpace.link_holders`, called
   from `bring_concept`: where a row holds another (a conjunction over it,
   or a stored form nearest to holding its form;
   `BasicPercepts.holder_rows`, `held_rows`), the held row's concept is
   given an entry on the holder's row at zero. It is an entry of the
   order-zero Sigma and not a recorded member, so nothing that reads a
   concept's members sees it.
3. *No Not entry is made at order zero by this* (§12.5): the link is at
   zero and its value is the Sigma's to learn.

### 13.2 What is left in place, on purpose

The lanes keep their shape, with the second at nothing, and these stay
until item 1.5's sharing of the opening read is settled, since they are
the functions it works in (§11.5): the first Pi's stored against entries
(`SparsePiLayer3.against`, `against_keys`, `_refresh_pi`), the against
half of a row's code (`against`, `lanes`, `bank_codes`), `held_at`'s
`added`, `outside`, the six fields of `read_basis`, the Not of order zero
(`order_zero_not`, which now changes no number) and `through_the_not`.
Taking them out is the second part and changes no value.

### 13.3 Measured

Bounded runner, two workers at 9.6 GiB, `RUN_SLOW` and `RUN_TRAINED`
unset, 124 files chosen by name (items 1.4, 1.6, 1.7, 1.8; percepts, XOR,
salience, looks, places, scalars, fields): 1,083 tests, all run, in 31
minutes. The same files on `ffbed4fd5b` in a second worktree: 1,075 tests.

- *Both stopping gates pass.* The XOR gate passed three of three run
  apart; each place's link to the conjunction had moved to -0.063 by the
  time its bar was met. `numeric_xor`'s certificate, which trains the
  readout alone, still answers XOR to 1e-6 with both links at zero: the
  three rows are enough for a linear readout.
- *On the reading lesson nothing is read against,* in 134 readings of
  order zero and 120 looks. No holder link was written in its first
  sixteen sentences: no row's nearest holder was itself a row.
- *The link is learned.* Taught that a place's concept is absent where the
  conjunction is found, its entry goes from 0 to -1 and no entry is added
  (`test_a_link_at_zero_is_reached_by_the_gradient_and_learned_below_zero`).
- *Thirty-eight tests fail on `ffbed4fd5b` itself* in these files, before
  any change; they are not this item's and are not in `todo.md`. With the
  change the same ones fail, less four that passed this time (two of
  `test_item17_places.py`, one each of `test_item17_fragments.py` and
  `test_item17_symbols.py`; not looked into, and may be order of running).
  `test_item18_perceptual_scalar.py::test_text_uses_the_same_percept_collection_reader`
  failed with the change in the suite and fails on `ffbed4fd5b` alone.
- *Eleven certificates asserted the old lane and are rewritten to the new
  rule,* each marked with this item: `test_a3_an_atoms_row`,
  `test_v3_the_pi_over_values`, `test_47_for_and_against_at_the_first_pi`,
  `test_56e_...`, `test_31c_...`, `test_54c_...` (now also the link and its
  learning to -1), `test_membership_read_keeps_both_until_symbol_readout`,
  `test_observed_complement_is_pooled_inside_one_bracket`,
  `test_order0_unions_alternative_percept_conjunctions`,
  `test_basic_read_ties_both_towers_and_teaches_the_properties`,
  `test_padding_reads_nothing_and_teaches_no_property`. They are
  certificates of the sigma-pi rules 6, 47 and 51 to 55, which this item
  changes; the rules' text in the sigma-pi plan is not yet rewritten.
- One of them shows §12's rule at work: a concept is still read both where
  48 is found under the other of two properties, a row read for on which
  the concept has an entry below zero.
- `test_loop_of_looks.py::test_5_a_read_with_no_sentence_admits_no_word`
  takes about 4 GiB by itself on either tree and stopped two runs at
  smaller caps.

### 13.4 Not done

1. The second part (§13.2).
2. A value's row is told against by nothing and linked to nothing: a level
   is no holder of another in `holder_rows`. Whether a higher level's row
   is to be linked to a lower's concept is not decided.
3. The mereology's refinement goes by a concept read both (§12.3). It now
   has that only from an entry below zero; none of these tests turned on
   it, and no lesson was trained to see what it does to refinement.
4. The sigma-pi plan's rules 51 to 55 and `doc/Logic.md`'s "Evidence
   lanes" still describe the against lane at the first Pi.
5. No complete default sweep, and no reading-lesson training run.

Later the same day Alec resolved it as a theory, "testable, some day":
"nothing" is a first-order concept with no percept, "the negation of every
zero-th order concept". It is written in Philosophy in his words, with what
a test must show. Nothing is built for it.

## 14. The removal, second part (Claude, 2026-11-26)

*Alec, of §13.4: "The dead code can be removed. Value levels need to be
linked as linear SOM, 0..1. [...] Docs still describe the old lane, so
please update. Negative evidence still exists, but it moves into concept
documentation. After finishing and before pushing (on a branch) we can run
the sweep." Local branch `item1-4`, uncommitted.*

### 14.1 Taken out

- The first Pi's against entries (`SparsePiLayer3.against`, `row_against`,
  `opposed`, the `against` of `append` and of `refresh_members`).
- The against half of a row's code (`BasicPercepts.against`, `against_keys`,
  `follow`; `lanes` and `bank_codes` give nothing on the second lane).
- `WordIdentity.against_atoms`; `held_at`'s `added`; `BasicPercepts.outside`
  and the degree a whole is witnessed outside in an occurrence's what
  (`_occurrence_what` gives the code alone); the bank's `holder` mask; two
  of the six fields of `read_basis` (it is part, whole, and the two place
  factors).
- The Not of order zero (`ConceptualSpace.order_zero_not`). A member
  declared against a concept is an entry below zero in its Sigma.

Kept, and why: the second lane of a percept's value, of an occurrence's
what and of a row's code keeps its place in the tensors and is empty; every
reader of perception takes `[..., 2]`, and concepts' lanes are two by
design. `OrderZero.read_word` is as it was: it reads a signed match on a
path not traced here (`Spaces.py`, the word's concept at its locations).
`Salience.through_the_not` is kept; with nothing against it gives each
reading's greatest occurrence its for lane.

### 14.2 Both, one order up

Alec: "if refinement refers to the BOTH entry of the tetralemma, that is a
conceptual thing, it is not a perceptual thing, so you can move the test up
an order."

Measured first, on the reading lesson's sixteen sentences: on `ffbed4fd5b`
the both that refinement reads was lit in 28 of 30 reads (0.66 at most) and
`refine_over_collected` returned 503 requests; with the first Pi's against
lane gone, 0 of 30 and none. Every one of them had come from a percept read
both, mostly by lying outside a whole.

Built: `ConceptualSpace.both_above`, read by `refinement_field`. A concept
of order zero is both across its entries on basic percepts, one above zero
and one below found together, as `order_zero_both` already read it once the
rows had one lane. A concept above order zero is now also both across the
concepts it reads, where one is read for and another against, an entry
below zero exchanging the two; the greater of that and the measure carried
up from order zero is kept. Certified on a kind over a spoon and a fork
(`test_both_is_read_one_order_up_across_the_concepts_a_concept_reads`); the
ten tests of `test_refine_raise.py` pass unchanged. On the reading lesson
it is still silent: nothing there tells against a concept until a link is
learned below zero.

### 14.3 The levels as a linear self-organizing map

Alec: "linear self-organizing map, right? each hit both moves its own
vector and, to a lesser degree, those of its neighbors. And linked at fixed
0 and 1 endpoints."

Built in `BasicPercepts.learn`, as first written: a hit moved its level to
the running mean of its hits and each neighbour half as far. That broke
five certificates of item 1.6, and the share was set to zero while Alec was
asked. The cause: the alphabet has 256 levels over 255 steps, so most
levels have no hits of their own; the first hit carried a level the whole
way to the value, its neighbours halfway, and at the next presentation the
hit level's cell was half as wide. Five values within 0.4 of a step of
level 76 fell to 76 before one presentation and to 75, 76 and 77 after it.

Alec, shown that: "The fact that the quantization levels of the SOM are
changing is fine, but they should change very slowly." And of two values
of one level being put back as nothing: "I think 'putting back at their
mean' might be a misunderstanding of the algorithm: why are they put back
as nothing, why do their new levels have no row?"

*Why no row.* A level's row exists only once MTM has nominated it on
recurrence (rule 20). The two values had recurred at one level and its row
was nominated; when the neighbours closed in they fell to two other
levels, met for the first time, with no row yet, and the way back reads
only rows. It was a passing state of a map moving too fast, and not a rule
of the algorithm.

*As it stands.* Each hit moves its level `LEVEL_RATE` (1e-4) of the way to
it and the level on each side `NEIGHBOUR_SHARE` (one half) of that; the
first level stays at 0 and the last at 1. A level is therefore not the mean
of what fell to it: it is a quantization level that drifts toward its
data, and a value is put back at its level, within half a step. Two
certificates of item 1.6 said otherwise and are rewritten to that
(`test_a2_learned`: the level moves toward the mean by the rate;
`test_v11_reconstituted_to_the_centroids`: each value comes back within
half a step, two values of one level as one). The other three pass as
they were. The rule is certified in
`test_the_alphabet_learns_as_a_linear_self_organizing_map_with_fixed_ends`,
with a hundred presentations about a level each still falling to it. The
two numbers are Claude's; over very many hits the levels beside a level
that is met still close in on it, which is what such a map does, slowly
enough for rows to be nominated as they go. The XOR gate, whose values are
0 and 1, reads the fixed ends and is unchanged.

Also built, from Claude's first reading of "linked" and not asked for: a
level's row is linked in the Sigma to the rows of the levels beside it, at
zero both ways (`BasicPercepts.level_neighbours`), so that a level found at
a place can come to tell against its neighbours there. It is Alec's to
keep or drop.

### 14.4 Documents

[Architecture](../Architecture.md) (the two-lane paragraph, the first Pi,
the Not of order zero, the concepts of order zero, a scalar, the row's
code), [Logic](../Logic.md) ("Evidence lanes" opens with where each kind
of evidence lives; the Not), the sigma-pi plan (an amendment at its end
naming rules 6, 51 to 53 and 55, the rules' text left as written), and
`OrderZero.py`'s own account. [Philosophy](../Philosophy.md) has the
three sections of this conversation.

### 14.5 Measured

Bounded runner, two workers at 9.6 GiB, 131 files chosen by name, 1,160
tests, 30 minutes: no failure that `ffbed4fd5b` does not have, less four
that passed. That run was before §14.2 and before four more certificates
of the old lane were found in files the names did not reach
(`test_concept_memberships.py`, three; `test_primitive_properties.py`,
one), so a selection by name is not enough and the complete default sweep
is what counts. Certificates rewritten in this part, besides §13.3's:
`test_46_the_code_is_two_halves_of_64_on_two_lanes`,
`test_46_printed_on_the_dictionary`,
`test_47_the_first_pi_is_written_again_when_a_nearer_holder_comes`,
`test_48_on_the_dictionary`, `test_refreshed_pi_preserves_weights_until_a_row_changes`,
`test_the_order_zero_sigma_is_sparse_and_not_penalized`,
`test_rows_reading_each_key_after_every_append`, the reference read of
`test_item17_table.py`, and the fixtures of `test_item17_looks.py`,
`test_item15_performance.py`, `test_item17_sparse_ldu.py`,
`test_live_concepts_from_percepts.py` and `test_word_identity_links.py`.

### 14.6 The levels kept linear and fixed, by default (Alec, 2026-11-26)

Alec: "please add a value to the model parameters to keep the intensities
linear and fixed, so that they map to the range 0..1 in BF16 when
compiled"; and "lets also set that as default, otherwise the memories of
the values will distort over 1 million sentences."

`architecture.intensityLevelsFixed`, true in `data/model.xml`: level k of n
is k / (n - 1) for the life of the model; a hit is counted and moves
nothing. With it false the levels learn as §14.3 describes. So the
self-organizing map is built and certified and is off unless a
configuration asks for it. In bfloat16 the 256 levels are 256 distinct
values in order, 0 and 1 exact
(`test_the_levels_can_be_kept_linear_and_fixed`). The two certificates of
learning set the learned alphabet for themselves.

## 15. What makes a meta-concept (Alec, 2026-11-26; to be evaluated at the 1.4 integration)

> I found out what should be necessary to create a meta-concept. The word
> is followed by the object, entails the object, causes the object, is a
> part of the object. If we also have the reverse for all of those, and the
> object is a part of the word, then the two relations will create an
> equivalence class (since they are equal) and the meta class must be
> formed to contain them. So MTM needs to maintain a promotion from a
> symbol to a concept, but if the relation also takes the opposite shape,
> the concept is lowered to a symbol and a new meta concept is formed to
> hold the equivalence class.

Claude's reading, not decided:

- *One direction promotes.* Where the word is followed by, entails, causes
  and is a part of the object, the object stands above the word: MTM
  promotes it from a symbol to a concept over the word.
- *Both directions equate.* Parthood is antisymmetric: a part of its own
  part is the same thing. So where the object is also a part of the word,
  the two are equal, neither stands above the other, and the promotion is
  undone: the concept is lowered to a symbol beside the word's, and a
  concept one order up is made to hold the two as an equivalence class.
- *What exists.* The second stopping gate already raises a class from
  equalities that are stated: `symbol_equality` counted to `raiseCount`
  makes a parent one order above with the members as its parts
  (`test_a_previously_named_shared_concept_denotes_its_raised_class`), and
  `ConceptualSpace.same_thing` makes one symbol over two concepts said to
  be the same. This would find the equality from the two directions being
  observed, with nothing said.
- *Where the directions come from.* "Is a part of" is a row of a Pi. "Is
  followed by" is what the delayed field of §5.8 gives: the word in the
  field before and the object now, and the reverse on another occasion.
  "Entails" and "causes" are expectation's.

Open:

1. Whether all four relations are needed in both directions, or mutual
   parthood alone, the other three being how it is come to be known.
   Mutual following is also a cycle or a co-occurrence, and mutual causing
   a loop, neither of which is identity taken alone.
2. By degree: each direction is counted on recurrence, so the equality is
   presumably the lesser of the two directions' evidence, and the lowering
   and the raising happen when that passes MTM's count.
3. What is done with the entries the promoted concept had gathered when it
   is lowered.

The two tests deferred with it are `test_81` (expectation restores the
omitted word) and the conditional speech of `test_item17_word_said_back.py`
(§14 and the todo).

### 15.1 The rule, as specified for the integration (Alec, 2026-11-27)

> Add the meta-concept rule to the 1.4 integration notes. we want the word
> to be linked with the object, and the object to be linked with the word
> (presumably by sentence definition, but regardless, at the conceptual
> level).
>
> Then when we see that word is a type of object, and object is a type of
> word, there will be a sorting issue: the resolution of that (two concepts
> that are improper parts of one another) can only be an equivalence class
> over them. So the test of that is word < object AND object < word (at the
> conceptual level, so using M1 relations to link the word and object in
> both directions, which will cause two MTM promotions).

This settles open question 1 above: the test is mutual parthood at the
conceptual level, whatever brings each link. What is to be built:

1. *Both links, at the conceptual level.* The word is linked to the object
   and the object to the word as relations (M1; the shorthand is below),
   one in each direction. A sentence definition is the expected source of
   each link, but the rule does not depend on the source.
2. *Each link promotes.* Each direction, on recurrence, causes its own MTM
   promotion: word < object (the word a type of the object) and
   object < word (the object a type of the word). Two promotions, one per
   direction.
3. *Both together cannot be ordered.* Two concepts that are each an
   improper part of the other cannot be placed one above the other. The
   only resolution is an equivalence class over them: a concept one order
   up whose members are the two, and which holds what the two share.
4. *The test.* `word < object` and `object < word`, both read at M1 at
   the conceptual level, form the class. Either one alone does not.

The shorthand (Alec, 2026-11-27): "M0 = shorthand for idea, LTM0, STM0,
MTM0. M1 = shorthand for relation, LTM1, STM1, MTM1." So an "M1 relation"
is a relation in whichever memory holds it, working, medium-term or
long-term, and not a row of `LTM1` in particular, as this section first
read it. Alec adds that his own use of the terms above was not exact.

Still open: question 2 (by degree, the class presumably formed when the
weaker direction passes MTM's count) and question 3 (what becomes of the
entries each promotion gathered once both are under the class). Today
`architecture.createMetaConcepts` makes a word's meta-concept on its first
reading, with a blank object, whatever is observed; this rule is to replace
that, and the switch is turned off when it is in place. The two deferred
tests (`test_81`, the spoken request) are evaluated with it.

### 15.2 The testpoint (Alec, 2026-11-27)

> Please try adding a testpoint that creates MetaConcepts by word/object
> learning. minimally we need to from concepts of those two classes (e.g
> "Two" as a word and 2 as an intensity). After doing that, we need to link
> the two concepts in the subjects mind; we can do that in LTM by
> conditioning (serial presentation should cause one to be a predictor of
> the other as long as it is relevant, so we would need output error
> penalty). That should give us enough to make two sequences that form a
> tight loop.

`test/test_item14_meta_concept.py`, on the naming model of item 1.6 with
`createMetaConcepts` false, the word `two` and a pixel of intensity 50 steps
(the band of 2). The stages are lettered A to C, since M0 and M1 name the
tiers of memory. Run through `make test` on 2026-11-27:

| Stage | Asks | Measured |
|---|---|---|
| A | the word and the intensity are each a concept of order zero, of two classes, with no relation at M1 | passes: concepts 93 (`word`) and 158 (`value`) |
| B | six rounds of serial presentation each way, each direction with its output error (the word the answer to the intensity, the intensity the answer to the word), leave a relation each way at M1, kept in `LTM1` or on trial in MTM | fails: the intensity as an answer is refused, the intensity is answered with nothing, and M1 holds nothing in either memory |
| C | with both relations written into `LTM1` by the test, the next readings make one class one order up and leave the two at one order | fails: both relations stand (rows 160, 161), both concepts stay at order zero, and no class is made |

What each tier held after stage B's rounds:

| Tier | Before | After |
|---|---|---|
| M0, `LTM0`: ideas kept | 10 | 34 |
| M0: ideas naming the word's concept in a slot | 4 | 16 |
| M0: ideas naming the intensity's concept in a slot | 0 | 0 |
| M0, MTM: ideas staged | 0 | 0 |
| M1, `LTM1`: `word < intensity`, `intensity < word` | none | none |
| M1, MTM: rows on trial holding both (`MTM1`, pair rows) | 0 | 0 |

`STM0` and `STM1` are a sentence's and are not kept between readings, so
they were not read. The same holds where the word and the pixel are given
in one row: nothing at M1.

What the failures say is missing:

- *The ideas are kept, in order, and stop there (M0).* Every reading closes
  an idea into `LTM0`, so the serial presentation is in long-term memory as
  rows in the order met. But nothing joins one row to the next, and an idea
  of the intensity names no concept in its slots (its four slots are
  empty), so there is nothing at M0 by which the word's idea could come to
  predict the intensity's.
- *Nothing is offered at M1.* No relation between the two concepts is put
  on trial in MTM, in either direction, so there is nothing for MTM to
  promote. Expectation learns to predict (`Expectation.ActivationPredictor`)
  but keeps what it learns in its own weights.
- *The intensity cannot yet be an answer in this model.* The model has a
  numeric output in the range 0 to 1 (`OutputSpace.read_field`, a linear
  read of the field; the XOR tests train and test it on the numeric stem),
  and this model has that head too. But where text is read word by word,
  the answer that is scored is text: an intensity given as the word's
  answer is refused ("output trial and supplied answer do not align"). So
  the direction from the intensity to the word has an output error and the
  direction from the word to the intensity has none. An earlier note here
  said that the model has no output of an intensity; that was wrong (Alec:
  "I thought we had numeric output (0..1) and were testing that in the XOR
  test"). Intensity input and intensity output are to come (Alec,
  2026-11-27), and stage B asks for the intensity as an answer.
- *The resolution (stage C).* `LTM1` accepts a relation in each direction,
  and nothing reads the pair as a conflict of order. The class raising that
  exists (`ConceptIndex.index_part_row`) starts from a stated equality with
  a shared side, not from two parts of one another.

Stage B's last assertion (a relation each way, in `LTM1` or on trial in
MTM) is Claude's reading of where the conditioned link is to be found, and
is to be put right when the mechanism is specified.

Stages B and C are left failing, unmarked; `make push` will ask for a
written ok for each.

### 15.3 The literature review (2026-11-27)

Alec asked whether sequence learning in LTM and conceptual order share an
equivalent recursive mechanism, "where the use of symbols allows thought to
replace behavior", and guessed that they do. The review is
[Sequence learning and conceptual order](../../reports/Sequence%20learning%20and%20conceptual%20order.md),
with its six sets of notes under `research_notes/`. It is a reading of the
literature, not a decision, and it marks what it could not verify (the
searches ran out part way through five of the six strands, so 2025 and 2026
are thinly covered). What it says of the two rules:

- *One recursion, two operations.* What follows what is joined into a
  whole (a chunk: parts within wholes); what is met in the same contexts
  is grouped into a kind. Every system in the review that generalises
  alternates the two; a learner that only chunks reproduces what it was
  given.
- *The rule of §15.1 is a standard construction.* A relation that holds in
  both directions resolves into a class, with the order holding among the
  classes (the quotient of a preorder by its symmetric part). It needs the
  relation to be transitive, and applied a second time it does nothing, so
  it sorts one order and does not of itself make the next.
- *What the class means depends on the relation.* Mutual parthood gives
  coincidence, which is the rule as §15.1 has it. Mutual succession gives a
  loop, the mark of a composite. So conditioning in both directions is a
  way to the two relations only if what it leaves is parthood and not
  succession; the review's test of a class is that the two predict, and
  are predicted by, the same others, and that what is taught of one is
  found in the other.
- *A third code.* In monkeys taught numerals, the cells that answer to the
  same number as a numeral and as a count of dots are apart from the code
  of magnitude: the nearest thing found to a meta-concept joins the two
  and replaces neither.
- *The direction that carries.* In children, teaching the naming direction
  (the object, then its word) gives the other direction untaught; the
  reverse seldom does. And the word is first tied to the magnitude, the
  magnitude to the word only later.
- *Symbols.* Thought takes the place of behavior without them (a rat's
  hippocampus runs down the paths before it chooses). Where one mechanism
  for sequence and concept is claimed is in making a mastered sequence a
  thing to be operated on (Piaget), and no experiment found tests it.

## 16. Known defects, fixed on this branch (Claude, 2026-11-26 and 27)

*Alec: "lets fix all known defects"; "zero known defects"; "Please try
fixing or at least diagnosing the 49 failing testpoints". Local branch
`item1-4`, uncommitted. Attribution was by running each failing test on
`ffbed4fd5b`, on both parents of the merge of items 1.5 and 1.6
(`ce2a173370`, `40eef77fad`) and on their base (`ad8fafea92`), and by
bisecting item 1.5's history where that was needed.*

### 16.1 Production defects found and repaired

| Defect | From | Repair |
|---|---|---|
| The first Pi did not tell forms apart: a form's parts code was a point of the table of forms, every coordinate lit, read by a test of sets. `Felix`'s row read 0.77 at Felix and 0.85 at What | `53825210c5` (1.5) | The Pi reads a form as the OR of its parts' codes again (`WordIdentity.LIVE_TABLE_CODES` false); the table keeps its points for nearness |
| Native references were not bound at a sentence's close: an import named `native` hid the local test of a reference | `42ce85fcf3` (1.5) | `ClauseJournal._finish_clause` imports it under another name |
| A word could be nominated onto a row of order zero already taken, where a prepared batch was presented again | `6e6a231323` (1.5) | `BasicModel._lex_embed_stem` refreshes the free rows of a word pool that exists |
| The sentence report dropped words not yet nominated, and then failed on their positions | `6e6a231323` (1.5) | `Assessment.read_sentence` spells each unit from the sentence's bytes |
| A model not yet built raised before the query-phase mask | `ea79693b8d` (1.5) | `_stage_host_surface`, `_present_input_sentence` |
| A word of six parts was refused for needing 32: every unit is laid out to `formLongest` columns | `ea79693b8d` (1.5) | `_stage_fixed_residual_part_capacity` drops unfilled columns; the refusal is for a real part beyond the capacity |
| The answer walk recompiled: one table was sized by the answer slots offered, which vary | `3eee5e1e14`, met since 1.5 | `generate` sizes it by the padded stack |
| A cache keyed on tensor versions was read inside the compiled tiling | `126456080e` (1.5) | `_analysis_property_signature` skips the cache under capture |
| The unit tiling gathered every property at every byte, `[B, bytes, properties]`: gigabytes with 65,536 properties | 1.5 | `_device_unit_tiling` reads tables by byte value and by pair of byte values; equal to the old on 200 random cases |
| The property pulls kept 512 observations for every row, densely, and read every row at each observation: tens of gigabytes at 65,536 rows | `91f7e6085a` (1.5) | `PropertyPulls` keeps histories by seat and reads only the rows a unit holds; equal to the old on 60 random histories |
| A space made with no model failed at reset | 1.5 | `reserve_candidate_trials` |
| A candidate's journals were allocated for every idea store at construction | `a45361a6c0` (1.5) | `IdeaStack` allocates them at the first lease |

With the last three, the tests that build `MM_20M_xor.xml` run at about
4 GiB where they had passed 16 GiB and stopped every sweep.

### 16.2 Tests and fixtures brought up to date

About seventy, each to a change that was made on purpose and named in a
comment beside it: stand-in models given what item 1.5 now reads (the chunk
journal, the parse program, a keyword of `WholePaths.credit`, the serial
word rows); word strings read from `sentence_bytes` and `unit_spans`; the
spatial request as a start half and an extent half; the place's three axes
(item 1.6); an answer taken only from an executed `output(meaning)`; a
repeated grammar rule refused at construction; item 1.4's own certificates
(§13, §14). No assertion was removed. Three restate a claim and are worth
Alec's eye: `test_54bd` (an untaught request arrives above zero, where it
asserted above 0.5), `test_hash_order_producers` (a repeat is refused,
where it was de-duplicated), `test_item4_native` (silence with no
emission; the emission is supplied to the writer and not executed).

### 16.3 Left failing or intermittent, with the decision each needs

| Test | State | Needs |
|---|---|---|
| `test_item17_looks.py::test_32_...` | fails for a prefix pair (`the` in `there`) | at the 1.4 integration: how a look uses a link below zero (Alec, 2026-11-26) |
| `test_item18_expect.py::test_81_...` | fails; carried since before 1.5 | at the 1.4 integration, with the meta-concept (§15) |
| `test_item17_word_said_back.py::test_the_answer_depends_on_the_spoken_request` | fails; conditional speech, deferred in the sigma-pi plan | the same |
| `test_item20_round5_repair.py::test_default_pinned_banks_use_the_declared_word_bound` | 0.293 GiB against a bound of 0.25; 1.5 and 1.6 each fit alone | raise the bound, or trim 1.5's reservations |
| `test_reasoning.py::TestWriteMask::test_partition_isolation` | by seed (7 of 31): `RamsifiedModel.xml` declares `S = swap(S, S)`, which the chooser offers and the parse validation refuses | make the two agree |
| `test_item16_naming.py::test_n7_the_corpus` | by run: the pair tallies overflow on the felt corpus now that words are told apart | more room than 16 times capacity, or fewer pairs kept |
| `test_item18_intuit.py::test_84_...` | failed once in a sweep (intuition read five times), not reproduced | watch |
| `test_training_compile_while.py::test_one_lesson_sentence_trains_with_the_compiled_output_walk` | does not end in 15 minutes alone (8.2 GiB at its peak); left out of the sweep; not measured on main | measure on main, then decide |
| `test_item17_stacks.py::test_seconds_against_an_mlp_layer[mps]` | failed once in the sweep on a GPU hang (`kIOGPUCommandBufferCallbackErrorHang`); passes alone here and on main | none: the machine, not the code |

### 16.4 The complete default sweep (2026-11-27)

One run from the start on the repaired tree, two workers of 9.6 GiB each: 7,807 tests in 67
minutes, 12.4 GiB at the aggregate peak, 7 failing. Four are in the table above (`test_32`,
`test_81`, the spoken request, the pinned banks). One is the GPU hang. The other two pass on main
and were brought on by the set codes (§16.1); each is a certificate that assumed something the
point codes happened to give, and is now restated:

- `test_item17_fragments.py::test_50d_...` counts the words of a sentence read whole. On main
  one word in three is said back correctly (word accuracy 0.333), so adaptive
  omission never starts. With the set codes every word is (1.0), omission starts
  at its rate of one in ten, and a training read sometimes hides a word. The fixture now holds
  omission off (`omission.target = 1`), since these certificates are about the fragment option.
- `test_item20_round6_loop.py::test_parallel_input_...` compares two routes to the same decode.
  The decode is a draw among equals (`FieldReverse.drawn`). A reading that holds `0` and `1`
  equally is a tie under the set codes; the point codes broke it, always toward `0`, by the
  unequal sizes of their rows. The two routes are now compared on the same draw (one seed).

After these two, the sweep's failures are the first four rows of the table and nothing else. The
intermittent rows (`test_partition_isolation`, `test_n7`, `test_84`) passed in this run.

### 16.5 The marks and the gate (Alec, 2026-11-27)

The four tests that fail on some runs (`test_partition_isolation`, `test_n7_the_corpus`, `test_84`,
the MPS timing) carry the new `intermittent` mark, a non-strict xfail; the compiled lesson step is
`slow` (run with `RUN_SLOW=1`; still unmeasured). The four that fail on every run are not marked
("Don't mark them xfail"): they stay failing, and `make push` asks for a written ok for each
([Testing](../Testing.md)). `test/failures_ok.txt` holds Alec's words of 2026-11-26 for three of
them (`test_32`, `test_81`, the spoken request). The pinned banks have none, so `make push` refuses
until the bound is decided or an ok is written.
