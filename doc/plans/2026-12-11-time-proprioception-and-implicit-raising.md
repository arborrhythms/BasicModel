# Time, proprioception and implicit raising

*Specification, 2026-12-11. **Mostly not built.** An Item 1.1 deliverable, to be built in conjunction with [Attention, `look` and `act`](2026-12-10-attention-look-act.md); the sequence between the two is open ([Order of work](#order-of-work)). It records Alec's rulings of 2026-12-11, made during the review of `95c9d23a2b` ([Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md#after-the-review-of-95c9d23a2b-2026-12-11)). The review began with the `.when` stamped on a row of LTM. Removing that stamp needs proprioception, and removing the explicit raising of orders, which read the stamp, needs the candidates refactored.*

Where a form is Claude's proposal and not Alec's ruling, it says so.

## What is built with this spec

These landed in the same change as this document. Everything else here is to build.

| Subject | Built |
| --- | --- |
| LTM rows | No write reuses a row the store holds. Within one WFF a node two clauses share is one row (`Ideas.write_wff`) |
| Forgetting | Runs in Sleep and nowhere else (`Sleep.sleep`, `Forgetting.sleep_pass`). A pass drops a remembered sentence whole: its head with everything under it |
| Mention history | Ordered by the store's row names; no `.when` is decoded (`ReferenceClose.accessible`) |
| The order of an `implies` rule | The order the store wrote its two ends in (`Queries`) |
| The kind of a relation | `Relations.infer_relation_kind` had no caller and is removed |
| The round's choice | Drawn in training at `composeTemperature` (one); evaluation takes the greatest |
| The cost of a round | `operatorCost / attentionBudget` |
| The reading's costs | Counted once whatever the number of trials |
| The review's defects | Listed in [Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md#after-the-review-of-95c9d23a2b-2026-12-11) |

The whole suite was not run on the final tree: Alec stopped it in favour of spot checks until the review is finished. The files each change touched were run and compared with the failures of the baseline `80ff06af06`; none was new. The Inductor run on MPS compiled with no graph break on the tree before the last three changes above.

## Rulings

### LTM

1. **Rows are not reused.** "Deduplication is probably not necessary, and if it is a part of forgetting, it can happen host-side, inter-sentence."
2. **Forgetting happens only during Sleep.**
3. **Forgetting is simple**: "a simple reference count and recency based forgetting in LTM that preserves some maximal number of LTM entries specified in model file".
4. **What is kept at a time is one head.** "'A store of clause trees' is not what is saved at every time step, but a single M0 or M1." Alec's guess of the record: "for every time, the `.when` (if in fact that is useful), a reference count, and an index pointing to the M1 or M0 that is the head of the remember()ed sentence."
5. **There is no cross-linking.** "Dropping that entry should also remove the M0/M1 that it links to, and the descendants of that M1."

As built, 1, 2 and 5 hold. For 3, the most rows a pass leaves is `forgetLowWater` × `ltmCapacity`, and a pass drops only where the store has reached `forgetHighWater`; the ranking is the row's `activity`, which rises at each access and decays at each pass, so it stands for the count and the recency together. For 4, there is no table of one record for each time: the head is itself a row of `Ideas`, what is under it is found through `Relations`, the count of the wholes that hold a part is computed in the pass, and every row carries a `.when`. Whether to store the record of ruling 4 is open.

**Nothing calls Sleep.** No loop of training or serving calls `BasicModel.sleep`. Until a host does, a store that reaches `ltmCapacity` refuses its writes. When Sleep is called is open.

### The `.when`

6. **A concept is opaque.** "`.state` is written at the observation, `.when` should be present and muxed into an opaque concept; nothing should slice or stamp that concept after that, except for state."
7. **The `.when` stored on LTM is a duplicate.** "Unless there is a client of the `.when` stored on LTM, please treat that `.when` as an erroneous duplication of the `.when` that is already blended inside of the concept from the addition of the `.when` to all of its conceptual constituents."

The `.when` of a row is four wires of the row's own vector. The duplication is that the store overwrites them with the tick of the write (`RowTime.write_time` from `Ideas.append_idea` and `_write_point`). Its readers, and the ruling on each:

| Reader | Where | Ruling | State |
| --- | --- | --- | --- |
| A reference's mention history | `ReferenceClose.accessible` | "Needs order only, not `.when`, so just reference LTM via the existing index in the tensor" | Built |
| The order of an `implies` rule | `Queries` | "The implies order is the M1 storage order" | Built |
| The kind of a relation | `Relations.infer_relation_kind` | "May not actually be necessary" | Removed; nothing called it |
| Recall by a time address | `EpisodicMemory.recall` | "Already content-based, since that's where the `.when` exists" | Stands as it is |
| Ages, for the expectation and for Attention | `RowTime.compared`, `how_far_back`; from `Layers._prediction_inputs`, `Language.choose_operation`, `Models` | "Just expose the current time written to the `.when` written to subjective state" | To build: [Proprioception](#proprioception) |
| The stamp of the thought state | `Models._clause_end_state` | "The `.when` inside the concept should be sufficient" | To build |
| Telling two witnesses apart | `PartClosing._distinct_member` | Goes with the explicit raising ([Raising](#raising-is-implicit)) | To build |

To build:

- **`_clause_end_state` stamps nothing.** Today it picks a time (the row's stamp, else the clause's `.when`, else the sentence's tick), writes it into the last four wires of the closed idea, and writes the `.where` of the top chunk before them. Both writes go. The idea is kept as it stands.
- **The store stamps nothing.** `write_time` at a write goes once the ages are read from proprioception. A row then holds the `.when` its idea carried.
- **Check first** what `.when` the loop leaves on the root of a clause. A root with no time reads as "no time" to every reader of it. This is not measured.
- **`ClauseRow`'s `situation` label** reads whether a row has a time. It was not ruled on; it reads the idea's own wires and needs no change if a root carries its time.

A spy on the readers over three training tests of [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md) counted the age read some seventeen thousand times, the mention history about nineteen hundred and the thought-state stamp about a hundred. The age count includes values read from STM.

### Proprioception

8. **The subjective state is a modality.** "Please make sure that state is tracked via a proprioception modality that is a simple record of previous mental state."
9. **What it holds.** "The 16 attention nodes, the now, and what had been state carried on the Model (delegated to STM?) should be a part [of] subjective state."
10. **How it is read.** It is "exposed via a PI that allows collection by basic concepts, just like text and intensity modalities".
11. **Ages come from it.** The expectation and Attention "might read STM, which can have a `.when`", and the age they need comes from the present on the subjective state, "much as attention keeps 16 units of state".

The [Attention specification](2026-12-10-attention-look-act.md#proprioception) already defines proprioception as rows of the first Π that no input feeds, in two kinds: the record of the last round, and Attention's own percepts (`architecture.attentionPercepts`, sixteen proposed). This spec adds to it:

| Added | Meaning |
| --- | --- |
| The now | The present of the clock, in the encoder's own code (`Memory.ModelState.when_code`) |
| The state carried on the model | What today lives on `Memory.ModelState` (the last place attended, the look history, `cognitive_state`) and on the model itself |
| A range of places | Proprioception is a modality in `WhereRegistry`, beside `text`, `numeric`, `scalar`, `scene` and `symbols`; today it has none |

To build (the form is Claude's proposal):

- A range `proprioception` in the registry, with a Π over it, so that basic concepts collect over its rows as they do over the rows of text and intensity.
- One record of the previous mental state, written to that range each step: the record of the last round, Attention's percepts, the now, and the carried state. Each step replaces the last.
- The readers of an age take the now from that record. `RowTime.compared` and `how_far_back` then compare a value's own `.when` with it, as they do today with the model's present; what changes is where the present is read from, so that nothing reaches outside the state.
- An inventory of what is carried on the model and what moves. "Delegated to STM?" is Alec's question and is not answered here.

What the Attention specification says of proprioception holds for the additions: the graph uses them as it will, they are present without a look, they are not part of the sentence, and the writes of the record carry no gradient.

### The cognitive state

12. **Where it is and how it is delayed** (ruled before the review, on the question of what the round reads). "There should be a cognitive state on CS, and it should be delayed before the OA pass (if it was cleared at reset, then that cleared state becomes the cleared delayed version) and by calling cognize (forward) or imagine (reverse)."

Whether the code does this was not verified. The open issue in [todo](../../todo.md), *Residual into Attention*, is the related defect: after a `remember` the round's cognitive state is given the residual as its open field.

### Recall

13. **The operation is `recall`, not `query`.** "Its use in psych literature is established, and it contrasts with the recognition that happens in cognition."
14. **MTM and recall.** "MTM should continue to cache LTM references, but they probably need only be added to MTM when recalled."

As built, an entry of MTM gains an occurrence when a referent is linked during reading (`ReferenceLedger`), not only at a recall. Neither ruling is built. The rename is wide: code, tests and documents.

### Raising is implicit

15. **No operation of the graph is explicit.** "You should take out explicit order raising, all graph operations should be implicit and possibly taught by repeated training (e.g. LTM application)." An order "should be raised on a ladder by the architecture".
16. **Over a Π, by place.** "Raising over a PI is based on concepts that occur in the same place in conceptual space, one order down." It "should be a periodic check that nominates edges based on location", by "the PI candidates that find correlations by within-concept-space multiplies".
17. **Over a Σ, by time.** "Raising over a Sigma is based on symbols that form parts of that sigma. So lots of serial presentation A then B should induce the membership A → B. This will happen naturally as a result of the hierarchy being embedded in time, i.e. every time the recursion loops, time advances." It "can be learned by promotion of a delayed concept which has strong entailments by multiple parts/previous concepts", by "candidates that look for strong membership".
18. **Consolidation teaches.** What is said once is kept in LTM and replayed until "it is learned by the network".

The principles are in [Architecture](../Architecture.md#decided-in-direction-raising-is-implicit-alec-2026-12-11).

**What is explicit today, and goes:**

| Path | Where | Covered by |
| --- | --- | --- |
| A class made when counted witnesses agree ("X is a Y") | `PartClosing.observe_members`, `_admit_member`, `ConceptIndex.index_part_row`, `raiseEvidence` | Σ by time, with consolidation replaying the relation. Y's rung one order above X is the ladder's (`Layers.raise_ladder`), which stays |
| Two symbols taken as the same thing | `same_thing` | Σ by time each way: two entries that give no order |
| An identity or a candidate of MTM minted as a concept | `FamiliarTier.promote_identity`, `promote_candidates` | Π by place, a candidate taking the free row |
| The raise on a stalled reading | `Spaces.maybe_raise_order` | Σ by time: A and A′ both come before the same B |
| Things that occur together | `FamiliarTier` (percept collections, conjunctions) | Π over the field ([What a Π reads](#what-a-π-reads)) |

`alloc.raised`, which these fill, is read at about a dozen places (`Spaces`, `ConceptIndex`, `ConceptHierarchy`, `ConceptLessons`, `ReferenceLedger`, `corpus_lessons`). About forty test files exercise the paths.

**What the two principles do not give by themselves** (Claude's reading):

- **Denial.** Order in time only adds membership. "X is not a Y" needs the against lane of the stored relation replayed by consolidation.
- **Incidental sequence.** Every adjacent pair in a sentence also induces a membership. The penalty on the weights and repetition thin those; what is asserted and what is incidental differ in degree only.
- **Consolidation's source.** `Consolidation.run_on_space` replays the queue the explicit closing fills (`pending_relations`). With that closing gone it must read LTM.
- **Sleep.** Consolidation runs only in Sleep, which nothing calls.

### Candidates

19. **What a candidate is.** "Candidates are parts of the sparse sigmas that are full rows; they exist in that way so that they can detect connection patterns that sparse connections would miss, and promote them. Candidates that find a nice group of inputs are promoted."
20. **How it learns.** "They learn in the context of regular graph processing, their progress is monitored and handled periodically."
21. **What it is in the graph.** "Candidates are concepts in sigma (and symbols in pi), they participate in order to learn, but they are managed and promoted to a sparse receptive field once they find one. And they will participate in the higher orders, at least because the higher orders have candidates with full receptive fields also."

As built (`BasicModel._register_layer_candidate_loss`, `_promote_layer_candidates`, `Layer.forward_candidates`, `promote_candidates`; `candidateNodes` is eight):

| Ruling | As built |
| --- | --- |
| A full row of the layer, taking part in the graph | A computation beside the graph. `forward_candidates` is called by a loss of its own and by consolidation; the layer's forward does not run it |
| Learns from regular processing | Driven once at a sentence's close toward firing on the symbols active there, under a penalty on its weights (`layer.candidates`) |
| Reads what came before (ruling 17) | Reads no delayed concept. What it finds is what is active together at the close |
| Monitored and promoted periodically | Between sentences, a candidate whose four greatest weights hold half its weight becomes a row. This stands |
| At every layer | The candidates of the percepts' Π and of the Σ of order zero are penalized and not driven |

To build:

- A candidate's output is a row of its layer: a concept of a Σ, a symbol of a Π. The layer's forward computes it, and the layer above reads it through its own candidates' full rows.
- The loss `layer.candidates` goes. A candidate learns from the losses that reach the graph.
- A Σ's candidates read the activations one step back as well as the present ones (`delayed_concepts`; `link_delayed_concept` has no caller today).
- The periodic check reads a candidate's weights and promotes it to sparse entries, as now.

### What a Π reads

22. **Both activity and place.** On the Π reading "symbol activations, not coordinates of a conceptual space": "there should be a measure of both; please consider what it would look like to operate on those vectors as weighted by their activity, I think that is the right choice, at all orders."
23. **The field form is to be built.**

As built, the symbols' Π has one input for each concept's row (`Symbols.SymbolTable`): its activation, and not its place.

The field form (Claude's proposal, accepted by ruling 23):

- **The field of an order** is the sum of that order's concept vectors, each weighted by its activity, on each lane.
- **A Π row is a product over the coordinates of the field**, not over concepts.
- **Sameness.** A row with weight on coordinates several concepts share is raised by any one of them.
- **Co-occurrence.** A row with weight on coordinates that different concepts supply needs them all, since a product needs each factor.
- **Width.** A full candidate row is as wide as the conceptual space and not as wide as the count of concepts.

What it needs, none of it checked:

- Coordinates that are not negative at every order, since the Π works in the log domain.
- A bounded sum where several active concepts share a coordinate. A probabilistic OR is proposed.
- Acceptance that two active concepts in different places blend: a row cannot tell one concept at both coordinates from two concepts, one at each.
- New symbol rows. The Π's width changes from the count of concepts to the width of the space, so rows and checkpoints of the present form do not carry over.

The alternative not taken tests each concept's vector against the row's cone and sums the matches by activity. It keeps concepts apart, costs concepts × dimensions for a row, and gives sameness only.

### Attention and the round

These were ruled in the same review. The first three are built.

24. **Every choice is probabilistic.** "There is no explore/exploit any more. Every operator choice is probabilistic depending on temperature." The round explores "with non-0 temperature" and exploits "with a zero value".
25. **The cost of a round** is its share of the budget.
26. **The expectation's cost.** "If expectation is done within the `look()`, which seems appropriate, then that cost is fine (but it should teach and not discourage attending)." As built the expectation's cost does not enter the credit of a clause.
27. **Operators and spaces are percepts.** "Please confirm operators and spaces are returned as percepts, since they are useful information for cognition." They are not, today: a look that lands on a delimiter leaves the field unchanged and names no concept. This is ruling 11 of the [Attention specification](2026-12-10-attention-look-act.md) and is built there.
28. **The chooser is called Attention.** Ruling 1 of the Attention specification.

## Order of work

Alec: "All of this should be added in conjunction with the Attention changes, then, in 1.1, although I don't know in what sequence." A proposed sequence (Claude's), against the steps of the [Attention specification](2026-12-10-attention-look-act.md#order-of-work):

1. **The thought state stamps nothing.** Measure the `.when` on a clause's root first. Depends on nothing else.
2. **Proprioception's range and record**, with Attention step 3 (the record of the last round): the range in the registry, its Π, the now and the carried state. Attention's percepts join at Attention step 4.
3. **Ages from proprioception; the store stamps nothing.** After step 2.
4. **Candidates take part in the graph**, with the delayed activations as input to a Σ's.
5. **The field form of the Π.** With or after step 4, since the Π's candidates change width.
6. **Consolidation reads LTM, and Sleep is called.** Before step 7.
7. **The explicit raising is removed**, with `raiseEvidence`, `alloc.raised` and their tests. After steps 4 to 6, or nothing above order zero forms.
8. **`query` becomes `recall`;** MTM takes an LTM reference at a recall.

Each step leaves the suite passing, with no fixed seed, no skipped test and no loosened tolerance.

## Acceptance checks

1. No write to `Ideas` changes the `.when` wires of the idea it is given.
2. `_clause_end_state` leaves the closed idea's wires as it found them.
3. The expectation and Attention give the same ages as before step 3 on a fixed reading, read from the record.
4. The proprioception range is in `WhereRegistry`, shares no place with another range, and a basic concept can hold an entry on its rows.
5. A candidate's output is among its layer's outputs, and a loss on the layer above moves its weights with `layer.candidates` absent.
6. A then B, presented repeatedly, leaves an entry of B on A's delayed column, and B then A does not leave the same one.
7. Two concepts that share coordinates raise one Π row singly; a row over coordinates two concepts supply is raised only by both.
8. With the explicit paths removed, a class said in sentences and replayed in Sleep is read by `wholes`.
9. LTM is the same before and after every boundary that is not a Sleep (built: `test_forgetting.py::test_nothing_but_sleep_forgets`).
10. A pass leaves no idea whose whole it dropped (built: `test_item11_state_and_wff.py::test_forgetting_drops_a_remembered_sentence_whole`).

## Open

- When Sleep is called, and by what.
- Whether the record of ruling 4 is stored.
- What `.when` a clause's root carries.
- What of the model's carried state moves, and whether to STM.
- Whether the cognitive state is delayed as ruling 12 says.
- The items left open by the review: whether a compiled run persists a WFF; the trial's index written onto STM before selection; ordinary recall over a WFF untested; no gradient for a row with no clause; the thirteen failures by order.
- The whole suite on the final tree.

## Documents to change when this is built

[Architecture](../Architecture.md) (the counted raise, the candidates, the Π above order zero, `Ideas` rows and their time), [STM](../STM.md), [Params](../Params.md) (`raiseEvidence`, `candidateNodes`, the forgetting settings), [Glossary](../Glossary.md), [Testing](../Testing.md), the [Attention specification](2026-12-10-attention-look-act.md#proprioception), and [todo](../../todo.md).
