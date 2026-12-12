# Time, proprioception and implicit raising

*Specification, 2026-12-11. **Steps 1–8 and the `ModelState` proprioception fold-in are integrated on `main`.** An Item 1.1 deliverable, built alongside [Attention, `look` and `act`](2026-12-10-attention-look-act.md); integration receipts and follow-up verification live in [todo](../../todo.md). It records Alec's rulings of 2026-12-11, made during the review of `95c9d23a2b` ([Complex WFFs and fork retirement](2026-12-10-complex-wff-and-fork-retirement.md#after-the-review-of-95c9d23a2b-2026-12-11)). The review began with the `.when` stamped on a row of LTM. Removing that stamp needs proprioception, and removing the explicit raising of orders, which read the stamp, needs the candidates refactored.*

## Build status (2026-12-12)

| Area | Status | Landed in |
| --- | --- | --- |
| Steps 1–3: no LTM `.when` stamp, `_clause_end_state` stamps nothing, age readers migrated, Sleep-only forgetting & pre-save Sleep | **Integrated** | `b1543c9236`–`fb15594289`; `4D` expectation input settled (Alec, 2026-12-12) |
| Proprioception modality (`WhereRegistry` `'proprioception'`, `now`, `attentionPercepts`, order-zero Σ `proprioceptive_input`, the carried state) | **Integrated** | `Proprioception.CarriedState` (**C1**, `f890c81bc6`) |
| Step 4: candidates take part in the graph + delayed activations | **Integrated** | **X13** (`e908edf1c2`) |
| Step 5: field form of Π | **Integrated** | **X14** (`13f2a47b50`) |
| Step 6–7: Sleep LTM consolidation & explicit-raising removal | **Integrated** | **C3** (`1ae52e44d7`) |
| Step 8: `query` → `recall` rename + MTM recall caching | **Integrated** | **X12** (`cf8d08087d`) |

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
2. **Forgetting happens only during Sleep.** Run Sleep before saving the model so that the saved model includes the result.
3. **Forgetting is simple**: "a simple reference count and recency based forgetting in LTM that preserves some maximal number of LTM entries specified in model file".
4. **What is kept at a time is one head.** "'A store of clause trees' is not what is saved at every time step, but a single M0 or M1." Alec's guess of the record: "for every time, the `.when` (if in fact that is useful), a reference count, and an index pointing to the M1 or M0 that is the head of the remember()ed sentence."
5. **There is no cross-linking.** "Dropping that entry should also remove the M0/M1 that it links to, and the descendants of that M1."

As built, 1, 2 and 5 hold. For 3, the most rows a pass leaves is `forgetLowWater` × `ltmCapacity`, and a pass drops only where the store has reached `forgetHighWater`; the ranking is the row's `activity`, which rises at each access and decays at each pass, so it stands for the count and the recency together. For 4, there is no table of one record for each time: the head is itself a row of `Ideas`, what is under it is found through `Relations`, the count of the wholes that hold a part is computed in the pass, and every row carries a `.when`. Whether to store the record of ruling 4 is open.

**Sleep runs before a save** (`BasicModel.save_weights`; built). Between two saves a store that reaches `ltmCapacity` refuses its writes. What MTM holds of LTM is kept by the pass (`Forgetting.sleep_pass`).

### The `.when`

6. **A concept is opaque.** Write `.when` as a field on each percept at creation and mux it into the concept. Gradients may subsequently modify that representation. Every consumer uses the composed intension as a whole, including when its percepts span several times. No consumer demuxes a concept to recover an age. The existing ruling on `.state` still applies.
7. **The `.when` stored on LTM is a duplicate.** "Unless there is a client of the `.when` stored on LTM, please treat that `.when` as an erroneous duplication of the `.when` that is already blended inside of the concept from the addition of the `.when` to all of its conceptual constituents."

The `.when` of a row is four wires of the row's own vector. The duplication was that the store overwrote them with the tick of the write (`RowTime.write_time` from `Ideas.append_idea` and `_write_point`); the store writes none now, and `write_time`, `read_time` and `present_stamp` are removed. The readers of the stamp, and the ruling on each:

| Reader | Where | Ruling | State |
| --- | --- | --- | --- |
| A reference's mention history | `ReferenceClose.accessible` | "Needs order only, not `.when`, so just reference LTM via the existing index in the tensor" | Built |
| The order of an `implies` rule | `Queries` | "The implies order is the M1 storage order" | Built |
| The kind of a relation | `Relations.infer_relation_kind` | "May not actually be necessary" | Removed; nothing called it |
| Recall by a time address | `Memory.recall_intension(..., when=...)` | Match a temporal cue through the whole intension | Built: `recall_intension`, `EpisodicMemory.query` and `ThoughtLTMCapability.query` take no `when`, and the time column of the top of STM is no address of a recall (`EpisodicMemory.stm_address` gives its place alone); the time a cue holds is among the wires of the inner product |
| Temporal context for expectation and Attention | `RowTime.compared`, `how_far_back` and their callers | Read the present from proprioception and use the whole intension | Built: both are removed with the Metal kernel under them (`MetalNumerics.clock_code`). The thought chooser, generation, the answer's read (`Attention`'s `score_keys` is gone), grammar's legality and its reference bank, the held concept of a `bind` and the mixer's bind read take the whole intension. The expectation predictor reads whole keys and a whole context and has no input of time beside them: its four wires of age are removed, and a checkpoint that had them loads without (`SymbolExpectation._prediction_inputs`, `ActivationPredictor`). The present is supplied by nothing but proprioception's record |
| The stamp of the thought state | `Models._clause_end_state` | "The `.when` inside the concept should be sufficient" | Built: the close writes no time or place over the idea it keeps |
| Telling two witnesses apart | `PartClosing._distinct_member` | Goes with the explicit raising ([Raising](#raising-is-implicit)) | To build |

To build:

- **`_clause_end_state` stamps nothing** (built). It used to pick a time (the row's stamp, else the clause's `.when`, else the sentence's tick), write it into the last four wires of the closed idea, and write the `.where` of the top chunk before them. Both writes are gone, and the kept idea is the clause's point and not the stored row. The node's own time column in STM keeps the clause's `.when`.
- **A root often holds no time of its own** (measured over 109 closes of the loop, MTM and forgetting tests: 65 roots with an empty time band, which the stamp had been filling). The words of those fixtures carry no `symbol_when`. Where a percept is given a time it reaches the root through the head at each compose (`Language`, the `percept_band`). The stored row holds no stamp either, so such a root is stored with an empty time band. Measured again per leaf (two runs of five test files, 136 leaves at the close): every leaf that holds content holds its time, in its wires and in its time column alike; the 11 leaves without one hold nothing at all (an empty node, as of a sentence written as silence). An earlier count of 52 untimed leaves in 114 did not reproduce and is withdrawn.
- **The store stamps nothing** (built). No idea write puts a time over the row (`Ideas._write_point`, `LongTermMemory._write_point`, `GroundedSequence.record`). A delayed write stores the intension it was given (`test_store_stamps_nothing.py`). `Ideas.row_by_content` compares the whole row. A tick wanted for what is not learned (the `when` of an MTM entry at a recall or a thought's write) is the present's (`RowTime.present_tick`) and is not decoded from the row.
- **Trace composition.** Follow a clause built from percepts observed at different times. Compare the whole root before and after close and storage.
- **Audit `ClauseRow.situation`** (built). `ClauseRows.part_row` typed an occurrence a `situation` where its row's time wires were not all zero, which under the stamp was every row of a store with a clock. An occurrence the store holds is now a situation by being one, in a store whose ideas have time wires at all (`when_start`); no time wire is inspected. `spatial` still tests the row's `.where` wires.

A spy on the readers over three training tests of [Complex WFFs](2026-12-10-complex-wff-and-fork-retirement.md) counted the age read some seventeen thousand times, the mention history about nineteen hundred and the thought-state stamp about a hundred. The age count includes values read from STM.

### Proprioception

8. **The subjective state is a modality.** "Please make sure that state is tracked via a proprioception modality that is a simple record of previous mental state."
9. **What it holds.** "The 16 attention nodes, the now, and what had been state carried on the Model (delegated to STM?) should be a part [of] subjective state."
10. **How it is read.** It is "exposed via a PI that allows collection by basic concepts, just like text and intensity modalities".
11. **The present comes from proprioception.** Attention and expectation use that record alongside the composed intension. Temporal information in the concept remains learned and may have no single age.

The [Attention specification](2026-12-10-attention-look-act.md#proprioception) already defines proprioception as rows of the first Π that no input feeds, in two kinds: the record of the last round, and Attention's own percepts (`architecture.attentionPercepts`, sixteen proposed). This spec adds to it:

| Added | Meaning |
| --- | --- |
| The now | The present of the clock, in the encoder's own code (`Memory.ModelState.when_code`) |
| The state carried on the model | The last place attended, the look history, `cognitive_state` and the sentence roots, owned by [`Proprioception.CarriedState`](../../bin/Proprioception.py) (`stm.proprioception`); the record gives the last place attended and the last stroke in the where code, and the look history in two values |
| A range of places | Proprioception is a modality in `WhereRegistry`, beside `text`, `numeric`, `scalar`, `scene` and `symbols` |

To build (the form is Claude's proposal):

- **The range may change the codes of existing checkpoints** (Alec, 2026-12-11: "the range should be allowed to update existing checkpoints").
- **`architecture.useProprioception`**, true in the model file, "so that attention can read it" (Alec). Built as the switch of the record, which Attention, `look` and `act` read on the shared encoding.
- A range `proprioception` in the registry, with a Π over it, so that basic concepts collect over its rows as they do over the rows of text and intensity.
- One record of the previous mental state, written to that range each step: the record of the last round, Attention's percepts, the now, and the carried state. Each step replaces the last. Built: `Proprioception.last_round` composes it (`Proprioception.rows`: the operators, the loop's rows, `now`, `where`, `stroke`, and the two rows of the look history), on 256 seats.
- Expose the current clock on the proprioceptive record (built: the `now` rows of `Proprioception.last_round`). `RowTime.compared` is removed: no temporal coordinate is taken out of or replaced in a concept presented to Attention or expectation.
- An inventory of what is carried on the model and what moves. Built: `Proprioception.CarriedState`, which STM holds beside its clock, owns the last place attended, the look history, the cognitive state the last sentence's looks left and the sentence roots; `look` has no place input of its own and `act` none for its last stroke, both read the record's rows. The clock (`when_time`, `when_code`) and the looks' costs stay on `Memory.ModelState`, and the record exposes the clock as `now`.

What the Attention specification says of proprioception holds for the additions: the graph uses them as it will, they are present without a look, they are not part of the sentence, and the writes of the record carry no gradient.

### The cognitive state

12. **Where it is and how it is delayed** (ruled before the review, on the question of what the round reads). "There should be a cognitive state on CS, and it should be delayed before the OA pass (if it was cleared at reset, then that cleared state becomes the cleared delayed version) and by calling cognize (forward) or imagine (reverse)."

The code does this (verified 2026-12-11). The conceptual space keeps the field and what it was one step back (`ConceptualSpace._concept_delay_current`, `_concept_delay_previous`, `_concept_delay_opening`). An opening moves the last opening's field one step back before the open pass composes (`_step_concepts_at_opening`), so a field cleared at a reset is the cleared one step back; each look moves it again. `test_item14_unit_delay.py` holds the checks (`test_openings_are_compared_with_openings`, `test_a_hard_reset_clears_what_is_one_step_back`, `test_a_hard_reset_clears_the_opening_and_the_trace`). The open issue in [todo](../../todo.md), *Residual into Attention*, is the related defect: after a `remember` the round's cognitive state is given the residual as its open field.

### Recall

13. **The operation is `recall`, not `query`.** "Its use in psych literature is established, and it contrasts with the recognition that happens in cognition."
14. **MTM and recall.** "MTM should continue to cache LTM references, but they probably need only be added to MTM when recalled."

MTM refers to LTM and CognitiveState by index. Reading an indexed value makes no further choice of referent. MTM need not know the layout of either structure. A successful `recall` that pushes a row caches its LTM reference. Indices survive sentence close. Sleep retains LTM entries while MTM holds their indices, including explicit bindings and events on alternative timelines. Once MTM releases the last reference, ordinary forgetting can reclaim the entry. A lookup by itself concludes nothing.

### Raising is implicit

15. **No operation of the graph is explicit.** "You should take out explicit order raising, all graph operations should be implicit and possibly taught by repeated training (e.g. LTM application)." An order "should be raised on a ladder by the architecture".
16. **Over a Π, by place.** "Raising over a PI is based on concepts that occur in the same place in conceptual space, one order down." It "should be a periodic check that nominates edges based on location", by "the PI candidates that find correlations by within-concept-space multiplies".
17. **Over a Σ, by time.** "Raising over a Sigma is based on symbols that form parts of that sigma. So lots of serial presentation A then B should induce the membership A → B. This will happen naturally as a result of the hierarchy being embedded in time, i.e. every time the recursion loops, time advances." It "can be learned by promotion of a delayed concept which has strong entailments by multiple parts/previous concepts", by "candidates that look for strong membership".
18. **Consolidation teaches.** What is said once is kept in LTM and replayed until "it is learned by the network".

The principles are in [Architecture](../Architecture.md#decided-in-direction-raising-is-implicit-alec-2026-12-11).

**Explicit paths retired in Steps 6–7**

| Path | Where | Covered by |
| --- | --- | --- |
| A class made when counted witnesses agree ("X is a Y") | `PartClosing.observe_members`, `_admit_member`, `ConceptIndex.index_part_row`, `raiseEvidence` | Σ by time, with consolidation replaying the relation. Y's rung one order above X is the ladder's (`Layers.raise_ladder`), which stays |
| Two symbols taken as the same thing | `same_thing` | Σ by time each way: two entries that give no order |
| An identity or a candidate of MTM minted as a concept | `FamiliarTier.promote_identity`, `promote_candidates` | Π by place, a candidate taking the free row |
| The raise on a stalled reading | `Spaces.maybe_raise_order` | Σ by time: A and A′ both come before the same B |
| Things that occur together | `FamiliarTier` (percept collections, conjunctions) | Π over the field ([What a Π reads](#what-a-π-reads)) |

Class readers use seated order, membership and declared class roles. Checkpoints no longer write `alloc.raised`. Binding may reuse a known identity. A count of repeated mentions cannot create one.

**What the two principles do not give by themselves** (Claude's reading):

- **Denial.** Order in time only adds membership. "X is not a Y" needs the against lane of the stored relation replayed by consolidation.
- **Incidental sequence.** Every adjacent pair in a sentence also induces a membership. The penalty on the weights and repetition thin those; what is asserted and what is incidental differ in degree only.
- **Consolidation's source.** `Consolidation.run_on_space` reads live LTM relations during pre-save Sleep. A positioned operand takes evidence from its parent, including the parent's paired against row. The pairing link itself contributes no membership. An idea without an explicit referent must have a unique positive match at its own order. Replay combines repeated evidence by taking the maximum on each lane independently, then updates the corresponding Σ reads. The standalone queue remains available for maintenance without LTM.
- **Sleep.** The save path must run Sleep, including consolidation, before serializing the model.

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

Requirements checked by `test/test_item11_field_pi.py` and `test/test_layer_implicit_candidates.py`

- Coordinates that are not negative at every order, since the Π works in the log domain.
- A bounded sum where several active concepts share a coordinate. A probabilistic OR is proposed.
- Acceptance that two active concepts in different places blend: a row cannot tell one concept at both coordinates from two concepts, one at each.
- New symbol rows. The Π's width changes from the count of concepts to the width of the space, so rows and checkpoints of the present form do not carry over.

#### Production read and migration (X14)

In the version 4 conceptual store, `store.field_pi[k]` holds the learned
products over source order `k`. At a higher rung the read uses the selected
inventory addresses per stream, clamps the codes and evidence to [0, 1],
and pools independently by order, place and lane. Candidate feedback uses
the same code coordinates. The result supplies both ordinary and candidate
Σ inputs. The bias and the delayed columns keep their original meanings.

A candidate has one exponent per conceptual coordinate. Promotion keeps
up to four concentrated coordinates in a free symbol slot of the same order.
The slot is local to the block. Add the block start to get its Σ column.
The `coordinates` and `exponents` tensors never contain concept addresses.
For Sleep, reuse the ordinary rung read when replaying a scene. Applying
`symbol_table.pi` alone only follows the explicit membership graph.

Stated principals and reversible coverage remain addressable. Unpromoted
slots retain their stated reads. A pre-field checkpoint starts with no
promoted coordinate products and zero candidate feedback. Its old address
candidates cannot be converted exactly, even at equal widths. Resume with
fresh optimizer state for the changed parameters. New checkpoints retain
coordinate indices, exponents, candidate weights and gains under distinct
per-order keys.

The alternative not taken tests each concept's vector against the row's cone and sums the matches by activity. It keeps concepts apart, costs concepts × dimensions for a row, and gives sameness only.

### Attention and the round

These were ruled in the same review. The first three are built.

24. **Every choice is probabilistic.** "There is no explore/exploit any more. Every operator choice is probabilistic depending on temperature." The round explores "with non-0 temperature" and exploits "with a zero value".
25. **The cost of a round** is its share of the budget.
26. **The expectation's cost.** "If expectation is done within the `look()`, which seems appropriate, then that cost is fine (but it should teach and not discourage attending)." As built the expectation's cost does not enter the credit of a clause.
27. **Operators and spaces are percepts.** "Please confirm operators and spaces are returned as percepts, since they are useful information for cognition." They are not, today: a look that lands on a delimiter leaves the field unchanged and names no concept. This is ruling 11 of the [Attention specification](2026-12-10-attention-look-act.md) and is built there.
28. **The chooser is called Attention.** Ruling 1 of the Attention specification.

### Rulings after the review of `d7ff5fff64` (Alec, 2026-12-11)

29. **A join in LTM is a relation.** "We used to have references in LTM to join 'he said that she said that X', and they will just be relations (M1) that span other M1 and M0. That means LTM independence and that all STM that make it into LTM are at least WFF (although they may be meaningless)." Built: LTM joins nothing. "AND, OR, NOT all seem to be operations that act on sentences and return sentences" (Alec; `conjunction`, `disjunction` and `not` in `data/complete.grammar`, which Alec names `negate()`: no operator of that name exists), so a sentence of several sentences is joined in STM and remembered as one tree. `Ideas.write_wff` writes one tree and refuses a second clause; a row remembers once. The row with no `.what`, `is_wff`, `wff_of` and `clauses_of` are gone.
30. **A round that drew nothing is not credited.** "It is not an exploration, so it is an expression of what we know, instead of being a trial to learn from." The estimator is the likelihood ratio with an importance weight, `∇p(a) ΔC / q(a)` (`SentenceCredit.segment_score_function`), and it is unbiased only under coverage: the policy that drew the choice gives a chance to every choice the trained policy can make. A greedy or supplied choice was drawn from no such policy. Coverage is Sutton and Barto's term (*Reinforcement Learning: An Introduction*, second edition, section 5.5, read in a draft copy); the application to a greedy or supplied round is Claude's inference from it. Checked further against the literature (2026-12-11, read by a research agent; what was read is noted with each):
    - *The estimator is the standard one.* Schulman, Heess, Weber and Abbeel, [Gradient Estimation Using Stochastic Computation Graphs](https://arxiv.org/abs/1506.05254) (2015; full text), give the score-function estimator and a surrogate of the chance of the choice over its chance at the draw, held constant, times the cost downstream. Degris, White and Sutton, [Off-Policy Actor-Critic](https://arxiv.org/abs/1205.4839) (2012; pages 1 to 4), give the same form for a draw from another policy.
    - *A greedy round gets no score term.* The same paper sums score terms over stochastic nodes only. Rennie and others, [Self-critical Sequence Training](https://arxiv.org/abs/1612.00563) (2017; full text), use the greedy decode as a baseline only.
    - *A supplied round gets no score term, and teaches nothing by it.* Ranzato and others, [Sequence Level Training with Recurrent Neural Networks](https://arxiv.org/abs/1511.06732) (2016; pages 1 to 8), train the forced steps by cross-entropy and only the sampled steps by REINFORCE. A supplied choice is learned only if a likelihood term is added for it; none is today.
    - **Open, and a risk: the credit of a round is short-sighted.** A round in segment `k` is credited with `ΔC_k` alone. The estimator of the same paper credits a choice with every cost downstream of it: here the loss after the last clause less the loss before segment `k`, with the rounds from segment `k` on. `ΔC_k` alone is unbiased only where a clause cannot change the loss differences or the rounds of later clauses, which does not hold for a cover that accumulates. With one `remember` in a row there is one segment, so the short sight no longer arises among clauses; the rounds after the `remember` are still uncredited.
31. **Attention reads proprioception through the field.** "Attention reads the field, and proprioception now contributes to that field." No direct input to Attention is added for it. Built: the record (`Proprioception.last_round`, `architecture.useProprioception`) takes 256 reserved rows of the cognitive state after the concepts' and the binding seats (`CognitiveState.with_proprioception`), each round's record replacing the last, in the compiled loop as in the eager one. Attention's trunk reads those rows one value each through `RequestRead.proprio_proj`, which starts at zero, so a network at its start scores as one without them. Not built: a range of places for the rows and a Π over them, so no concept collects over them yet and nothing but the trunk reads them.
32. **`everything()` and `nothing()` are operators on the conceptual state.** "Percept activations are recorded there. Presumably the conceptual state is also what is set by attention, even though it might use the extension of a single concept to do so." The open look is then `everything()` on the percepts, with what they entail. Built on Alec's later ruling that percept activation belongs in the `CognitiveState`: each occurrence has a row there, `CognitiveState.everything()` and `nothing()` light them, and the open look reads what `everything()` lit, with no request and no `open` branch ([attention, look and act](2026-12-10-attention-look-act.md)). The methods of the same names on `SymbolField`, which set the candidates a noun may take, stand as they were.
33. **Every basic concept carries its `.when`.** Verified at the close: no leaf with content lacks one (see the measure under [The `.when`](#the-when)). The roots found with an empty time band are not traced to a cause.
34. **`WholePaths` and `WalkTrials` both go.** "We don't have two readings, we have one large WFF with potentially many clauses." This extends the [fork retirement](2026-12-10-complex-wff-and-fork-retirement.md), which had kept the trials of thought and output. Not built.

## Order of work

Alec: "All of this should be added in conjunction with the Attention changes, then, in 1.1, although I don't know in what sequence." A proposed sequence (Claude's), against the steps of the [Attention specification](2026-12-10-attention-look-act.md#order-of-work):

1. **The thought state stamps nothing.** Trace the whole clause root through close.
2. **Proprioception's range and record**, with Attention step 3 (the record of the last round): the range in the registry, its Π, the now and the carried state. Attention's percepts join at Attention step 4.
3. **Expose the present through proprioception and migrate readers to whole intensions.** Remove the store stamp. After step 2. Built, but for `PartClosing._distinct_member`, which goes with step 7.
4. **Candidates take part in the graph**, with the delayed activations as input to a Σ's.
5. **The field form of the Π.** With or after step 4, since the Π's candidates change width.
6. **Consolidation reads LTM during pre-save Sleep.** Before step 7.
7. **The explicit raising is removed**, with `raiseEvidence`, `alloc.raised` and their tests. After steps 4 to 6, or nothing above order zero forms.
8. **`query` becomes `recall`;** MTM takes an LTM reference at a recall.

Each step leaves the suite passing, with no fixed seed, no skipped test and no loosened tolerance.

## Acceptance checks

1. Delaying an idea write leaves the stored intension identical to the intension supplied at the write (built: `test_store_stamps_nothing.py::test_a_delayed_write_stores_the_intension_it_was_given`).
2. `_clause_end_state` leaves the closed idea's wires as it found them (built: `test_clause_scope.py::test_the_close_leaves_the_closed_idea_as_it_found_it`).
3. Compose a clause from percepts created at different times and delay its write. Verify creation sets each percept’s time, then exercise Attention, expectation and recall with concept time-band access disabled. They consume the composed intension without requiring a scalar age.
4. The proprioception range is in `WhereRegistry`, shares no place with another range, and a basic concept can hold an entry on its rows.
5. A candidate's output is among its layer's outputs, and a loss on the layer above moves its weights with `layer.candidates` absent.
6. A then B, presented repeatedly, leaves an entry of B on A's delayed column, and B then A does not leave the same one.
7. Two concepts that share coordinates raise one Π row singly; a row over coordinates two concepts supply is raised only by both.
8. With the explicit paths removed, a class said in sentences and replayed in Sleep is read by `wholes`.
9. Eviction happens only in Sleep. Save a model with eligible rows, reload it and verify the saved state includes the effects of pre-save Sleep (built: `test_forgetting.py::test_save_sleeps_first_and_the_reloaded_model_holds_the_result`, `test_nothing_but_sleep_forgets`).
10. A pass leaves no idea whose whole it dropped (built: `test_item11_state_and_wff.py::test_forgetting_drops_a_remembered_sentence_whole`).

## Open

- Whether the record of ruling 4 is stored.
- What of the model's carried state moves, and whether to STM.
- The items left open by the review: whether a compiled run persists a WFF; the trial's index written onto STM before selection; ordinary recall over a WFF untested; no gradient for a row with no clause; the thirteen failures by order.
- The whole suite on the final tree.

## Documents to change when this is built

[Architecture](../Architecture.md) (the counted raise, the candidates, the Π above order zero, `Ideas` rows and their time), [STM](../STM.md), [Params](../Params.md) (`raiseEvidence`, `candidateNodes`, the forgetting settings), [Glossary](../Glossary.md), [Testing](../Testing.md), the [Attention specification](2026-12-10-attention-look-act.md#proprioception), and [todo](../../todo.md).

## Review notes for Gemini on main `220910533`

**Time and recall — steps 1 to 3 and 8.** Trace delayed writes and a clause composed from two observation times. The [current comparator](../../bin/RowTime.py) slices the idea, and [intension recall](../../bin/Memory.py) scores an optional four-wire time address separately. Migrate both paths and exercise them through ordinary Attention and recall. Update the `query` spelling in [ModelLoop](../ModelLoop.md) with step 8 and retain its “concludes nothing” contract.

**Proprioception and Attention — one shared interface.** Give the Attention and modality implementers the same two-round trace. Specify what the first round sees after reset, when the current clock becomes visible, and which round supplied the previous action and the 16 Attention values. Include two batch rows with only one attending. Reading the record twice should expose the same observation. Trace the first cognition call after `remember` separately to distinguish the carried cognitive field in ruling 12 from the reconstruction residual. These checks can proceed alongside the time trace.

**Implicit raising — steps 4 to 7.** Split candidate participation and LTM rehearsal into independent assignments. Join them before retiring the explicit raise. For participation, follow a candidate through an ordinary upper-layer loss, promotion and a checkpoint round trip. For rehearsal, start from a saved sentence after reload with an empty pending queue. Compare repeated A–B with B–A, and an affirmed membership with its denial. Check the result through `wholes` with the explicit path disabled. For the field Π, add a control in which one concept supplies the same weighted field as two concepts together. Their Π outputs must agree on the same lane. Check 7 can establish sensitivity to jointly supplied coordinates only when each individual input lacks a required coordinate. Decide the coordinate encoding and how existing Π checkpoints load before changing row width.

**Sleep and retention — steps 6 and 8.** [The existing test](../../test/test_forgetting.py) calls Sleep directly. Add a save/reload integration test with one evictable head and another referenced by MTM. Verify that eviction is reflected in the saved model and the retained reference resolves to the same head and descendants after compaction. [sleep_pass](../../bin/Forgetting.py) already gathers retained occurrences from working memory.
