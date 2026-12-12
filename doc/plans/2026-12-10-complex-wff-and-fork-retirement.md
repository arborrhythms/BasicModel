# Complex WFFs: joining clauses, and retiring the sentence fork

*Specification, 2026-12-10. All three steps are built (2026-12-11: [step 1](#step-1-as-built), [steps 2 and 3](#steps-2-and-3-as-built)). It gives the contract for a row that holds several clauses, `S₁ AND S₂ AND S₃`, and the order in which the separate explore and exploit passes are removed ([ModelLoop](../ModelLoop.md#one-loop-and-complex-wffs); [STM spec](2026-12-09-stm-cognition-and-bind.md#where-the-code-differs-now), item 3). Function names are those of `main` at `c819f5b6db`.*

## Decisions

1. **No new operator.** `remember` is the operator that joins. Each call adds the clause at the root to the row's WFF. The word "and" between two clauses is read as two calls.
2. **The WFF is a set of whole clauses.** It has no intension of its own. Nothing is computed from the clauses' vectors to stand for them, so nothing is pooled.
3. **A clause is stored as its tree.** One vector does not keep its operands; the tree does.
4. **`remember` leaves STM untouched.** Later clauses can then reuse what the first one built.
5. **No state label.** The `state_code` path added in `b3baaa827f` is removed.
6. **The fork goes in two steps.** First the default becomes one reading per row; then the fork and its parameter are deleted. Trials of thought and output, which reuse the reading, stay.

## The contract of `remember`

By signature, in the notation of [ModelLoop](../ModelLoop.md#tree-rules), with `W` the row's WFF:

```
W = remember(W, I1)
```

`W` is not a node of STM and no compose rule reads it. It is empty when the row opens.

| | |
| --- | --- |
| **Reads** | The root of STM and the tree under it. |
| **Requires** | A root; that the root is closed; that the root has not been remembered as it stands; room in the row's records. |
| **Writes** | One clause record. STM and the field are unchanged. |
| **When a requirement fails** | Nothing is written, and the round is charged as any operator whose precondition fails. |

- **Closed.** A root that still waits for an operand is not a clause. Nothing else leaves a root open: a delimiter is read by a look and is never a node of the tree, so a root cannot hold one.
- **Remembered as it stands.** Each node of STM carries one flag, set on the root by `remember`. Every rule that makes a root makes a new node, whose flag is clear. A second `remember` on the same root therefore adds nothing, and a root rebuilt from the same parts is a new clause.
- **Unordered and without repeats.** The WFF is a set. The order of the calls carries no meaning.

### Why `remember` must leave STM untouched

As built, `remember` removes the root with what is under it (`STMChunks.dequeue`). Only sibling chunks survive. The parts a second reading would reuse are inside the tree that was just removed: for "I saw the man with the telescope" they are "the man" and "with the telescope".

Left in place, the tree can be taken apart by the reverse rules and put together another way, each step one round:

| Round | Operator | STM |
| --- | --- | --- |
| 1 | `remember` | [[saw [the man]] [with the telescope]], recorded as S₁ |
| 2 | reverse rule | [saw [the man]], [with the telescope] |
| 3 | reverse rule | saw, [the man], [with the telescope] |
| 4 | rule | saw, [[the man] [with the telescope]] |
| 5 | rule | [saw [[the man] [with the telescope]]] |
| 6 | `remember` | recorded as S₂ |

A tree is moved, never copied, so taking S₁ apart destroys it in STM. The record therefore holds the tree, taken at the time of the call.

### The clause record

One record per call, in the per-sentence buffer the loop already carries (`rem_carry`), which now holds for each clause:

| Field | Shape | Content |
| --- | --- | --- |
| Nodes | `[B, K, N, D]` | The intension of every node under the root |
| Children | `[B, K, N, 2]` | Each node's left and right child, or none |
| Rule | `[B, K, N]` | The rule that made each node |
| Order, evidence | `[B, K, N]`, `[B, K, N, 2]` | As STM holds them |
| Place and time | As STM holds them | Each leaf's source `.where` and `.when` |
| Valid | `[B, K]` | Whether the record is in use |

`K` is the capacity in clauses, sized by STM capacity as now. `N` is the number of nodes STM can hold. The record is a copy of the fields `STMChunks` holds for those nodes. Whatever `.state` the looks wrote is already in the intensions; no field is added for it.

## The WFF in LTM

At sentence close the winning records are written to LTM, as they are now, but as trees.

| Thing | Row |
| --- | --- |
| Each node of each clause | One new row of `Ideas` (`append_idea`). No row the store already holds is reused |
| Each child of each node | One row of `Relations`, part to whole, with the child's position |
| The WFF | One tree: the sentence a row remembered, however complex. LTM joins nothing (Alec, 2026-12-11). A sentence that holds several sentences joins them in STM by an operator (`conjunction`, `disjunction`, `not` in `data/complete.grammar`) before it is remembered |
| Each clause of the WFF | A node of that tree, under the operator that joined it |

- **Shared parts.** STM is a tree, with one parent per node. LTM is a graph: within one WFF, a node two clauses share is one row with two wholes. "The man" in S₁ and in S₂ of one sentence is the same idea. Across sentences nothing is shared: what is said twice is held twice (Alec, 2026-12-11). If rows are ever merged, that belongs to forgetting, on the host and between sentences.
- **Ordered operands.** "Alec helped Bea" and "Bea helped Alec" are two roots over different trees. Who helped whom is read from each clause's own relations. `append_relation(part, whole, ...)` has no argument for position today; one is needed, since two children exchanged at one node are otherwise the same pair of rows.
- **The WFF's row replaces the event label.** Clauses are grouped now by `source_event_id`, a key held beside the store. Grouping by relation keeps the WFF in the graph, where a query can follow it.
- **One clause.** A row with one clause writes that clause and no join. "Alec typed" is stored as it is today.

### Reading a WFF back

No operator is added. `query` matches by content against clause rows and brings the best to STM, as it does for any idea.

| Question | How it is answered |
| --- | --- |
| "Did someone help?" | Every clause matches. They agree. |
| "Who helped Bea?" | The clause whose tree has Bea in the helped position matches best. Its other operand is the answer. |
| "Who had the telescope?" | Two clauses match, with different answers. Both are returned with their evidence; `measure` decides, or leaves both standing. |
| "What else was said of this?" | Within the sentence's tree, by `operands_of` and the relations of `parts`. |

A read may match on `.state` only as it matches on place and time: as part of what the clause's concepts carry ([State attention](2026-12-10-open-state-attention.md)).

## What the row is charged

With `F` the open-attention field, `D(S)` the field a clause decodes to, and both in two lanes:

```
cover_k = max(D(S₁), …, D(S_k))        lane by lane; cover_0 = 0
ℓ_k     = mean((cover_k − F)²)
```

- **The row pays `ℓ_K`**, the loss of the whole WFF, once.
- **A row that remembers nothing pays `ℓ_0`.** Otherwise the cheapest course is never to remember.
- **A clause earns its place by what it adds.** Its gain is `ℓ_{k−1} − ℓ_k`, against the cost of the rounds that built it.

The cover is used for the charge alone. It is never stored and never stands for the WFF.

| | As built | To be |
| --- | --- | --- |
| Join of the decoded fields | Sum | Greatest, lane by lane |
| What is charged | The mean of `ℓ_1 … ℓ_K` | `ℓ_K` |
| A row with no clause | Nothing | `ℓ_0` |

- **Sum against greatest.** Two clauses that share a part both decode it. Summed, the shared part is counted twice and overshoots the field, so sharing is penalised. Under the greatest it is counted once.
- **Greatest on both lanes.** A clause may assert evidence against something. Two clauses that contradict each other then light both lanes of a concept, and the conflict stays visible for `measure`.
- **A limit worth knowing.** Two readings that light the same concepts decode to the same field, and the second adds nothing. A second reading is kept only where the field itself holds something the first leaves out. That is the intended test of "the field supports both", and it means role order alone will not earn a second clause unless concepts above order zero carry it.

## What the loop reads

After each `remember` the attention network reads the residual in place of the open field:

```
residual_k = max(F − cover_k, 0)        lane by lane
```

This is what turns the next look toward what the WFF has not yet accounted for. A second clause then differs from the first because the input differs, without a sampled departure. `done` becomes worth choosing when no residual is worth a round.

## Credit without the fork

The fork exists to give discrete choices a comparison: the cost of the row with one choice changed, less the cost of the row as read. `SentenceCredit.score_function` turns that difference into a gradient on the choice.

A row with several clauses carries its own comparisons. The WFF before a clause and the WFF after it differ by exactly the choices of the rounds between the two calls:

```
ΔC_k = (ℓ_k − ℓ_{k−1}) + cost of the rounds of segment k
```

Every choice in segment `k` is credited with `ΔC_k`, through the same `score_function`: the WFF before the clause is the path kept, and the WFF after it is the departure. The first clause is compared with the empty WFF.

This covers the choices of reading. It does not cover the choices of thought and output after the last clause, which have no pair inside the row. They keep their trials, which reuse the reading and need no fork (until output `act()` inside the loop replaces separate output trials).

- **Part-of-sentence credit (Alec, 2026-12-11):** Beyond sequential `ℓ_k − ℓ_{k−1}`, a multi-clause WFF `S₁ AND … AND S_K` lets us evaluate parts of the same sentence against the open-attention field `F` directly — for example, leave-one-clause-out `cover_{-k} = max_{j ≠ k} D(S_j)` with counterfactual delta `ℓ_K − ℓ(cover_{-k}, F)` (plus sub-clause ablations of a clause's own parts) and a running/batch baseline when `K = 0` so early `done` without `remember` does not receive zero gradient. Because each clause `S_k` already decodes to `D(S_k)`, computing `cover_{-k}` vs. `cover_K` requires no second pass or fork and replicates the counterfactual gradient differential across explore derivations within one complex sentence.

## Retiring `SentenceFork`

`Models.py` reads each row once, then again for each of `explorePaths` departures, replaying the reading from a saved round (`SentenceFork`), and keeps the cheaper path (`SentenceCredit.path_comparison`). With `architecture.singlePassExplore` on, departures are confined to thought and output, the reading is reused, and the fork is never started.

| Step | Change | Gate |
| --- | --- | --- |
| 1 | Clause records as trees; `remember` leaves STM untouched; the cover, `ℓ_0`, `ℓ_K` and the residual; the LTM writer with the WFF row. Passes unchanged. | The acceptance checks below. |
| 2 | Credit by clause pairs. `singlePassExplore` on by default. | Lessons that now pass with the fork still pass: the echo lessons, word learning from grammar, and exploration coverage. |
| 3 | Delete the fork. | The whole suite. |

Step 3 removes:

- `bin/SentenceFork.py`.
- In `Models.py`: the second reading in `compose` (`exploit is not None`), `fork_choices`, `reading_flags`, the `fork.*` calls, and the selection among readings for the unit delay.
- In `SentenceCredit.departure`: the walks `attention`, `compose` and `bind`, and `close_round`. `thought` and `output` remain.
- `architecture.singlePassExplore`, from `data/model.xml`, `data/model.xsd` and `Models.py`. One reading is then the only mode.
- The two-regime sampling/temperature split (`composeTemperature = 0` greedy main pass vs. `masked_action` departure-only `explorationTemperature` / `explorationFraction` in `Language.select_logits` and `data/model.xml`), replaced by single-pass training sampling (gentler temperature / small uniform floor scaled to multi-clause length with `1/q(a)` correction when `q ≠ p`, greedy `argmax` in `eval`).
- Cross-pass explore/exploit selection and exposure weighting in `SentenceCredit.py` (`costs_and_winner`, `path_comparison`, `describe_comparison`, `reader_weights`, `reader_costs`, `expectation_costs`, `credit_schedule`), plus cross-pass `WalkTrials` / `explorePaths` once `act()` inside the single loop replaces separate thought/output walks.
- The references to the fork in `bin/Language.py`.
- The tests of the fork itself. Nine test files name `SentenceFork` and twelve name `singlePassExplore`; each is to be read and either rewritten for the one loop or removed with the design.

With one reading pass, `explorePaths` remains only while thought and output still run separate post-reading trials.

**Risk.** Credit by segment gives every choice in a segment the same difference, where a single departure isolates one choice. The estimate is noisier. Step 2 is separate so that this is measured while the fork still exists to compare against.

## Removing the state label

`b3baaa827f` added a label for readings, which Alec ruled out on 2026-12-10: there is one `.state`, the pair attention writes, and no label names a reading.

| Remove | Where |
| --- | --- |
| `state_code`, `dedup_state` arguments | `ValueOps.remember_to_ltm`, `Memory.append_idea` |
| `_state_codes`, `_dedup_state_row` | `Memory` |
| `ComplexWFF.states`, `measure_in_state`, `query_across_states` | `ValueOps` |
| `rows_for_source_event` as the grouping of a WFF | `Memory`; replaced by the WFF's row |
| `test_joint_state_complex_wff_preserves_correlations_and_recovers_reading` | Replaced by the checks below |

No label is kept beside the store, and no write looks for a row to reuse.

## Acceptance checks

- **One sentence in a row.** A row calls `remember` once: after it `remember` is closed, and the writer refuses a second clause (`NotImplementedError`). The path of several `remember`s in a row is stubbed out.
- **One clause, no WFF row.** A row with one `remember` writes what it writes today.
- **STM untouched.** After `remember`, STM holds exactly the nodes it held before.
- **No repeat.** A second `remember` on the same root writes nothing and is charged as a failed precondition. A root rebuilt from the same parts writes a second clause.
- **Shared part.** "I saw the man with the telescope", remembered under both attachments by the six rounds above, gives one row for "the man" with two wholes.
- **Ordered operands.** "Alec helped Bea" and "Bea helped Alec" give two roots. A query for who helped Bea returns Alec from the first and nothing from the second.
- **Agreement.** A query that every clause answers alike returns one answer.
- **Disagreement.** A query the clauses answer differently returns both, each with its clause's evidence.
- **Sharing is not penalised.** For two clauses with a common part, `ℓ_2` under the greatest is at or below `ℓ_2` under the sum.
- **Nothing is free.** A row that remembers nothing is charged `ℓ_0`.
- **Residual.** After a clause that covers the field, the residual is zero and `done` is the cheapest choice.
- **No label.** No row of LTM carries a state code, and two ideas with the same content are one row.
- **After step 3.** No source file names `SentenceFork` or `singlePassExplore`.

## Not examined

- **An open delimiter.** An earlier text of this specification refused a root that holds one. No root can: `STMChunks` has no node for a delimiter, and the [Attention specification](2026-12-10-attention-look-act.md) leaves a delimiter as percepts like any other input.
- **The trials of thought and output** (`WalkTrials`, `LookForecast.ForecastTrial`). They are assumed to stand as they are once the reading is fixed. That follows from the single-pass branch in `Models.py`, which reuses the first reading, and was not traced further.
- **Speaking a WFF.** Generation from several clauses is left to `query` and `act`, one clause at a time, and is not specified here.
- **The size of the record.** `K × N × D` per row may be too large at the run's batch size. If so, the alternative is to write each node to MTM's temporary concept table at `remember` and keep references.

## Step 1 as built

Built 2026-12-11. The checks are in `test/test_item11_state_and_wff.py`.

| Part | Where | Note |
| --- | --- | --- |
| The flag | `STMChunks.REMEMBERED` (field 23), `remembered`, `mark_remembered` | Set on the root alone. A node is cleared when it is allocated, so a root rebuilt from the same parts is new. |
| A closed root | `STMChunks.closed`, `SentenceAttends.open_cues` | False where a node at or under the root holds an operator and no operand, or is a `pending` application that no `compound` holds beside its operand. |
| The record | `STMChunks.clause`; the carry in `SentenceAttends` | `K` is `stmCapacity` and `N` is `stmNodes`. Each `remember` copies the nodes, children, operator, order, evidence, place and time at and under the root. |
| `remember` | `SentenceAttends`, the tree round | Requires a closed root that is not remembered and room in the records. A call that fails is counted with the round's failed operators. STM is not changed apart from the flag. |
| The cover | `ValueOps.remember_clause`, `clause_field`, `cover_loss`, `residual_field` | `D(S)` is the decoded value of each concept: evidence for it where positive, against it where negative. |
| The charge | `Models.py`, `memory.remember_reconstruction` | `ℓ_K` once for each row present, which is `ℓ_0` where nothing was remembered. |
| The residual | `Attends._choose_round` | After a `remember` the round's cognitive state is given the residual as its open field. The [Attention specification](2026-12-10-attention-look-act.md), written later, removes the open field from that network's inputs; when it is built the residual leaves with it. |
| The writer | `Memory.Ideas.write_wff`, with `operands_of`, `places_of` | A second writer beside the close's |
| Position | `Relations.position`; `append_relation(..., position=)` | 0 unordered, 1 the first operand, 2 the second. A checkpoint of before positions loads as unordered. |
| The label | Removed | `state_code`, `dedup_state`, `_state_codes`, `_dedup_state_row`, `ComplexWFF`, `measure_in_state`, `query_across_states`, `remember_to_ltm`. `append_meaning(by_content=True)` finds a row by content. |

`Ideas.row_by_content` is a read that leaves out a row's time, which the store stamps at the write. No write uses it: the earlier reuse of a row found by content is removed, here and in `append_meaning`.

Kept: `source_event_id` and its readers on `Ideas`. They hold the common source of the readings `comprehend_superposition` writes (item 1.25), where evidence is counted once. The sentence close no longer groups a WFF by them.

## Steps 2 and 3 as built

Built 2026-12-11. Each row is read once; there is no other mode.

| Part | Where | Note |
| --- | --- | --- |
| Credit by clause pairs | `Attends.clause_credit`, `SentenceCredit.segment_score_function`; registered in `Models.py` as `output.clause_score_function` | `ΔC_k = (ℓ_k − ℓ_{k−1}) + (operatorCost / attentionBudget) × the rounds of segment k` (`Language.round_cost`). A round drew what it took from its own policy, so its correction is one over the chance it gave that choice: the gradient is `ΔC_k ∇ log p`. Every round of the segment that had more than one choice is credited with it. Rounds after the last `remember` have no pair and get none. The cost of a round is the flat `operatorCost`, not the cost of the operator the round took. |
| The departure | `SentenceCredit.departure`, `WALKS = ('thought', 'output')` | A trial departs at one round of thought or of output and reuses the reading. `explorePaths` is the number of trials. |
| Removed with the fork | `bin/SentenceFork.py`; in `Models.py` the second reading, the saved rounds in the loop's carry, the forced slot and its credit (`output.compose_score_function`, `expectation.bind_score_function`, `output.close_score_function`); in `WholePaths.credit` the term `attention.outcome`; in `SentenceAttends` the replay of a reading from a saved round and its checkpoints; `Language.derive_pair` and the second derivation of `derive`; the option of the occurrence selector that departs from a recorded look | |
| The parameter | Removed | `architecture.singlePassExplore` is gone from `data/model.xml`, `data/model.xsd` and `Models.py`. A configuration that still names it fails the schema. |

Removed after review (2026-12-11): the column of proposals in the look history and in `Reading`, which nothing read, and `SentenceCompose.fork_perception`, which nothing called.

Left in place, and not used by any reading:

- `masked_action` on `choose_operation` and on the operation layer's `forward`, with the layer's eligible departures (`_distinct_departures`). No reading passes one. They go with the sampling split listed under [Retiring `SentenceFork`](#retiring-sentencefork), whose other half the thought walk still uses through `select_logits`.
- `ReferenceClose.preview(departure=)`. The close always passes `-1`; the departure it names is the one `finish_thought_bind` still takes in a trial of thought.

Open in the credit:

- **The draw and its correction.** In training a round of the loop draws its choice at `composeTemperature` (`ComposeRounds.choose`), which `data/model.xml` sets to one; evaluation takes the greatest, and so does every other caller of `choose_look`. The round keeps one over the chance its draw gave what it took, and its credit is scaled by that: at temperature one the term is `ΔC_k ∇log p`. A round that drew nothing, at temperature zero or under a supplied reading, is no sample and is not credited (Gemini's review of `cef902b276`). No uniform floor is mixed into the draw. A row with no clause pays `ℓ₀` and has no segment, so an early `done` receives no gradient from this term; the baseline proposed for it is not built.
- **The reading's costs count once.** A trial copies the reading's terms. `WholePaths.objectives` charges them with the reading alone, at weight one, whatever the number of trials; the credit of the reading's rounds is charged once under either owner (`chooser`, or `compose_policy` with `separateChooser`). Before the review these summed to two (the two readings of the fork each weighed one), so the reading's ordinary costs now weigh half of what they did against the answer's. The expectation cost does not enter `ΔC_k`: it trains the forecast and does not charge the look.
- **The cost of a round** is its share of the budget, `operatorCost / attentionBudget` (Alec, 2026-12-11): a row that spends its whole budget pays `operatorCost` once.

## After the review of `95c9d23a2b` (2026-12-11)

Codex reviewed `95c9d23a2b` and Alec ruled on the open points the same day. What was found, and what was done:

| Finding | Held? | Done |
| --- | --- | --- |
| The close read the loss history as the validity mask | Yes. Step 2 added two columns to the record and the close still unpacked it from the end | The record is read by its named places (`SentenceAttends.staged_clauses`), which refuses a record cut elsewhere |
| A repeated operand interrupted a write | Yes | One relation holds both places (`Relations.position` reads 3; `Ideas.places_of`) |
| The round's choice was never drawn | Yes | Drawn in training at `composeTemperature`, now one |
| The correction | Correct for a drawn choice | Scaled by the chance of the draw |
| Shared reading terms weighed two; the round credit scaled with the trials under `separateChooser` | Yes | Counted once |
| Only the first row of a content was compared; evidence lost on reuse | Yes | Moot: no row is reused (Alec) |
| A zero vector read as a WFF | No longer arises: no row stands for a WFF apart from its tree |
| A full store dropped the write though reuse would fit | Yes | The writer counts what it needs and writes nothing where it does not fit; the model counts refusals in `_wff_writes_refused` |
| An unfinished cue passed the closed check | Yes | `STMChunks.closed` takes the grammar's `pending` and `compound` operators |
| A unary operator is no part of an idea's identity | True, and as specified: `Ideas` holds no operator | Not changed |

Since no row is reused, the store fills with trees, and every node of a tree is an endpoint of a relation. The forgetting pass used to keep every such row, so a store of clause trees forgot nothing. It now forgets by remembered sentence: the head, the idea no whole holds, goes with everything under it, the least active head first and then the older (`Forgetting.forget`; [Params](../Params.md#ltm-forgetting-architecture)). The most rows it leaves is `forgetLowWater` × `ltmCapacity`, both in the model file. LTM forgets in Sleep and nowhere else (`BasicModel.sleep`; Alec, 2026-12-11): the passes at document and epoch boundaries and before a serving write are removed, with `forgetMinInterval` and `forgetAtEpoch`. Sleep runs before every save (`BasicModel.save_weights`).

Gemini's review of `cef902b276` found three more, fixed: a node of two-lane evidence is two rows and the pass could drop one, so the against row is now a part of its for row, by a relation of against evidence alone (`Ideas.write_wff`, `is_wff`); a round that drew nothing was credited by its policy's chance; and the close wrote every WFF at trust one, where it now writes at the row's own (`_commit_sentence`).

**One sentence, one remember (Alec, 2026-12-11).** "There is something wrong if you are letting LTM join nodes. Let's just stub out the multiple `remember()` path, and accept an arbitrarily complex sentence (which may include multiple S just as an English sentence does)." As built: the loop's clause records hold one clause (`rem_cap = 1` in `SentenceAttends`), `Ideas.write_wff` writes one tree and refuses a second, and the row with no `.what`, `is_wff`, `wff_of` and `clauses_of` are removed. The sections above that describe several clauses under one WFF's row, the cover as the greatest of several clauses, and credit by clause pairs describe the design this replaced. Credit is now `(ℓ_1 − ℓ_0)` with the rounds up to the `remember`; a row that remembered nothing is given its `ℓ_0` less the batch's mean loss, with its rounds (`Attends.clause_credit`). Leave-one-clause-out credit has nothing to leave out and is not built.

Not done, and open:

- **Compiled runs.** The close stages a row's clauses only in eager execution, and `_commit_sentence` returns early while compiling. This was so before this work for every write of the close. Whether a compiled run persists a WFF was not measured.
- **The trial's index on STM.** `Models.py` still writes each path's ordinal into the STM state column before selection (item 1.25). With one reading the paths differ only after the reading.
- **Queries.** The tests of [reading a WFF back](#reading-a-wff-back) supply the clause rows to a reader in the test. That an ordinary `query` follows a WFF's relations, merges agreeing answers or returns conflicting ones is not tested.
- **The time on a row, and proprioception** (Alec, 2026-12-11; the full record and what is to build are in [Time, proprioception and implicit raising](2026-12-11-time-proprioception-and-implicit-raising.md)). A row's `.when` is four wires of its own vector, which the store overwrites with the tick of the write. Alec rules that no reader needs that stamp:
  - *Mention history* needs order and no time. Done: `ReferenceClose.accessible` places an event at the latest mention whose row the store named at or before the event's (`Ideas` names its rows in the order it writes them).
  - *Ages* for the expectation and for attention are to come from the present, written to the subjective state, and not from a stamp on a row. Not built.
  - *The thought state* is to take the `.when` already inside the concept. Not built.
  - *Proprioception.* The subjective state is to be one record of the previous mental state, a modality of its own with a range of places and a Pi, so that basic concepts collect over it as they do over text and intensity. It holds the attention state (the sixteen units the [Attention specification](2026-12-10-attention-look-act.md) proposes as `attentionPercepts`), the now, and the state now carried on the model. Today these are apart: `Memory.ModelState` on STM holds the clock (`when_time`, `when_code`), the last place attended, the look history and `cognitive_state`; the model holds the rest; and `WhereRegistry` has ranges for text, numeric, scalar, scene and symbols and none for the model's own state. Not built.
  - *The order of an `implies` rule* is the order the store wrote its two ends in. Done (`Queries`).
  - *Recall by a time address* matches the `.when` inside the idea and stays as it is.
  - *The kind of a relation* was classified by `Relations.infer_relation_kind`, which nothing called. Removed.
  - *Raising an order on evidence* (`PartClosing.observe_members`, `raiseEvidence`) still tells two tokenless witnesses apart by their `.where` and `.when`. Alec rules that an order is raised on a ladder by the architecture and not explicitly; the explicit raising is not yet removed.
  - The store's overwrite of the `.when` at a write stands until the ages and the thought state are moved.
- **Delimiters as percepts.** A look that lands on a delimiter (a space, an operator sign) still leaves the field unchanged and names no concept. The [Attention specification](2026-12-10-attention-look-act.md) returns its percepts like any other look; that is not built.
- **The thirteen failures by order.** The receipts in [Testing](../Testing.md) show they also fail on the baseline in a smaller run. That shows overlap, not cause: the worker order and random state were not kept.
