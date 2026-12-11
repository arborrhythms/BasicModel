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

- **Closed.** A root that still waits for an operand, or holds an open delimiter, is not a clause.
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
| Each node of each clause | One row of `Ideas` (`append_idea`), found by content if it is already there |
| Each child of each node | One row of `Relations`, part to whole, with the child's position |
| The WFF | One row of `Ideas` with no `.what`, at the sentence's place and tick |
| Each clause of the WFF | One row of `Relations`, the clause's root to the WFF's row, with no position |

- **Shared parts.** STM is a tree, with one parent per node. LTM is a graph: a node found by content is one row with two wholes. "The man" in S₁ and in S₂ is the same idea.
- **Ordered operands.** "Alec helped Bea" and "Bea helped Alec" are two roots over different trees. Who helped whom is read from each clause's own relations. `append_relation(part, whole, ...)` has no argument for position today; one is needed, since two children exchanged at one node are otherwise the same pair of rows.
- **The WFF's row replaces the event label.** Clauses are grouped now by `source_event_id`, a key held beside the store. Grouping by relation keeps the WFF in the graph, where a query can follow it.
- **One clause.** A row with one clause writes that clause and no WFF row. "Alec typed" is stored as it is today.

### Reading a WFF back

No operator is added. `query` matches by content against clause rows and brings the best to STM, as it does for any idea.

| Question | How it is answered |
| --- | --- |
| "Did someone help?" | Every clause matches. They agree. |
| "Who helped Bea?" | The clause whose tree has Bea in the helped position matches best. Its other operand is the answer. |
| "Who had the telescope?" | Two clauses match, with different answers. Both are returned with their evidence; `measure` decides, or leaves both standing. |
| "What else was said of this?" | From a clause, follow its relation to the WFF's row and back to the other clauses. |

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

An idea is found by its content alone.

## Acceptance checks

- **Two clauses, one WFF.** A row that calls `remember` on two closed roots writes two clause roots, one WFF row, and two relations from the roots to it.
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

- **An open delimiter in `STMChunks`.** No field that shows one was found, so the closed-root check does not look for it ([as built](#step-1-as-built)).
- **The trials of thought and output** (`WalkTrials`, `LookForecast.ForecastTrial`). They are assumed to stand as they are once the reading is fixed. That follows from the single-pass branch in `Models.py`, which reuses the first reading, and was not traced further.
- **Speaking a WFF.** Generation from several clauses is left to `query` and `act`, one clause at a time, and is not specified here.
- **The size of the record.** `K × N × D` per row may be too large at the run's batch size. If so, the alternative is to write each node to MTM's temporary concept table at `remember` and keep references.

## Step 1 as built

Built 2026-12-11. The checks are in `test/test_item11_state_and_wff.py`.

| Part | Where | Note |
| --- | --- | --- |
| The flag | `STMChunks.REMEMBERED` (field 23), `remembered`, `mark_remembered` | Set on the root alone. A node is cleared when it is allocated, so a root rebuilt from the same parts is new. |
| A closed root | `STMChunks.closed` | False where a node at or under the root holds an operator and no operand. An open delimiter is not looked for. |
| The record | `STMChunks.clause`; the carry in `SentenceAttends` | `K` is `stmCapacity` and `N` is `stmNodes`. Each `remember` copies the nodes, children, operator, order, evidence, place and time at and under the root. |
| `remember` | `SentenceAttends`, the tree round | Requires a closed root that is not remembered and room in the records. A call that fails is counted with the round's failed operators. STM is not changed apart from the flag. |
| The cover | `ValueOps.remember_clause`, `clause_field`, `cover_loss`, `residual_field` | `D(S)` is the decoded value of each concept: evidence for it where positive, against it where negative. |
| The charge | `Models.py`, `memory.remember_reconstruction` | `ℓ_K` once for each row present, which is `ℓ_0` where nothing was remembered. |
| The residual | `Attends._choose_round` | After a `remember` the round's cognitive state is given the residual as its open field. The [Attention specification](2026-12-10-attention-look-act.md), written later, removes the open field from that network's inputs; when it is built the residual leaves with it. |
| The writer | `Memory.Ideas.write_wff`, with `wff_of`, `clauses_of`, `operands_of`, `is_wff` | A second writer beside the close path's own. A node is found by content only where its parts there are the same. The WFF's row holds its time and no place. |
| Position | `Relations.position`; `append_relation(..., position=)` | 0 unordered, 1 the first operand, 2 the second. A checkpoint of before positions loads as unordered. |
| The label | Removed | `state_code`, `dedup_state`, `_state_codes`, `_dedup_state_row`, `ComplexWFF`, `measure_in_state`, `query_across_states`, `remember_to_ltm`. `append_meaning(by_content=True)` finds a row by content. |

A row is found by its content without its time: the store stamps the tick of the write on a row, so the same content written at two ticks is one row (`Ideas.row_by_content`).

Kept: `source_event_id` and its readers on `Ideas`. They hold the common source of the readings `comprehend_superposition` writes (item 1.25), where evidence is counted once. The sentence close no longer groups a WFF by them.

## Steps 2 and 3 as built

Built 2026-12-11. Each row is read once; there is no other mode.

| Part | Where | Note |
| --- | --- | --- |
| Credit by clause pairs | `Attends.clause_credit`, `SentenceCredit.segment_score_function`; registered in `Models.py` as `output.clause_score_function` | `ΔC_k = (ℓ_k − ℓ_{k−1}) + operatorCost × the rounds of segment k`. A round drew what it took from its own policy, so its correction is one over the chance it gave that choice: the gradient is `ΔC_k ∇ log p`. Every round of the segment that had more than one choice is credited with it. Rounds after the last `remember` have no pair and get none. The cost of a round is the flat `operatorCost`, not the cost of the operator the round took. |
| The departure | `SentenceCredit.departure`, `WALKS = ('thought', 'output')` | A trial departs at one round of thought or of output and reuses the reading. `explorePaths` is the number of trials. |
| Removed with the fork | `bin/SentenceFork.py`; in `Models.py` the second reading, the saved rounds in the loop's carry, the forced slot and its credit (`output.compose_score_function`, `expectation.bind_score_function`, `output.close_score_function`); in `WholePaths.credit` the term `attention.outcome`; in `SentenceAttends` the replay of a reading from a saved round and its checkpoints; `Language.derive_pair` and the second derivation of `derive`; the option of the occurrence selector that departs from a recorded look | |
| The parameter | Removed | `architecture.singlePassExplore` is gone from `data/model.xml`, `data/model.xsd` and `Models.py`. A configuration that still names it fails the schema. |

Left in place, and not used by any reading:

- The `proposals` column of the look history and the `proposal` column of the round history. Nothing writes a value other than zero to either. They are part of the loop's carry, and the [Attention specification](2026-12-10-attention-look-act.md) rebuilds that history.
- `masked_action` on `choose_operation` and on the operation layer's `forward`. No reading passes one. `select_logits` keeps its own, which the thought walk uses.
- `SentenceCompose.fork_perception`, which had no caller before this work either.
- `ReferenceClose.preview(departure=)`. The close always passes `-1`.

Open in the credit:

- **The correction is the builder's reading.** This specification does not give the scale of a round's credit. As built it is one over the chance the round gave its own choice, which makes the term `ΔC_k ∇log p`. It is correct only when the round drew its choice from that policy.
- **The main pass is greedy.** With `composeTemperature = 0` a round takes its greatest logit and draws nothing, so the term above is a log-probability gradient on choices that were not sampled. Sampling each round, with a `1/q` correction where the sampling differs from the policy, is listed under [Retiring `SentenceFork`](#retiring-sentencefork) and is not built.
- **A possible double count, not verified.** Each trial's registry copies the reading's terms. `WholePaths.objectives` may then count the reading's expectation cost once for the reading and once for each trial.

