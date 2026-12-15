# State attention: the rule for `architecture.openStateAttention`

*Specification & Implementation Notes, 2026-12-10. **Built.** It resolves the open item of the [Item 1.1 brief, §11.6](2026-11-28-item1-1-math-corpus.md#11-post-item-115-reconciliation-2026-12-10): how the request's two lanes over concepts become the two values on a percept, and how those values filter the order-zero Σ.*

## Decisions

1. **What a lane means.** Lane 0 is openness to counting *for*. Lane 1 is openness to counting *against*. This holds for the request on a concept, for the pair on a basic percept row, and for the pair on an occurrence.
2. **One rule in both directions.** A lane travels only its own routes. On the way up, a concept's for pile reads presence filtered by lane 0, and its against pile reads presence filtered by lane 1. On the way back, a row's lane 0 is asked only through routes into for piles, and its lane 1 only through routes into against piles.
3. **Nothing is netted.** Every term is at or above zero, so nothing can cancel. A percept wanted both ways has both lanes open, each to the degree its own routes are asked.
4. **Openness is joined by the greatest.** A row's lane is as open as the most open concept it feeds on that lane. A request of 1 on both lanes of every concept therefore gives [1, 1] on every row, which is the open pass.

The pair is named (for, against). The names "sought" and "avoided" belong to the reading this one replaces ([Why not the rule as built](#why-not-the-rule-as-built)).

**Reconciliation (Alec, 2026-12-15):** Decision 2's same-lane rule (`s₀` through `w⁺`, `s₁` through `w⁻`) stands at Order 0 for `look()`'s `.state` attention gate so wide comprehension sees co-present objects together and one-sided `[1, 0]` / `[0, 1]` looks do not cross-leak or block their own evidence. Above order zero (`Salience.above`), concepts hold `(for, against)` truth lanes and `w⁻ᵀ` swaps lanes; likewise `imagine()` painting `SensoryField.imagined` keeps `w⁻ᵀ` lane-swapping at all orders (preserving top-down *apoha*, painting opposing percepts as expected-absent `[0, 1]`).

## Notation

| Symbol | Shape | Meaning | In the source |
| --- | --- | --- | --- |
| `r` | | A basic percept row: a row of the first Π | `bank.rows` |
| `c` | | A concept of order zero | Rows of `owner.order_zero` |
| `e` | | An edge: one selected pair, row `r(e)` read by concept `c(e)` | `SelectedSigma._pile_layout()[4]` |
| `R[e, o]` | `[E, 2]`, ≥ 0 | The edge's route into pile `o`: 0 the for pile, 1 the against pile | `SelectedSigma._pile_routes()[:, 0]` |
| `x[r, b]` | `[R, B]`, 0..1 | Presence of row `r` in stream `b` under the look | The first Π's value |
| `q[c, b, o]` | `[C, B, 2]`, 0..1 | The request on concept `c`, after the orders above zero are undone | `Salience.above` |
| `s[r, b, o]` | `[R, B, 2]`, 0..1 | The row's pair | New |
| `P[c, b, o]` | `[C, B, 2]`, ≥ 0 | The concept's two piles | `SelectedSigma._pile_sums` |

A signed weight `w` gives `R = (max(w, 0), max(-w, 0))` (`signed_lanes`). Under `four_routes` the two routes are independent and both may be above zero.

## The way up: the filter

Per Alec's explicit cap (`percept_activation = [min(s₀, a), min(s₁, b)]`), implemented via `BasicPercepts.lesser(s, x)`:

```
P[c, b, o] = Σ_{e : c(e) = c}  min(s[r(e), b, o], x[r(e), b]) · R[e, o]
```

At all four Boolean corners (`[0, 0]`, `[1, 0]`, `[0, 1]`, `[1, 1]`) and on the open pass `s ≡ [1, 1]`, `min(s, x) == s · x` bit-for-bit; for intermediate values `s ∈ (0, 1)`, `min(s, x)` caps rather than rescales presence, with exact unit slope wrt `s` where a lane limits presence and tie gradients reaching both operands via `lesser`. On delayed/paired inputs already carrying `(a, b)`, the same idempotent cap `[min(s'₀, a), min(s'₁, b)]` applies. The concept's value is made from its two piles exactly as now.

| Pair on a row | What reaches the concepts it feeds |
| --- | --- |
| [1, 1] | Everything: the present forward, unchanged. |
| [1, 0] | Its support only. It counts against nothing. |
| [0, 1] | Its opposition only. It counts for nothing. |
| [0, 0] | Nothing. |

- **Open pass.** `s ≡ 1`. The result must equal the present forward exactly.
- **Order zero only.** Attention acts where percepts enter. The Σ of every higher order reads symbols unfiltered.
- **Delayed inputs.** A row read one step back is filtered by the pair it carried at that step. The unit delay therefore stores the pair beside the presence. Reading it at [1, 1] would reopen a lane the earlier look had closed.
- **Gradient.** `s` is not detached in the filter. A closed lane has a small value, not zero, so the reconstruction loss against the open-attention field can teach the request to open it.
- **Place.** One `lesser(s, x)` cap in `ConceptualSpace._read_percept_lanes` (under `architecture.openStateAttention`) and one lane-wise pile term `read * coefficients[..., 0, :]` in `SelectedSigma._pile_sums(..., filtered_presence=True)`, before the `index_add`.

## The way back: the open item

The steps replace `SelectedSigma.back_presence_lanes` and the second branch of `Salience.rows_asked_lanes`.

**1. The request.** `RequestRead.request` gives two learned lanes per concept, each a logistic. The term read from the field, each concept's both (`Salience.both_of`), is added to *both* lanes: a concept lit on both lanes is in conflict, and resolving it needs evidence of both kinds.

**2. Above order zero.** `Salience.above` is unchanged. It already carries two lanes per concept and returns `q` on the concepts of order zero.

**3. Relative strength.** Each edge's route is taken relative to the strongest route of its own row on that lane:

```
ρ[e, o] = R[e, o] / max_{e' : r(e') = r(e)} R[e', o]        (0 where the row has no route on lane o)
```

**4. The row's pair.**

```
s[r, b, o] = max_{e : r(e) = r}  q[c(e), b, o] · ρ[e, o]
```

One `scatter_reduce(..., 'amax')` per lane over the edges, the idiom `Salience.through_the_reading` already uses. No solve, no normalisation by a row norm, and no subtraction of known inputs: a delayed input is not in the sensory field and is not asked.

**5. Occurrences.** With `read[r, b, k]` the row's read of occurrence `k` as the way up reads it (`Salience.rows_read`):

```
state[b, k, o] = max_r  s[r, b, o] · read[r, b, k]
events[b, k]   = mean_o state[b, k, o]
activity[b, k] = min(events[b, k], own[b, k])
```

`state` is what `BasicPercepts.stamp_bank_state` writes on the bank. `events` is the admission: the mean of the two lanes (Alec, 2026-12-12), bounded by the occurrence's own activity as now (`SentenceAttends.bounded`).

### Why the greatest, and why relative strength

| Requirement | Greatest of `q · ρ` | The present normalised transpose |
| --- | --- | --- |
| Values within 0..1 | Yes | Only after a clamp |
| A request of 1 everywhere gives the open pass | Yes: the strongest route of each row has `ρ = 1` | No: a concept with `n` equal supporters opens each to `1/n` |
| One requested concept opens its rows whatever else they feed | Yes | Yes |
| A negligible route does not open a row | Yes: `ρ` is small | Yes |

The second row is the deciding one. The transpose answers "what presence would produce this much evidence", which is the right question for reconstruction and the wrong one for a filter. Under it, a concept asked at 1, whose rows nothing else asks, could never receive more evidence than 1 however much was present, and a focussed look at full openness would differ from the open pass.

The greatest is also the model's own join: union is the greatest of graded values ([Glossary](../Glossary.md), "Intersection, union").

### A percept wanted both ways

Three rows and two concepts, every route of strength 1:

| Row | Route to `c1` | Route to `c2` |
| --- | --- | --- |
| `p` | for | none |
| `d` | against | none |
| `m` | for | against |

| Request on `c1` | Request on `c2` | `p` | `d` | `m` |
| --- | --- | --- | --- | --- |
| [1, 0] | [0, 0] | [1, 0] | [0, 0] | [1, 0] |
| [0, 1] | [0, 0] | [0, 0] | [0, 1] | [0, 0] |
| [1, 1] | [0, 0] | [1, 0] | [0, 1] | [1, 0] |
| [1, 0] | [0, 1] | [1, 0] | [0, 0] | [1, 1] |

In the last line `m` is wanted both ways: as support for `c1` and as opposition to `c2`. It receives [1, 1], and each lane opens exactly the route that was asked. With all three present, `c1` receives (2, 0) and `c2` receives (0, 1).

The table was computed from steps 3 and 4 and the filter, not written by hand. A request of [1, 1] on both concepts gives piles (2, 1) and (0, 1), the same as the unfiltered forward.

A row with both routes into one concept, possible under `four_routes`, is the same case: its two lanes are set independently by that concept's two lanes.

One limit is inherent in a pair held on the percept. Once a row's for lane is open, it supports every concept it has a for route to, asked or not. An exact filter would gate each pile by its own concept's request and need no way back at all. It is not chosen because `.state` is to be a property of the percept: written on it, carried into the concepts that read it, and stored with them.

## Why not the rule as built

`b3baaa827f` routes across the lanes:

```
sought  = for·w⁺ + against·w⁻
avoided = for·w⁻ + against·w⁺
```

There the pair says whether the percept's presence is wanted. That suited lanes that were presented to the network and not applied. As a filter it fails. Ask for evidence against `c1`, a request of [0, 1]. Row `d`, the only such evidence, is given (sought, avoided) = (1, 0). Its one route is an against route, which lane 1 filters, and lane 1 is 0. The evidence that was asked for cannot arrive.

The same request under this specification gives `d` the pair [0, 1], and its opposition passes.

The built rule also cannot express a one-sided look at one concept. A request to seek `c1` admits its supporters and its opponents alike, so [1, 0] and [1, 1] on a concept would mean the same thing.

## The way back from the field: `visualize` and `imagine`

Both call `Salience.rows_asked_lanes` with the field's evidence in place of a request. The same rule applies, with `q` the two evidence lanes of each active concept. A row's lane 0 is then how strongly it is support for something held true, and its lane 1 how strongly it is opposition to something held false: the percepts that carry the field as it stands. `SentenceAttends.strongest` admits by the sum, as built, and the pair is written on what is lit.

## Where the code changes

| Place | Prior | Built |
| --- | --- | --- |
| `SelectedSigma.back_presence_lanes` | Cross-lane routing, normalised by the row norm, known inputs subtracted | Steps 3 and 4, handling both single-owner and floating `_back_lanes_layout()` |
| `Salience.rows_asked_lanes`, second branch | Each lane sent through `back_rows`, summed over concepts with sign, then split | Steps 3 and 4 via `back_presence_lanes` |
| `Salience.asked_rows_lanes` | The both term added to lane 0 | Added to both lanes |
| `Salience.salience` | Occurrence pair by a sum over rows, clamped; `SalienceMap.rows` net difference | Greatest over rows (`occ_state`); `events` sum over rows and lanes; `SalienceMap.rows` removed |
| `RequestRead` | `ask_against_bias` starts at −8, or 3 below the for lane | Starts equal to the for lane (`0` / `val`), weights at zero |
| `SelectedSigma._pile_sums` | No filter | `min(s, x)` filter (`filtered_presence=True`), at order zero, under the parameter |
| The unit delay on percepts | Stores presence | Stores presence in `_percept_delay_*` and filtered pair in `_percept_pair_*` |
| `BasicPercepts.stamp_bank_state` | Runs only when `state_entries` exists (`architecture.parallelState`) | Two state wires created whenever `openStateAttention` or `parallelState` is true |
| `data/model.xml`, `data/model.xsd` | No entry | `<openStateAttention>true</openStateAttention>` |

- **The start of the against lane matters.** Under this rule a request of (f, 0) is a look that admits support only. A start at −8 would make every early look one-sided. Equal starts make every early look open both ways, and a one-sided look becomes something learned.
- **`SalienceMap.rows`**, each row's for less against, had no callers and was removed.
- **The parameter.** `architecture.openStateAttention`, on by default. Off, the Σ reads every row at [1, 1]; the pairs are still computed, admitted by their sum, and written. There is one rule for the way back in both settings.
- **Not examined.** Three paths were not read closely enough to specify:
  - The second branch of `rows_asked_lanes` serves an order-zero Σ with floating symbols and a Not. Several symbols may share one owner there, and their routes would be combined per owner first, as `SelectedSigma.back_lanes` does.
  - Place rows, which read the `.where` and `.when` wires. They follow the same rule if they pass through the order-zero Σ.
  - The pair kept on the attend buffer and on STM nodes (`AttendBuffer.state`, `STMChunks.STATE`).

## Acceptance checks

- **Open pass.** With every pair at [1, 1], the order-zero Σ returns what it returns today, to the bit, for presence inputs and for delayed inputs.
- **Full request.** A request of 1 on both lanes of every concept gives [1, 1] on every row that has a route on each lane, and the look's field equals the open pass on those rows.
- **The table above.** The four requests give the twelve pairs listed, and the last gives piles (2, 0) and (0, 1).
- **One-sided evidence arrives.** A request of [0, 1] on a concept, with one supporter and one opponent present, yields a pile of (0, w) with `w` the opponent's route. The same request under the rule as built yields (0, 0).
- **No netting.** A row that supports one asked concept and opposes another has both lanes above zero, and lowering either request leaves the other lane unchanged.
- **No dilution.** A row that feeds fifty concepts, one of them asked at 1 through its strongest route, has that lane at 1.
- **Gradient.** A loss on a concept's against pile reaches `ask_against.weight` through the filter.
- **Start.** A new `RequestRead` gives equal lanes on every concept.
- **Parameter off.** The field of a look equals the field with the filter removed, and the bank carries the same pairs.

`test_two_lane_back_presence_and_salience_admit_avoided_and_conflict` asserts the rule as built and is to be rewritten: its row 1, which supports a concept asked at [0, 1], becomes [0, 0], and its row 2 becomes [1, 0].

## Text for ModelLoop.md

To replace the section "State" of [ModelLoop.md](../ModelLoop.md#state), up to "One loop and complex WFFs", when the filter is built.

> ## State
>
> `.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept meets the observer, that is at `attend`. `attend` attends to `.state` as it does to `.where` and `.when`.
>
> - **Presence** — An unsigned scalar on the percept, on the way up and on the way back. A percept is never negative.
> - **Sign** — Belongs to the edge. One presence counts for a concept that reads it by a positive weight and against a concept that reads it by a negative one.
> - **`.state`** — A pair in 0..1 that attention writes on a percept: how open the look is to its counting for, and how open to its counting against.
>   - [0, 0] — not looked at.
>   - [1, 0] — open only to its counting for.
>   - [0, 1] — open only to its counting against.
>   - [1, 1] — open to how it is.
> - **Request** — `attend` gives two learned lanes on every concept: openness to evidence for it, and to evidence against it.
> - **The way back** — A lane travels only its own routes. A percept's first value is the greatest request for support among the concepts it supports, and its second the greatest request for opposition among the concepts it opposes, each scaled by the strength of the route. Nothing is netted.
> - **Filter** — The percept's presence reaches a concept's for pile filtered by the first value and its against pile filtered by the second. Attention adds no evidence and reweighs none: it selects which percepts enter and, for each, which way of counting may pass.
> - **Admission** — A percept enters the sensory cortex by the sum of its two values.
> - **Open attention** — The open round is the unfiltered case, [1, 1] everywhere, and a request of 1 on everything reproduces it. A focussed look is charged for failing to reconstruct the open-attention field, so a one-sided look is possible and costs something.
> - **Collapse** — `measure` applied to a concept's lanes. What the two share is cancelled, and the remainder is certainty. Focus builds certainty by choosing which evidence to admit; the open round is the reference that shows what was left out.
> - **Memory** — `remember` neither writes `.state` nor strips it. The pair is written on the percept at `attend`, passes into the concepts with everything else, and is transformed as the concepts combine. `remember` stores the idea as it stands.
> - **One `.state`** — There is no label that names a reading. Two readings differ in `.state` only where they were reached by different looks.
> - **`architecture.openStateAttention`** — On by default. Off, every percept is read at [1, 1]; the pairs are still written.
>
> Determinacy arises only where an expectation meets evidence. Evidence alone does not collapse, and expectation alone is hallucination.

The line "State — Unset" under "One Open Attention Round" becomes "State — [1, 1] on every percept: nothing is filtered." The Terms entry becomes "`.state` — The pair attention writes on a percept: how open the look was to its counting for, and to its counting against."

## Text for the STM spec

To replace, in [the STM spec](2026-12-09-stm-cognition-and-bind.md#state-as-the-trace-of-attention-proposed-not-implemented), the subsections "Principle", "Presence, use and admission" and "Selection only". "Memory", "Deferred" and "Reading" stand. Item 1 of "Where the code differs now" is replaced by a pointer to [Where the code changes](#where-the-code-changes) above.

> ### Principle
>
> `.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept interacts with the observer, at `attend()`, which attends to `.state` as it does to place and time. Every basic concept has room for it. The open pass reads every percept at [1, 1]: nothing is filtered, and nothing is collapsed.
>
> ### Presence, filter and admission
>
> | Quantity | Form | Where it lives |
> | --- | --- | --- |
> | Presence | An unsigned scalar | The percept, on the way up and on the way back |
> | Request | Two lanes: open to evidence for, open to evidence against | Every concept, from `attend()` |
> | `.state` | Two values: open to counting for, open to counting against | The percept, written at `attend()` |
> | Admission | The sum of the two values | Selection into the sensory cortex |
> | Evidence for and against | Two piles | Concepts only |
>
> - A percept is present to some degree and is never negative. The sign belongs to the edge.
> - On the way back a lane travels only its own routes: `s[r, o] = max over edges e of row r of q[c(e), o] · ρ[e, o]`, with `ρ` the route's strength relative to the row's strongest on that lane. Nothing is netted, within a concept or across concepts.
> - On the way up the pair is a filter: `P[c, o] = Σ over edges e of concept c of s[r(e), o] · x[r(e)] · R[e, o]`.
> - A request of 1 on both lanes of every concept gives [1, 1] on every percept, which is the open pass.
>
> | `.state` | Meaning |
> | --- | --- |
> | [0, 0] | Not looked at. |
> | [1, 0] | Open only to its counting for. |
> | [0, 1] | Open only to its counting against. |
> | [1, 1] | Open to how it is. |
>
> The full rule, its reasons and its acceptance checks are in [State attention](2026-12-10-open-state-attention.md).
>
> ### Attention as a filter
>
> Attention adds no evidence and reweighs none. It selects which percepts enter and, for each, which way of counting may pass. Two observers with the same evidence may therefore reach different results, because they need not admit the same evidence. The open pass admits all of it and is the reference: a focussed look is charged for failing to reconstruct the open-attention field, so a closed lane costs something and the request can learn to open it.
>
> Collapse is `measure` applied to a concept's lanes: what the two share is cancelled, and the remainder is certainty.
>
> Comparing the pair with presence gives four cases.
>
> | Lane open | Present | Absent |
> | --- | --- | --- |
> | For | Support admitted | Support missed |
> | Against | Opposition admitted | Opposition missed |

## Review note (`6a84898ab0`, 2026-12-12)

Commit `6a84898ab0` rewrote `Salience.rows_asked_lanes` and `Salience.salience` ([Salience.py](../../bin/Salience.py)) so salience uses `sigma.back_rows(..., charted=True)` on both lanes (passing `silent` past inputs on the against lane), replaces per-occurrence normalization / `through_the_reading` / `where_share` with `occ_state = occ_lanes.amax(0)`, and set occurrence admission to `events = occ_state.amax(-1)`.

Ruling & remaining **C2** items ([todo](../../todo.md)):
- **Settled (Alec, 2026-12-12):** Use the unclamped **mean** of the two lanes (`events = occ_state.mean(-1)`) — counts both `for` and `against` linearly without saturation (`<= 1`) — and update [ModelLoop](../ModelLoop.md#state) and this spec alongside `Salience.py`.
- Built: `Salience.rows_asked_lanes` takes each lane down alone by `sigma.back_rows` and opens a row on that lane by the magnitude of the result: the sign of a weight is applied by the way up (the for and against piles), not by the way back, so a row that counts against a concept is opened by either lane of that concept and its presence is capped by the lane the request used. The way back is now a solve, so this spec's checks of the route-by-route way back (the three-row table, no netting, no dilution) are superseded by Alec's ruling of 2026-12-11 that salience is the inverse; `test_item11_state_and_wff.py` tests the inverse on square Sigmas. `back_presence_lanes`, `through_the_reading` and `where_share` are removed.
