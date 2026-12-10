# Proposed STM interface to cognition — Implemented (Item 1.15, 2026-12-10)

> **Status:** Implemented in Phase 1 & Phase 2 (`bin/STMWorkspace.py`, `bin/TemporaryPools.py`, `bin/ValueOps.py`, `bin/CognitiveState.py`, `bin/RequestRead.py`, `bin/AttentionNetwork.py`, `bin/Memory.py`, `bin/Language.py`, `bin/ThoughtFaces.py`, `bin/SentenceAttends.py`, `bin/Models.py`, `bin/Spaces.py`). All legacy ledger/candidate-pool classes (`STM0`, `STM1`, `MTM0`, `MTM1`, `StagedIdeas`, `MTMPairRows`, `MTMLinks`, `CandidateGrowth`, and `_cache` ledger views) have been retired alongside `MTMRememberedBuffer`, `ObjectStore`, `AttentionNetwork.mtm_*`, `STMChunks.next`, `think`, `imagine`, and `next`.

STM is a graph operator with a symbolic workspace. Cognition processes percepts, compiles treelets, and drives motor output. STM exchanges symbols with cognition. Only `bind()` gives STM explicit access to MTM.

`.state` is the two evidence lanes that attention writes on a percept at `attend()`. It is muxed into concepts from there, and `remember()` neither writes it nor strips it: it stores the idea as it stands. Rather than running separate explore/exploit passes, one operator loop starts from open attention, reuses shared `Idea` fragments across alternative attachments or bindings, and calls `remember()` for each derived clause of one complex WFF (`S₁ AND S₂ AND S₃`) in LTM ([One loop and complex WFFs](../ModelLoop.md#one-loop-and-complex-wffs)).

| Operation | Effect |
|---|---|
| `attend()` | Pump cognition one step. Advance `.when` and the temporal delays together (including when refreshing an STM chunk), and decay every chunk's STM recency by `1/8`. Bring new bottom-up input into the lowest-recency STM slot (replacing it with recency `1.0`), carrying its source `.where` and `.when` without modifying `.state`. |
| `enqueue()` | Pull the symbol for the highest eligible conceptual activation into the lowest-recency (or free) STM slot with recency `1.0`, carrying the source occurrence’s `.where` and `.when` even if enqueued later. |
| `dequeue()` | Inverse of `enqueue()`: transfer the head concept from STM back into cognition (`CognitiveState`) and remove it from STM; novel composed ideas allocate a temporary concept at that idea's order + pass-through symbol in MTM without quantizing onto base concepts. |
| `nothing()`, `everything()` | Field operators to darken (clear symbolic activation) or illuminate (set full activation); unattended STM chunks release automatically via 8-tick recency decay (replacing explicit `drop()`). |
| `bind(o1, o2)` | Attention guides MTM to select antecedent occurrence `o1` using the graph context of mention `o2`. MTM creates or updates a high-order temporary `Sigma` **binding symbol** in the shared temporary concept table (`BindSymbolLinks`, addressed in `CognitiveState.bind_slice`), reference-counting active links and scheduling unreferenced slots for deletion. |
| `query()`, `act()`, `part()`, `ask()` | Request information, cast a value operation (`part`, `ask`, relations) as a visualization in perceptible space, or emit speech/action through cognition. |

## Unified temporary concepts & pass-through symbols (`BindSymbolLinks`)

Both `bind()` (high-order temporary `Sigma` symbols over bound identities/occurrences) and `apply()` / `dequeue()` on novel STM ideas (allocating a temporary concept at the idea's order with a pass-through symbol, single activation without forcing base-concept quantization) share MTM's fixed per-stream table (`BindSymbolLinks`, alias `TemporaryConceptLinks`), avoiding dynamic node allocation inside the compiled loop. Reserving a fixed per-stream tail slice of `CognitiveState` symbol seats (`bind_slice`) lets `AttentionNetwork`, `MotorNetwork`, `apply`, and `enqueue` read them uniformly, retiring `ObjectStore` and `mtm_obj_proj`. MTM tracks reference counts (`add_ref` / `release_ref`) and marks slots with zero references (`sigma_scheduled_delete`) for deletion (`sweep_deleted`). Temporary `Pi` compilation pools (`compile_slots`) were retired alongside `TemporarySymbolPools`: `dequeue()` transfers known concepts back to `CognitiveState` or allocates a temporary concept + pass-through symbol when novel.

Because temporary binding symbols and compiled treelets differ across batch streams `b ∈ [0, B)` and explore/exploit trials, pool membership tensors live as per-stream runtime state (reset or restored between explore/exploit rounds and sentences), rather than as in-place mutations on shared batch-global `nn.Parameter` weights.

## Physical `Ideas`/`Relations` memory simplification

Beside introducing the decaying-activation STM workspace (`1.0` recency decaying `1/8` per `attend()` or `cognize()` tick, in-place chunks with single-parent trees, no shifting/copying, and no reference counts) and per-stream `Sigma` binding links (`BindSymbolLinks`), this work simplifies operators (`apply` replacing `think`, `visualize` replacing `imagine`, retiring `next`, rule rows, and the attended buffer) and consolidates STM/MTM/LTM down to canonical `Ideas` and `Relations` tensor structures in [Memory.py](../../bin/Memory.py):

- **MTM as binding-symbol manager:** Reduce MTM to creating/updating `bind()`’s high-order temporary `Sigma` symbols via `BindSymbolLinks` and managing references/scheduled deletion for them. `remember()` does not write `.state`; it contributes each derived clause together with the `.state` already stamped by its `attend()` derivation directly to the complex WFF in LTM (charged its conceptual-field reconstruction loss), `query()` places recalled LTM results into STM, and `ObjectStore`, `mtm_obj_proj`, `MTMRememberedBuffer`, and MTM’s LTM cache are retired.
- Collapse `STMChunks`’s 22 separate field tensors down to minimal GPU-resident idea (`Ideas`) and relation (`Relations`) structures aligned with `LongTermMemory` (`Ideas`) and `Relations`.
- Retired the legacy memory subclasses and Python ledger views (`STM0`, `STM1`, `MTM0`, `MTM1`, `StagedIdeas`, `MTMPairRows`, `MTMLinks`, `_TokenLedgerView`, `_NameLedgerView`, `_PendingLedgerView`, `_SightingLedgerView`, `_PlacementLedgerView`), replacing callers with canonical `Ideas`/`Relations` tensors, `BindSymbolLinks`, and MTM’s binding-symbol references.

## Identity, `.state`, and event space

MTM retains only active binding-symbol references (mapping immutable source `.where`, `.when`, and short-term identity/occurrence references onto temporary binding symbols) for attention-guided `bind()`. Pool `Sigma` binding-symbol members are occurrences rather than bare type concepts, so unifying a coreference chain (`box → it₁ → it₂`) into one flat equivalence-class symbol `S_k = {box, it₁, it₂}` in the cognitive graph never conflates distinct objects observed in the same look.

Time-ordered retrieval over an equivalence class’s members (taking the latest state at or before query `.when`) recovers updated conditions (filled at the move) while preserving earlier conditions (`empty` at `t₀`). Cognition supplies the relationships among histories in event space; a literal wave equation would require a separate specification of amplitudes and their evolution.

`.state` is not a label for a reading. Alternative readings (the two attachments of `"I saw the man with the telescope"`, or `"Alec helped Bea"` beside `"Bea helped Alec"`) are kept as whole clauses of one WFF, each with its ordered operands, without mutating shared open-attention observations in place. Their `.state` differs only where their looks differed.

Occurrences from the same look keep distinct occurrence references. Binding lets attention form a temporary equivalence class over occurrences while preserving observed particulars. Generalization can disregard a different distinction: two objects with separate histories can satisfy the same intension for a particular action.

Separate explore/exploit passes are replaced by one operator loop (Item 1.1 target; runtime migration from `SentenceFork` / `singlePassExplore` tracked in [Where the code differs now](#where-the-code-differs-now)): starting from one open-attention observation, the loop can reuse a well-supported `Idea` fragment, try another attachment or binding, and call `remember()` for each clause of one complex WFF (`S₁ AND S₂ AND S₃`), charged its open-attention conceptual-field reconstruction loss. Visualization-valued `part` / `ask` (casting relation readouts into perceptible space) are bundled into the same Item 1.15 implementation pass.

## Trust, narrative and `.state`

*Superseded in part (Alec, 2026-12-10): `.state` is only the two evidence lanes written at `attend()`, described in the next section. The coordinate for a source or a narrative described here is not part of that design and is left to a later specification.*

A user can load a set of truths into LTM with a degree of trust. LTM trains the network on them up to that degree and no further.

The stories one point of view supplies are all given the same coordinate on `.state`, apart from every other source. The concepts that belong to that source therefore cohere, and its narrative comes to be recognized as one thing: a worldline in `.state`.

`.state` is the fifth dimension of a concept, the one dimension beyond space and time. It is the space of multiple interpretations: different accounts of one event, alternative parses, puns, and the thousand words for one picture. The presumption is that reality is described by how this space varies across accounts and narratives, much as a wave equation describes its system in higher dimensions.

## `.state` as the trace of attention (proposed, not implemented)

This section records the unified `ModelLoop` `.state` design ([One loop and complex WFFs](../ModelLoop.md#one-loop-and-complex-wffs)). The runtime code does not yet behave this way across all paths; the four remaining implementation deltas are listed at the end of this section.

### Principle

`.where` and `.when` are stamped when a percept is produced. `.state` is stamped when a percept interacts with the observer, that is at `attend`. Every basic concept has room for it, and it is written as an affix only at the time of attention. Open attention leaves it unset: what is not attended is not collapsed.

### Presence, use and admission

| Quantity | Form | Where it lives |
| --- | --- | --- |
| Presence | An unsigned scalar | The percept, on the way up and on the way back |
| Use | Two lanes: as positive evidence, as negative evidence | Computed from the weights above the percept |
| Admission | The sum of the two lanes | Selection into the sensory cortex |
| Evidence for and against | Two lanes | Concepts only |

- A percept is present to some degree and is never negative. The sign belongs to the edge: one presence counts for a concept that reads it by a positive weight and against a concept that reads it by a negative one.
- A percept's *use* is how much the concepts active now use it as positive evidence, and how much as negative. The two are kept in separate lanes. They are not netted, neither within a concept nor across concepts.
- `.state` is the use of a percept at the time it was attended: a pair in 0..1.

| `.state` | Meaning |
| --- | --- |
| (0, 0) | Unattended: open attention. |
| (1, 0) | Sought: its presence counts for what is active. |
| (0, 1) | Avoided: its presence counts against what is active. |
| (1, 1) | Conflict: it counts both ways. |

- A percept is admitted to the sensory cortex by the sum of its two lanes. Strong evidence in either direction makes it important, and conflict makes it most important.
- The direction travels with the percept as `.state`. It never decides whether the percept is seen.
- On `attend`, the request has both lanes: what is looked for and what is looked away from. Both are learned, and occurrences are ranked by their sum.
- On the way back (`visualize`, `imagine`), a concept's positive and negative contributions go down the Σ in separate lanes and reach each percept as its use.

### Selection only

Attention selects; it does not weigh. The observer decides where a question is put to the field and where it is not. The evidence alone decides the answer. Two observers with the same evidence therefore collapse it the same way, and no degree of seeking can tilt a result.

Collapse is `measure` applied to the lanes: what the two share is cancelled, and the remainder is certainty. Open attention admits every interpretation, conflicting ones included; focus builds certainty by eliminating conflicting evidence.

Comparing use with presence gives four cases.

| Use | Present | Absent |
| --- | --- | --- |
| Sought | Confirmation | Miss |
| Avoided | Violation | Confirmed absence |

### Memory

`remember()` neither writes `.state` nor strips it. The two lanes are written on the percept at `attend()`, pass into the concepts with everything else, and are transformed as the concepts combine. By the time STM holds a sentence, what remains of them is part of the idea, and `remember()` stores that idea as it stands. Called once per clause, it builds one complex WFF (`S₁ AND S₂ AND S₃`) in LTM, preserving shared `Idea` fragments and each relation's ordered operands. The sentence is scored for WFF validity and how faithfully the remembered WFF reconstructs the open-attention conceptual field.

There is one `.state`. No label names a reading: two readings differ in `.state` only where they were reached by different looks.

### Where the code differs now

1. **Two-lane `(sought, avoided)` admission & `.state` stamping at `attend()` — landed in Item 1.1:** `SelectedSigma.back_presence_lanes`, `Salience.rows_asked_lanes`, `SentenceAttends.strongest`, and `RequestRead.ask_against` / `ask_against_bias` now carry unsigned `(sought, avoided)` lanes, admit by `occ_sought + occ_avoided`, and stamp `(sought, avoided)` into the basic percept `.state` via `stamp_bank_state` and STM slots via `STMChunks.set_slot_state`. Remaining follow-up: `architecture.parallelState` default cutover (`data/model.xml`).
2. **STM & `remember()` runtime semantics (`bin/SentenceAttends.py`, `bin/ValueOps.py`) — partially landed in Item 1.1:** `remember()` now evaluates against the open-attention field `s.held` with cumulative multi-record WFF reconstruction (`prior_ideas` / `prior_valid`) and pops only the committed root (`STMChunks.dequeue`) while preserving sibling STM fragments; `ComplexWFF`, `measure_in_state`, and `query_across_states` are implemented in `bin/ValueOps.py`. Remaining follow-up: full `DecayingSTM` (`bin/STMWorkspace.py`) runtime cutover in `SentenceAttends.py` and wiring a runtime operator that joins clauses into `S₁ AND S₂ AND S₃` during composition.
3. **Single operator loop (`bin/Models.py`):** `Models.py` still executes separate serial explore/exploit passes (`for path_index, draw in enumerate(draws):` / `SentenceFork`) rather than one operator loop calling `remember()` across alternative attachments/bindings in one verbose sentence.
4. **Live `dequeue()` transfer (`bin/SentenceAttends.py`) — already implemented in Item 1.15:** `dequeue()` transfers the STM root back into `CognitiveState`, allocating a temporary refcounted MTM concept + pass-through symbol for novel ideas.

### Deferred

- A coordinate for a source or a narrative. `.state` is not one.
- `.state` for a truth set a user supplies at startup, where the supplied trust would be the starting certainty.

### Reading

Determinacy arises only where an expectation meets evidence. Evidence alone does not collapse: the open pass holds all of it and stays undetermined. Expectation alone is collapse onto nothing, which is hallucination. This is collapse in the epistemic sense, a field of admitted possibilities narrowed by an observer, and is no claim about physics.

## STM as decaying activation

STM holds chunks. Each chunk is a small tree and stays where it was placed; nothing is shifted or copied.

- **Recency.** A chunk's root carries a recency activity, separate from the conceptual activation that evidence reads. It is set to 1 when the chunk is enqueued or attended.
- **Decay.** Each tick advanced by `attend()` lowers every chunk's recency by 1/8. A chunk at zero is released with its tree.
- **Order and capacity.** The head is the most active chunk, and stack order is recency of attention. With one chunk enqueued or refreshed per tick, at most eight are held; no separate limit is imposed.
- **Remembering.** Attending to an earlier chunk restores its recency to 1 and makes it the head. Its source `.where` and `.when` are unchanged, so position says when it was last attended and `.when` says when it was observed.
- **Ownership.** A tree is moved, never copied. Every node has one parent, so release needs no reference counts. A reused occurrence is reached through `bind()`.
- **The head only.** Operations act on the head. An application that needs an earlier chunk attends to it first.
- **Without temporal delay.** A decrement of 1 leaves the present chunk alone: unary operations only, and no application across two `.when`s.

## Root as a small tree grounded at order 0

At any time the chunk in focus has one root, and that tree is the derivation itself.

- **One application per node.** Every combination is an operator applied to an operand, with the result held beside the application: `Relation(S, Relation(VP, NP))`, where a phrase-structure grammar writes `S → NP VP`.
- **Operators are concepts.** Each operator is a noun or a verb, one order above what it applies to, and is pumped through the tree operator first: “The cat jumped” is `jumped(the(cat))`.
- **Grounded leaves.** Every leaf is an occurrence of an order-zero concept, with its source `.where` and `.when`.
- **A tree of occurrences.** The derivation projects onto the concept graph, and the projection can fold: one concept can occur twice. A second use of the same occurrence is a `bind()`, never a second parent.

## One-time (noun) vs. two-time (verb) concepts

Identifying concepts whose support contains nodes at **one time** (present-tick edges only) versus nodes at **two times** (combining present and unit-delayed edges across orders) is essential for understanding the architecture:

- **One-time concepts (nouns):** Synchronic objects or states whose structure and edges lie within a single `.when`.
- **Two-time concepts (verbs):** Diachronic transitions or actions whose structure spans two times across orders via the temporal delay, enabling noun vs. verb routing directly from graph connectivity without hard-coded POS tables.

## Acceptance checks

- From identical starting states, run `enqueue → attend` (letting the chunk decay without `dequeue`) and `enqueue → dequeue → attend`. Both advance one tick. Only the second compiles the head treelet in cognition and presents a result symbol (propagated on the next `attend`).
- Attend to two occurrences, then enqueue them in reverse order. Each retains its own source observation tick `.when` and place `.where`.
- Read “The box was empty. I put bricks in it. Then I moved it.” After `bind(box, it₁)` and `bind(it₁, it₂)`, all three occurrences share one flat high-order `Sigma` equivalence class while retaining their respective observation ticks. Time-ordered retrieval recovers both the box and its filled condition at the move, while retaining its earlier empty condition.
- Give “it bit me” two plausible antecedents. Keep the cat and dog source place and tick unchanged. Across explore/exploit rounds (or distinct `.state` understandings), one reading binds the mention into the cat’s temporary `Sigma` equivalence class and the other into the dog’s with no cross-round leakage.
- Observe two boxes in one look. Either can hold the bricks. Move just one and ask which moved. Both qualify for containment, while moving one binds only the moved occurrence into the motion event so only the moved occurrence answers which moved.
- Enqueue one chunk and advance eight ticks without attending to it: it is released at the eighth. Attend to it at the fourth tick: it is the head, its source `.where` and `.when` are unchanged, and it is held for eight ticks more.
- Enqueue one chunk on each of nine ticks: eight are held and the first is released. No node has two parents at any tick.
- Read “The cat jumped.” The chunk in focus has one root, whose node holds both the result and the application that made it; every leaf is an order-zero occurrence carrying its source place and tick.
- Set the decrement to 1: one chunk is held, and no application joins two chunks.

## Philosophical reading

In Stcherbatsky’s account of Buddhist logic, perception presents particulars and conceptual judgment can treat distinct particulars alike for a purpose. Here attention can disregard their differences in a containment judgment and recover them in a judgment about motion. This is an architectural interpretation of abstraction and exclusion (*apoha*). [Stcherbatsky, *Buddhist Logic*, vol. I](https://mahajana.net/en/texts/buddhist-logic.pdf) · [Dharmakīrti](https://plato.stanford.edu/entries/dharmakiirti/)

The project's reading of Yogācāra gives MTM the continuity that *manas* grasps and associates LTM with the eighth, store consciousness (*ālaya-vijñāna*). Here `bind()` makes that distinction operational: a succession of occurrences is available in MTM, and attention forms temporary `Sigma` equivalence classes over them as one continuing thing while `.state` indexes distinct understandings of the same reality. Tracking the box is ordinary conventional identification. Taking one such continuity as an inherently enduring “I” is the closer analogy to the afflicted seventh consciousness. Multiple state-indexed histories are the model's extension of that account. [Project philosophy](../Philosophy.md) · [Stanford Encyclopedia of Philosophy, Yogācāra §2.1](https://plato.stanford.edu/entries/yogacara/#DefiMind)
