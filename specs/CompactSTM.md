# Compact STM specification

**Status: Default on `main`** (`BASICMODEL_STM=compact`; legacy paired ring available via `BASICMODEL_STM=paired`). This spec describes the replacement of the [paired temporal state](../doc/STM.md#paired-temporal-state)
with one live graph and eight phrase trees. Review the [open questions](#questions-for-review)
before using the [Codex implementation prompt](#codex-implementation-prompt).

## One live graph and eight phrase trees

Keep one live truth field on the graph. Carry working memory as a forest
of up to eight phrases per stream. Each phrase contains conceptual points
in prefix order. A thought can stay active while the animal looks elsewhere.
Attention can find the thought by content and use it in a later descent.

The central question for review is **what must survive when the historical
truth field is gone?** A point can reactivate an idea under the current graph
weights. It cannot in general recover the exact evidence present when the
animal acquired that idea.

## Representation and cost

| State | Shape | Meaning |
| --- | --- | --- |
| Live graph | `[B,V,2]` | Current support and opposition at each graph vertex |
| Phrase forest | `[B,8,N,D+1]` | Up to N occurrences per phrase, each carrying D idea coordinates and its conceptual order |
| Node metadata | `[B,8,N]` per scalar | Occupancy, structural links or arity, occurrence identity and activation stamps |
| Phrase metadata | `[B,8]` per scalar | Generation, open or closed status, completion event and root ownership |

B counts streams and V counts graph vertices. D is the existing idea
dimension. N is a bounded node capacity to choose from measured phrase
lengths. The order coordinate is the existing graph order. Prefix position,
grammatical role and age have separate meanings. Multihead requests remain
transient. A motor head does not automatically create a memory node.

For B = 48, V = 1,000,000, N = 16 and D = 64, in decimal MB:

| Allocation | Calculation | MB |
| --- | --- | ---: |
| Existing eight extensions at bf16 | 48 × 8 × 1,000,000 × 2 × 2 bytes | 1,536 |
| One live graph at bf16 | 48 × 1,000,000 × 2 × 2 bytes | 192 |
| Proposed forest at fp32, matching current focus precision | 48 × 8 × 16 × 65 × 4 bytes | 1.59744 |
| Alternative forest at bf16 | 48 × 8 × 16 × 65 × 2 bytes | 0.79872 |

The live graph is required in both designs. The saving comes from retiring
the eight cached extensions. Each additional int32 node field costs 24,576
bytes in this example. These figures describe payloads only. Measure peak
memory including scan carries, inverse learning, projections and snapshots.
No operation may materialize all phrase extensions, even temporarily.
Additional persistent STM space should be independent of V.

## Structure lives in phrases

For `see(dog, chase(dog, mouse))`, a single prefix traversal is
`[see, dog, chase, dog, mouse]`. One possible grammatical segmentation is

| Phrase name for illustration | Prefix entries | Ordered arguments |
| --- | --- | --- |
| Main predicate | `[see, ref(A), ref(B)]` | Observer, observed event |
| A, noun phrase | `[dog]` | First mention |
| B, embedded predicate | `[chase, ref(C), ref(D)]` | Agent, patient |
| C, noun phrase | `[dog]` | Second mention |
| D, noun phrase | `[mouse]` | Third mention |

The two dogs may share a point. Their occurrences and roles remain
distinct even if later binding establishes that they refer to the same
animal. The labels A–D are explanatory. A reference carries a child root
point and a validated occurrence link in metadata. Never encode a physical
slot number in a learned vector. Follow links only while their generation
matches. Pin reachable children while a parent needs them.

Use grammatical boundaries supplied by the parser. Keep small subtrees
inline. A separate phrase is useful when a constituent must remain
independently addressable or execute in a separate descent. Prefix order
requires known arities or explicit child spans, including open arguments.
Keep the existing parse frontier authoritative while a phrase is forming.
Closing it records the ordered occurrences and links. **Closure performs
no reduction of the extension.** It neither deletes constituent evidence
from the live graph nor replaces the phrase with its root vector.

## Activation, time and selection

1. Every present concept starts at activation 1, irrespective of either
   truth pole. Acquisition records a point and a stamp. Repeated looks at
   the same occurrence need no new phrase. Preserve the point's coordinates
   and order exactly as activation decays.
2. The world clock advances on a new external observation. Internal steps
   count pumps within that observation. Write `(1,10)` for the tenth pump
   of world event 1. Display labels such as `1.1` and `1.2` are pairs,
   not floating-point timestamps. Maintain a monotonic live-pump count
   for elapsed internal time across world boundaries.
3. A candidate two-pole activation is
   $A_w=\lambda_w^{w-w_i}$ and $A_k=\lambda_k^{K-K_i}$, with
   $0 < \lambda_w,\lambda_k \le 1$. Here K counts live pumps. Compute
   these from stamps on demand. Begin with both factors at 1 as a control.
   Test external and internal decay independently. Neither clock encodes
   tree structure. Activation must remain readable even at truth `(0,0)`.
4. Match a Summit idea against occupied points using the existing content
   geometry. A shared reader may use parent content, argument role, order,
   activation and closure status to distinguish matches. Make completion
   recency observable so a neutral cue can request the most recent completed
   thought even when the new stimulus is unrelated. Resolve ties using
   logical event and occurrence order. Mask empty, expired and illegal
   entries before selection. A miss leaves the live state unchanged.
5. `activate` selects a resident occurrence or phrase. `recall` searches
   eligible long-term experiences by content. Both can supply a point to
   the same graph projection. Physical gathering happens after selection.
   Permuting storage slots and remapping links must preserve behavior.

The simplest initial reader uses the existing nearest-point match, with
recency breaking ties. **That alone cannot solve arbitrary one-back.**
A learned preference for a recently completed root must be able to overcome
a stronger content match to the current input. Test this explicitly.

## One pump and one boundary

Read the pre-step forest and live graph, ascend, let Summit select an
operation, then commit the selected occurrence and descend. Project only
the selected content through the graph's existing point and order basis.
Keep internal activation distinguishable from external presence. An
activated dog can guide an answer without registering a new sighting.
Apply the existing unit delay before the next operation observes the write.

Overlapping verb phrases can execute in successive descents. For example,
selecting `see` can leave `chase` pending. A later selection of `chase`
uses its own argument links. Sharing a concept or motor region does not
authorize simultaneous execution. Preserve existing within-phrase ordered
motor behavior and the distinction between an acquisition and a stroke.

At sentence close retain the completed root and its reachable phrases.
During the next observation keep that root eligible while building the new
one. In `bat · bag → bat · cub → bag`, closing `bag` makes it the previous
completed root for `cub`. No target enters the read or write path. A world
boundary can move recency without allocating a phrase. Padding advances
neither clock. A hard episode reset clears all working references.

For a first prototype reclaim the oldest unreferenced closed phrase that
is neither active nor protected for the current response. Reclaim a
released tree only when no live parent still needs it. If all slots are
pinned, or an inline tree exceeds N without a legal split, report explicit
capacity failure. Never truncate, silently redirect a link, or force an
LTM write to make space.

## Replacing the paired ring

| Existing dependency | Proposed replacement |
| --- | --- |
| [CognitiveState](../bin/CognitiveState.py) `temporal`, `advance`, cursor, `trace_bank`, `focus_bank`, `syntax_bank` and summaries | One live extension, bounded point forest and event-stamped occurrences. Commit on acquisition, composition or explicit refresh. Preserve per-lane masks and detach semantics. |
| [ParseFrontier](../bin/Memory.py) and [TreeRead](../bin/TreeRead.py) | Reuse prefix traversal, argument order and occurrence provenance. Resolve or copy sentence-local links before their backing storage expires. |
| [Attention](../bin/Attention.py) and [Proprioception](../bin/Proprioception.py) | Replace age-indexed history features with shared content reads. Keep the selected focus, operator feedback, clock and error signals. Preserve equivalent decisions across slot permutations. |
| [GraphPump](../bin/GraphPump.py) `at_delay`, `extension_at`, `concentrate`, `intent` | Replace delay-based activation with selection and reprojection. Preserve ordered heads, negation of the intended operand and separate phrase descents. |
| [SentenceAttends](../bin/SentenceAttends.py) field operations and close | Resolve both operand occurrences for union and intersection before either write. Project or stream them through bounded workspace. Replace ring publication at close and audit downstream consumers. |
| [Valuation](../bin/Valuation.py) automatic archive and completed-sentence replay | Preserve automatic storage, eligibility, affect and source stamps. Replace the extra dense closing field with a compact completed-root record. A recalled occurrence must survive reuse of its original STM slot. |
| Scan, learning and persistence | Migrate serial and packed carries, local inverse records, snapshots and restore together. Version the layout. Reject incompatible in-flight snapshots explicitly if no lossless conversion exists. Preserve compatible weights. |

**Semantic limit.** Two historical fields can have the same root point
and opposite evidence. Reprojecting that point cannot distinguish them.
Before retiring the ring, test negation, union, intersection, delayed
credit and recall on such pairs. Preserve required evidence with bounded
occurrence provenance where possible. If an operation requires an exact
arbitrary historical field, document the conflict and seek a design
decision. Do not silently substitute current truth or hide a dense cache
in a different subsystem.

## Semantic decisions & resolved review questions

1. **Inorder phrase stack + per-slot activation on dual clocks:**
   Inside each of the 8 STM phrase slots, prefix ordering encodes structure
   and argument roles (no per-node activation inside a phrase is needed).
   Per-slot activation decaying on the **existing dual clocks**
   (`world_clock` for external observations, `live_pump` for internal steps)
   is retained to sort the 8 slots for eviction, neutral-cue / one-back
   selection, and synchronization with graph delays. **Activation affects
   selection only** — it never scales the projected vector magnitudes, keeping
   readout norm-invariant.
2. **Basic-level perceptual space for in-graph set/logical operations:**
   Higher-order symbolic vertices ($k \ge 1$) are 0D point handles (one scalar
   pole pair per vertex), so `union`, `intersection`, and `complement` cannot
   run over arbitrary pairs of symbols without pre-allocating a new vertex.
   Basic-level percepts ($k = 0$) are aligned high-dimensional vectors over
   `(.what, .where, .when, .state)`. To evaluate `union` ($\max$),
   `intersection` ($\min$ / $\sqrt{ab}$), or `complement` ($a(1-b)$) on two
   STM phrases without extra `[B, 8, V, 2]` storage or predefined symbolic
   nodes, descend the operand phrases to basic-level perceptual space, run a
   basic-order `apply` of the coordinatewise lattice operation, and let
   $\Pi_0 / \Sigma_0$ ascend the result back into the live graph inside the
   existing **Descent → Ascent** round schedule.
3. **Graph-only `AttentionRF.Cortex` contract:**
   Never wire direct focus-slot indices or raw phrase vectors into `Cortex`.
   The shared content reader exposes only permutation-invariant metadata
   (`is_previous_completed_root`, per-slot `A_w`, `A_k`, `role_tag`) and pins
   `previous_completed_root` for one world event so one-back never evicts it
   mid-turn.
4. **Smallest occurrence record & truth polarity:**
   Each slot/node carries `(idea[D], order[1], truth_poles[2], role_tag,
   child_span, generation)` plus per-slot `(world_stamp, pump_stamp)`. Adding
   the 2-float `(e^+, e^-)` truth polarity buffer (`~49 KB` fp32 at
   `B=48, 8, 16`) resolves the "same root point, opposite evidence" limit for
   `not` and `measure` while keeping activation strictly orthogonal to truth.

## Questions for review *(resolved where noted)*

- *Smallest occurrence record?* Resolved above: `(idea[D], order[1], truth_poles[2], role_tag, child_span, generation)` with per-slot dual-clock stamps.
- *Commit/release policy & capacity?* Commit on parser close (or atomic turn boundary in System 1); release only when unreferenced, inactive, and unpinned (`previous_completed_root` pinned for 1 world event). Measure slot/N exhaustion on real corpus sentences.
- *Activation scope?* Resolved above: **selection only** (never scaling projected signal); still run the decay-disabled control on one-back.
- *Shared reader without physical addresses?* Resolved above: expose permutation-invariant `(is_previous_completed_root, A_w, A_k, role_tag)`.

## Codex implementation prompt

> Implement the finalized `specs/CompactSTM.md` proposal in BasicModel on a
> new branch from `main`. Read this spec, the [current paired ring](../doc/STM.md#paired-temporal-state),
> and the `previous_sentence` one-back diagnostic in `bin/AgeChart.py` /
> `test/test_biological_clocks.py`. Keep concepts strictly valence-free, keep
> `AttentionRF.Cortex` strictly graph-only, keep the dual clocks (`world_clock`,
> `live_pump`) as they are, and keep the existing paired-ring path behind a
> comparison flag until migration is verified.
>
> 1. **Inventory & conflict baseline:** List every reader, writer, and snapshot
>    of temporal graph fields (`trace_bank`, `focus_bank`, `syntax_bank`,
>    archive closing state, native scans, local credit). Add a unit test
>    covering two historical phrases with the same root point and opposite
>    evidence (`(1, 0)` vs `(0, 1)`).
> 2. **Implement `[B, V, 2]` live graph + `[B, 8, N, D+1]` phrase stacks:**
>    Store prefix-ordered nodes per phrase (no per-node activation inside a
>    phrase), plus per-slot dual-clock stamps (`world_stamp`, `pump_stamp`),
>    per-slot activation `(A_w, A_k)` affecting **selection only**, and 2-float
>    `(e^+, e^-)` truth polarity (`[B, 8, N, 2]` or per-slot `[B, 8, 2]`). Pin
>    `previous_completed_root` for 1 world event. Expose only
>    permutation-invariant `(is_previous_completed_root, A_w, A_k, role_tag)`
>    to the shared content reader — never physical slot indices or direct
>    focus side-wires into `AttentionRF.Cortex`.
> 3. **Basic-level perceptual set operations (no predefined symbolic nodes):**
>    Route `union`, `intersection`, `complement`, `overlap`, and `part` on two
>    STM phrase operands by descending them to basic-level perceptual space
>    (`(.what, .where, .when, .state)`), applying a basic-order `apply` of the
>    coordinatewise lattice (`max`, `min` / `sqrt(ab)`, `a(1-b)`), and ascending
>    via `Pi_0`/`Sigma_0` inside the existing **Descent → Ascent** round
>    schedule. Verify zero extra `[B, 8, V, 2]` allocation.
> 4. **Prefix trees, boundaries, and slot-permutation invariance:**
>    Test repeated-entity sentences (`see(dog, chase(dog, mouse))`), inline vs.
>    linked subtrees, overlapping verb phrases, ordered descents, stale-link
>    rejection, full-capacity explicit error (no silent truncation), snapshot
>    round trips, and exact invariance under physical slot permutations.
> 5. **Migrate consumers & preserve invariants:**
>    Migrate `CognitiveState`, `ParseFrontier`/`TreeRead`, `Attention`/
>    `Proprioception`, `GraphPump`, `SentenceAttends`, `Valuation`, and native
>    scans. Verify serial and packed turns, padding masks, asynchronous lane
>    boundaries, automatic `store()`, `recall()`, affective transfer, and
>    extinction.
> 6. **Verification & measurements:**
>    - CPU pytest: `test_biological_clocks.py`, `test_affective_transfer.py`,
>      `test_animus_conditioning.py`, `test_four_cortices.py`,
>      `test_paired_temporal.py`, `test_doc_links.py`, plus `scan-cpu` 2-brick
>      exact sequential tick parity.
>    - One-back & partial-cue diagnostics (`bat · bag → bat · cub → bag`,
>      `bat · ba → bat` vs `bag · ba → bag` with balanced distractors) against
>      matched controls for blocked STM, blocked recall, and disabled decay.
>    - Live GPU gates on `ArborStudio.local` (`mps`, `bf16`, `mlx-native`):
>      `make speed_gate` (`STEADY >= 300 w/s`, 0 warm rebuilds, 0 graphs) and
>      `make age_gate` in a fresh output dir. Report persistent bytes and peak
>      memory vs. `V` (including `V = 1,000,000`), exact trials/sentences, and
>      retention.
