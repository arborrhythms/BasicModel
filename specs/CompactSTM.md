# Compact STM specification

**Draft for review.** This proposal would replace the [paired temporal state](../doc/STM.md#paired-temporal-state)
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

## Questions for review

- What is the smallest occurrence record that preserves polarity, binding
  and operand identity for each existing operator?
- Which parser event commits a phrase, and when can a completed child be
  released safely? How often do real sentences exhaust eight slots or N?
- Should activation affect selection alone or also the strength of the
  projected internal signal? Can one-back be learned with decay disabled?
- Can the same shared reader distinguish repeated roles and retrieve the
  previous completed root without receiving a physical address?

## Codex implementation prompt

> Implement the compact STM proposal in BasicModel on a new branch from
> the reviewed baseline. Read this proposal, the [current paired ring](../doc/STM.md#paired-temporal-state) and the
> [one-back diagnostic](../doc/LessonPlan.md#one-sentence-back).
> Test single-word sequences such as `bat · bag → bat · cub → bag`.
> For partial cues, compare `bat · ba → bat` with `bag · ba → bag`,
> then add a distractor and balance which word the cue identifies.
> Record the starting revision, devices and baseline results. Keep the
> existing path available for comparison during migration.
>
> 1. Inventory every reader, writer and snapshot of temporal graph fields,
>    including archive closing state, native scans and local credit. Map
>    each dependency to its compact replacement. Add tests for the historical
>    evidence conflict before changing those semantics.
> 2. Implement one live `[B,V,2]` graph plus a bounded `[B,8,N,D+1]` forest
>    with compact metadata. Start with single-node phrases. Keep the prior
>    completed root available across turns. Implement shared content selection,
>    role and recency signals, masked writes, reset and projection. Keep
>    activation separate from truth and point identity. No fixed slot,
>    forced retrieval, answer hint or direct copy to the motor output.
> 3. Extend to prefix trees and grammatical boundaries. Test the repeated
>    dog example, inline versus linked subtrees, overlapping verb phrases,
>    ordered descents, stale links, full capacity and snapshot round trips.
>    Verify invariance under physical slot permutations. Preserve the
>    full live extension at closure.
> 4. Migrate all consumers in the table. Exercise packed and serial turns,
>    padding, asynchronous lane boundaries, automatic storage, recall,
>    affect transfer and extinction. Maintain local learning and the unit
>    operator delay. Keep the compact path free of any eightfold graph
>    allocation or equivalent fallback. Retire the old path only after
>    reviewing compatibility and measured regressions.
> 5. Run the paired temporal, biological clock, school and conditioning
>    tests. Adapt representation-specific assertions while retaining
>    behavioral coverage. Run CPU parity and available native parity.
>    Compare natural one-back and degraded-word exams with matched frozen
>    controls for blocked STM, blocked recall and disabled decay. Adapt
>    instrumentation to the new path. Report source selection, exact
>    answers, collapse, retention, trials and sentences separately.
>    Preserve all certification thresholds. Use fresh output directories.
> 6. Measure persistent bytes and peak memory as V grows, including a
>    million-vertex allocation estimate or measurement clearly labeled as
>    such. Report throughput and rebuilds. Distinguish measured results,
>    unresolved semantic differences and unavailable hardware checks.
>    Update the architecture documents to reflect only verified behavior.
