# Item 0.8 — Two-Vector Intensions, Double-Lane Operations, 4-Place `.state`, and Edge-of-Graph Collapse

## 1. Revised Principle: All Intensions Are Two Vectors `(v_pos, v_neg)`

Instead of negating a single form vector via `-v` or `1 - v` (which either leaves the `[0, 1]^d` monotone cone or turns every absent `0` coordinate into `1`), **every intension is defined as a pair of nonnegative vectors `(v_pos, v_neg) ∈ ([0, 1]^d)^2`**:

- **Positive / For vector (`POS`):** `v_pos ∈ [0, 1]^d`
- **Negative / Against vector (`NEG`):** `v_neg ∈ [0, 1]^d`

**Consequences:**
1. **All operations over truth and intensions operate on BOTH vectors `(v_pos, v_neg)`** uniformly.
2. **Negation (`IS NOT` / `NotLayer`):** swaps the two vectors `(v_pos, v_neg) -> (v_neg, v_pos)` (and swaps `(t, f) -> (f, t)` on `.state` poles). It is a lossless involution, preserves `[0, 1]^d` monotonicity and sparsity (`0` stays `0`), and keeps `"X"` = `(v, 0)` distinct from `"not X"` = `(0, v)`.
3. **Edge-of-graph collapse into the existing single-vector graph:** wherever a two-vector intension `(v_pos, v_neg)` meets the existing single-vector graph / codebook, collapse it at the boundary via:
   ```text
   collapse_edge(v_pos, v_neg) = max(0, v_pos - v_neg)
   ```
   This keeps the collapsed vector strictly in `[0, 1]^d` and cancels shared opposing mass (`min(v_pos, v_neg)`), matching K3 measurement.

---

## 2. Four-Place `.state` Vector at Every Node

Every node in perception/conception carries a **4-place `.state` vector** separating world-determined evidence from mind-determined attention:

```text
.state = (t_perc, f_perc, t_attn, f_attn)
```

- **Perception half (`OA`, Open Awareness):** `(t_perc, f_perc)` — grounded world evidence.
- **Attention half (`FA`, Focused Attention):** `(t_attn, f_attn)` — mind/perspective stance.

**Key properties:**
1. **Lossless provenance:** Changing attention never overwrites perception; world-falsity (`f_perc`) and attentional negation (`f_attn`) remain distinct.
2. **World-mind interaction (quadratic readout):**
   - `IS` (parallel wiring): `(t_p * t_a + f_p * f_a,  t_p * f_a + f_p * t_a)`
   - `IS NOT` (crossed wiring): `(t_p * f_a + f_p * t_a,  t_p * t_a + f_p * f_a)`
3. **Trust / speaker alignment (`OA` vs. `FA(speaker)`):**
   - Alignment (`tau_pos`): `t_p * t_a + f_p * f_a`
   - Interference (`tau_neg`): `t_p * f_a + f_p * t_a`

---

## 3. Collapse Operators: Intensional & Extensional Definitions

Because `measure` and `collapse` are **lossy**, they must be represented **intensionally** as explicit relational operators (leaving a syntactic trace in the graph) while their **extensional** action transforms dual-rail truth pairs `x = (t, f)` in `[0, 1]^2` (and `(v_pos, v_neg)` via `max(0, v_pos - v_neg)` at the graph edge).

| Operator | Intensional Definition (Syntax / Self-Relation) | Extensional Action on `x = (t, f)` | Surviving Subspace |
| :--- | :--- | :--- | :--- |
| `IS` (4-logic / FDE) | Identity `(v_pos, v_neg)` / `x` | `(t, f) -> (t, f)` | Full `[0, 1]^2`: `{N, T, F, B}` |
| `IS NOT` (Negate) | Swap `(v_pos, v_neg) -> (v_neg, v_pos)` and `not(x)` | `(t, f) -> (f, t)` | Full `[0, 1]^2` (reflection across `t = f`) |
| `MEASURE` (`not-both`, K3) | `not(x AND not(x))` | `(t - min(t, f), f - min(t, f))`; edge `max(0, v_pos - v_neg)` | Lower-left L (`t = 0` or `f = 0`); diag -> `N (0, 0)` |
| `MEASURE` (`not-neither`, LP) | `x OR not(x)` | `(t + 1 - max(t, f), f + 1 - max(t, f))` | Upper-right L (`t = 1` or `f = 1`); diag -> `B (1, 1)` |
| `COLLAPSE` (2-logic / XOR) | `(x OR not(x)) AND not(x AND not(x))` | `t > f -> (1, 0)`, `f > t -> (0, 1)` (tie via oriented `beta`) | Only `{T (1, 0), F (0, 1)}` |

**Architectural summary:**
- Base nodes (`S0`) remain uncollapsed in 4-logic with a 4-place `.state = (t_perc, f_perc, t_attn, f_attn)`.
- `IS`, `IS NOT`, `MEASURE`, and `COLLAPSE` act as **explicit relational operators** preserving the intensional trace in the graph.
- All three n-logics (`4`, `3`, `2`) run as parallel `(3, 2)` lanes sharing one attention pass, with selective per-phrase `IS NOT` at negated phrase heads.

---

## 4. Clean Separation: STM (Intensions) vs. Graph (Extensions over Defined Nodes)

- **STM** handles two-vector intensions `(v_pos, v_neg)` (`IDEA` and `REL` composition; `non`, `lift`, `lower`, `marker`, `measure` tightened to `IDEA:IDEA`; `symbolize`, `interpret`, `modifier`, `surface`, `bind` on `IDEA`).
- **Graph** handles extensions over defined (and preallocated temporary `bind_links`) `NODE`s (`sign`, `project`, the 11 graph relations, and the 5 state relations), collapsing two-vector intensions at the graph edge via `max(0, POS - NEG)`.

---

## 5. Arithmetic & Negation/Cancellation on Both Idea and Field

At **Descent**, the leaves of the **word-tree** (word-concepts in STM) map onto the **object-tree** (defined object-concepts in the Graph):

1. **Dual definition for arithmetic (`add`, `subtract`, `multiply`, `divide`):**
   - **On `IDEA` (STM intension):** same-channel operations on two-vector intensions `(v_pos, v_neg)` (`(a⁺ op b⁺, a⁻ op b⁻)`).
   - **On `Field` / `NODE` (Graph extension in Descent):** because word-tree leaves resolve onto object-tree `NODE`s at Descent, the arithmetic operators act on a well-defined extension of object nodes as well, giving them an immediate definition on **both idea and field**.
2. **Negation & cancellation (`non` / `not` and `measure` / `measure_rel` / `measure_lp` / `collapse`):**
   - **On `IDEA`:** `non` swaps `(v_pos, v_neg) -> (v_neg, v_pos)`; `measure` cancels shared opposing mass `min(v_pos, v_neg)` (and collapses at the graph edge via `max(0, POS - NEG)`).
   - **On `NODE` / `Field`:** `is_not` / `not` swaps `(t, f) -> (f, t)`; `measure_rel` (K3), `measure_lp` (LP), and `collapse` (2-logic/XOR) act over `.state = (t_perc, f_perc, t_attn, f_attn)` and the mapped object-tree extension.
3. **`bind` & `define`:**
   - Accept `(IDEA, NODE)` / `(NODE, NODE)` so word/indexical `IDEA`s tie directly to perceived `NODE`s, with 4-logic truth on the combined value.
4. **Unified `stm="field"` on Descent graph relations:**
   - All `NODE NODE:REL` graph relations (`part`, `whole`, `implies`, `define`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity`) unroll onto the conceptual field in Descent consistently.

---

## 6. Unified Operator Taxonomy & Inventory Cleanup

### Retired / Consolidated Operators
- **Retire:** `pending` (redundant with SR vine), `is_not` (use `not(is(...))`), `is-a` (use `is` with lowered RHS determinant), `boundary` (compose from simpler mereology), `generic` (unused), `assertPart` (replaced by mereology and `imagine`).
- **Consolidate / Rename:**
  - `define`, `equal` → synonyms for **`is`** (Sigma).
  - `has-a` → rename to **`has`** (Pi).
  - `infer`, `inferBackward` → rename to **`implies`**, **`impliedBy`** (step up/down truth space for what is inferred by / what infers an intension or extension).

### Five Clean Categories
1. **Intension Only (STM SR-vine & order ops):**
   - `lift`, `lower`, `swap` *(plus loop/POS controls `look`, `enqueue`, `dequeue`, `apply`, `done`, `noun`, `verb`)*.
2. **Memory & Side Effects (neither intension nor extension):**
   - `act` (motor side effect), `remember`, `recall` (memory ops).
3. **Extension / Graph Only (`NODE`s):**
   - `intuit`, `imagine`, `bind` (graph operation using preallocated `bind_links` nodes).
4. **Bridge (Intension ↔ Extension):**
   - `project`, `symbolize`, `interpret`.
5. **Both Intension (`(v_pos, v_neg)`) AND Extension (Graph in Descent):**
   - **Sigma / Pi & truth-value operators:** `is` (`define`/`equal`), `has`, `non`, `not`, `measure`, `measure_rel`, `measure_lp`, `collapse`, `conjunction`/`intersection`, `disjunction`/`union`, `nothing`, `everything`.
   - **Implication & `k=1` implication:** `implies`, `impliedBy`, `sign` (`k=1` most-likely `implies`).
   - **Arithmetic (word-tree → object-tree at Descent):** `add`, `subtract`, `multiply`, `divide`.
   - **WFF modifiers & markers:** `modifier`, `surface`, `marker`.
   - **Mereology, identity & projections:** `part`, `whole`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `parts`, `wholes`, `cognize`, `extend`, `intend`, `conceptualize`, `visualize`.

---

## 7. Implementation Notes: Strict Unary/Binary Typing (Bivectors vs. `NODE`s)

1. **No mixed `(IDEA, NODE)` or `S` wildcard signatures in `<compose>`:**
   - **Intension ops** act strictly on **bivectors** (`(v_pos, v_neg)` `IDEA` or `REL`): unary `IDEA -> IDEA` / `REL -> REL`, binary `(IDEA, IDEA) -> IDEA` / `(REL, REL) -> REL`.
   - **Extension ops** act strictly on **graph `NODE`s**: unary `NODE -> NODE` / `NODE -> REL`, binary `(NODE, NODE) -> NODE` / `(NODE, NODE) -> REL`.
   - **Dual ops** (Set 5: `is`, `has`, `non`, `not`, `measure`, `measure_rel`, `measure_lp`, `collapse`, `conjunction`, `disjunction`, `implies`, `impliedBy`, `sign`, `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `marker`, `part`, `whole`, `overlap`..`referentialIdentity`) have **two clean, non-mixing overloads**: one on bivector intensions (`IDEA`/`REL`) and one on graph `NODE`s.
2. **Bridge ops (`project`, `symbolize`, `interpret`) isolate the crossing:**
   - `project(NODE) -> IDEA` and `symbolize(NODE) -> IDEA` lift a graph `NODE` into an STM bivector `IDEA`.
   - `interpret(IDEA) -> NODE` resolves an STM bivector `IDEA` (e.g., a word or indexical) onto a defined or temporary (`bind_links`) graph `NODE`.
   - Because `interpret` handles the `IDEA -> NODE` crossing, **`bind(NODE, NODE)`** and **`is(NODE, NODE)`** (covering `define`/`equal`) remain strictly `NODE`-only on the graph, while `is(IDEA, IDEA)` remains strictly bivector-only in STM.
3. **Grammar & Seat Checklist (`complete.grammar`, `OrderContract.py`, `OperationSeats.py`):**
   - Replace `S` wildcards in `data/complete.grammar` with explicit `IDEA`, `REL`, or `NODE` rules.
   - Move retired names (`pending`, `is_not`, `is-a`, `boundary`, `generic`, `assertPart`, `define`, `equal`) into `<retired>` so chooser rows and saved flag positions remain stable.
   - Rename `has-a` → `has` and `infer`/`inferBackward` → `implies`/`impliedBy` in `OperationSeats.py`, `complete.grammar`, `Extension.py`, and `Language.py`.
   - Keep edge-of-graph collapse (`max(0, POS - NEG)`) at the LTM write boundary until `FutureWork` extends `Ideas` / `LTM0` to store `(v_pos, v_neg)` pairs directly.

## 8. Synchronous WFF execution at descent

Every sentence pump must execute the word-tree at its descent boundary,
regardless of `parallelWff`, availability of the `project` command, or whether
an optional root executor was enabled. Construction and execution are distinct:
attaching a parent records its operator and ordered children; it does not by
itself establish that the parent's meaning has been computed. The evaluator
reads an immutable child snapshot and advances the intension and extension of
each ready application together. “Simultaneous” means one semantic transaction
and one readiness decision, not simultaneous processor instructions.

The intensional face retains two bounded vectors, POS and NEG. Each ordinary
operator applies its declared bounded kernel independently to the rails;
negation exchanges them. The extensional face operates on the children's
grounded evidence with its own declared field operation. An extension's
for/against evidence is not the POS/NEG axis of its intension, even when their
physical tensor layouts happen to agree. Neither face may be reconstructed
from the other's newly computed result merely to make them agree. Graph-side
readouts preserve OA/FA provenance, and explicit measurement and collapse
remain applications in the syntax.

Both faces share node addresses, ordered operand links, masks, and the same
generation of the sentence. A parent becomes ready only when both faces of
all required operands are ready. Syntax edits invalidate the changed node and
its dependants; unrelated siblings remain available. Inactive streams, missing
operands, unresolved nodes, and cycles must not publish a stale result. Memory
and binding effects retain their existing owners: evaluating a value must not
reserve a second identity or replay a side effect. Temporary bind nodes are
valid grounded addresses within their declared lifetime.

The result of the extensional face participates in the current descent, rather
than waiting until sentence termination. The computed POS/NEG pair remains in
STM. Only an explicitly single-vector Graph/LTM boundary uses
`max(0, POS - NEG)`; this lossy cache is not the canonical intension and cannot
be used as the sole input to a later negation. Both outputs must remain visible
to the following pump and to an uncompiled execution trace. Compilation may
fuse their arithmetic, but must preserve this data dependency and readiness
contract without device-to-host predicates during page construction.

A separate consistency check compares the directly evaluated extension with
`extend(project(intension))`. Projection for this check retains both POS and
NEG rather than first discarding negative mass. Exact grounded constructions
can require exact agreement; approximate codebook projection is assessed using
its existing numerical/error contract, with discrepancies reported per pole.
Negation, contradiction, common opposing mass, shared children, and nested
operators must be included. This check is an independent diagnostic, not an
assignment that overwrites one face with the other, and it does not justify
loosening existing assertions or tolerances.

The ordered-execution requirement is stronger than computing two tensors from
one dependency frontier. The word-tree is visited in left/operator/right
(inorder) order, with operand positions retained. Visiting an operator and
applying it are distinct events: a binary application waits until both operand
results exist. That application must execute the same declared operation on
the intension operands and on their corresponding graph operands, in one
shared application order. Scheduling by physical STM slot alone does not
establish this order. A code-coordinate evidence calculation followed by a
final graph projection does not establish graph-side operator execution.

### Paired prototype receipt and ordered graph reference

The paired prototype was tested on 2026-12-25 with seven tests passing and
none failing (`output/tests/20261225-155340-40e976/result.json`). One call for
`not(conjunction(A, B))` published both faces under one root-readiness decision:
POS `[0.70710677, 0.70710677]`, NEG `[0.87157553, 0.49026126]`, extension-for
`[0.20, 0.40]`, and extension-against `[0.125, 0.45]`. These numbers describe
the prototype's code-coordinate evidence, not a completed graph traversal.
Its separate grounded-negation fixture matched `extend(project(intension))`
exactly, preserving negative evidence. That is a fixture-level result, not a
universal equivalence claim for arbitrary learned codebooks or operators.

The ordered reference takes independently supplied leaf intensions and named
graph extensions. It visits left/operator/right and applies the operator when
both child results exist. In that one application event it invokes the declared
intensional operation on the children's POS/NEG vectors and the declared
`compose_extend` operation on their graph ConceptSets. There is no generic
code-space fallback for a missing graph contract. The graph result retains
its operator and child traces. Both faces are published together only after
both operations succeed; validation rejects undefined operands and cycles
before execution. Sharing is by node address, never by equality of values.

`WffExecution.execute_ordered` is the uncompiled semantic reference for this
contract. Its visit and application traces distinguish inorder visitation
from operand-ready application order. It does not substitute for the native
page recorder: promoting the native descent path requires graph-operation
parity, the existing numerical tolerances, zero page-construction host reads,
and the unchanged speed gate. The tensor prototype's passing tests alone do
not certify that promotion.

`execute_stm_ordered` adapts the stored STM children, rule addresses, roots,
and canonical intensions directly to this reference. The caller supplies a
ConceptSet for each grounded leaf; missing groundings and unknown or ambiguous
operator addresses are errors. The adapter accepts an explicit CPU snapshot
and rejects invocation inside a native recording page, so it cannot introduce
hidden tensor-to-host reads into the speed gate. Tests distinguish physical
storage order from traversal order, confirm paired operation events, exercise
shared subtrees and distinct equal-valued occurrences, and change a real graph
membership edge while retaining identical intensions. The latter must change
the extension without changing the intension.

### Open native execution performance defect (2026-12-25 checkpoint)

This checkpoint is not ready for integration. The unchanged Metal speed gate
was stopped during prewarm after 9.5156, 14.4841, and 14.4316 words/second;
the required steady threshold remains 290.98 words/second with zero scored
rebuilds. These prewarm measurements are not a completed steady-state score.
All three prewarm bricks rebuilt. No successful current speed receipt exists.

A completed two-brick host profile attributes 55.626 and 56.420 seconds of
internal time to the nested native `_run_steps`. There are 119 bounded WFF
invocations per brick. Unlike the eager evaluator, the native page executes
to the full node-capacity bound even after no pending application is ready.
Operator candidates are evaluated before masking unselected results, adding
unnecessary work inside that recurrence. Hoisting fixed-input expressions
preserved results but did not resolve the slowdown. The profile identifies
the recurrence as the dominant cost; it does not separately quantify each
candidate operator or prove that dual-rail representation itself is costly.

The repair must eliminate completed iterations and unnecessary operator work
without skipping sentence WFF execution, reducing configured capacities,
weakening assertions, or changing paired application semantics. Preserve
inorder visitation, operand-ready application order, independent graph
operations, and simultaneous publication of both faces. Runtime readiness
reads have not been introduced; page construction remains host-read-free.
The ordered CPU reference remains a semantic reference, not a substitute for
native graph-operation parity or performance acceptance.

Functional evidence: the broad repair selection passed 275/275 tests in
`output/tests/20261225-163202-09d1dc/result.json`; after the final bfloat16
subnormal repair, the affected native selection passed 11/11 in
`output/tests/20261225-163514-ff705f/result.json`. These are separate runs,
not one aggregate suite. Logs and profiles are locally retained under
`output/benchmarks/item08-dual-rails/ordered/native-host-profile/`.
Publishing this non-main checkpoint records unfinished work; it does not
waive the full-suite, graph-parity, or speed requirements for integration.

### Full graph execution as the word-tree unrolls

The stored word-tree is the AST. Its rule addresses and ordered child links
supply the instructions for both faces of each application. At descent, a
grounded leaf activates its physical graph seat with its observed evidence.
All other seats start at zero. Every extensional operand and result spans
the full physical inventory, including dark locations. The execution path
must avoid extracting named subsets, joining their coordinate lists, or
calling `compose_extend` per application. Keep the named-set interpreter as
an independent reference for tests.

There are two distinct orders. The AST schedules applications by dependency
level. Leaves are ready first. Freeze the current set of ready applications
until each has published both faces, then admit the next level. Independent
branches may share a batch. Retain left and right operand positions even
when storage addresses or batch order differ. A unary chain can have several
applications at a single conceptual order. The reference retains inorder
visits and the native schedule can reorder independent, pure applications.

Within a graph instruction, a structural ascent reads lower orders first
and a descent reads higher orders first. Apply the live Sigma and Pi edge
weights at each order to the corresponding activations on the full field.
Keep the two operand readings independent throughout this pump. Each
instruction combines its witnesses with the declared field operation.
A graph read must leave learning accumulators and identity allocation to
the enclosing sentence pump. A sign or truth readout uses its operand's
evidence and attention. Guard LP measurement and biased collapse with the
operand's applicability before alignment, so zero padding cannot light
unrelated seats. Retired and unoccupied seats remain dark.

At the root, the full field can drive this very descent directly. The
independent projection comparison remains a diagnostic. A test should
change a membership edge while keeping the leaf intensions fixed, observe
a change at the root of a nested expression, and verify every other seat.
The runtime may bound its loop by the maximum number of unfinished
applications in any stream. Each productive step consumes one per live
stream, and a stalled stream cannot acquire operands from another stream.
The current MLX implementation reads this one scalar during execution.
Recording a page must remain free of host reads. The speed threshold and
zero warm rebuild requirement still apply.

#### Full-field implementation and acceptance result

The sentence path uses the structural upper and lower kernels in
`CodeProjection` with a complete inventory and precomputed edge addresses.
Both operands share one traversal as independent readings. The level barrier
admits one ready instruction per stream per step. Independent streams run in
parallel, while siblings within a stream currently run serially. Intermediate
fields live inside a traversal. Only the completed root field crosses the
descent boundary. An earlier attempt to carry all intermediate fields across
descents exhausted the MPS memory limit. A changed tree can require replaying
unchanged siblings to reconstruct their fields.

The CPU selection passed 296/296, including real training replay, graph edge
sensitivity, zero fill, and dependency order. The test receipt is
`output/tests/20261225-182508-02da91/result.json`. The unmodified Metal gate
completed all ten prewarm and ten replay bricks with zero replay rebuilds.
The gate rejected 86.56 words/s against the 290.98 minimum. The integration
target for this experiment is above 300 words/s. Keep this implementation
experimental. Timings use total words divided by total seconds in each window.

| Replay bricks (one-based) | Words | Seconds | Words/s |
| --- | ---: | ---: | ---: |
| 2–10 (official) | 8,859 | 102.343 | 86.56 |
| 4–10 | 6,893 | 79.608 | 86.59 |
| 5–10 | 5,896 | 68.011 | 86.69 |

Local receipts are in `output/benchmarks/item08-dual-rails/full-graph/`.
The earlier runtime-bound code-coordinate experiment reached 106.53 words/s
on the same gate. A competing workload was reported during benchmarking.
These runs cannot isolate the cost of full-field execution or establish
which face dominates. The separate timing probe was stopped before scoring.
No integration into main is proposed on the strength of these measurements.

#### End-of-sentence execution in sentence waves

This schedule supersedes execution on every descent. Word ticks still
select and edit syntax, perform attention and record local credit. A lane
that closes or reaches its sentence allowance parks until its peers finish.
The host computes one duration per column from the longest admitted
sentence cap in that column. Their sum reserves the history. The widest
lane can change at every boundary. The packer orders independent sentences
by length within each lane and moves their source indices with them.
Document streams retain their original order.

At the barrier, evaluate the completed trees before resetting any lane.
One dependency frontier drives both the POS/NEG intension and the full
graph field. Temporary storage is indexed by application, with leaves read
directly from their graph seats. Serial syntax can add one application per
tick. Parallel syntax reserves the complete tree capacity. All graph
coordinates remain present and the existing applicability masks protect
dark seats. A continuing document receives its root as a new leaf
without the prior tree's child links with both rails and evidence, plus the graph field in cognitive state.
A document boundary clears this context. An exhausted lane keeps its
final result without opening another sentence.

The native recorder builds one word program and a separate pure boundary
program. After the eager opening tick, the word program advances through
each wave on the same queue. Its exploration cursor and learning journal
span the entire brick. Each boundary updates the next wave's inputs
before its first tick. The runtime charges both programs to the same
receipt, including a rebuild of either one. The bounded traversal reads
its application limit only during execution. No device scalar is read
during page construction.

#### Wave checkpoint receipt

At `53c7b9d98e`, the CPU runner passed 103 of 103 cases, including the
seven WFF and Item 0.8 files, sentence bricks, two real training replay
budgets, continuous refill, sentence ring and indexical prerequisites.
The local receipt is `output/tests/20261225-200033-bf2be6/result.json`.
An independent Metal recurrence check matched eager output exactly across
four unequal waves and rebound different input values without rebuilding.

The Metal speed gate used the existing environment with
`make -o .venv/.installed-bin speed_gate` to avoid reinstalling the shared
environment. All ten rehearsal and ten replay bricks finished without an
MPS allocation failure. Each scored brick ran four boundary calls and
119 recurrent word ticks following the opening tick. The nine scored
bricks processed 8,859 words in 34.3905 seconds, or **257.60 words/s**.
Torch graphs, program rebuilds and MLX rebuilds were all zero in replay.
Mean execution time was 2.369 s per brick including the four boundaries,
with 1.452 s outside execution. This measurement does not isolate the
cost of the word program. Meeting 290.98 words/s on the same workload
requires saving about 0.44 s per brick.

The speed gate failed. Keep this checkpoint off main. The separate
age investigation was outside this run.
