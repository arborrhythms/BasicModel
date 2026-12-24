# Build the sentence in STM with cached `understand(node)` and a frontier loop

**Item 1.0 specification (revised December 19, 2026).** Extends
[single-pump cognition](2026-12-16-single-pump-cognition.md). The opt-in implementation is under evaluation.
See the [CPU receipt](../Testing.md#parallel-wff-frontier).

A reader can take in a word, edit the parse tree, speak and optionally run
`understand(node)` in the same round, leveraging the single per-round graph
pump. Each node keeps its full grammatical and binding metadata and caches its
resulting `idea` / intension alongside it. Evaluation uses a tiny device-only
**frontier loop** instead of order buckets, height tracking or a separate
deferred-overflow queue.

## Parsing, compilation and publication

With `architecture.parallelWff=true`, a pump has three explicit sections.
[GraphPump.cognize](../../bin/GraphPump.py) runs PS → CS → SS.
Attention can issue both a parse edit and an addressed read.
`GraphPump.apply` processes that read at the apex, then `GraphPump.imagine`
runs SS → CS → PS. No subtree opens another sensory pump.

Let S be the immutable syntax snapshot, K the compilation state, H the
identity bank and F the live conceptual field. The interfaces are

```text
parse(S, edits, incoming)                    → S'
compile(S', request, K, H)                   → (K', idea, proposed H', publish)
apply(F, idea, publish)                      → F'
```

- [Parser](../../bin/WffRound.py) writes ordered syntax, lexical content,
  type and scope. Its `Syntax` borrows one functional tree version. Attaching
  `bind(x)` records the instruction even if the identity bank is full.
  It never reserves a hub, chooses a referent or changes F.
- [Compiler](../../bin/WffCompiler.py) accepts a read-only snapshot and
  an explicit address or close request. It returns effects without a
  writable grammar handle. The [frontier](../../bin/WffFrontier.py) may
  resolve a temporal bind only when its operand is ready and it belongs
  to the requested subtree. An unsuccessful request rolls back its
  speculative reservations. Missing identity capacity blocks the result.
- Each occurrence has two independent views. Its syntax includes its
  original word-concept or operator and ordered links. Its optional
  compiled intension is `cache.idea[stream, node, :, :]`, with a ready
  bit and a per-stream generation. Both views use the same node ID.
  `understand(node)` is a command. It adds no grammatical parent.
  An enclosing expression can reuse a closed child's intension without
  replaying its bindings. Rewriting a dependency invalidates the affected
  cached results. Rollover invalidates the prior generation.
- A partial read can inform the next Attention decision. Its identity
  proposals stay private. Only a well-formed, input-complete close can
  apply the resulting intension to F and stage H' for brick commit.
  The compiler pins the closed tree and idea by sentence generation.

## One parallel round per active stream

In the [incremental Attention pipeline](2026-12-23-ascent-summit-and-tree-descent.md#one-round),
one clock tick overlaps Ascent for a newer operation with Descent for an
earlier one. The latter edits the sentence using its reserved addresses.
Those edits become visible to the next tick, with no same-tick feedback.

| Stage | Limit per round | Effect |
|---|---|---|
| `attend()` | Implicit every pump | Previous imagination guides the ascent; the current field supplies the attended concept. |
| `enqueue()` | 0 or 1 | Accept one located word-concept as a new STM leaf. |
| Unary tree ops (incl. `interpret()`) | 1 per independent target | Resolve a symbol to its lexical concept, annotate it or wrap a subtree. |
| Binary tree op | 0 or 1 | Replace two eligible roots with one ordered parent. |
| `act()` | 0 or 1 | Commit a stroke directly to motor cortex; proprioception feeds it back next round. |
| `understand(node)` | Optional, parallel with `act()` | Evaluate a target node's subtree via the single per-round pump and cache its `idea` non-destructively. |

Attention reads one snapshot and gives `enqueue`, `act` and optional
`understand(node)` independent gates alongside one binary choice. Reserve
binary operands first and mask conflicting unary writes; dependent edits wait
for the next round. An existing mandatory lexical interpretation satisfies its
unary step exactly once.

Address operands by `(stream, sentence generation, node ID)` before editing
the root array. Commit the reduction and incoming leaf atomically (reducing
`A` and `B` while admitting `C` leaves `[op(A,B), C]`), even at the root cap
when the reduction succeeds and the arena has room; otherwise retain the
unread occurrence and do not advance the sensory cursor. `act()` reads the
pre-edit snapshot.

Clean $N$-word sentences need $N-1$ binary reductions (~`N + 2` to `N + 3`
pumps including drain). Starved streams do no work; end of input never
certifies completion.

## Non-destructive per-node cache (partial compilation without loss)

At `782129b9e`, [Attention](../../bin/Attention.py) draws `enqueue` and
grammar from one menu, [GraphTree.attach](../../bin/GraphTree.py) highlights
each new node and operands, [SentenceAttends](../../bin/SentenceAttends.py)
calls `GraphTree.finish` to write the next ascent's answer back into STM, and
the optional [root executor](../../bin/RootExecution.py) can advance roots over
several ticks. Keep [BasicModel.understand](../../bin/Models.py)'s external
API and give node/root execution a distinct typed entry point.

- **Never overwrite grammar or binding state:** Every STM node retains its
  operator, ordered child IDs, syntactic category, evidence lanes, occurrence
  region, time and binding metadata untouched. Running `understand(node)`
  writes only its cached `idea` tensor and a `ready` bit alongside the node.
- **Keep STM visible to `Attention`:** Remove destructive mid-parse
  `GraphTree.highlight`, semantic seed injection and `GraphTree.finish`
  result-peak replacement from this path. `SharedEncoding.stm` continues to
  expose the root stack (lexical concepts, categories, head summaries, plus
  cached `idea` where present) for attachment, valency and early `act()`.
- **Cache reuse soundness rule:** A cached `node.idea` may be reused as a
  ready leaf inside an enclosing `understand(parent)` **iff `node` has no open
  external binder** (no free variable bound or shadowed above `node`). Closed
  subtrees (`the red dog`, `John loves Mary`) reuse their cache immediately;
  open subtrees (`loves(x, y)` where `x` is bound higher up) stay uncached for
  the outer pass until their binder closes.
- **Close strictly:** Only a sentence whose input is accounted for, reduced to
  one well-typed root, with required interpretations and bindings resolved
  (reachability, arity, types, acyclicity, scope) may publish its root `idea`
  into the conceptual field. Partial or failed parses never publish from their
  newest leaf. Pin the closed tree until its result commits, including across
  ring turnover.

## Compact frontier loop (no order buckets)

Drop `bucket[k]`, parse-time height tracking and separate height-overflow
queues. Provision the STM arena in the
[development model](../../data/BasicModel_dev4096.xml) at **256 occurrence
slots** (backed by ordered spill slots past the 8 visible roots so right-nested
parses never evict unfinished constituents).

Evaluate `understand(target)` over compact packed node tensors
`[B_active, nodes, D, 2]` with **one shared typed Sigma/Pi operator** (width
$D$) — never pushing intermediate nodes through the `8,100`-row `SparseGraph`.
Project only `idea[target]` into the conceptual field on close (or feed it
into `SharedEncoding.stm` / `act()` when invoked mid-sentence).

```text
ready = is_leaf | (has_cached_idea & closed_binders)
torch.while_loop(
    cond: (~ready[target]).any() & (step < max_nodes),
    body:
        frontier = (~ready) & ready[left] & ready[right]
        idea[frontier] = shared_op(idea[left], idea[right], op, evidence)
        apply body-local lane flip (NOT) or LCA binder marginalization
        ready |= frontier
        step += 1,
)
if ready[target]:
    cache idea[target] (and publish to cognitive field on sentence close)
```

### Simple rules & device guardrails

1. **Use `torch.while_loop` (zero host syncs, native compiler op):** Never
   use a host Python `while` calling `.item()` / `bool()`, and do not replace
   the loop with a fixed unrolled `for` loop. Use `torch.while_loop` with the
   device-only termination condition `(~ready[target]).any() & (step <
   max_nodes)` so PyTorch Inductor, CUDA, Metal and ExecuTorch see the loop as
   a first-class control-flow operator, execute only the actual uncached
   height, and stay guaranteed finite with zero separate height-overflow queue.
2. **Two fixed role ports (`Order`):** After minimalistic grammar retirement
   (`094e60edb8`), every binary rule has exactly two ordered children (with
   `swap` for reordering). Passing `(port_0, port_1)` (`2D` input) into the
   shared binary Sigma/Pi operator preserves asymmetric order (`loves(John,
   Mary)` vs. `loves(Mary, John)`, `gun(oil)` vs. `oil(gun)`) without a
   verb-specific role table.
3. **Scope and bounded binding (`A = 1` fast path, `A_max = 8`, LCA):**
   - Unary `NOT` swaps `(for, against)` **only** on its addressed body; both
     lanes stay live through every gather and op.
   - Sentence-local binder IDs resolve the nearest visible declaration under
     shadowing. Correlated uses share one assignment index so `loves(x, x)`
     combines self-directed pairs before marginalizing (see
     [bind and remember credit](2026-12-18-bind-and-remember-credit.md)).
   - Use an **`A = 1` fast path** when no ambiguous or quantified binder is
     live (zero multiplier on most sentences).
   - Marginalize each binder at the **lowest common ancestor (LCA)** of its
     uses so disjoint clauses do not multiply domains.
   - Cap inline joint assignments at **`A_max = 8`** (configurable up to `16`);
     flag `A > A_max` in the device packet rather than truncating scope or
     silently picking one referent.

## Rollout, credit and acceptance

- **Phase 1:** Independent `enqueue` and `act` gates on the existing parser
  (defaults unchanged).
- **Phase 2:** Parallel disjoint unary edits + 1 binary reduction per round;
  keep `SharedEncoding.stm` stack visibility and drop destructive mid-parse
  `highlight` / `finish`.
- **Phase 3:** Optional parallel `understand(node)` + non-destructive per-node
  cache + compact `torch.while_loop` frontier loop (2 role ports, `A = 1` /
  `A_max = 8` LCA binding). Record issued
  commands and node IDs on the sentence tape; charge pump + per-op costs;
  apply Bellman credit to executed choices and local reconstruction credit at
  matched graph orders; publish updates only at brick commit.
- **Correctness tests:** Verify simultaneous push + reduction + unary edit +
  stroke + optional `understand(node)` at the root cap, failed reservation,
  stale IDs, no cross-sentence binding leakage, and compare both evidence
  lanes against a small sequential WFF reference interpreter covering: partial
  mid-sentence cache reuse, open-binder cache bypass (`loves(x, y)`), role
  swaps, nested negation, quantifier scope, shadowing, correlated `loves(x,
  x)`, disputed evidence, a deep uncached chain completing in one
  `torch.while_loop` pass with `0` host reads and `0` graph breaks, and
  explicit `A > A_max` flagging.
- **Metrics & gates:** Report acknowledged **words/s** (projected SWAG on M4
  Max `MPS bf16` Inductor `--submit-every 2` once trained with low parse
  error: `~250–320 words/s` at `B=16`, `~350–400 words/s` at `B=48`),
  words/pump, drain rounds, cache hit rate, completed WFF rate, semantic
  accuracy and peak memory. Preserve `0/0/0` host/solve/decomp, `0` steady
  graphs, driver `< 10.66 GiB` and 3× reload `age 1.00` gates.
