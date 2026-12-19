# Build the sentence in STM and understand its completed WFF in one pass

**Item 1.0 specification (revised after review, December 19, 2026).** Extends
[single-pump cognition](2026-12-16-single-pump-cognition.md). No runtime
change or speedup is claimed yet.

A reader can take in a word, edit the parse tree and speak in the same round.
Parsing constructs a well-formed formula (WFF) purely in STM — **never running
partial mid-parse `understand()`** — so grammatical structure, syntactic
categories, valency and binding links stay intact until the sentence closes.
`understand(root)` executes **only on a completed WFF**, once, in a compact
shared-weight evaluator, projecting only the final root into the conceptual
field.

## One parallel round per active stream

| Stage | Limit per round | Effect |
|---|---|---|
| `attend()` | Implicit every pump | Previous imagination guides the ascent; the current field supplies the attended concept. |
| `enqueue()` | 0 or 1 | Accept one located word-concept as a new STM leaf. |
| Unary tree ops (incl. `interpret()`) | 1 per independent target | Resolve a symbol to its lexical concept, annotate it or wrap a subtree. |
| Binary tree op | 0 or 1 | Replace two eligible roots with one ordered parent. |
| `act()` | 0 or 1 | Commit a stroke directly to motor cortex; proprioception feeds it back next round. |

Attention reads one snapshot and gives `enqueue` and `act` independent gates
alongside one binary choice. Reserve binary operands first and mask conflicting
unary writes; dependent edits wait for the next round. An existing mandatory
lexical interpretation satisfies its unary step exactly once.

Address operands by `(stream, sentence generation, node ID)` before editing
the root array. Commit the reduction and incoming leaf atomically (for example,
reducing `A` and `B` while admitting `C` leaves `[op(A,B), C]`), even at the
root cap when the reduction succeeds and the arena has room; otherwise retain
the unread occurrence and do not advance the sensory cursor. `act()` reads the
pre-edit snapshot.

Clean $N$-word sentences need $N-1$ binary reductions, so one binary slot
keeps pace with intake (~`N + 2` to `N + 3` pumps including drain). Starved
streams do no work; end of input never certifies completion.

## Completed-WFF-only parsing (no partial `understand()`)

At `782129b9e`, [Attention](../../bin/Attention.py) draws `enqueue` and
grammar from one menu, [GraphTree.attach](../../bin/GraphTree.py) highlights
each new node and operands, [SentenceAttends](../../bin/SentenceAttends.py)
calls `GraphTree.finish` to write the next ascent's answer back into STM, and
the optional [root executor](../../bin/RootExecution.py) can advance roots over
several ticks. Keep [BasicModel.understand](../../bin/Models.py)'s external
API and give closed-root execution a distinct typed entry point.

- **No partial semantic evaluation:** Evaluating subtrees mid-parse can drop
  grammatical category, valency or binding information needed later in the
  sentence. During parsing, record operators, ordered child IDs, syntactic
  categories, evidence lanes, occurrence region, time and binding metadata in
  STM without modifying the conceptual field.
- **Keep STM visible to `Attention`:** Remove intermediate
  `GraphTree.highlight`, semantic seed injection and `GraphTree.finish`
  result-peak replacement from this path, while keeping `SharedEncoding.stm`
  exposing the root stack's lexical concepts, categories and head summaries so
  the parser can make attachment and valency decisions.
- **Close strictly:** Invoke `understand(root)` only when input is accounted
  for, one well-typed root covers the sentence, and required interpretations
  and bindings are resolved (validating reachability, arity, types, acyclicity
  and scope). A partial or failed parse never publishes an idea from its newest
  leaf. Pin the closed tree until its result commits, including across ring
  turnover.

## Compact one-pass `understand(root)`

Run `understand(root)` **only for closed lanes**, over **compact packed node
tensors** `[B_closed, active_nodes_at_level, D, 2]` using **one shared typed
Sigma/Pi operator** (width $D$) reused across levels — **never** pushing
intermediate WFF levels through the `8,100`-row `SparseGraph`. Project **only
the final root** `[B_closed, D, 2]` into the `8,100`-row conceptual field once
at the end.

```text
value[leaf, assignment] = lexical evidence or bound referent
for level k = 1 .. K_fast (compact shared-weight Sigma/Pi; closed lanes only):
    nodes  = reachable entries in bucket[k]
    ports  = gather(value, nodes.children, assignment)   # (port_0, port_1)
    value[nodes] = shared_op(ports, nodes.op, nodes.evidence)
    apply body-local lane flip (NOT) or LCA binder marginalization
idea = project(value[root], current cognitive context)
```

### Three simple bounds

1. **Arena vs. compiled fast-path depth (`K_fast = 8`):**
   Provision the STM arena in the [development model](../../data/BasicModel_dev4096.xml)
   for **256 occurrence slots and 128 max height** (backed by ordered spill
   slots past the 8 visible roots so right-nested parses never evict unfinished
   constituents). Do **not** run 128 masked levels on every pump. In the hot
   compiled brick, evaluate a fixed depth cap of **`K_fast = 8`** (typical
   English binary parse height). Flag rare `height > K_fast` trees in the
   device packet and route them to explicit deferred execution — never truncate
   scope or silently drop a sentence.
2. **Two fixed role ports (`Order`):**
   After minimalistic grammar retirement (`094e60edb8`), every binary rule has
   exactly two ordered children (with `swap` handling reordering). Passing
   **two fixed ports** `(port_0, port_1)` (`2D` input) to the shared binary
   Sigma/Pi operator preserves asymmetric order (`loves(John, Mary)` vs.
   `loves(Mary, John)`, `gun(oil)` vs. `oil(gun)`) without a verb-specific
   role table.
3. **Scope and bounded binding (`A = 1` fast path, `A_max = 8`, LCA):**
   - Unary `NOT` swaps `(for, against)` **only** on its addressed body; both
     lanes stay live through every gather and op.
   - Sentence-local binder IDs resolve the nearest visible declaration under
     shadowing. Correlated uses share one assignment index so `loves(x, x)`
     combines self-directed pairs before marginalizing (see
     [bind and remember credit](2026-12-18-bind-and-remember-credit.md)).
   - Run an **`A = 1` fast path** when no ambiguous or quantified binder is
     live (zero multiplier on most sentences).
   - Marginalize each binder at the **lowest common ancestor (LCA)** of its
     uses so disjoint clauses do not multiply domains.
   - Cap inline joint assignments at **`A_max = 8`** (configurable up to `16`);
     defer trees exceeding `A_max` rather than truncating or choosing one
     referent.

## Rollout, credit and acceptance

- **Phase 1:** Independent `enqueue` and `act` gates on the existing parser
  (defaults unchanged).
- **Phase 2:** Parallel disjoint unary edits + 1 binary reduction per round;
  keep `SharedEncoding.stm` stack visibility and drop mid-parse `highlight` /
  `finish`.
- **Phase 3:** Compact completed-WFF-only `understand(root)` (`K_fast = 8`,
  2 role ports, `A = 1` / `A_max = 8` LCA binding). Record issued commands and
  node IDs on the sentence tape; charge one pump cost plus per-op costs; apply
  Bellman credit to executed choices and local reconstruction credit at matched
  graph orders; publish updates only at brick commit (test rollback and mixed
  completed, draining, starved and failed lanes).
- **Correctness tests:** Check simultaneous push + reduction + unary edit +
  stroke at the root cap, failed reservation, stale IDs, no cross-sentence
  binding leakage, and compare both evidence lanes against a small sequential
  WFF reference interpreter on role swaps, nested negation, quantifier scope,
  shadowing, correlated bindings (`loves(x, x)`), disputed evidence, and
  explicit deferral past `K_fast` / `A_max`. Require zero mid-parse semantic
  readbacks and one root projection per closed sentence.
- **Metrics & gates:** Report acknowledged **words/s** (projected SWAG on M4
  Max `MPS bf16` Inductor `--submit-every 2` once trained with low parse
  error: `~250–320 words/s` at `B=16`, `~350–400 words/s` at `B=48`),
  words/pump, drain rounds, completed WFF rate, deferred fraction (`height >
  K_fast`, `A > A_max`), semantic accuracy and peak memory. Include close and
  deferred work in total time. Preserve `0/0/0` host/solve/decomp, `0` steady
  graphs, driver `< 10.66 GiB` and 3× reload `age 1.00` gates.
