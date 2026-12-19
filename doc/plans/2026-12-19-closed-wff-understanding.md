# Build the sentence in STM and understand its root in one graph pass

**Item 1.0 proposal for Gemini review, December 19, 2026.** This extends
[single-pump cognition](2026-12-16-single-pump-cognition.md). No runtime
change or speedup is claimed.

A reader can take in a word, work on the sentence and speak in the same
round. The sentence is a well-formed formula (WFF) of word-concepts.
Construction preserves the instructions for producing an idea. Only
`understand(root)` executes those instructions in cognition.

## One round per active stream

| Stage | Limit per round | Effect |
|---|---|---|
| `attend()` | Implicit every pump | The previous imagination guides the ascent. The current field supplies the attended concept. |
| `enqueue()` | Zero or one | Accept one located word-concept as a new STM leaf. |
| Unary tree operations, including `interpret()` | One per independent target | Resolve a symbol to its lexical concept, annotate it or wrap an existing subtree. |
| Binary tree operation | Zero or one | Replace two eligible roots with one ordered parent. |
| `act()` | Zero or one | Commit a stroke directly to motor cortex. Feed it back through proprioception on the next ascent. |

Attention reads one snapshot. Give enqueue and act independent gates and
retain one binary choice. Score unary operations over eligible node addresses.
A single learned choice per target suffices. Run disjoint edits together.
For the first implementation, reserve the binary operands first and mask
conflicting unary writes. A dependent edit waits until the next round.
An existing mandatory lexical interpretation satisfies the corresponding
unary step exactly once.

Address operands by stream, sentence generation and node ID. Select them
before changing the root array. Commit the reduction and append the incoming
leaf atomically. For example, reducing A and B while admitting C leaves
`[op(A,B), C]`. This works even at the root limit if the reduction succeeds
and the node arena has room. Otherwise retain the unread occurrence. Advance
the sensory cursor only on acceptance. Act reads the snapshot Attention
selected from, so a stroke cannot accidentally use a replacement operand.

For N leaves a binary tree needs N−1 reductions. One binary slot matches
sustained intake. Dependencies can still require a drain after the last word.
A starved stream with no command does no work. End of input alone never
certifies a complete sentence.

## What changes in the parser

At `782129b9e`, [Attention](../../bin/Attention.py) draws enqueue and grammar
from the same menu. [GraphTree.attach](../../bin/GraphTree.py) highlights
each new node and its operands. [SentenceAttends](../../bin/SentenceAttends.py)
calls `GraphTree.finish` to write the next ascent's answer back into STM.
The optional [root executor](../../bin/RootExecution.py) can advance roots
over several ticks. The existing [BasicModel.understand](../../bin/Models.py)
accepts external input. Keep that API and give its internal closed-root
operation a distinct typed entry point.

Keep the STM tree and grammar journal. Each node carries its operator or
lexical concept, ordered child IDs, syntactic category, semantic roles,
evidence lanes, occurrence region, time, state and binding information.
Parsing can consult lexical meaning, agreement, valency and scope. It
records a modifier restriction or negation without applying it to the
cognitive field. Remove intermediate highlight, semantic seed injection
and result-peak replacement from this path. Ordinary sensory pumps continue.

Close only when input is accounted for, one well-typed root covers the
sentence and required interpretations and bindings are resolved. Validate
reachability, arity, types, acyclicity and scope. A partial or failed parse
cannot publish an idea from its newest leaf. Pin the closed tree until its
result commits, including across per-lane ring turnover.

## How one pass evaluates a nested expression

**One pass means one bottom-up traversal of the conceptual graph.** Each
logical level runs once for the participating batch. Its ordinary downward imagination
still runs once in that pump. There is no pump per subtree. A parent depends
on its children, so one pass can contain several successive graph orders.

### Size the graph for ordinary English

Make depth a provisioned property of the graph. The
[development model](../../data/BasicModel_dev4096.xml) admits 64 words,
holds eight live roots, reserves 128 STM nodes and has five conceptual
layers. These limits describe different resources. A fully left-nested
64-word expression already uses 127 nodes and 63 binary levels before
semantic unary operators. Neither five layers nor eight roots should
limit its execution depth.

Start with **256 occurrence slots and 128 logical composition levels**
above the leaves for the 64-word profile. This accommodates 64 leaves,
63 binary nodes and 64 semantic unary nodes even if all 64 unary nodes
lie on the longest path (191 nodes, height 127). This is an initial
engineering bound, not an estimate of typical English syntax. For a
profile with W leaves and U semantic unary nodes, provision at least
2W−1+U slots and W−1+U levels. Count any additional semantic dependencies
in those bounds. Reserve room in the journal and parse budget too.

Extend the graph with sparse, feed-forward occurrence levels sharing
the same typed Sigma/Pi operator banks across depths. A level reads
earlier occurrence values exactly once for each parent. Sharing weights
does not share intermediate values. Do not clone the full conceptual
inventory per level or rerun the sensory graph. Store one packed array
of nodes with level offsets. A bounded device loop ends at the deepest
live root in the batch. Process only its occupied buckets without a host
depth read. One pass still has a sequential critical path proportional
to actual height. Measure the cost of that path.

Require zero depth or arena overflows on the agreed English evaluation
corpus, including nested relative clauses, coordination, negation and
quantifiers. Report median, p99 and maximum height, nodes and simultaneous
roots. Grow the profile before acceptance if coverage falls short.
Stress-test both branching directions. A right-nested parse may also
need more than eight pending roots. Keep the eight visible roots backed
by ordered device-resident spill slots in the same STM arena, restoring
them as reductions free space. Never evict an unfinished constituent.

### Compile addresses while constructing the WFF

Use the existing bounded device node arena. A leaf has height zero. On
attachment record the parent's height as one plus the maximum child height,
and append its ID to the appropriate order bucket. Pure lexical annotations
consume no order. Bucket entries are addresses and routing metadata only.
No intermediate conceptual activation is computed during construction.

At close select the root's reachable entries and freeze the binding
environment. Use a fixed-width, masked gather for each order. A shallow
child remains addressable when its sibling is deeper. Route through the
existing lower-order source columns, or carry its value unchanged if an
order accepts only the immediately preceding order. Reuse the same
Sigma/Pi weights for occurrences of the same operation across levels.
Occurrence slots are temporary activation addresses, never new concepts.

### Preserve three distinctions before projecting the idea

1. **Order.** Route each child into a distinct role port. For a transitive
   predicate, the agent and patient occupy different columns even when
   their concept inventory is shared. Preserve the grammar's mapping from
   surface position to semantic role. A commutative sum of the children
   loses this information.
2. **Scope.** Evaluate a modifier, quantifier or negation only over its
   addressed body. Keep separate occurrence slots for nested applications.
   In the four-valued logic, negation exchanges the body's for and against
   lanes. It does not negate the entire field. Keep both lanes through
   every gather and local operation.
3. **Binding.** Give each binder a sentence-local identity. Record each
   bound use's lexical binder address or equivalent relative scope index.
   Resolve the nearest visible declaration under shadowing. Gather its
   shared referent at every use while retaining distinct occurrence roles.
   Renaming a bound variable must leave the result unchanged. For uncertain
   references preserve the [weighted identity alternatives](2026-12-18-bind-and-remember-credit.md).
   Correlated uses share one alternative index. Combine their contributions
   before marginalizing, so two uses of one pronoun cannot independently
   choose different people. Binding links are environment reads, never
   recursive child edges.

For example, with a shared identity distribution over John and Mary,
`loves(x,x)` combines the two self-directed possibilities. Averaging each
argument separately would introduce spurious John/Mary cross-pairs.
Quantified variables that range over a finite domain use the same assignment
axis. Reduce that axis at the owning quantifier, inside-out, according to
its semantics. Anaphoric confidence weights and logical quantifiers have
different reduction rules.

### Execute at the next ascent

The final edit occurs after the current ascent. Schedule one explicit
`understand(root)` on the next pump. Fuse the following routes into the
ordinary conceptual order traversal, with a close mask per lane.

```text
value[leaf, assignment] = lexical evidence or bound referent
for each conceptual order k, once in increasing order:
    nodes = reachable active entries in bucket[k]
    ports = gather(value, nodes.ordered_children, assignment)
    routed = select role columns and operator support for each occurrence
    value[nodes] = order[k](routed, ports, nodes.evidence)
    apply the declared local lane or scope reduction at its owning node
idea = project(value[root], current cognitive context)
```

Pi combines the operator and role-specific evidence for each matched
assignment. Sigma collects the resulting features in the appropriate
conceptual basis. Use the existing signed evidence algebra. Include
the final projection in the root order's output. Only that result can
update the common idea field. The field contains conceptual activation
without child pointers, variable names or grammatical relations. The WFF
remains separately available for replay, verbal reconstruction and credit.
Distinct routing makes distinctions representable. Learned weights can
still collapse them, so test the final idea as well as the routing.

For `NOT(LOVES(John,Mary))`, order zero supplies the two people. Order one
evaluates LOVES with John in the agent port and Mary in the patient port.
Order two swaps the evidence lanes of that result. Reversing the people
changes the order-one inputs. Moving negation to a child changes which
evidence is exchanged. No intermediate node triggers another ascent.

**Capacity is an explicit condition.** This works when the dependency
height fits the provisioned levels, the role routes exist and the live
assignment product fits the configured budget. An unrestricted recursive
language has no such bound. Measure all three limits before enabling this
path. Flag unsupported cases in the device packet and retain the WFF for
explicit deferred execution. Never truncate scope, silently choose a
referent, count a multi-tick fallback as one pass or acknowledge a deferred
sentence as understood. Operators requiring a new observation or an
external action remain separate commands.

## Credit, rollout and acceptance

- First implement independent intake and motor gates with the existing
  parser. Then add parallel unary edits and a single reduction. Finally
  compare closed-root execution against a small sequential interpreter
  of the same WFF semantics. Keep defaults unchanged during review.
- Record issued commands and node IDs together on the sentence tape.
  Charge one pump cost per transition plus individual operation costs.
  Apply Bellman credit to executed choices using the shared successor.
  Use local reconstruction credit at the matched graph orders. Publish
  updates only at a successful brick commit. Test rollback and mixed
  completed, draining, starved and failed lanes.
- Test simultaneous push, reduction, independent interpretation and stroke
  with a full root array. Check failed reservation, stale node IDs, exact
  input consumption, motor feedback and no cross-sentence binding leakage.
- Compare both evidence lanes with the interpreter on asymmetric role
  swaps, nested negation, swapped quantifier scope, repeated concepts,
  alpha-renaming, shadowing, correlated bindings and disputed evidence.
  Include unseen combinations and one case beyond each capacity bound.
- Instrument a closed sentence. Require zero intermediate semantic
  readbacks, one root publication and exactly one visit per conceptual
  order during understanding. Check that no hidden tree replay or second
  traversal occurs inside an order.
- Report **acknowledged words per second**, words per pump, drain rounds,
  successful WFFs, deferred fraction, semantic accuracy and peak memory
  against the same corpus and weights. Include the close pump and any
  deferred work in total time. Preserve the host, solve, decomposition,
  steady compilation and reload age gates. Compare the savings against
  extra routing and assignment work before retiring the old executor.

**Gemini review request.** Review the shared-weight depth extension and
role-specific support for the grammar, and measure
the largest simultaneously live binding domain. These determine how much
of the corpus can use one-pass understanding without loss.
