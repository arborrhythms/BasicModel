# Item 1.0 — Direct recall and concurrent trees in STM

Proposal, 2026-12-12. This follows the [working roots design](2026-12-11-stm-roots-in-cognition.md).
The [existing test](../../test/test_item10_stm_roots.py) finds a stored root after
Sleep and reload and inspects its operands. The next test should put that root
into a live STM beside a newly built tree, apply an operator to it and check
what changes in cognition. Reading back the stored vectors alone cannot pass it.

## What S0 means

Use S0 for a tree free of judgments. Use S1 for a judgment. Keep the
[grammar's IDEA and REL signatures](../ModelLoop.md#sentence-syntax) at each
node. Record the conceptual order independently. An order answers what level
a value belongs to. A category answers which operations can consume it.
A containment check answers whether the *whole tree* can be stored as S0.

Compute `has_rel(node)` in operand order, children first. It is true if the
node returns REL or any operand has it. Follow structural operand links,
including a quoted or embedded clause, once per distinct node. Do not traverse
incidental associations, provenance or the entire concept graph. For a reference
that stands for an operand tree, resolve that tree's validated summary first.
An unresolved reference cannot certify S0.

| Expression | Root category | Conceptual order | Eligible as S0 |
| --- | --- | --- | --- |
| An individual | IDEA | 0 | Yes |
| A class of individuals | IDEA | 1 | Yes, if its construction contains no REL |
| A class of those classes | IDEA | 2 | Yes, under the same rule |
| A judgment about two individuals | REL | Determined by the rule, possibly 0 | No |
| A relation between two Order 2 intensions | REL | Its own declared result order | No |
| A relation between Order 1 and Order 2 intensions | REL | Its own result order, if this pair is legal | No |
| An IDEA formed by compound with a REL operand | IDEA | Determined by the rule | No |

The last case matters because `compound(S,S)` can return IDEA. Keep the mixed
tree and its actual category in the general WFF store. Do not recast it as a
judgment to fit a two-way storage split. Neither lifting an IDEA nor lowering
a judgment erases containment. A partial application can have a known order
and still be open. Only a closed tree is eligible for durable storage.

## Order in cognition and storage

For example, let A and B be two intensions of classes of classes. A relation
between A and B reads the two Order 2 intensions directly. It need not enumerate
their instances, reduce either to a particular, or automatically lift the result
to Order 3. A signature such as `R(IDEA[i], IDEA[j]) → REL[k]` has three order
positions. The operator declares the constraints that resolve them. It may
require equal operand orders, admit different orders, or preserve an operand's
order in its result. An unconstrained result needs an explicit witness.

Expose one order lookup for any live cognitive handle, including an idea that
has never been stored, an STM root, a recalled operand and a relation used as
an operand. A seated handle resolves through its inventory block. A temporary
result carries a witness in cognition for its lifetime. When a concept becomes
seated, verify agreement before replacing that witness. STM gathers the orders
of active roots from that same lookup for the chooser. Attention and Σ/Π must
be able to use the order even when no verbal tree is present.

At a durable write, save each node's resolved order with its stable identity
and ordered operand references. Retain the order even when Sleep replaces a
physical seat. On recall, use it to select the appropriate order block and
validate the resulting cognitive handle before exposing it. Trace root and
operand orders at creation, selection, storage, Sleep, reload and reactivation.
Assert equality at all six boundaries for a relation over two Order 2
intensions and for a permitted mixed-order pair. Reuse the recalled relation
as an operand of another application and check that its *result* order governs
that use. Also test two ideas with equal numerical values at different orders
so neither storage nor batched execution merges them by value alone.

## 1. Give the grammar an order contract

1. Inventory the operators in [complete.grammar](../../data/complete.grammar)
   and the generated catalogs in `bin/Language.py`. For each existing signature
   list input categories, result category, operand order constraints, result
   order and any remaining argument places. Preserve the existing surface names.
2. Allow signatures to bind order variables across inputs and the result.
   For example, the proposed notation `IDEA[k] → IDEA[k+1]` describes an
   available lift. A preserving operator uses the same variable on both sides.
   Independent variables allow mixed orders where the operator permits them.
   A judgment's order follows its declared result contract. Taking a second
   argument need not change order. Do not infer order from depth or arity.
3. Resolve variables against the configured inventory blocks. Compile the
   resulting legal combinations into bounded tables for chooser, execution
   and reverse. Reject ambiguous signatures at catalog construction. A missing
   projection, invalid order or wrong category at runtime charges one failed
   action and leaves all roots and bindings intact.
4. Use the concept seat for a seated node and the result witness for a rowless
   expression, as in `STMChunks.orders`. Expose each root's order in the STM
   view. Persist enough information to recover it on every LTM operand, including
   higher-order S0 roots. Validate a stored witness against any resolved seat.
   A missing order is unknown. Never substitute zero just because the tree is S0.

**Gate.** Round-trip pure trees at orders 0, 1 and 2, a REL at order 0,
and an IDEA containing a shared REL grandchild. Include projection bounds,
an illegal application and an ambiguous declaration. Check the same legal
choices before saving and after loading.

## 2. Bring a durable entry directly into STM

Use the normal retrieval ranking. At the boundary between retrieval and
execution, turn each selected occurrence into a working root in its stream.

1. Resolve the stable occurrence and its ordered operands through the current
   LTM index. Validate the graph, order witnesses, category, closed arguments
   and binding references. Reject dangling links and structural cycles before
   publishing a root. Recurrent activity remains legal across ticks.
2. Reserve root slots and MTM references for the selected entry. A WFF selected
   as a unit must fit as a unit. On insufficient space release the reservation
   and preserve the old roots. A separately selected single clause needs only
   its own reachable operands. A repeated selection can refocus a live handle.
3. Install a read-only reference to the durable tree in the ordered STM array.
   Resolve children on demand through the same node interface as local chunks.
   Keep the original occurrence, ordered roles, scope, time, evidence and
   identity bindings available. Leave the surface trace optional. Do not tokenize,
   parse, nominate words, call the motor path or replay the original sentence.
4. Pin the referenced entries through MTM until the last live root, parent,
   binding or pending operation releases them. Sleep may move rows only if
   handles are remapped consistently. Extend a recalled tree by allocating
   the changed path locally. The durable entry and other roots remain unchanged.
5. Recall grants access. It neither asserts truth nor spends a
   `memoriesPerSentence` write. Only an explicit successful `remember` of
   an eligible root consumes that allowance. Keep the default at one.
   `stmCapacity` bounds simultaneous roots independently.

**Gate.** Save two role-reversed clauses, close, run Sleep, reload, recall
both into one stream and a third tree into a second stream. Disable verbal
replay in the test. Inspect both operand orders and original occurrences.
Apply one root, release the other, reuse seats, then recheck the survivor.
Exercise full capacity, a stale occurrence, an unchanged re-selection and
a failed reservation. Verify reference counts and zero unintended writes.

## 3. Run several trees in one attention loop

First implement a serial reference over the same STM root array. On each tick
freeze the incoming field, delayed state and bindings. Gather the ready nodes
of selected trees, whether recalled or built in this sentence. Keep each
parent waiting for its required operands. A suspended root retains its unfilled
roles. Attention can resume it without rebuilding earlier applications.

Then batch independent ready nodes by operation, order signature and tensor
layout. Use bounded node and edge arrays with active masks. Preserve stream,
root, node and operand indices through gather and scatter. Evaluate a shared
node once only when its inputs, bindings, time and context agree. Accumulate
each use's gradient. Distinct occurrences with equal values retain distinct
identities. Combine concurrent evidence using the existing two-lane law at
the tick boundary. Serialize dependent writes in the reference order. A read
that needs a newly committed value waits until the next legal tick.

For example, recall “Alec helped Bea” and “Bea helped Alec” while constructing
a new question. At the first tick both roots can read their people together.
At the next eligible tick apply each verb to its own ordered roles. Compare
the two results separately against the question. Dropping one hypothesis
must leave the other intact. No implicit AND, OR or pooled sentence is created.
Only an explicit grammar operation combines the claims.

**Gate.** Compare serial and batched runs on identical captured inputs for
one, two and the maximum live roots. Include shared children, conflicting
bindings, opposing evidence, ragged streams, a suspended application and a
fully idle stream. Compare choices, costs, per-tick states, gradients, writes
and recovery of exact roles in eager and full-graph CPU runs. Vary live counts
without changing allocation shapes. Report graph count, peak memory, number
of Σ and Π calls, live nodes, ticks and sentences per second at equal budgets.

## 4. Migrate and release

Version the durable tree schema. Recover legacy order from a seated concept or
an unambiguous derivation. Recompute containment bottom-up on load. Report
unresolved legacy entries and keep them out of typed execution until resolved.
Test old and new checkpoints through Sleep, compaction and reload. Migrate each
reader of the inverse position index to the root view, then remove that index
after parity. Keep the serial executor as a test oracle. Run the bounded
[default suite](../Testing.md) and attach the measurements before making
concurrent execution the default.
