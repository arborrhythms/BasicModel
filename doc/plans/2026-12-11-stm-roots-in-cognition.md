# Item 1.0 — STM as an array of roots in cognition

Proposed 2026-12-11. This extends the [tree rules](../ModelLoop.md#tree-rules) and the
[complex WFF contract](2026-12-10-complex-wff-and-fork-retirement.md).

## First milestone — one remembered tree per sentence

Keep `memoriesPerSentence` as a positive integer model parameter with a default
of **1** when omitted. It sets the maximum number of closed roots a stream can
add to the current sentence's WFF. Only a successful `remember()` consumes a
slot. Once full, further calls follow the existing no-room rule and leave the
saved tree intact. The next sentence starts with the full allowance.

The limit is independent of `stmCapacity`. Attention may build, share and suspend
several fragments before committing one tree. First verify that path end to end.
Use values above one only for the later multi-root experiments below.

## The verbal tree is a scratchpad within cognition

Both the verbal tree and the object tree are subgraphs of cognition. A verbal
node represents a construction, such as a noun phrase or a verb phrase awaiting
its subject. Even an unfinished construction is a cognitive object that attention
can select and reactivate. MTM manages temporary nodes in both trees.

We expect a verbal construction over Order 0 particulars to live around Order 1.
For example, in *Alec helps Bea*, the phrase *helps Bea* can be an Order 1
object available to cognition before it takes *Alec* as subject. Its order
depends on what it abstracts over. Neither the number of words nor the depth
of the parse determines it.

The verbal tree is a formula for constructing the object tree. While reading, attention
needs word order, grammatical applications, open argument places and the ability to
return to an earlier fragment. Keep those dependencies in the verbal tree. As soon as
an application is understood, its result is available in cognition, even while the
rest of the sentence remains open.

Represent STM for each stream as a bounded, ordered array of symbol indices
referring to active roots of either tree in cognition.
Each live root identifies a fragment that attention can select, extend, suspend or
drop. The active root supplies the head used by the existing grammar. Ordered links
from a node to its operands preserve the derivation. Roots can share a subtree, so
the combined structure is a directed acyclic graph within recurrent cognition.
Keep recurrence across ticks distinct from the operand links within a derivation.

The array need not hold a second copy of each node's intension or conceptual order.
Use symbol indices at the interface and derive order from the concept's seat.
Keep grammatical information only while something needs it, including any surface
trace required for exact wording. No separate parsing stack is assumed.

## Application consumes arity, recursion consumes time, and abstraction increases order.

In *Alec helps the man who carries the box*, suspend `helps(Alec)` as one root
while building *the man who carries the box* under another. Resume the first root
with the second as its argument. A partially applied verb must retain the capacity
to act on a new operand. Replaying its old activation alone does not establish this.
Test that capacity before retiring the current STM tree.

This example fills the subject first. An object-first grammar can instead construct
the VP `helps(Bea)` and apply it to Alec. Preserve which argument was filled in
either derivation. Reversing subject and object must change the event. A binary
dependency can therefore execute as successive unary applications without raising
the remaining operand at each tick.

For *I saw the man with the telescope*, share the understood noun phrases.
One root attaches the telescope to the man, another to the seeing. Extending one
root must leave the other available. Attention may keep both until context supplies
evidence for an attachment.

## MTM manages temporary nodes

Extend the temporary concept and pass-through symbol machinery used by `bind()`.
MTM allocates nodes for STM, tracks live references and reclaims unused nodes.
Creating a fragment does not itself assert that two mentions have the same identity.
Attention still selects an explicit binding.

- `enqueue()` brings a symbol into the working set. `apply()` and `process()`
  build or advance the selected application in cognition. `dequeue()` presents the
  resulting symbol back to cognition without copying an entire tree.
- When an application extends a shared fragment, retain the original and allocate
  the changed path. A root, a parent link, a pending clause or a binding can keep
  a node alive. `drop()` and sentence close release only the references they own.
- MTM holds indices into CognitiveState and LTM. Indices retained by MTM survive
  sentence close. Sleep protects the corresponding LTM entries until release.
  A durable clause must remain reconstructible after temporary seats are reused.

## Later milestone — execute several object trees together

See the [implementation plan and acceptance tests](2026-12-12-item10-recalled-trees.md) for direct recall, S0 eligibility and typed execution.

Keep one attention loop. Each successful `remember()` contributes the selected
closed object tree to the row's WFF and leaves the working roots intact. Repeating
the call on an unchanged root adds nothing. Preserve the ordered operands of each
clause. The WFF is a collection of clauses with no pooled intension of its own.

On `recall()`, make the retained object roots available to the same executor.
Retrieval concludes nothing. A WFF from LTM and clauses assembled during the
current reading can both supply work without replaying their verbal derivations.

At each tick, gather applications whose operands are ready across all selected
roots. Evaluate independent applications together through Σ and Π against the same
incoming field. A parent waits for its operands. Compute a shared subexpression
once when its inputs and context agree, preserving every use and its gradient.
Keep the existing delay boundary and combine simultaneous evidence on the two
`.state` lanes. A root index is bookkeeping and adds no new state label.

Top-down activation can create interference. Batch disjoint writes and combine
additive contributions. Where one operation must observe another's update, retain
their dependency and execute them in order. Compare against a serial execution
with the same tick boundaries and evidence contributions.

For generation, `reverse()` can recover a verbal factorization of an object tree.
Different wordings can express the same event. Measure event recovery separately
from exact wording with a retained surface trace.

## Exit experiment

1. Verify that attention can recover the unfinished verbal node from its STM
   root index in cognition and resume it without a separate parse tree.
   Compare the nested sentence with and without suspension. Vary the final object
   and swap the roles. Check the resumed verb's result, argument order and conceptual
   order against uninterrupted execution.
2. Construct both telescope attachments. Drop one root, reuse its freed seats and
   verify that the surviving root still reads the shared fragments correctly.
3. With the parameter omitted and with an explicit `1`, verify identical behavior.
   An open root consumes no slot. Remember one closed tree, try a different closed
   root and verify that the first tree survives. Close, run Sleep, reload and
   recall it. Check that the next sentence can remember a tree of its own.
4. With `memoriesPerSentence=2`, remember two closed clauses, close the sentence,
   run Sleep, reload and recall.
   Verify both operand trees and any live bindings. Release the last reference and
   check that ordinary reclamation can proceed.
5. Compare serial and parallel execution for disjoint, shared and conflicting
   applications, including agreeing and opposing evidence. Check values, gradients
   and operator choices in eager and compiled runs. Report peak memory, live nodes,
   Σ/Π passes and sentences per second at the same batch and brick size.
