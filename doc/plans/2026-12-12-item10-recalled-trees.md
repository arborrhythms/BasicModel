# Item 1.0 — Direct recall and concurrent trees in STM

Proposal, 2026-12-12. This follows the [working roots design](2026-12-11-stm-roots-in-cognition.md).
The [existing test](../../test/test_item10_stm_roots.py) finds a stored root after
Sleep and reload and inspects its operands. The next test should put that root
into a live STM beside a newly built tree, apply an operator to it and check
what changes in cognition. Reading back the stored vectors alone cannot pass it.

## What S0 means

Use S0 for a tree free of judgments. Use S1 for a judgment. Keep the
[grammar's IDEA and REL signatures](../ModelLoop.md#sentence-syntax) at each
node. Derive conceptual order independently of category. An order answers what level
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
order in its result. A rowless result must have a unique derivation from its
operator and ordered operands before it can enter order-sensitive execution.

Use one order lookup for any cognitive handle. For a seated concept, resolve its
stable identity to the current inventory row and read the block containing that
row. For a reference, resolve the referent and use its order. For a rowless
application, recursively resolve the operands and apply the grammar's result
rule. A primitive takes its order from its seat or its declared primitive type.
Missing operands or an ambiguous result leave the order unknown. A pass may
reuse a derived result while its inputs, bindings and inventory mapping remain
valid. Expose these results to the chooser, Attention and Σ/Π, including for
ideas that have never been verbalized or stored.

A durable node contains its primitive or operator identity, ordered operand
references and bindings. The schema has no per-node order column. After Sleep
or compaction, restore identities and links first. Recompute order against the
current seats and the same grammar rules used in STM. Trace the derived root
and operand orders at creation, selection, storage, Sleep, reload and
reactivation. Check agreement at each boundary for two Order 2 intensions
and for a permitted mixed-order pair. Reuse the recalled relation as an
operand and check its derived *result* order. Two distinct ideas with equal
numerical values at different orders must retain their separate identities.

### Ramification and recurrence

The proposed `architecture.ramsifiedOrders` setting selects the discipline for
admitting dependencies. With the default `true`, Ramsey ramification requires a
kind's defining members to belong to lower orders. They can come from several
lower orders. A symbol still reads one concept space. Distinguish that
definition from applying a previously defined relation to two Order 2
intensions, whose operand and result orders follow the relation's signature.
The [order ladder](../Orders.md#1-orders-are-sets-of-symbols) describes the
existing membership discipline.

With `false`, admit recurrent dependencies among concepts, including peers in
the same order. A recurrence reads a prior tick's state and publishes its
result at the next tick boundary. Its seat supplies the order of a recurrent
reference, so recursive tree traversal can stop there. In both modes the
finite syntax of an application has ordered operands, grammar categories and
a derivable result order. A cycle of rowless structural operands has no base
case and fails validation. Enable the same mode in admission, the serial
reference, batched execution and reload. Exercise a lower-order definition in
both modes, a same-order recurrent definition across successive ticks in
nonramsified mode, and its rejection under ramification. On loading under a
different mode, revalidate dependencies before exposing roots.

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
4. Extend X11's seat-derived lookup to rowless trees. Replace the temporary
   expression-order fallback in `STMChunks.orders` with recursive derivation
   from the operator and its operands. Expose each root's order in the STM
   view computed for this tick. A higher-order S0 root resolves by the same
   rule as any other root. Unknown orders cannot satisfy a typed application.

**Gate.** Round-trip pure trees at orders 0, 1 and 2, a REL at order 0,
and an IDEA containing a shared REL grandchild. Include projection bounds,
an illegal application and an ambiguous declaration. Check the same legal
choices before saving and after loading.

## 2. Bring a durable entry directly into STM

Use the normal retrieval ranking. At the boundary between retrieval and
execution, turn each selected occurrence into a working root in its stream.

1. Resolve the stable occurrence and its ordered operands through the current
   LTM index. Validate the graph, recursively derived orders, category, closed
   arguments and binding references. Reject dangling links and structural cycles before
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

Version the durable tree schema. Resolve legacy identities to their current
seats and derive rowless orders from their construction. Discard legacy
per-node order fields after validation. Recompute containment bottom-up. Report
unresolved legacy entries and keep them out of typed execution until resolved.
Test old and new checkpoints through Sleep, compaction and reload. Migrate each
reader of the inverse position index to the root view, then remove that index
after parity. Keep the serial executor as a test oracle. Run the bounded
[default suite](../Testing.md) and attach the measurements before making
concurrent execution the default.

## 5. Compute parthood directly on conceptual codes

**Open Item 1.0 task, 2026-12-13.** A recalled tree and a newly formed
tree should be able to answer the same mereological question by applying
an operator to their codes. Keep the graph for learning, provenance and
checking the implementation. Remove graph walks from the execution of
all mereological operators, including calls made by the grammar, attention
and the reverse path.

The [production reads and cross-order conditions](../CodeMereology.md)
describe the first integration. Signed structural coordinates provide
the comparison basis while similarity learns. The exact geometry and
scaling checks below remain open.

### Mirror the graph in each Sigma space

Within an order, let `a ⪯ b` mean that the represented structure makes
`a` a part of `b`, including transitive parts. Require the code comparison
to give the same answer in both directions of the following equivalence.

    a ⪯ b    if and only if    code(a) ⪯ code(b)

Check both directions. Monotone Pi and Sigma operations can preserve
containment while still collapsing two incomparable things onto one code.
A proper part must remain distinguishable from its whole, and unrelated
things must stay incomparable. Do not introduce a new unit interval
constraint. If a normalized view serves similarity, retain the order
information in the code used for parthood.

The position that moves belongs to the Sigma head in its own conceptual
space. A symbol can unite several inputs and supply scalar evidence
through Pi. A low-dimensional placement signal can guide attraction and
repulsion without becoming another factor in the product. Balance the
pull of informative coactivation with the push of the surrounding
population. Retain the strength of a head's activation in its movement.
Check a common instant against shuffled pairings and a uniformly active
field. General activity should not draw every head to the same place.
Any movement must preserve established inclusions and separations.

Use the grammar's order bindings for mixed-order membership. Resolve
the operands into a common, legal comparison space through the typed
symbol or lift operation. Never compare coordinates across independent
Sigma spaces solely because they have equal width. Preserve X11 and
derive order from seats or construction. Keep this contract in both
modes of `architecture.ramsifiedOrders`.

### Operations and evidence

1. Inventory the calls in [StructureRead](../../bin/StructureRead.py),
   [FieldProjection](../../bin/FieldProjection.py), the
   [grammar](../../data/complete.grammar) and their consumers. Record
   which return a truth pair, a code, a witness field or direct members.
   Preserve the [grammar witnesses](../Mereology.md#witnesses-in-the-language-grammar)
   separately from the older numerical scores.
2. Implement directed part and whole, proper part, mutual containment,
   the identity tests, boundary and copart on the codes. Preserve type,
   reference and occurrence distinctions. Keep evidence for and against
   an assertion separately from structural inclusion. A claim made in
   a sentence need not already hold in the learned structure.
3. Compute intersection, union, fusion, overlap, underlap, relative
   complement and connectedness from the encoded constituents, containers
   and grounded locations. Two disjoint wheels may have a common car
   without sharing a part. A common whole must be represented. Inventing
   an arbitrary upper bound would make every pair underlap. Preserve the
   spatial domain and face-adjacency rule for connectedness.
4. Return `parts` and `wholes` by batched code operations. Preserve the
   difference between direct and transitive results. If a bolt is part
   of an axle and the axle is part of a car, the bolt is part of the car.
   A request for the car's immediate parts should report the axle. If the
   graph also asserts a direct car–bolt link, transitive order alone cannot
   recover that fact. Encode the direct membership evidence at write time.
   Keep ordered operands available for analysis and generation.
5. Update affected codes on learning, retraction and consolidation.
   Publish a consistent version to all live roots at the tick boundary.
   Validate after Sleep, compaction and reload. If the representation
   cannot distinguish two required cases, report that limitation before
   retiring the reference implementation.

### Acceptance checks

Use the graph as a test oracle. Compare every ordered pair in chains,
diamonds, incomparable siblings, shared parts and disconnected components.
Include explicit redundant links, conflicting claims, absent evidence,
cross-order membership, and two occurrences of one idea at different
places. Verify exact Boolean answers, graded evidence, witness identities
and gradients where applicable. Run the same cases on recalled and new
roots, singly and concurrently, before and after reload.

Disable graph access during the measured queries. Fail on any traversal
or construction of a transitive closure during a read. At fixed code
width, measure pair queries as depth and edge count grow. Separately
report enumeration cost, code width, memory and update time against the
graph implementation. A wider code or expensive maintenance can offset
a faster query. Record the tradeoff before rollout.

## Branch implementation and rollout

On `codex/item10-recalled-trees`, the grammar contracts bind order
variables at application. Primitive order follows the current seat.
Structural order follows the operator and ordered children. A rule ID
identifies syntax and carries no result order. Changing the inventory
requires revalidation. A checkpoint with unresolved legacy syntax cannot
use a former order label as a substitute.

`ShortTermMemory.recall` resolves selected occurrences and checks capacity
before installing the ordered roots. It materializes the reachable working
nodes on admission, so shared children occupy one slot but a large subtree
can exhaust the node pool even with spare root positions. The durable
occurrence remains pinned. Lazy child materialization is still open.

Use `model.enable_root_execution(concurrent=False, ticks=3)` to exercise
the serial reference or set `concurrent=True` for the batched executor.
The hook runs on the selected streams at sentence close. The attention
policy does not yet independently schedule individual roots during a
sentence. Keep this opt-in pending full-suite and end-to-end timing
evidence. The inverse stack is retired. Its former tuple slot is empty
for positional compatibility.
