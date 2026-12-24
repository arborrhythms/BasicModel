# Item 0.9 — Build the Attention Cortex during Ascent

## Scheduling target

**Ascent prepares the decision.** While higher orders are still rising, process
settled inputs into AC. Reduce surprise patches, gather learned ports and
prepare independent STM context as soon as dependencies permit. Where
cross-order MTM can still change a value, defer its final reduction or
repair it before use. Summit should only finish dependent work and choose
once. Measure how much work remains between the last graph order and that
choice. An order loop that starts after the graph returns cannot demonstrate
this saving. That is where the current opt-in fold runs in
[SentenceAttends](../../bin/SentenceAttends.py), after cross-order
coactivation in [Attention](../../bin/Attention.py).

**Descent executes the STM formula.** Apply the ready WFF vector at its
address and let the ordinary Σ/Π downward traversal perform the supported
operator work as it reaches the relevant orders. Overlap any independent
preparation with that traversal. First measure what remains after direct
application. Avoid a separate tree walk for work the descent already does.
The [operator tiers](2026-12-23-attention-replaces-language-space.md)
distinguish WFF execution from explicit control decisions.

In the current implementation, `GraphPump.apply` still evaluates the WFF
before activation. `IntensionProcess.apply` adds an operand by default.
`process` includes upward work by default, so calling it unchanged would
repeat Ascent. `Salience.visualize` reads an already descended field.
Treat upward composition as implicit in verb application where possible.
An extra graph `merge` remains unproven. The reference ledger's `merge`
identifies tokens and has a separate purpose.

## MTM traversal

**Read timing is the primary constraint.** Separate choosing `bind()`
from using the resulting identity. In steady state the required order is

`Descent(t) → Ascent(t+1) → MTM identity return → AC(t+1) → Summit(t+1)`.

Use the returned cues and the committed chain membership. Reserving a
bind seat alone does not establish a participant link. Downward projection
through an older snapshot is optional and cannot substitute for this read.
While orders rise, prepare only work independent of pending identity
returns. Any affected AC result must wait or be recomputed before use.

`BASICMODEL_MTM_TREE=1` attaches the active identity links to the ordinary
four-cortex pump. The default remains off. Independent of AC folding,
the implementation takes the snapshot at the end of sensory Ascent,
before grammar can edit a chain. It keeps the existing physical addresses.
A simulated examination retains its isolated Summit read.

For one pole, let $x_i$ be the activation at participant $i$, $m_{ki}$
its mass on chain $k$, and $b_k$ a valid bind cue when present. The
parent drive is $d_k=\max(b_k,\max_i m_{ki}x_i)$. Return
$\max(x_i,\max_k \mathrm{clamp}(m_{ki}d_k,0,1))$ to each participant.
Ignore invalid edges and empty chains. A high order can change a low-order
winner, so delaying that return until after the choice breaks equivalence.
The sparse return replaces the existing Summit coactivation. The current
prototype still waits for the last sensory order.

On the downward path substitute the combined physical request for $x$,
omit bind cues and restrict edges to admitted rows. Expand the compact
request and the sparse returns into physical addresses in one maximum
reduction. The selected point per head remains unchanged. Only the extent
of its physical request may change. Compare against the original inverse
with active chains before considering this behavior for the default.
One graph traversal still costs sparse tensor operations. Count them and
measure the effect on device time separately.

## Withdrawn experiment

[Matched ArborStudio trials](../Testing.md#incremental-attention-and-lagged-sentence-execution-2026-12-23)
measured 229.54 words/s with a lagged tree wave and 247.28 without it.
The schedule below records that experiment. It did not isolate either
early AC preparation during graph production or direct WFF execution
within the downward pass.

## One round

| Phase | Work | What becomes visible |
| --- | --- | --- |
| A · Ascent | Lift percepts and proprioception through cognition. As each order settles, contribute its activation to AC while the next order rises. | A complete AC and the committed STM/MTM context at the Summit. |
| B · Summit | Attention reads the completed snapshot once. Its Language Cortex chooses one legal grammatical or control operation per active lane. Attention heads and Motor Cortex write independently from the same snapshot. | One tree operation with its operand addresses, the attention requests and the motor write. |
| C · Descent | Execute the selected tree operation alongside the downward projection. Join dependent work where its operands become available. | Completed tree results and the sensory return for the next Ascent. |

Preserve the opening open-awareness pass and the lag-one contract
`C(t) ≡ A(t + 1)`. Each steady round has one Ascent and one Descent.
These are dependencies for one operation. In steady tick `t`, Ascent
builds AC for a newer operation while Descent advances an earlier one
in the [incremental sentence](2026-12-19-closed-wff-understanding.md#one-parallel-round-per-active-stream).
Both read the tick-entry snapshot. Descent publishes at the boundary,
so its result reaches Ascent at `t+1`. Track operation IDs across ticks.
No extra integration round is needed to construct AC. Weights remain fixed
throughout a brick. Scheduling grammar separately at different conceptual
orders and adding a tick of delay per order remain future work.

## A · Build AC incrementally

Use [Cortex.forward and Cortex.select](../../bin/AttentionRF.py) as the
whole-field reference. Start each lane's round with empty accumulators.
Read each settled order against the same held prior and modulation as the
reference. Keep both truth lanes and the normalization references for Descent.

- **Surprise.** Compute discrepancy, bias and excess mass as each row arrives.
  Keep one winner per original contiguous patch across the entire graph.
  Carry its score, absolute address and both poles. Higher score wins, with
  the earliest address winning ties. Preserve address normalization and
  zero records for empty or nonpositive patches.
- **Canopy.** Select by mass over the upper slice with its own patch boundaries.
  This completes when the top order settles.
- **Learned ports.** Gather the eight established slots by original slot
  position as their orders arrive. Preserve the final reduction order.
  Wide candidates must see every input. Accumulate their linear contributions
  before applying any nonlinear operation. Keep a single full projection as
  the reference if splitting a reduction changes decisions or costs more.
- **Memory.** Prepare the ordered STM frontier and remaining committed context
  independently where possible. Finalize AC in its existing layout. Submit
  local learning once against the final winners, with the original lane masks.

For example, a patch can straddle Orders 0 and 1. An Order-0 winner survives
an equal score at Order 1. A stronger Order-1 row replaces the complete record.
Neither provisional winner can trigger a grammatical choice.

## B · Choose once at the Summit

The serial dependency is between successive grammatical choices. The next
choice must see the committed tree produced by the preceding choice. Within
a round, the attention heads, operator scores and motor drive can be computed
together. Keep their separate learning signals. A silent motor write and open
awareness consume no grammar turn.

## C · Execute the tree during Descent

Use the [Item 0.9 tree and projection rules](2026-12-21-intension-extension-duality-and-imagination.md).
Issue the selected operation against stable STM child addresses. Execute
independent ready subtrees concurrently, sharing common premises. Respect
child-before-parent readiness even when conceptual orders descend in the
opposite direction. Publish each result once through `STMChunks[IDEA]` and
`STMChunks[READY]`. A pending result cannot be consumed as an empty idea.

For example, when grammar selects an intersection of two dynamic ideas, keep
both intensions in STM. Descend their extensions separately and intersect at
the common lower order specified by the operation. Preserve the two-tick
contract for operations that require it. Carry unfinished work forward without
reissuing the choice or charging it twice. An explicit projection leaves the
original dynamic idea intact.

Keep sensory conjunction in PS and the opening reconstruction in RC separate.
At rollover publish feedback for the next Ascent and clear only completed
lanes. A tree result produced during Descent cannot change the motor write
already issued at that Summit.

## Acceptance

1. Compare incremental AC against the whole-field reference at every Summit,
   including cross-order ties, empty patches, distant candidate inputs and
   ragged lane rollover. Compare scores, choices and local updates.
2. Compare serial and overlapping tree execution on identical choices. Check
   child addresses, readiness, shared premises, delayed results, motor output,
   sensory return and credit. Require identical decisions and sample counts.
3. Trace one Ascent, one Summit choice and one Descent per active steady tick.
   Verify the last order contributes before scoring and no second full-field
   scan is needed for patch selection.
4. Benchmark the same bricks with and without overlap. Record Summit wait,
   GPU overlap, dispatch count, peak memory, rounds per sentence and steady
   words/s. Check Stage 5 and age 1.00 retention. Adopt the schedule only
   after parity and an end-to-end benefit on target hardware.
