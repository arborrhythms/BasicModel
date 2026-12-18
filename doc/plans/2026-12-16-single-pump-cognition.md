# One graph pump per unit of cognition

**Execution contract, 2026-12-16.** Attention drives one traversal
up the graph and one traversal back down. This pair is a **pump**. Open
Attention (OA) takes one pump. Focused Attention (FA) may take many. A
sentence ends independently in each stream. A brick groups sentences for
training and has no cognitive significance.

This specifies a successor to the [current loop](../ModelLoop.md) at
`134e95fd51`. It revises the timing in the [December 15 discussion](2026-12-15-attention-and-cognition.md).
The key decision is **Attention can choose from what the current ascent
revealed. Its choices cannot change the evidence that just came up.**

## Implementation status

The default is `<singlePump>true</singlePump>` under `<architecture>`. It selects the synchronous layout internally and is incompatible
with `laggedRounds`. The other experiments remain independent.

The focused loop in [SentenceAttends](../../bin/SentenceAttends.py) reuses
the opening reading when available. [GraphPump](../../bin/GraphPump.py)
keeps physical expectations separate from raw observations. The ascent
reuses the occurrence bank. Ordinary activity illuminates sensory cortex.
There is no separate look choice or pending word in this schedule. Union and intersection combine
the resident operand directly. Extension and intension consume the two
directions already available. Attention commits directly to motor cortex
with a pressure gate and a separate cursor per stream. An accepted stroke
feeds its position, strongest address and strength into the following pump.

With `viterbiCredit`, the policy learns from the commands actually issued.
With `inverseSigmaPi`, the traversal stages sparse local learning records
for the existing batch commit. `localBoundaryCut` remains separately selectable.
The legacy loop and its trained heads remain available with `singlePump=false`. The [measurements](../Testing.md#single-pump-cognition)
cover the focused schedule. Incremental recomputation of only changed
orders, quality equivalence and retirement of the old heads remain open.

## One pump

```text
       live concepts + symbols + STM
                   │
               Attention ── act() ──→ motor cortex ──→ output()
                   │                                      │
           attend(), operator()                     accepted stroke
                   │                                      │
  cognize() ↑      │      ↓ imagine()                     │
       ↑                       ↓                          │
  gated evidence ←── next sensory expectation              │
  proprioception ←── next pump: action, cursor, clock ─────┘
```

Apex means the decision point after the ascent. Attention can address a
node at any order. It need not reduce the field to a single root. Treat `attend()`, `operator()` and `act()` as functions of
one Attention decision. Every open FA pump must issue an explicit command.
The grammar head may hold when the motor drive is positive. If no
command is available, issue `done`. The initial OA observation is independent
of this FA choice.

A failed command still counts as an attempt and retains its learning cost.
A padded slot is outside the pump count even if the static device loop
evaluates it. Seeing is automatic. Sensory activation alone cannot spend
a turn or keep the grammar head idle.

| Phase | Reads | Publishes |
|---|---|---|
| Admit | Current external occurrence, eligible held percepts, prior expectation and proprioception | The encounter and its provenance |
| `cognize()` | Encounter, graph weights and eligible unit-delay edges | Activations by order, with the addresses used to compute them |
| Attention | These activations, committed STM, legal choices, current budget and cursor | One choice with optional emphasis, one grammar operation and optional motor command |
| `act()` and `output()` | Graph state and STM before sibling edits, pressure, cursor and capacity | Accepted stroke and feedback for the next ascent |
| Apply | The choice and its named operands on the same snapshot | Updated live field, staged STM edits and focus |
| `imagine()` | The resulting field with the matching graph addresses and weights | Downward values by order, next sensory expectation |
| Commit | Staged edits, prediction and feedback | Next field, clock and receipts |

All effects of a choice read the same operands. A binding may change the
field that descends immediately. A sibling action cannot read a newly
pushed STM operand until the following pump. Apply edits once in a
defined order at the barrier. A conflict rejects the incompatible write
and records its cost. There is no dependence on kernel completion order.

### Opening and focus

OA admits the current observation with both possibilities open, performs
the broad ascent and descends for reconstruction. The apex takes the
identity operation, with no selective emphasis or motor drive. No FA
choice, STM push or FA budget is spent. With observation and weights
fixed, changing the preceding sentence's delay, request or motor feedback
must leave opening selection, both evidence lanes and reconstruction
unchanged. Compare the opening reconstruction with the original evidence.
The opening descent seeds the first FA encounter. This lets ordinary
activation direct attention even before a deliberate highlight. It cannot
retroactively filter the opening observation.

On FA pump $t$, admit the sensory expectation committed by the previous
pump. Read delayed edges from the entry snapshot. Record the chosen
operation, the accepted motor write and the updated cursor in
proprioception for the next ascent. Advance the cognitive clock once
and supply its new `.when` as “now” for $t+1$.
Retain each external occurrence's original `.where` and `.when`.

A pump can change activity without acquiring another external observation.
If an operation needs another ascent, preserve its continuation in STM and
charge another pump. An explicit request to cognize or imagine consumes
the corresponding phase of the schedule. No operator may recursively run
a second graph traversal inside its handler.

## Direct enqueue

On each FA pump, the ascent preserves concept activity at each source
location. Attention can choose `enqueue()` on that same pump, including
the first. Among unread locations in the active sentence, select the
concept and location with the greatest sum of positive For and Against
magnitudes. Both lanes must come from that same position. An exact tie
prefers the earlier location and then the first seat in the field. A
supplied lesson can restrict the source positions. It cannot substitute a
lexical concept for the winner. No positive evidence means no leaf.

Deposit the winning physical concept with its evidence, source coordinates,
state and percept support. Carry its identity into scope and parse records.
Only a committed leaf consumes its source. An unsuccessful operation
retains its policy cost. The common descent and the previous ascent
supply the trace for the following pump. The shared Attention encoding,
motor head and opening observation remain available.

The old occurrence sampler, fragment request, pending unit, look policy
credit and lexical arrival forecasts belong to the legacy schedule.
Switching to direct enqueue changes those learning objectives. Keep the
legacy loop available for comparison. Supervised pressure on unread input
now targets enqueue directly. A deliberate `attend()` highlight remains
a separate design question. The old look head is never invoked to provide it.

## How activation directs Attention

**Every active node can influence the next focus.** Its ordinary descending
connections determine which expectations it supports. `attend(node)`
adds deliberate emphasis at an address in that same field. Its salience
may propagate through a shared symbol, a relation or a percept. Preserve
the contribution of other activity. With the explicit highlight removed,
an active concept can still direct attention. With identical concepts at
two places, a highlight can distinguish their occurrences.

`operator()` applies the selected grammatical or conceptual operation to
live activation and STM. A failed precondition costs a choice and leaves
the operands intact. A valid `remember` can stage any eligible WFF as soon
as it is available. `conclude` closes the episode. It creates no result
slot. An attended node can designate an answer and `act()` can express
it. A silent, concluded stream is possible.

For example, seeing a cup activates the concept of a handle. Even without
an explicit highlight, the descent can increase sensitivity to the handle.
Attention can then emphasize the handle of the left cup. The next ascent
uses that emphasis at the left occurrence. A newly heard crash can still
redirect attention while the cup remains in STM.

### The encounter

Keep a bank of raw percepts keyed by occurrence and modality. Encode an
unchanged occurrence once. Reuse the bank across pumps, reapplying the
current expectation to the original evidence. Invalidate changed inputs,
bindings, addresses or weights and propagate affected dependencies.
A repeated look does not mint another witness or raise trust. Keep
unobserved, withheld, excluded and observed-absent cases distinguishable.

For each eligible encounter express the observation $A_t$ and incoming
expectation $E_t$ in the same coordinates. Record the pure pair
$E_t=(E_t^+,E_t^-)$ in `.state` on that reading. Apply the
[encounter rule](2026-12-15-state-and-attention.md#modality-and-the-realization-of-the-encounter)
once, independently to each lane.

$$
X_t^{\pm}=(1-\beta)A_t^{\pm}+\beta A_t^{\pm}E_t^{\pm}
$$

* With $0\leq\beta<1$, unexpected evidence retains at least
  $(1-\beta)A_t^{\pm}$. Preserve raw evidence for reconstruction.
* With $A=(0,1)$, $E=(1,0)$ and $\beta=1/2$, the encounter is $(0,1/2)$.
  A new focus of $(0,1)$ only affects the next encounter.
* Dreaming can supply synthetic white noise at $\beta=1$. The product is
  then noise modulated by expectation. Unit drive reproduces expectation
  exactly. Neither synthetic input nor motor feedback is external evidence.

A local inverse target at a higher order does not apply this bottom mix
again. Preserve the distinction between same-lane sensory selection and
the lane exchange through a negative imaginative route.

## Motor output on every pump

Attention issues `act()` on the graph snapshot that selected it. The
[motor network](../../bin/MotorCortex.py) reads the addressed STM percepts
and the learned present, delayed or lexical source. It commits one stroke
to the canvas before any sibling edit. The next `model.forward()` reads
the accepted location, strongest motor address and strength through
proprioceptive input neurons. Sensory `model.reverse()` reads only the
observed bank and cannot authorize a stroke. Ordinary
imagined speech with closed motor pressure must remain silent.

For the first implementation use an explicit pressure junction. For each
live stream, gate emission on positive pressure, a valid articulation,
nonzero motor activity and an available destination. Begin at threshold
zero. Compare higher thresholds separately. Evaluate the gate every pump
and dispatch stroke work only for emitting lanes.

| Event | Canvas and next proprioception |
|---|---|
| Silent pump | No write, no new column, unchanged cursor. Report silence so the last stroke cannot replay. |
| New addressed stroke | Write its content, strength and `.where` once. Advance cursor and count once. Feed back the accepted stroke and position. |
| Additional activity at the same position | Accumulate on that position under the [canvas rule](../../bin/MotorCortex.py). Preserve its address and count. |
| New position beyond capacity | Reject the write, preserve the cursor and report overflow in the break packet. |
| Conclude or cutoff | Preserve prior accepted strokes. A stop command cancels siblings. Suppress future writes for this episode. |

Zero motor activation gives exactly zero output and zero gradient into
stroke content and articulation weights, including their biases. To learn
when speech is owed, retain separate credit to the pressure decision.
Test that learning signal independently of the silent content path.

`output()` reads **inside the model** on every pump. In packed training it
writes a device canvas. External delivery occurs once for a sound completed
stream at the authorized boundary. Interactive streaming would need its own
publication contract. Keep a pending canvas segment private on failure.
A new sentence receives fresh cursor, pressure, focus and delay state.
Preserve only the context explicitly carried by memory.

## One matched traversal for learning

At each order retain the local input, actual output, route identity and
the corresponding downward target until its update is staged. Use the
same weight version throughout a pump. The [local inverse](../../bin/InverseLearning.py)
distinguishes reconstruction of the actual output from inversion of the
target. For a layer $f$ with local inverse $g$, the remainder is
$r=x-g(f(x))$. The input target is $g(y^*)+r$. The two local inverse
evaluations may share a kernel. Neither warrants an independent traversal
of the full graph. Keep this target distinct from the sensory expectation
that gates the next encounter.

Use [Bellman credit](../../bin/ViterbiCredit.py) for the discrete choices.
Record step costs, failures, terminal obligations and operand links.
Back up within the stream and sentence segment. Route tree credit through
valid children only. Detach recurrent carries at pump boundaries for this
experiment. `localBoundaryCut` controls entry gradients to inverse-trained
stacks. It does not by itself cut every recurrent path. Verify that each
trained parameter has one owner and that no loss disappears at the cut.

## Scheduling and implementation

The following pseudocode specifies data dependencies per stream. The
scheduler batches independent streams. It can evaluate bounded tiles in
parallel and mask padding without consuming a choice for a padded lane.

```text
for tick in bounded_schedule:
    live = admitted & sound & ~closed & within_budget
    encounter = sense(bank, incoming_expectation, feedback, live)
    up = cognize(encounter, entry_delay, live)
    choice = Attention(up, stm, cursor, live)       # OA uses identity
    accepted = output(act(up, stm, choice), canvas, cursor, live)
    field, edits = apply(up, stm, choice)          # attend, operator
    down = imagine(field, up.routes, live)
    stage_credit(up, down, choice, accepted, segment)
    commit(edits, down.sensory, accepted, choice, live)
    # Refresh live status and admit a new segment only at the barrier.
```

A lane finishing its last legal operation commits it before cutoff.
A failed choice and a failed stream have different consequences. Only the
latter suppresses durable writes. A rollover changes the segment identifier
before OA. Reject stale receipts and isolate new-segment credit. No Python
decision may depend on a device value during the brick. Validation on
checkpoint replay belongs to the originating transaction.

Count the actual work. A batch containing several independent full-graph
queries still represents several traversals per lane. The implementation
must visit each required order once per direction for the joint field.
Charge any additional query columns, backward rematerialization and
masked work separately. A cached or unchanged order may require no work.
Report capacity, issued and evaluated lane-turns, active routes, pumps/s
and completed sentences/s together.

### Migration and retirement gates

The existing controls are `synchronousRounds`, `projectOnDemand`,
`sensoryField`, `sigmaPiPredictors`, `viterbiCredit`, `inverseSigmaPi`
and `localBoundaryCut`.

1. Instrument [the focused loop](../../bin/SentenceAttends.py) and
   [occurrence credit](../../bin/LookForecast.py) by direction, order,
   lane and consumer. `synchronousRounds` already batches several requests
   in `Salience.imagine`. The base, focused and motor requests differ in
   delay, gradient ownership and purpose. Inventory those differences.
2. Build a one-stream reference and compare the batched pump against it.
   Keep the other controls independent in [the schema](../../data/model.xsd).
3. Compare the direct sensory route with the legacy look and arrival
   objectives on held-out skills.
   Audit [all six expectation mechanisms](../ExpectationRetention.md#which-expectation-is-being-tested)
   for concealed input, omission, priors, arrival, root and Sleep semantics.
4. Replace the independent motor descent after matching cursor, articulation,
   silence, gradients and replay. Retire the serial training thought loop
   after all remaining legal choices, answers, failures and termination use
   the same pump budget. Keep cold typed inspection and checkpoint migration.

### Acceptance tests

| Test | Required observation |
|---|---|
| OA isolation | Perturb only prior delay, focus or motor state. Opening evidence, selected occurrences, gain and reconstruction are identical. |
| Causality | Change only the current highlight. The encounter is fixed. The next expectation can change. Remove the highlight and retain a route from ordinary activity. |
| Traversal accounting | One ascent and one descent per active pump including simultaneous focus, operation and action. No recursive operator pass, duplicate forecast or output descent. |
| Cache invalidation | Re-gating unchanged raw evidence equals fresh encoding. Replacing one occurrence invalidates its dependents. No extra witness, time stamp or trust. |
| Motor sequence | Emit A, pause, emit B, conclude. Exactly two ordered positions survive. Verify silence, same-position reinforcement, capacity failure and next-pump feedback. |
| Learning | Check local remainder and credit against small hand-computed graphs. Perturb a later segment and require identical earlier credit. Check inactive gradients, pressure learning and optimizer conflicts. |
| Mixed lanes | Interleave failed, silent, partial and completed streams through rollover. Preserve earlier accepted work and reject stale writes. Replay must not double-publish. |
| Hardware | Compare CPU reference and direct MPS bf16 eager and Inductor at S=1,2 and B=4,8. Require 0/1/0 host reads, zero steady new graphs or breaks and driver memory below 10.66 GiB. Compare default behavior to its own baseline. |

### Performance hypothesis

Gemini reported about 65 ms for a traversal and 526 ms for an FA round on
M2, plus 10.96 s at S=1 B=4 and 20.25 s at S=2 B=4 with
`synchronousRounds` and `viterbiCredit` enabled. These are planning inputs.
The forecast path varies with configuration. Measure matched devices,
shapes, completions and objectives before attributing the gap to duplicate
traversals. The ratio is not a predicted speedup.

For 10 completed sentences/s at S=1 B=8, the entire brick has 800 ms.
At 52 scheduled turns that allows about 15.4 ms per turn even before
reserving time for opening, backward and commit. If 65 ms describes a
full batched pump at that shape, sharing the traversal alone falls short.
Measure fewer evaluated turns and less work per active order separately.
