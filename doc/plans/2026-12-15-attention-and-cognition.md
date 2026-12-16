# Alternating Attention and Cognition

**Discussion draft. No scheduling or network change has been made.**
The [multiplicative evidence rule](2026-12-10-open-state-attention.md#the-way-up-the-filter)
can be evaluated independently of this proposal.

The companion [state and attention experiment](2026-12-15-state-and-attention.md)
asks how a perceptual reading supports modal alternatives and local
learning across orders. Test it independently of the timing change.

## What happens on every round?

Consider hearing a loud crash while reading. A weakly attended sound can
outweigh a quiet, closely attended sound. Turning to identify the source is
a further decision. A person can also prepare to speak and remain silent.

The proposal separates three events that currently tend to coincide.

1. **Write.** On every active tick, Attention supplies graded inputs to
   Sensation and Action. Each can be exactly zero. There is no menu entry
   for whether to perform these writes.
2. **Read.** Sensation and Action each transform their input in the context
   of the committed conceptual field. The two transformations can proceed
   independently of one another and of Attention's next decision.
3. **Commit.** Cognition integrates the results and any deliberate focus.
   We need to decide which results become observations or outward actions.
   A prepared response alone is insufficient evidence that a word was said.

In this document `attend()` names Attention's recurring computation,
`look()` names Sensation's processing, `act()` names Action's processing,
and `cognize()` names the integration phase. These are **roles in a proposed
schedule**. The existing operators of the same names retain their current
meaning. In particular, a focused look still denotes a deliberate sampling
operation in today's [model loop](../ModelLoop.md#registered-rounds).

## Timing and ownership

The [current implementation](../Attention.md#execution-schedules) has a shared
encoding. Attention writes its own working-memory rows when proprioception
is active. Focused look and stroke decisions determine when the respective
networks use those inputs. Stage 3 can overlap compatible selections and
can register a command. The proposed change is to make the two input
writes intrinsic to every active pass, including a thought-only pass.

```text
                     committed conceptual field
                                │
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
Phase A      attend()         look()           act()
             next writes      sensory result   motor result
             focus proposal   prior request    prior preparation
                └───────────────┼───────────────┘
                                ▼
Phase B                     cognize()
                 integrate once and publish together
                                │
                          next snapshot
```

**Recommended first comparison.** All three readers see the same immutable
state, including Attention's last committed writes. Cognition sees their
results together. A new write takes effect on the next pass. The first
pass starts from open reception and silent motor preparation. No invented
previous command is needed. Cognition remains the only publisher of the
next snapshot. Each reader may use a private workspace.

| Decision | Registered reads, as drawn | Same-pass alternative |
| --- | --- | --- |
| When can a new request affect sensation? | Next pass | After Attention completes this pass |
| What can run together? | Attention, Sensation and Action | Sensation and Action after Attention |
| Main risk | An extra pass to react to a surprise | A dependency through Attention on every pass |
| What to measure | Total ticks to the first useful response | Time on the longest dependency chain |

Reading the current write while computing it would violate the diagram.
The choice of delay is independent of whether the networks eventually
share graph nodes. Neither arrangement requires predicting the next input.

**Ownership.** Environment stays outside Model. Model owns the sensory
field between percepts and concepts, the motor canvas, the loop and the
three memories. Sensation reads external evidence. Action reads the
previously committed STM reading mask and cursor. Attention reads committed
concepts and priming. A new push cannot authorize a stroke on the same
snapshot. A new look cannot overwrite the unit being enqueued.
See [Architecture](../Architecture.md#overview).

## What a zero write means

Start with separate, independently trainable sensory and motor inputs
on the conceptual graph. Use zero as the neutral write. The receiver
still runs. A neutral request leaves ordinary bottom-up reception available.
A zero motor contribution spends no canvas capacity, advances no cursor
and earns no credit for speech. A zero write replaces the previous control
value. It preserves independent state such as an accepted word or prior stroke.
Inactive and finished lanes make no writes.

A zero **control** differs from a zero **truth-lane gain**, which admits
no evidence on that lane. An examined absence differs from both and
counts as an observation. A low gain can attenuate a strong input without
capping it. For example, an intensity of one at quarter gain exceeds an
intensity of one eighth at full gain. This example holds the other factors
fixed. A fully closed lane cannot be overcome by increasing intensity.

**Open question about the graph.** A common conceptual representation could
support both a request for detail and preparation of a response. Try two
addressed regions of the existing graph first. Compare a shared population
with distinct readouts only after testing whether suppressing one output
can leave the other unchanged. Sharing representations does not imply
tying their gradients, addresses or truth lanes. No new prediction network
is proposed.

## Focused attention and System 2

One hypothesis is that focused attention corresponds to some of what is
called System 2. Resolving an ambiguous reference, deliberately inspecting
a detail or rehearsing a sequence might require additional selected
operations. The automatic pass would continue throughout. This is a
functional analogy. It does not identify a brain system or require a second
chooser.

For example, suppose the reader has just enqueued “cup”.

| Pass | Parallel reads | Cognition at the boundary |
| --- | --- | --- |
| First | A crash enters broad reception. Attention still reads the cup. Action prepares no speech. | The new evidence changes the committed situation. |
| Second | Attention requests detail about the sound. Sensation reads the previous control. Action can prepare a warning. | Publish the request and keep the existing word receipt. |
| Third | Sensation examines the requested place while Attention can reconsider. Action reads the previous preparation. | Compare the new observation with any imagined source and decide what to retain. |

The example illustrates latency. The model has not demonstrated this task.
If the delay costs a critical response, compare the same-pass alternative.
Whether a sufficiently strong signal should interrupt a current focus is
a separate decision from how evidence is weighted.

## Decisions to discuss before implementation

- **External effects.** Should every nonzero motor write immediately paint,
  or should speech require a separate commitment? Start with preparation
  and explicit emission so rehearsal cannot speak accidentally. Compare a
  direct graded motor write with exactly silent zero as a second experiment.
- **Sampling.** Should ordinary reception examine every available address,
  or only new environmental events? Begin with newly supplied observations.
  Repeated computation on an unchanged input must not count as repeated
  independent observations or increase LTM trust.
- **Focus.** Should the menu retain directed sampling and emission, or only
  operations on concepts and STM? Test the former first. Keep the existing
  three-way schedule as the comparison until we know the cost of continuous
  writes and whether voluntary silence and reading survive.
- **Cost.** Distinguish writing an input from executing a full inverse.
  A zero input can still have a learning gradient. Skipping work requires
  a forward and backward equivalence check, including at zero.

## Experiments required for a decision

1. Instrument both receivers during idle, thought, enqueue and focused
   rounds. Check exactly one write per active lane, independent silence,
   gradients to each writer and no dependence on withheld observations.
2. Hold the input, weights and draws fixed. Compare all six orders of
   Phase A with serial snapshot execution. Compare outputs, gradients,
   delay, credit, cursor and receipts exactly. Reject any dependence on
   which reader finished first.
3. Verify lane rollover, early completion, checkpoint replay and `blink()`.
   Preserve separate observed and imagined histories, Order-0 same-lane
   look and lane-swapping imagination. A stale write cannot cross a
   sentence boundary. A final uncommitted preparation must have a specified
   drain or cancellation rule before training.
4. Compare automatic-only and focus-enabled behavior for weak and loud
   competing stimuli, delayed recall, voluntary echo, deliberate silence
   and hypothetical rehearsal. Count useful actions, extra passes and
   false admissions. Score the issuing decision once.
5. Compare serial, existing Stage 3, registered alternating and same-pass
   schedules on the same inputs. Measure wall time, active ticks, time to
   first correct response, peak memory and actual device overlap.
   Per-tick speed alone cannot decide between them.

[Stage 3 tests](../../test/test_item10_stage3.py) provide a reference for
registered parity. [Sensory tests](../../test/test_item10_sensory_surface.py)
cover source isolation. Neither validates the proposed alternation.
