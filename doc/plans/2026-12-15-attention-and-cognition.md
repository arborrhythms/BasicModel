# Alternating Attention and Cognition

**Discussion draft. No scheduling or network change has been made.**

## What happens on every round?

**Attention sets the cognitive field.** One grammatical operation,
Sensation and Action all take their direction from that field.
While they work, Attention prepares the next change of emphasis.
The field carries this influence between rounds. There is no separate
`attend()` operator or pair of sensory and motor policy heads.

```text
{Attention ∥ operator() ∥ look() ∥ act()} → cognize() → repeat
```

These are four concurrent computations within the existing architecture.
`operator()` stands for the selected grammar operation. It adds no network.
In the [current loop](../ModelLoop.md#registered-rounds), focused sampling
and emission still involve decisions. In this proposal every active
round runs both `look()` and `act()` alongside one grammar operation,
including during extended thought.

## Timing and ownership

All four computations read one immutable snapshot. Each contributes
separately to the integration step.

| Computation | Work on the committed field |
| --- | --- |
| Attention | Read the situation and propose how to shape the next field. |
| Grammar | Use the current focus to select and execute one legal operation on the available operands. |
| Sensation | Use `imagine()` to project the current field. In `look()`, compare that projection with external input for reconstruction. |
| Action | Apply the motor network to the current motor region. Its activation determines expression or silence. |

`cognize()` integrates these contributions and publishes the next field
once. Start with open reception and a silent motor region. Waiting for
Attention's new write before choosing the current operator, looking or
acting would put Attention back on the critical path.

**Ownership.** Environment stays outside Model. Model owns the sensory
field between percepts and concepts, the motor canvas, the loop and the
three memories. Sensation reads external evidence. Action reads the
previously committed STM reading mask and cursor. Attention reads committed
concepts and priming. A new push cannot authorize a stroke on the same
snapshot. A new look cannot overwrite the unit being enqueued.
See [Architecture](../Architecture.md#overview).

## Which expectation belongs to the encounter?

When testing the [modality and activation rule](2026-12-15-state-and-attention.md#modality-and-the-realization-of-the-encounter),
pair each observation with the **committed** $E(c)$ that governed its
look. Carry that pair together to the barrier. In parallel, `act()`
reads the committed motor region, grammar operates on the current
focus and Attention proposes the next field change.

At the barrier, `cognize()` records the modality and mixes the aligned
truth lanes once for the current encounter.

$$
\mathrm{.state}(p)=E(c),\qquad
A^\pm(c)=(1-\phi)A^\pm(p)+\phi E^\pm(c)
$$

Only then publish the updated cognitive field.
Keep the raw observation available for reconstruction. A pass without
a new observation creates no external witness.

**Timing test.** Suppose the committed expectation is (1, 0), the
observation is (0, 1), and $\phi=1/2$. While the look runs, Attention
changes its next request to (0, 1). This encounter must still record
(1, 0) and realize (0.5, 0.5). Using the new request would erase the
disagreement. Vary the next focus alone and verify that the current
operator, reading and stroke remain unchanged.

## What a zero write means

Attention learns to suppress unwanted babbling by quieting the motor
region. Verify that zero activation yields silence even with learned
biases. It spends no canvas capacity, advances no cursor and earns no
credit for speech. Check that the model can also learn to resume speech.
A previously committed stroke or accepted word survives motor silence.

Open awareness admits both possibilities. Excluding an object with
`.state` (0, 0) differs from observing its absence. Continuous looking
must preserve these distinctions and keep imagined detail separate
from external evidence.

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
| First | Grammar binds the cup to a phrase. A crash enters broad reception while the motor region is quiet. | Integrate the binding and the sound together. |
| Second | Attention shifts emphasis toward the sound while grammar, Sensation and Action still use the current focus. | Publish the new emphasis and preserve the word receipt. |
| Third | The new focus guides the next rule, the sensory projection and any warning expressed by the motor network. | Compare the observation with the imagined source and retain the result. |

This is a proposed latency test. The model has yet to demonstrate it.

## Decisions to discuss before implementation

- **Sampling.** Which addresses does each look examine? Reuse the
  sensory projection for reconstruction where the inputs agree. Looking
  repeatedly at unchanged input must never manufacture independent
  observations or raise LTM trust.
- **Cost.** Measure continuous motor work and the incremental cost of
  looking. A zero input can still have a learning gradient. Skipping any
  work requires forward and backward equivalence, including at zero.
- **Termination.** Specify when the final stroke becomes visible to
  the environment and how to cancel unpublished writes on rollover.

## Experiments required for a decision

1. Count one grammatical operation, one look and one motor evaluation
   per active round. Check gradients through the shared field, silence
   during rehearsal and no dependence on withheld observations.
2. Hold input, weights and draws fixed. Compare all 24 orders of the
   four computations with serial execution on the same snapshot. Compare
   operator choices, outputs, gradients, modality, delay, credit, cursor
   and receipts exactly. Reject dependence on completion order.
3. Verify lane rollover, early completion, checkpoint replay and `blink()`.
   Preserve separate observed and imagined histories, Order-0 same-lane
   look and lane-swapping imagination. A stale write cannot cross a
   sentence boundary. A final uncommitted preparation must have a specified
   drain or cancellation rule before training.
4. Compare automatic-only and focus-enabled behavior for weak and loud
   competing stimuli, delayed recall, voluntary echo, deliberate silence
   and hypothetical rehearsal. Count useful actions, extra passes and
   false admissions. Score the issuing decision once.
5. Compare the serial reference, [existing Stage 3](../Attention.md#execution-schedules)
   and the proposed alternation on the same inputs. Measure wall time, active ticks, time to
   first correct response, peak memory and actual device overlap.
   Per-tick speed alone cannot decide between them.

[Stage 3 tests](../../test/test_item10_stage3.py) provide a reference for
registered parity. [Sensory tests](../../test/test_item10_sensory_surface.py)
cover source isolation. Neither validates the proposed alternation.
