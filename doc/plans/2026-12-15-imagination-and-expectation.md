# Imagination, expectation and sensory attention

**Proposal for Items 1.0 and 1.1, based on 05b865e69.** The isolated
[accumulator](../../bin/SensoryField.py) and its [tests](../../test/test_sensory_field.py)
implement only the write rule. The live reader continues to follow
[Attention](../Attention.md) and [Expectation retention](../ExpectationRetention.md).

## Decision

Use the same downward graph for voluntary imagination and for rendering
a sensory expectation from concepts. Keep three questions distinct.

- **What do I want to examine?** Attention chooses a look and LookNetwork forms its request.
- **What do I expect to find?** Cognition supplies a hypothesis from evidence available before that observation. Imagination expresses it in percept coordinates.
- **What did I find?** A look selects external evidence. Preserve this evidence for comparison and learning.

A search for a cat in a room believed empty is the test case. The request
can favor cats while the expectation assigns little cat activity. A model
that uses the request itself as its expectation loses this distinction.

A voluntary image can be counterfactual. It may enter the accumulated field
without becoming a prediction target. Record whether a rendering was made
from context for comparison. Only a prediction fixed before the observation
can earn expectation credit. No extra prediction network is implied by
this distinction. Whether recurrent cognition can supply adequate
hypotheses is an empirical question.

## One chooser, four responsibilities

| Responsibility | Decisions | Feedback to the chooser |
|---|---|---|
| Sensory | `look()`, fragment and fixation selection, `blink()`, idle | Pending unit, observation readiness, accumulation count, excess and omission |
| Conceptual | `apply()`, `cognize()`, `extend()`, `intend()`, `imagine()` | Current concept activity, priming and available operands |
| Structural | `enqueue()`, grammar operations, `dequeue()`, `remember()` | STM roots, completeness, pending unit and capacity |
| Motor | `act()`, idle and completion | Prior stroke, available canvas and answer credit |

Keep the shared encoder. Conceptual and structural choices initially share
the existing concept stage. These categories do not require four new heads.
`done` closes the lane and cancels new work. Attention chooses useful
operations. The scheduler may overlap independent reads without asking
the learner to choose threads or kernels.

## Sensory state and write rule

Maintain a mean M of shape [B, P, 2] in fp32 and an integer count N of
shape [B, P]. P indexes stable sensory addresses within the current episode.
Align by percept identity and the relevant place and time extent. A new
address must never inherit a former occupant's count. A top-k position is
not an address. Resolve repeated sightings within one source to one
contribution per addressed cell per tick. Preserve the For and Against
lanes separately with a shared count. No signed netting or sigmoid on the
mean.

At the boundary, apply `blink()` to selected batch lanes, setting M and N
to zero. Then commit writes for that tick. For each address, let k be the
number of sources that wrote and X the sum of their contributions.

```
if k > 0:
    M_next = (N * M + X) / (N + k)
    N_next = N + k
else:
    M_next, N_next = M, N
```

A measured zero counts. An unexamined address contributes nothing.
A first write has full strength. Two simultaneous first writes each have
half strength. After an imagined 0.8 and three observed 0.2 writes the
mean is 0.35 and the count is four. Repeated imagining changes the
mixture but earns no additional external evidence or trust.

Keep the sensory field separate from the pending unit's identity,
percepts, activity and fragment. Enqueue consumes that immutable receipt.
An imagined reading cannot admit a word, set `accepted`, satisfy a
required STM push or overwrite the receipt. `blink()` leaves pending
receipts, STM, delayed cognition, LTM, attention memory and painted strokes
intact. Existing sentence reset clears the accumulator for ending lanes,
including rollover inside a brick. Keep raw arrivals unchanged for
reconstruction, truth, admission and assessment. Apply the mixture only
to the experimental perceptual read. Do not apply a second expectation
gain to the same contribution.

## Lagged cortex operations

**Use a one-tick delay between cortices.** A tick is a logical operator
round within one lane. Each cortex reads the committed state at the start
of tick t and publishes its result for tick t+1. The chooser can issue
commands to all three stages from one encoding. No stage can consume a
sibling's newly computed value in the same tick. This timing must hold
even when the device runs the kernels serially.

| Stage at tick t | Committed inputs | Available at tick t+1 |
|---|---|---|
| Sensory | Look request, external occurrences, sensory history | External reading, place, extent and pending receipt |
| Cognitive | Previous sensory field and receipt, STM, delayed concepts and previous outcomes | Updated concepts and STM, optional imagined percepts |
| Motor | Previous concepts, previous confirmed pushes, prior motor cursor | Stroke, canvas and proprioceptive feedback |

The sensory and cognitive stages produce independent contributions to
one sensory commit. If tick t issues both look and imagine, the external
reading and imagined percepts are averaged at that boundary. Cognition
first sees the mixture at t+1. The prior state alone supplies the
imagined contribution, so it may be compared with the external reading
before mixing even when the two computations finish in either order.
A voluntary image still requires prediction eligibility for this comparison.
A motor stroke issued alongside enqueue cannot claim the new push until
the following tick. The interstage delay does not add another delay to
an existing recurrent edge.

### Example of continuous operation

Assume one cognitive action suffices to prepare each response, the
next fixation can be requested independently, and the motor is ready.
Letters identify work, not a requirement to emit a stroke per word.

| Tick | Sensory | Cognitive | Motor |
|---|---|---|---|
| 0 | Look A | Idle | Idle |
| 1 | Look B | Consume A | Idle |
| 2 | Look C | Consume B | Express A |
| 3 | Idle | Consume C | Express B |
| 4 | Idle | Idle | Express C |

There are five ticks for three items, including fill and drain. With
independent one-tick stages the ideal schedule for n items takes n+2
ticks. Additional grammar operations, repeated fixations, or a dependency
on the immediately preceding result increase that count. Actual device
time approaches the slowest stage plus scheduling and merge costs only
if kernels can overlap. One shared accelerator may serialize them.

### Backpressure, feedback and completion

- A one-entry receipt permits simultaneous consumption and refill. If the
  consumer stalls, hold its receipt and block replacement only in that lane.
  A completed look that finds nothing leaves the released receipt empty.
  Imagination writes no receipt. A blink cannot discard a pending word.
- If look B depends on what cognition concludes about A during tick t,
  issue B no earlier than t+1. Meanwhile a ready motor command or work
  on independent STM operands can proceed. Do not substitute stale data
  for an explicitly awaited result. Prior committed data remains valid
  for operations defined to use it.
- A stage that idles preserves its state and does not increment any write
  count. Carry validity, receipt ownership and completion per lane. Advance
  the neural delay and credit clock once per tick, not once per stage.
  Record the issuing tick and sentence on each command. Attribute a later
  fixation error or stroke to that command, including across idle ticks.
- Normal completion drains accepted work before the sentence is scored.
  A voluntary early done cancels unissued work and receives existing
  incomplete-answer costs. A hard boundary invalidates outstanding work
  for the retiring lane. No later completion can resurrect its receipt,
  prime the next sentence or add a second optimizer step.

### Scheduler acceptance test

Build a serial reference with the same registered inputs and output
boundary. Compare it with all six execution orders of the three stages,
then the overlapped implementation. Require the same fixed-command
outputs, gradients, write counts, push history, delay and credit. Include
a slow lane, dependent second look, simultaneous release and refill,
blink, done, and checkpoint resume during an active pipeline. Check
that changing the new observation cannot affect this tick's motor output
or imagined contribution. It may affect the next tick. Compare against
the original immediate-read algorithm separately for learning quality,
since adding a delay changes its behavior.

## Round contract

1. Freeze the incoming encoding, concept field, delay, STM, sensory field,
   receipt and motor cursor. The open look still reads the whole external
   bank without a request. Count it once if placed in the accumulator.
   Never score it against an expectation derived from itself.
2. Select the stages. A simultaneous enqueue releases the old receipt
   before a new look publishes its replacement. Keep the existing
   backpressure when the receipt cannot be consumed. Treat blink as a
   sensory choice exclusive with look initially. It can coincide with imagination.
3. Read the prior state independently. Look prepares external evidence,
   imagination renders concept activity, and motor projects the prior
   cognitive state. Independent grammar work can proceed on existing
   operands. A prior field remains a valid operand. A request explicitly
   requiring an unavailable new result must wait or receive the existing
   illegal-action treatment. No penalty for a valid prior-state read.
4. Score eligible forecasts before the write. Merge sensory writes once,
   publish the new receipt and canvas, then expose the results next tick.
   Pending work carries a lane and episode identity. Discard stale results
   at a blink or rollover. No gradient crosses a cleared sensory history.

Replace the broad `field_busy` check only after separating the destinations.
Today [the loop](../../bin/SentenceAttends.py) writes the current concepts
as well as the buffer on some operations. Averaging sensory writes cannot
resolve two different updates to the same cognitive field. Stage the new
look's conceptual evidence for the next tick and preserve the current
concept operation's result. Keep conflicting operations serialized until
tests cover their merge. No shared write to mutable caches or codebook
views during concurrent reads.

## Expectation, surprise and credit

Let P be the context-conditioned rendering before it is bounded by sensory
activity. Let O be the detached external reading in the same coordinates.
Score only addresses examined by the look with a valid prior prediction.
Context for a withheld region must exclude its opening evidence, derived
activations and delayed copies of that target. If exclusion cannot be
guaranteed, keep the existing withheld forecast. An observed absence may
produce omission. A region outside the observation cannot.

```
excess   = relu(O - P)
omission = relu(P - O)
```

Retain both residuals for each evidence lane. Reduce over the scored
domain using the existing mass normalization before comparing losses.
The cumulative mean is never its own teacher. A prior mean containing
earlier observations can measure change but cannot stand in for a
context-only prediction. A blink invalidates earlier unconsumed predictions.

Keep sensory prediction gradients into the rendering and its cognitive
source. Preserve a distinct signal for the request, location and fixation
policy. Test this with a frozen rendering and two selectable locations,
then freeze the chooser and test the rendering independently. Do not
reward minimizing surprise by looking away, repeatedly blinking or
ending early. Keep task accuracy, reconstruction, answer, time and
legality costs, including the existing importance caps and stage masks.
An omitted observation produces no prediction loss, not a success.

## Retirement decisions

| Current mechanism | Proposed experiment | Evidence required before retirement |
|---|---|---|
| [OccurrenceCredit](../../bin/LookForecast.py) | Share the pre-observation rendering and grade fixation content and location. | Request gradients and fixation learning survive. Show fewer descents on the same schedule. |
| [LookForecast](../../bin/LookForecast.py) | Use context-only cognition for the withheld extent. Retain its masks and surprise accounting. | Changing only the concealed target leaves its prediction identical. Both excess and omission still reach the chooser. |
| [ConceptExpectation](../../bin/Expectation.py) | Compare recurrent association followed by imagination against the learned conditional read. | Preserve omitted-property learning and [sleep replay](../../bin/Consolidation.py) for unreinforced S0 and relational S1. |
| [PerceptExpectation](../../bin/Expectation.py) | Compare a prior-tick rendering with incoming percepts. | Preserve temporal ordering, unexpected arrivals and checkpoint history. |
| [SymbolExpectation](../../bin/Layers.py) | Keep linguistic and recent discourse prediction initially. | Require equivalent word and field prediction, including delayed transitions and document changes. |
| [IdeaRead](../../bin/IdeaRead.py) | Classify as intuition. Compare with the existing intuition path. | Preserve the fixed opening input and detached final meaning teacher. Avoid duplicate losses. |

Sharing a graph does not imply sharing a tensor. Reuse a rendering only
when source activity, lanes, chart, delay, spatial support, routes and
gradient ownership agree. The sensory request and expected content
usually differ. Do not cache a detached result for a differentiable path.

## Integration order and release gates

**Parallel now.** Develop the aligned accumulator, independent tests and
spec outside the live loop. Gemini can continue Item 1.0 against its
unchanged baseline. Log the exact parent for comparisons. No runtime
switch, menu change or checkpoint migration is needed for this phase.

**Serialize after Gemini's changes.** Rebase onto integrated main.
First reconcile changes to Salience, field reversal, Pi/Sigma, the motor
read and sentence credit. Then extend the existing `pipelinedRounds` path behind a separate
opt-in switch for the lagged cortex semantics.
Keep old checkpoints and the default menu bit-identical. Append new
operator indices only in the experiment and initialize new control
parameters neutrally. Persist counts, address ownership and pending
predictions wherever a checkpoint can resume an active episode.

1. Run in shadow mode with no policy, output, RNG or optimizer changes.
   Validate alignment, live zeros, coverage, order independence, partial
   blinks, simultaneous enqueue/look/imagine/act, and ragged lane reset.
2. Enable accumulated perception and blink separately from replacing
   losses. Verify no imagined-only word admission, output credit or LTM
   reinforcement. Check gradient isolation and exact checkpoint continuation.
3. Replace one forecast at a time. Compare baseline, rendering only,
   accumulation only and both. Run unseeded early lessons and isolated
   naming in both directions. Report held-out accuracy, observed coverage,
   blink and stop rates, errors, useful rounds and retained activations.
   Preserve the original gates. Revert a replacement that loses capability.
4. Benchmark identical schedules at B=4 and B=8 with one warmup and at
   least four measured bricks. Record actual simultaneous strokes and
   looks, inverse calls, host reads, graphs, peak memory and sentences/s.
   A silent motor workload cannot validate overlap. Check eager CPU,
   fullgraph AOT and CPU Inductor first. Antigravity verifies bf16 MPS
   Inductor on ArborStudio. No throughput claim from fewer observations.

Until these gates pass, retain all six paths and the original configuration.
