# One perceptual state, several orders of understanding

**Experiment for discussion.** Can a single act of attention isolate a
story from superposition and still provide a basis for local learning
at every order of Cognition?

**Working rule. Write `.state` at the encounter. Preserve it through the
orders. Compare what was understood with what was expected wherever an
independent comparison is possible.**

## Why the distinction matters

[Basic Model](../BasicModel.md#what-the-three-share) describes possibility
as a fifth dimension alongside the three dimensions of space and time.
`.what` gives content, `.where` and `.when` locate it, and `.state` is
also a modality of perception. A subject's attention participates in
what is witnessed. A change of attention can isolate a different story
from the same superposition of readings. See the account of
[collapse and back-action](../Philosophy.md#direct-perception-and-the-conceptual-overlay-gelug).

The [STM specification](2026-12-09-stm-cognition-and-bind.md#memory)
makes a crucial distinction. The two values of `.state` trace attention.
Giving each story an arbitrary identifier on those wires was set aside.
Two readings can share an attentional state and differ in attachment,
binding or operand order. Keep those differences in the structure of
the reading. Source trust is another distinct quantity.

A new conceptual order by itself supplies no new observer, place, time
or alternative history. What changes at that order is what the encounter
means. For instance, the person receiving help and the cost to the
person helping can both be understood from one event.

```text
One opening, alternatives still available
    ├─ attend to the recipient → perceptual reading → received help
    │                                                → consequences
    └─ attend to the helper    → perceptual reading → gave up time
                                                     → consequences
```

A horizontal step of understanding can expose a new discrepancy. Only
a fresh encounter warrants another perceptual stamp. A later look can
be directed by something learned at a higher order. Preserve the earlier
witness when that happens.

## Operational contract

| Quantity | Where it changes | What to preserve |
| --- | --- | --- |
| `.state` | When attention meets a percept, including a new look at the same source | The state of that particular reading alongside its content, place and time |
| Conceptual activation | At each Sigma–Pi transformation | The supporting and opposing evidence for that concept, with its dependencies |
| Expectation | Wherever context or a higher relation supplies an independently testable implication | The account, address and tick to which the implication applies |
| Surprise | At the order of a valid comparison | Which contribution differed, in which direction, and whether it was examined |
| Learning | On the local relationship under test | The ability to change future readings without altering the historical witness |

Do not copy a new pair onto every concept or write a global `.state` on
a shared concept definition. Existing bindings and ordered operands should
retain access to their source occurrences. A whole can have parts from
different looks. Averaging their stamps would lose that fact. Test whether
the existing structure suffices before adding storage. `remember()` stores
the resulting idea or relation without restamping its constituents.

The current [bank](../../bin/BasicPercepts.py) has separate state wires.
[Wire round-trip and colocated reading tests](../../test/test_unified_attention_and_superposition.py)
exercise components of the representation. Full modal reasoning and the
learning experiments below remain to be demonstrated.

## The proposed write is A(c)

At the moment of perception attention stamps `.state`. At the next order
the encounter supplies **activation**. In the simplest case, where a
single part and its expectation already share the receiving concept's
coordinates, test the following rule independently on each truth lane.

$$
A(c) = \frac{(1-\alpha) A(p) + (1+\alpha) E(p)}{2}
$$

$$
\mathrm{surprise} = A(c)-E(p)
                  = \frac{1-\alpha}{2}\bigl(A(p)-E(p)\bigr)
$$

Here $p$ is the presented part and $c$ the concept being activated.
$E(p)$ is expected content for that part under the current reading.
It is distinct from the attention that selected the reading. With
$-1 \leq \alpha \leq 1$, the result stays within the unit interval.
At equal participation ($\alpha=0$), agreement at 0.6 yields activation
0.6 and zero surprise. Opposite pairs (1, 0) and (0, 1) yield activation
(0.5, 0.5) and signed surprise (0.5, −0.5). Neither result changes
the perceptual stamp. Propagate the activation upward. Keep the signed
difference beside it for local learning.

**Several parts.** A whole need not have the coordinates of any one
part. Test the weighted combination for each aligned part at the receiving
edge, record surprise there, then apply the existing Sigma–Pi composition
to obtain $A(c)$. In this case the right side of the first equation gives
one input to that composition. The second equation applies to that input
in the part's coordinates. Never subtract a part's expectation directly
from an unrelated whole. Compare separately with composing first and
combining the two resulting contributions in the concept's coordinates.
Nonlinear composition can distinguish these two hypotheses.

**Experimental controls.** Begin with fixed equal participation, then
test intermediate values and both endpoints. When $\alpha=1$ experienced
surprise vanishes even for a wrong expectation. Keep the independent
discrepancy available as a check. Where expectation is unavailable,
pass the activation through at full strength. Do not treat an unprovided
expectation as a prediction of zero. Apply the rule once per relationship
and check an identity chain with agreement at every link. The activation
and original stamp should both be preserved.

This tests a new forward rule. Compare it to the current forward pass
with the learning rule held constant before changing credit assignment.
The earlier gradient probe did not test this interpolation.

## Experiment 1 — can one open the other at perception?

Keep the present perceptual stamp rule fixed for the conceptual experiment.
In a separate ablation vary **`.state` and attention** at a new encounter. Present the same source
again under a different focus. Preserve the first reading. Score the new
reading and how it changes the observer's next choice. Keep the open
pass, location, coverage, weights, sensory permeability and schedule
fixed. Keep expectation as content distinct from the openness with which
that content is sought.

| Condition | Intervention at the encounter | Discriminating observation |
| --- | --- | --- |
| Existing multiplication | Use the [current gains](2026-12-10-open-state-attention.md#the-way-up-the-filter) on presence independently for each pole. | Stronger inputs retain an advantage at positive gain. A fully closed lane passes nothing. |
| Equal participation | At a fresh encounter, try the midpoint of the prior state and current attention as the new pair. | Agreement is preserved. Either contribution can reopen a zero. |
| Attention opens state | Move a lane toward greater openness offered by attention, leaving an already more open lane alone. | Can a one-sided reading become receptive to another account? |
| State opens attention | Keep this reading. Let its stronger incoming contribution open attention for the next look. | Can an overlooked feature recruit another look? A fully closed lane requires access to the broad opening for this test. |
| Reciprocal opening | Compute both changes from the same committed inputs, then publish together. | Do the participants change one another without feeding the result back into the same encounter? |

For the opening interventions compare no movement, halfway and full
movement. With prior state (1, 0) and open attention (1, 1), the midpoint
is (1, 0.5) and full opening is (1, 1). Neither establishes a contrary
fact. Test whether a formerly unavailable reading can now be examined.
The multiplication control concerns **admission of evidence**. The proposed
opening rules concern **how a new encounter is constituted**. Record the
stamp and the resulting evidence separately so the comparison exposes
which changed. Never feed an already filtered observation through its
own gain again simply because it has risen an order.

Use a loud crash during reading and a quiet sound under full attention.
Then use a cup whose far side is hidden. Let attention reopen the question
of a handle. Include an intact handle, a broken attachment and a trial
with no reveal. Measure receptivity before the reveal and revision after
it. Reject a rule that produces a new witness to damage from openness alone.

## Experiment 2 — the modal test

Use one presentation of “I saw the man with the telescope.” Keep the
source words, places and times fixed. Let two attentional paths isolate
the instrument of seeing and the man's possession of the telescope.
Retain the two ordered attachments in the same underlying account of
the opening. Never tell the learner which reading to choose by assigning
a story number. Test both orders of exploration.

| Question over the two admissible readings | Required answer |
| --- | --- |
| Might I have used the telescope to see? | Yes, in the instrument reading. |
| Must I have used it? | No. The other reading leaves that open. |
| Must I have seen the man? | Yes, in both readings. |
| Did a second look alone establish which occurred? | No. Selection supplies no additional external witness. |

Here “might” ranges over some admissible readings and “must” over all,
as in [Language](../Language.md#words-narrow-the-domain-of-discourse).
Keep the domain explicit. Restrict it with a premise that I used the
telescope, ask again, then withdraw the premise. The original alternatives
must still be available. A reading left unexamined is no basis for
necessity. Count unsupported certainty, lost alternatives, mixed bindings
and changes in the original perceptual stamp.

Repeat with [Cloud's change of perspective](../Personalities.md) on
“Bea stayed late to help me.” The two readings can both be true. Changing
focus to Bea should reveal her cost while preserving who helped whom.
Exchanging the participants is a separate hypothetical intervention.

## Experiment 3 — reconstruction through the orders

Keep the perceptual stamp fixed within each reading. At each applicable
order, compare bottom-up activation with a top-down implication of the
same present situation. The witnessed result at one order contributes
to what the next order encounters. Only the **conceptual result** changes
as it rises. A high-order discrepancy may redirect attention and cause
a new look. It cannot rewrite the look that led to it.

1. Compare the existing open-attention input reconstruction with a
   diagnostic read at every order. Require exact parity of outputs,
   gradients, original stamps, delays and receipts with diagnostics on.
2. Enable the proposed activation write at one order at a time, then at every eligible order. Use cases with identical words and different attachments, and the
   same relation expressed with different incidental detail. Test whether
   conceptual discrepancy distinguishes errors that sensory fidelity
   alone misses. Score each coherent reading against its own implications.
3. For each local target, withhold it from the context used to reconstruct
   it. Check paths through parents, shared operands, caches and delayed
   edges. Changing the withheld target must leave the estimate unchanged
   and yield zero gradient to the hidden input. [Salience.above](../../bin/Salience.py)
   retains the original lower value and adds a correction. Comparing that
   sum with its own source can reward a copy.
4. Record signed discrepancy per lane before any blending. Equal
   contributions must give zero discrepancy, even at intermediate strength.
   Measure experienced surprise after participation separately. If the
   observer can suppress surprise by imposing its expectation, the
   independent comparison should still reveal the disagreement.
5. With no independent expectation or no coverage, record no comparison.
   Preserve the distinction between an examined absence and a missing
   observation. At the highest order do not manufacture a teacher.
   Keep imagined consequences out of external witness counts.

As a negative control only, reapply the same gain at every link of an
identity chain. Four applications of half gain leave one sixteenth of the
input. The fixed-stamp model should acquire no such depth effect merely
from carrying a reading through four identities. Check the converse
failure of repeated opening driving unrelated readings toward (1, 1).

## Experiment 4 — can each encounter teach locally?

Hold attention and the presentation sequence fixed first. Then allow
attention to adapt and measure which story is selected next. Begin each
comparison from identical weights and draws, and repeat with independent
learners. Compare at equal encounters and at equal wall time.

| Arm | How a relationship learns |
| --- | --- |
| OA reference | Full gradient of the current input reconstruction |
| Exact sectioned control | Pass the boundary gradient, accumulate contributions to shared weights and step once |
| Independent local reconstruction | Each order learns only its own relationship from a local discrepancy with detached neighbors |
| Local learning with Sleep | The same local rule during waking and replay, retaining source and trust |

Begin with autograd inside each local relationship. Test a direct weight
rule separately. Start with simultaneous updates after all comparisons.
Earlier updates would change the situation seen by later orders.

An exploratory 1,024-update CPU probe on two active orders motivates
these controls. Passing boundary gradients matched the full computation
exactly in that fixture. Independent local gradients diverged despite
an initial cosine of about 0.995. The probe used squared percept error
and two lower conceptual rows. It did not test modal understanding,
independent withholding, biological plausibility or a speed advantage.
See the [opening fixtures](../../test/test_open_attend.py) and
[local spread](../../bin/ConceptSpread.py).

## Decision

Prefer local learning only if it improves held-out conceptual understanding,
retention or cost while preserving the modal tests, perceptual fidelity,
source isolation and earlier skills. Report learning curves, delayed
relations, omitted properties, novel controls, reciprocal naming, echo,
checkpoint retention, peak memory and time to matched performance.
Score alternatives before and after a new observation. A correct account
of what was possible before the reveal remains correct afterward.

Evaluate the [alternating schedule](2026-12-15-attention-and-cognition.md)
separately. Neither a new scheduler nor continuous prediction of the next
input is required for this experiment.
