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

## Modality and the realization of the encounter

**Proposed rule.** At perception, write the observer's expectation about
concept $c$ into the occurrence alongside its content, place and time.

$$
\mathrm{.state}(p)=E(c)=(E^+(c),E^-(c))
$$

The lanes say whether presence and absence are admitted as possibilities.
Open awareness admits both (1, 1). Necessity (1, 0) and necessary absence
(0, 1) are relative to the alternatives the observer admits. The pair
(0, 0) excludes the object from consideration. Intermediate values express
graded expectations. Whether they track empirical likelihood is a question
for calibration. Conceptual operations may transform modality in a derived
reading while preserving the original occurrence.

**The truth lanes record the jointly realized actuality.** They carry
activation outside the represented modal content. For evidence from $p$
aligned with $c$, apply one model parameter $0 \leq \phi \leq 1$ to
both lanes independently.

$$
A^\pm(c)=(1-\phi)A^\pm(p)+\phi E^\pm(c)
$$

For several parts, first express the bottom-up contribution in the
receiving concept's coordinates. Mix once at the encounter. Do not
repeat the mixture at every order. Keep the original observation
available for reconstruction. An excluded object or missing observation
is outside this comparison.

$\phi$ expresses the efficacy of Will relative to the inertia of both
participants. Open awareness exerts no Will ($\phi=0$), so the observer
can witness an unfamiliar object faithfully without foreknowledge.
At equal participation ($\phi=1/2$), evidence (0, 1) meeting expectation
(1, 0) yields activation (0.5, 0.5). The modality remains (1, 0).
At $\phi=1$ expectation determines activation entirely. Agreement at
(0.8, 0.2) preserves that pair at every setting.

### Hallucination and the possibility of changing the world

Under the assumption that the world stays fixed, $\phi$ governs how
much hallucination the interaction produces. The signed shift is

$$
A^\pm(c)-A^\pm(p)=\phi\bigl(E^\pm(c)-A^\pm(p)\bigr).
$$

The same Will can supply unsupported presence and suppress contrary
evidence. With exact agreement there is no shift, however strong the Will.

The philosophical hypothesis of dependent co-origination leaves open
whether some of this shift occurs in the world itself, in proportion to
the individual's effective inertia relative to the other participant's.
The equation describes one realization. It cannot distinguish subjective
distortion from a change in the world. Action can change the environment
through ordinary causal means. A direct effect of Will beyond those means
remains speculative. The model introduces no second coefficient or external
write. Only a fresh observation can provide additional external evidence.

## Timing of the encounter

**Attention sets the cognitive field.** The same attended field guides
one grammatical operation, sensory reception and motor expression.
On every active round these three read the field already committed
for this round while Attention shapes the field for the next.

```text
                 committed attended cognitive field
                ┌─────────┬─────────────┬─────────┐
                ▼         ▼             ▼         ▼
             Attention   operator()   look()     act()
             next focus  one rule     sensation  expression
                └─────────┴─────────────┴─────────┘
                                ▼
                            cognize()
                                ▼
                   next committed cognitive field
```

For example, while grammar enqueues a buffered word, `look()` uses
`imagine()` on the current field to compare the sensory projection with
the observation. This keeps reconstruction available during thought.
At the same time `act()` applies the motor network to the current motor
region. Attention can learn to quiet that region to prevent babbling.
Neither looking nor acting consumes the grammatical choice.

At integration, `cognize()` uses the **current** $E(c)$ for both
`.state` and the $\phi$ mixture. Attention's concurrent change of focus
cannot retroactively alter this encounter, redirect the selected rule
or authorize a stroke. Publish the integrated field once for the next
round. See the [schedule and timing test](2026-12-15-attention-and-cognition.md#which-expectation-belongs-to-the-encounter).

## Experiment 1 — can one open the other at perception?

Test the proposed write against the earlier alternatives below. Hold the
source, location, coverage, weights, sensory permeability and schedule
fixed. Vary $\phi$ independently of the modal pair. Verify that the
original stamp survives each change and that increasing $\phi$ cannot
erase the independent discrepancy used to assess the reading.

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
2. As a separate depth ablation, move the mixture to one order at a time, then repeat it at every eligible order. Use cases with identical words and different attachments, and the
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
