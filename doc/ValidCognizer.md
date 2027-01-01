# The Valid Cognizer

*(Alec, 2027-01-01. The design goal is his: "at every place (every activation in
cognitive state), we seek the minimum norm solution that fully meets the
input." The formal statement and the qualifications are the editor's.
**Status: specified, not built**, except where an existing term is named.)*

## Purpose

A mind can fail the world in two ways. It can lose what appears, which is
**dimming**, or hold what does not, which is **hallucination**. Reconstruction
error at the input charges both alike and does not say which happened. This
document states the error that a valid cognizer (*pramāṇa*) should minimize, so
that the two are told apart and dimming is never traded for economy.

> Remove as much as possible, and lose nothing that appears.

## Definitions

At one place and one truth lane, let $P \in [0, 1]$ be the evidence and
$A \in [0, 1]$ what the mind holds or attends to. The first error and the sum
exist as `truth_lane_errors` in `bin/SensoryField.py`.

| Error | Form | Names |
| --- | --- | --- |
| Meeting error | $(\min(A, P) - P)^2$ | dimming; the existing `luminosity_error` |
| Excess | $\max(A - P, 0)^2$ | hallucination |
| Reconstruction error | $(A - P)^2$ | their sum, exactly |

At any one lane only one of the two can be above zero, so the sum is exact.

*A caution on the word.* This luminosity, $\min(A, P)$, says how much of the
evidence is met. `field_luminosity` ([Logic](Logic.md#openness-is-not-luminosity))
says how decided the lanes are, and a mind that answers *yes* to everything
scores highest on it. Only the first is a constraint here.

## The objective

$$
\min \lVert A \rVert \quad \text{subject to} \quad \min(A, P) = P
\ \text{ at every place and lane.}
$$

**It has one solution, $A = P$.** The constraint says $A \ge P$ on every lane,
and the least such $A$ is $P$ itself. So where the evidence is given directly,
minimum norm with luminosity preserved *is* perfect reconstruction. Alec's
conjecture that minimum norm "will actually produce accuracy" holds there.

- Open attention, $A = (1, 1)$, meets everything and has the greatest norm.
- A narrowed attention has a small norm and fails the constraint.
- Exact attention meets everything with the least. This is the valid cognizer.

Accuracy here is to the evidence. Where the evidence misleads, the mind will be
faithful to it and wrong.

**The norm must never buy dimming.** The constraint comes first and the norm
second. If instead the norm is added to the error as a weighted penalty, the
cheapest solution loses some of what appears (table below).

## What the evidence is, at order zero

Order zero is where the mind meets the world, and the only order at which
evidence is removed. At each place:

1. **Negate.** What stands at a place is evidence against what cannot stand
   there with it ([Negation needs a place](Philosophy.md#negation-needs-a-place-alec-2026-11-26)).
2. **Measure.** What the two lanes share is cancelled.

$P$ is the evidence *after* these two steps. This matters: `measure` lowers a
lane, and against the raw evidence the meeting error would charge it as
dimming. So the raw lanes are kept, and the amount cancelled,
$\min(P^+, P^-)$, is reported beside $P$. Where it is large, the place may hold a
true *both* seen too coarsely, and should be looked at again and not settled.

`collapse` is not part of this. It can raise the norm, and it reads a tie as
*true*. It belongs to answering, when one answer has to be given.

## At every activation

Reconstructing the *input* from every activation cannot work. A kind does not
say which of its members was present: from *animal*, a dog comes back as half a
dog and half a cat. What can hold everywhere is **local accounting**: each
activation is answerable to what it reads, at its own resolution.

$$
P_k = \text{read}_k(A_{k-1}), \qquad A_k = P_k .
$$

- **Order zero** accounts for the input, and the input is reconstructed from it.
- **Each higher order** accounts for the order below. Its excess is a concept
  held with nothing beneath it, which is the imagined (*parikalpita*).
- **Higher orders stay open.** They may ask for another look and may not remove.
  A general concept applied back to phenomena errs by admitting its other
  members or, when it has lost the place, by removing what is there.

If every activation is exact in this sense, the whole is grounded in the input,
and higher-order knowing is computed and not chosen.

## Explaining what appears

Where the cause is hidden, and concepts must be *inferred* from appearances,
many explanations may meet the input equally. With $W$ the map from concepts to
appearances:

$$
\min \lVert x \rVert \quad \text{subject to} \quad W x = P,\ x \ge 0 .
$$

Any other explanation is this one with something added that changes no
appearance. The choice of norm matters.

- **Least total** ($L_1$) prefers few concepts. It is the more accurate where
  true causes are few, but may pick one of two equal explanations for no reason.
- **Least squares** ($L_2$) has one solution always and shares equal
  explanations equally, leaving the question open.

**Proposed:** $L_1$, with ties reported as open. Here minimum norm improves
accuracy and does not guarantee it.

## Measurements

These are small constructed examples run on 2027-01-01, outside the model. They
show directions, and the percentages depend on how the examples were made.

*Hidden causes: 10 appearances, up to 24 concepts, 3 present; 150 trials.*

| Objective | Input error | Real concepts met | False concepts lit |
| --- | --- | --- | --- |
| Meet the input only, from a random start | 0% | 79% | 12% |
| Meet the input, least $L_2$ | 0% | 82% | 12% |
| Meet the input, least $L_1$ | 0% | 90% | 3% |
| Error plus $0.5 \times L_1$, as a penalty | 14% | 65% | 9% |
| Error plus $2 \times L_1$, as a penalty | 41% | 36% | 7% |

*Negate, then measure, at three levels: 12 places, 1,500 scenes. Real evidence
was made stronger than spurious, and one thing stood at each place.*

| Applied to | Real things met | Hallucination left |
| --- | --- | --- |
| Nothing (open) | 100% | 41% |
| A thing at a place | 100% | 0% |
| A kind at a place | 100% | 17% |
| A kind anywhere | 40% | 32% |

## Training

1. **Keep the two errors apart** in `Layers.Error`: meeting error and excess, each
   by order, so that a run shows whether it dims or hallucinates.
2. **Meeting error first.** The gradient of the norm is used less any part that
   would raise the meeting error. The model already treats the answer's gradient
   this way against reconstruction's
   ([GradientFlow](GradientFlow.md#trained-total-and-diagnostic-objectives)).
3. **Review the existing penalties.** `definition_sparsity` and `gate_l1` are added
   to the total. They act on coefficients and not on activations, so they are not
   this norm, but the same question applies: does either buy economy by dimming?
4. **An unmet request is not an error about the world.** What was asked for and did
   not come teaches attention, and never perception
   ([FormalSpec](FormalSpec.md#311-dependent-co-origination-mind-error-and-world-error)).

## Tests

- **Dimming.** Raise the norm's weight. The meeting error at order zero must not
  rise. If it does, the constraint is not being kept.
- **Hallucination.** Present ambiguous evidence. Excess must fall with training
  while the real things stay met.
- **Order.** Apply the same removal at order zero and above it. The claim is
  wrong if the higher order does as well without losing what is real.
- **Coarse both.** Show the half-black ball. The cancelled amount must be
  reported and lead to another look, and not to *neither*.
- **Ablation.** Train with reconstruction alone, with the norm as a penalty, and
  with the norm under the constraint.

## The persona

[Longchenpa](Personalities.md#personas-longchenpa) is proposed as the mind held to
this objective: "fully luminous as a constraint", and attending "only in order to
get more crispness" (Alec, 2027-01-01). The build and its test are in
[FutureWork](FutureWork.md#longchenpa-a-mind-that-may-not-dim-alec-2027-01-01).

## Open questions

- **What excludes what.** Denial at a place needs to know what cannot stand
  together. Whether that can be learned soundly from omission is not shown, and
  a wrong exclusion removes something real.
- **Weak but real.** Cancelling assumes that true evidence is the stronger. A
  faint real thing beside a strong false one would be lost.
- **Context.** Order zero cannot use what only a higher order knows. Such a place
  should stay open until a request brings another look.
- **Where removal is now allowed.** The present attention heads choose a point
  across all orders ([Architecture](Architecture.md)), and the order-zero rule
  would restrict what they may remove and not what they may ask.

## Related

[Logic](Logic.md#restriction-and-collapse-two-three-and-four-values) for the
operations; [Emotions](Emotions.md) for narrowing that forgets itself;
[Philosophy](Philosophy.md#valid-cognition-in-dharmakirti) for valid cognition
in Dharmakīrti, whose two sources, perception and inference, are the order-zero
case and the inferred case here (editor's comparison).
