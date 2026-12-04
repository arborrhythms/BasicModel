# New Proposal for Language

**December 4, 2026 · Proposal for discussion**

Start with one intransitive clause, `S = NP VP`. The noun phrase identifies a
participant through what its events have in common. The verb phrase operates on
that participant's conceptual state. Knowing the clause lets the model recognize
an observed event and anticipate what it would perceive next.

## A field of stuff and a field of process

Let `S` be the field of stuff, learned from what is present in events, and
`P` the field of process, learned from how participants change across events.
A noun selects activations on a subset of the stuff nodes. A verb selects a
subset of the process nodes. The two hypercones and their product describe
the available combinations. How the network composes a particular NP and VP
is open.

For *the lamp brightened*, recognizing the event requires evidence that the
brightening occurred **in the selected lamp**. A steady lamp beside a screen
that brightens gives evidence for both cones separately. It supports a
different pairing in their product. In prediction, holding the lamp fixed and
varying the process gives different possible next states of the same lamp.
Holding brightening fixed and varying the participant lets one learned process
apply to a lamp, a candle, or a screen.

## Learn the NP across events

A particular encounter is an order-zero event. Across encounters, a symbol at
order one or above encodes the pattern of conceptual activations that gives
rise to its activation. A lamp can recur at several places and intensities.
The NP *the lamp* uses the learned pattern to identify a particular lamp in
the present event. Recognizing the lamp again and reconstructing its observed
features give the learner evidence about what belongs to the NP.

One option is for the symbol to retain graded evidence for and against each
constituent's fit. The learned pattern would summarize many encounters, while
the two activations for a particular use would belong to that occurrence.
This is a design choice. A useful comparison is whether the summary preserves
the difference between a feature observed with conflicting evidence and one
the learner has never observed. Both can have the same net activation.

## Learn the VP across changes

Write the sentence idea to LTM. For a VP training example, recover an earlier
state and a later observed state of the **same participant**,
together with the verb concept cued by the sentence. The change in its
conceptual activations supplies the training signal. Read the verb cue and
the initial state before revealing the later observation to the learner.
Existing M0 occurrences and M1 relations can supply references for replay.
The choice of what each sentence must retain to make both states recoverable
is open. The current verb learner already compares states of an identity in
MTM. [State of affairs](../Architecture.md#memory-as-the-development-stage-of-conceptual-space)

Use orthogonal Householder factors for the temporal verb map. For column
activations, write `W = Q_out D Q_inᵀ`. Its reverse is `Q_in D⁺ Q_outᵀ`,
evaluated by applying the same reflections in the appropriate order and
reciprocating each nonzero gain. A zero gain stays zero. This is the
Moore–Penrose inverse of the linear map and is its ordinary inverse when all
gains are nonzero. Neither direction requires a linear solve.

If a verb acts on a masked set of coordinates, both passes must use the same
active subspace. One solve-free construction restricts each reflection vector
to that subspace before forming the reflection. Rotating first and masking
afterward can discard information. The current masked verb inverse uses
`torch.linalg.solve_ex`; the proposed temporal map must support reversal
through its factors on the active subspace.

## Two ways to compose the clause

**Apply the process to a noun vector.** Let `x` be the activations of the
selected stuff nodes for this participant, indexed by node. This is already
a vector. It can retain both evidence lanes and the participant binding. A
compact projection of it is a further design choice. The VP selects the active
Π–Σ operations that take `x` to a predicted result `y`. A deterministic map
gives one result for a specified input, which can itself be distributed.
[Verb action](../Language.md#words-narrow-the-domain-of-discourse)

**Form a bound conjunction.** Keep the noun and verb activations distributed
and compose them as *this participant undergoing this process*. The resulting
pattern can serve as the sentence intension. Observed transitions of that
participant supply examples of its extension. For *the lamp brightened*, these
can include several later intensities for the same starting intensity.

The two accounts can meet in one learned relation `R(x, v, y)` over the
participant before, the cued process, and the participant after. Given `x`
and `v`, read the supported later states for prediction. Given an observed
`x` and `y`, assess how well the cued verb describes that change for
recognition. The relation can be implicit in the learned weights. Whether
the network supports both readings from one representation is a hypothesis.

### Automatic application during a System 1 pump

At each observation the recursive noun hierarchy reads all orders at the same
time. The expectation network carries the transition from T0 to T1. Its target
is the **symbol activations** observed at T1 for the participant selected at T0.
The verb factors this prediction by process, so the same initial participant
can have different predicted continuations. Extending
*lamp* and *brighten* separately supplies the two inputs. It leaves open how
the next activation comes to represent *this lamp brightening*. The existing
design assigns production of the phrase point to the grammatical `verb` and
`change` operations. [Verbs in the field, §5.5](2026-11-23-item1-4-verbs-in-the-field.md#55-the-representative-point)

One candidate uses a Π row in the expectation network to read both a process cue and
features of the participant at the attended occurrence. Its joint activation
contributes through Σ to predicted features of the same participant at the
next time. LTM examples supply the later observation that teaches those
contributions. At inference the next state must be available before that
observation arrives. On this account the conjunction does work because its
outgoing connections carry the change. Whether the existing wiring and
attention can preserve the occurrence through this update remains open.

The learned relations in the surrounding scene predict the consequences
for other participants. A lamp brightening inside a
closed opaque box and the same lamp brightening beside a wall can fit the verb
equally well. The visible wall may brighten only in the second scene. Training
on the subsequent percept can teach both the common change and its contextual
reach. Whether shared extension can recover those consequences while preserving
the participant binding is an empirical question.
[Selection from the active field](../extend_proposal.md#superposition-as-selection-from-the-active-field)

### Temporal chunking and refinement at one look

The observations *dim at T0* and *bright at T1* form an example of brightening
when they belong to one lamp. In this proposal the expectation network learns
that temporal relation. Within each observation the noun hierarchy can pool
evidence and refine which lamp is attended. This keeps order and time as
independent axes. The earlier unit-delay design is described in
[Events over time](2026-11-23-item1-4-verbs-in-the-field.md#52-an-event-is-a-whole-over-when-by-the-same-layers).

The order of binding and pooling matters. Two steady lamps, one dim and one
bright, supply *dim somewhere before* and *bright somewhere now*. Chunking
within each lamp's history before pooling across lamps preserves the
distinction from a lamp actually brightening. This gives a control for
recognition. For prediction the later percept is withheld, so the transition
must contribute to an expectation from the initial state and process cue.

## How modifiers could be learned implicitly

An adjective conditions the selection of a participant within one observation.
With two lamps present, *lamp* fits both and *bright lamp* can pick out one.
Reconstructing an independently indicated participant at T0 supplies a learning
signal. Vary the lamps' positions and show bright and dim examples across
several noun kinds. A cue that improves selection across kinds can acquire
the function of an adjective.

A manner adverb conditions the verb's prediction for the selected participant.
At a fixed starting intensity and elapsed time, *brightened slowly* predicts
less increase than *brightened quickly*. For *dimmed slowly* the smaller
change has the opposite sign. Training against the later observed symbols
across both directions can teach *slowly* as a modification of the transition.
If the observations have the same endpoints, rate requires the elapsed time
or an intermediate observation as evidence.

The role of a modifier can be learned from which use of its cue improves
grounded reconstruction or prediction. The model needs exposure to crossed
examples: varying the adjective at fixed noun and the adverb at fixed verb,
then testing a familiar modifier with a held-out noun or verb. Word-class
labels are unnecessary for this comparison.

## First comparison

Teach *brightened* and *dimmed* across several identifiable objects, reserving
one familiar noun–verb pairing. Match the initial intensities for the two
verbs. On the held-out pairing, read the NP and initial state once, vary the
verb cue, and compare each prediction with the corresponding later percept.
For recognition, present the observed transition and score both verb cues.
Include a scene where a nearby screen brightens while the named lamp stays steady.
Score both the change in intensity and recovery of the participant's identity.
Shuffling the verb cues provides a check on whether the network learned to use
the verb. Then hold the noun and verb fixed, vary the lamp's surroundings, and
score the lamp's change and the wall's change separately. This checks what the
verb contributes locally and what the model can predict elsewhere in the field.

For System 1, cue one of two lamps and one of the two processes, then run the
ordinary pump with the later percept withheld. Read the predicted symbol
activations for intensity at the two lamp locations, before any
grammatical compose or learned sentence readout. Swapping the selected lamp
should move the predicted change; swapping *brightened* for *dimmed* should
reverse its direction. Either cue alone should leave the missing information
unresolved in this matched test.
