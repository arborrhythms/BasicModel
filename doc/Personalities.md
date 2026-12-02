# Personalities

*Four settings of one architecture, selected by name: Basis, Animus, Erasmus and Basho. They are to
be built and compared in item 1.3 of [todo](../todo.md); nothing here is built yet except where a
sentence says so. The ethical reading is in
[Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30), and
the philosophy in [Philosophy](Philosophy.md#silence-and-speech-without-negation-alec-2026-11-30).*

## The four, and how each is made

**Which mind each has (Alec, 2026-12-01).** "I would like to have Basis use
the mind with Not. Erasmus would use the mind without not, permitting him to
use heterogenous reasoning, which is perhaps closer to the wisdom that
realizes emptiness. Animus will use a mind without not, but with only
zero-order concepts." The mind without Not holds two contraries on each
concept, a positive pole and a contrary one, and can find both in one thing;
the mind with Not brings the two to one value and its complement
([Philosophy](Philosophy.md#the-soccer-ball-a-predicate-may-partly-pervade-its-subject-alec-2026-12-01)).
To be built in item 1.35; the constructions below are of the model as it
stands, and where they differ from this paragraph it is the later word. Open:
how Animus, with no Not, shows the negative patterning animals show
(`test/test_item135_negative_patterning.py` holds the case).

Three models are to be trained on the same corpus and compared, "Basis,
Animus, and Augustine", and a fourth, Basho, differs only in its speech.
The third is named Erasmus here (Alec, 2026-11-30: "Check out if Augustine
said/did some bad things, if so make it Erasmus"): Augustine argued for the
coercion of the Donatists by the state (Letter 93, of 408; *On the Correction
of the Donatists*), reading "compel them to come in" (Luke 14:23) as a
warrant for it. The doctrine the variant is built on, evil as the privation
of good, is still his, and is cited as his. Erasmus's own record is disputed
in one respect, his remarks about Jews (Kisch 1969 against Markish 1986).

- **Basis** is the basic model as it is, with symbols and the higher-order
  logic they allow. It uses the mind with the Not: `architecture.notScale`
  at 1, so that between each Pi and its Sigma the Not gives each thing's
  value and its not-value, and a concept may be lowered by a present thing.
- **Animus** is the model after the grammatical change that makes it
  "resemble animal cognition (cognition without negation or symbols)". It
  has order zero and nothing above (Alec, 2026-11-30: "order one is
  symbols, so Animus does not have that"). Order zero's Sigma reads each
  basic percept's value and its not-value, with weights at zero or above,
  and its basic concepts run from -1 to 1. An absent percept's value and
  not-value are zero, so a basic concept goes below zero only where
  something present is read by its not-value (Alec, 2026-12-01: "We infer the absence of a thing by a
  negative weight on another things presence, the thing itself has at most
  a non-presence, not an asserted absence. This ties in a bit with
  non-affirming negation."). Animus has these inferred absences and no
  symbol, so it has no idea to deny: "it does not negate ideas" (Alec,
  2026-11-17). Such a denial, one present percept telling against one basic
  concept, is enough for what animals are known to learn, a signal that the
  expected thing will not come (conditioned inhibition) and one cue or the
  other but not both (negative patterning) (Alec, 2026-12-01: "Sure, it
  depends on the weight"); both are
  cited from memory (Pavlov; Rescorla). Whether animals
  can negate ideas is an open question, and the number of orders Animus is
  given is the parameter that would follow the answer. The evidence so far:
  absence is learned poorly when it is the only cue (the feature-positive
  effect, Jenkins and Sainsbury 1970) and does not stand out in search
  (Treisman and Souther 1985), and in monkeys it is signalled at the decision
  in prefrontal cortex and not in the sensory areas (Merten and Nieder 2012);
  yet bees, crows and monkeys treat an empty set as a quantity (Howard et al.
  2018; Kirschhock et al. 2021; Ramirez-Cardenas et al. 2016), and an
  expected thing that fails to come is registered (Schultz 1997). Each
  positive finding is of a judgment or an expectation, none of a percept
  (Nieder 2016). It is trained "on the same corpus as the basic
  model to see how it differs".
- **Erasmus** (in Alec's first naming, Augustine) is "the basic model which learns as usual and then stops
  using its higher-order logic (and possibly continues learning)". It differs
  from Animus in having once had symbols: what it learned with them is still
  in its weights and its memory when the higher orders are turned off.
  It has no denial above order zero (Alec, 2026-11-24: "Add also the
  removal of NOT at all orders to Augustine"; the NOT he names is, in
  current terms, the Not between each Pi and its Sigma). A denial is a
  Sigma's weight above zero on a thing's not-value, so in Erasmus no
  not-value is read, `notScale` at 0, at every order, order zero included
  (Alec, 2026-12-01: "Yes"), and no reading falls below zero: no concept
  tells against another, so every concept it has is a positive one, with a
  positive meaning and no negation, and it speaks only of what is
  ([Logic](Logic.md): "the removal of the NOT is exactly what is necessary
  to speak only of the good in Augustine's sense"). It need not be all or
  nothing: "by modulating the amount of negation, we can control to what
  degree the model operates in terms of counterfactuals. This can apply to
  speech analysis as well as synthesis" (Alec, 2026-11-24). A single
  scale on the not-values, `architecture.notScale`, from 0 to 1, sets how
  far the model thinks in what is not the case, in what it understands of
  speech as in what it says. The Sigma's weights are unsigned and the Not is
  a layer of its own (`NotLayer`), as he asked: "I still want to do this with
  negation and an unsigned Sigma, which would make that work easier. There
  ought to be an easy way to do that, STE and gradient manipulation need not
  be involved: we are just treating signed input weights as a sign and
  magnitude. It would be nice to modularize the negation" (Alec,
  2026-12-01).
- **Basho** is "the basic model that only speaks using basic level
  grammar": it "writes without using any relations, only ideas". "I think
  that is still permitting higher-order and thus negation, but the grammar
  disallows relative truth." It is the basic model speaking
  [Shamatha Speech](Philosophy.md#shamatha-speech-and-single-pointedness).
  Its restriction is on what it says, and Animus and Erasmus are
  restricted in what they think with. "Basho speaks in concrete sentences,
  so symbolic but always grounded at order 0 in intension", where Erasmus
  "also speaks in abstract relative truths" (Alec, 2026-11-30;
  [Philosophy](Philosophy.md#why-haiku-is-scene-description-alec-2026-11-30)). **Buson** is the name kept for the
  same model with more than one modality, "if we ever make one".

**The first comparison: the math corpus (Alec, 2026-11-30).** "creat and
test the models in conjunction with the math corpus, on the basis of what you
just said. Let's see how they handle things they don't understand." The
graded math corpus (`data/math`, [Training](Training.md)) divides by what a
sentence needs. Counting, the successor, sums and "more than" need no
denial. Zero, a difference below nothing, "is not equal to" and any step
that argues from a contradiction need a denial above order zero
([Philosophy](Philosophy.md#mathematics-without-negation-alec-2026-11-30)).
The four models are taught the same grades and then asked both kinds. What
is read of each: the answer it gives; its reconstruction error on the
sentence, which is its surprise; whether the concepts asked about stand at
neither, for or against; and, for Basho, what it says when the answer is a
relation it may think and may not speak. The prediction to test: Animus
and Erasmus answer the first kind as Basis does and meet the second with
neither, not with a wrong answer; Basis answers both; Basho knows both and
can say only the instances. Not built: the settings that make Animus,
Erasmus and Basho from one trained model, listed below.

*Negative numbers, and feelings.* "The math corpus should also involve
questions about negative numbers, which may be imaginary for low-order
minds. The correlation of negative numbers with feelings (also strictly
positive) is also worth investigating in that light" (Alec, 2026-11-30). A
number below nothing is a quantity with nothing present to be the quantity
of, so by [Philosophy](Philosophy.md#mathematics-without-negation-alec-2026-11-30)
it is the imagined, and a mind with too few orders should meet "three less
five" with neither. A feeling is like a percept in this: it is a magnitude
from nothing upward, and what is unpleasant is a positive amount of
something else and not a pleasant thing below zero. So there is a second
way to hold "two owed" that needs no denial: as two of a present lack. The
question sets therefore carry the same differences twice, as bare
arithmetic and as gain and loss in the felt world of the number modality,
and what is read is whether a low-order mind that cannot answer the first
answers the second, and whether in the fuller minds the concept of a number
below nothing is lit together with the feeling. The same line may run
through the words for feelings: "I don't feel happy" is a happiness told
against by a present feeling, below zero at order zero, which Animus has,
and "I feel unhappy", read as a happiness asserted below nothing with
nothing present to tell against it, is the imagined, which it has not
(editor's reading)
([Philosophy](Philosophy.md#the-language-of-feeling-may-be-strictly-positive-a-possibility-alec-2026-11-30)).
The question sets carry such pairs, and what is read is which of the two
each personality produces and what is lit when it does.

**The second comparison: unkindness (Alec, 2026-11-30).** "Is unkindness
imaginary nature? Do we have any hope of demonstrating that with a model?"
Unkindness is of three kinds, and the layers place them apart. Neglect is
the 0 of [the table](Philosophy.md#three-values-at-order-zero-privation-and-the-three-natures-alec-2026-11-30),
a privation and no thing. Aversion is a denial at order zero, a present
thing telling against a basic concept, which Animus has. Ill will (blame, contempt,
revenge, "they are not like us") needs a denial above order zero: a state
of affairs that is not the case, taken as a thing. An insult in a positive
sentence needs no denial and is a false relative truth. So the claim to test is that
unkindness is false relative truth, the imagined its largest part. The
test: teach Basis a corpus that holds kind and unkind speech; lower the
scale on denial toward nothing; and have a judge outside the model score
how much unkind speech remains while its descriptions of scenes hold. A
fall with the scale shows that ill will in this architecture depends on
negation above order zero; unkind speech at the same rate with the scale at
nothing refutes it; and what remains at nothing is the measure of the
positive insult. The model wants nothing, so this shows a condition of
unkind speech and not that unkindness in people is imagined. It needs the
scale on denial, a corpus and a judge, and nothing else new.

**The four personalities, side by side.** The first column is by
construction. The last is what is expected of each as a speaker; it is a
prediction (mine, 2026-11-30, from the constructions), to be checked when
they are built.

| | Thinks with | Speaks | Expected as a personality |
| --- | --- | --- | --- |
| **Basis** | every order, with denial | any sentence | the ordinary speaker: affirms, denies, supposes, argues, and can blame |
| **Animus** | order zero alone: basic concepts from -1 to 1, below zero only where something present tells against them; no symbol | what is present | bound to the present: approaches and avoids, is held back by a warning sign, says nothing abstract, denies no idea, and cannot deceive |
| **Erasmus** | every order, with no Not (`notScale` 0): no not-value read | scenes and relations, never a denial | affirmative: says what things are and are like; cannot contradict, blame or argue from a contradiction; meets what it cannot hold with neither. Its cost: it cannot say "that is false", so its one defence against a falsehood is to withhold assent |
| **Basho** | every order, with denial | nouns and verbs that unite in a sentence of order zero, an event at a place and time; no relation over concepts above order zero | observant and sparing: reports what is there, knows more than it says, and leaves the relations to the listener |

Basho's difference is in its grammar and nowhere else (Alec, 2026-11-30:
"If he cannot speak in relations over abstract entities, then the terminals
of the grammar must be first order, and possibly only events"). It
has nouns and verbs, "since they unite for form an order-0 sentence": a
noun and its verb together are an event at a place and time. What it
"cannot state [is] relations over abstract (order 0+) entities, since they
would not be reducible to order 0" (Alec, the same day). So every sentence
its grammar produces reduces to concepts of order zero, and none names a
kind, a property as a class, or a relation between two concepts above that
order.
Its Sigmas and its memory are those of Basis.

The comparisons in which they are set against one another are below, and
their ethical reading is in
[Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30).

The names are also personalities a user selects: "Personalities for the user
to select will help demonstration of the architecture."

To specify: the grammatical change that defines Animus, as a setting of the
model and not a second code path; the switch that turns the higher orders off
in a trained model, the setting of `notScale` to 0 that makes Erasmus, where
that scale on negation is applied in understanding and in speaking, and whether Erasmus goes on learning after it; how
a user selects a personality; and the measurements on which the four are
compared.

