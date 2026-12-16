# Personalities

*Basic, Animus, Erasmus, Basho and Paradox have named model files in `data/`.
Item 1.25 specifies three additional personas: Heraclitus, Cloud and Shankar. The final transfer assessment
uses the same held-out questions for each model. The comparisons are part of item 1.3 of
[todo](../todo.md). The ethical reading is in
[Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30), and
the philosophy in [Philosophy](Philosophy.md#silence-and-speech-without-negation-alec-2026-11-30).*

## Personalities and their construction

**Which mind each has (Alec, 2026-12-01).** "I would like to have [Basic] use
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

Three models are to be trained on the same corpus and compared, "[Basic],
Animus, and Augustine", and a fourth, Basho, differs only in its speech.
The third is named Erasmus here (Alec, 2026-11-30: "Check out if Augustine
said/did some bad things, if so make it Erasmus"): Augustine argued for the
coercion of the Donatists by the state (Letter 93, of 408; *On the Correction
of the Donatists*), reading "compel them to come in" (Luke 14:23) as a
warrant for it. The doctrine the variant is built on, evil as the privation
of good, is still his, and is cited as his. Erasmus's own record is disputed
in one respect, his remarks about Jews (Kisch 1969 against Markish 1986).

- **Basic** is the basic model as it is, with symbols and the higher-order
  logic they allow. Basic uses the model-wide Not reduction
  (`architecture.collapseEveryOrder` set to `yes`). After reads have contributed to the
  two sums, it subtracts Against from For, charts the difference, and carries
  its magnitude on the corresponding lane.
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
  from Animus in retaining the higher-order symbols it has learned.
  Erasmus uses the model-wide independent-lane setting
  (`architecture.collapseEveryOrder` set to `no`) at every order. On a contrary
  reading, For contributes to Against and Against to For. Each resulting
  sum is charted independently, so simultaneous evidence on both lanes
  survives. The swap describes the action of Not on a pair. Individual
  Sigma inputs can learn different weights for the two contributions.
  How this changes understanding and speech is a question for the
  personality comparisons.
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
  Under item 1.25, Basho calls `lower()` on a generated high-order sentence until it
  reaches order zero. Its speech describes the present scene in concrete terms. Given
  the corresponding percepts, “The tree was green” becomes “The fir tree in the yard is green.”
- **Heraclitus** retains an intact parse and working STM throughout each sentence. The
  break in STM continuity across sentences leaves Heraclitus without a continuing self.
- **Cloud** is meant to look at one scene in several different ways. Attention to
  different things in the same scene embeds some story lines in `.state` and not
  others, so several readings of one scene give Cloud its several lines. A sentence
  has one path, so the readings come from attention and not from paths tried
  beside one another: Cloud learns them by being asked different questions about
  the same scene. `Cloud.xml` sets nothing that tells Cloud from the default
  persona; the difference is in what it is asked.

  **Cloud does not take things personally.** When attention rests on the
  self, a sentence can seem to be about what happened to me. During
  interpretation Cloud can turn its attention to the other person and ask
  what the very same sentence tells us about them.

  In “Bea stayed late to help me,” I may first notice that I received
  help. When I attend to Bea, I notice that she gave up some of her time.
  Bea still helped me. The participants keep their roles, and both
  readings can be true. Repeatedly shifting the focus this way spreads
  attention in the **fifth dimension**, across the possible readings of
  one event. Cloud can retain the reading about the self alongside the
  reading about the other.

  A lesson can present the sentence once and ask “What did I receive?”
  and “What did Bea give?” Check that Cloud can answer both from the
  same scene without reversing who helped whom.

- **Shankar**, named for the Advaita scholar, takes the Golden Rule perspective by
  exchanging the subject and object of an action. On perceiving “Alec helps Bea,”
  the proposed Shankar could consider “Bea helps Alec.” The first describes the observation; the
  second lets Shankar consider the same action from the other participant's position.
  The proposed [dreaming experiment](plans/2026-12-15-imagination-and-expectation.md#shankar-and-golden-rule-learning-in-dreams)
  asks whether replaying an encounter backward helps Shankar discover
  how the person acted upon can in turn act on the original subject.

### Shankar and the Golden Rule

**Proposed experiment.** Preserve a witnessed episode in which Alec helps
Bea. During a dream, replay the outcome first. What could Bea now do
because of the help? Separately let Bea occupy the acting role and imagine
a reciprocal act. Run four conditions on matched episodes.

| Replay order | Roles preserved | Roles exchanged |
| --- | --- | --- |
| Forward | Alec helps Bea | Suppose Bea helps Alec |
| Backward | Trace Bea’s changed situation to Alec’s act | Trace a supposed benefit to Alec back to Bea’s possible act |

Score two answers independently on unfamiliar encounters. Can Shankar
identify who helped whom? Can Shankar consider a helpful act from the
other position? Keep imagined episodes out of the witness count. No
result on [sensory source separation](../test/test_item10_sensory_surface.py)
establishes Golden Rule learning. See the [agency interpretation](Buddhism.md#agency-and-dependent-coorigination)
and [voluntary rehearsal](Philosophy.md#rehearsing-a-possible-action).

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
and Erasmus answer the first kind as Basic does and meet the second with
neither, not with a wrong answer; Basic answers both; Basho knows both and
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
test: teach Basic a corpus that holds kind and unkind speech; lower the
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
| **Basic** | every order, with denial | any sentence | the ordinary speaker: affirms, denies, supposes, argues, and can blame |
| **Animus** | order zero alone: basic concepts from -1 to 1, below zero only where something present tells against them; no symbol | what is present | bound to the present: approaches and avoids, is held back by a warning sign, says nothing abstract, denies no idea, and cannot deceive |
| **Erasmus** | every order, with lane exchange on a contrary read and independent sums (`collapseEveryOrder=no`) | scenes and relations, never a denial | affirmative: says what things are and are like; cannot contradict, blame or argue from a contradiction; meets what it cannot hold with neither. Its cost: it cannot say "that is false", so its one defence against a falsehood is to withhold assent |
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
Its Sigmas and its memory are those of Basic.

The comparisons in which they are set against one another are below, and
their ethical reading is in
[Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30).

The names are also personalities a user selects: "Personalities for the user
to select will help demonstration of the architecture."

The five education models share the same grammar, dimensions, data and training settings.
`Basic.xml` collapses every order. `Erasmus.xml` keeps both lanes. `Animus.xml`
also keeps both lanes and sets `conceptLayers=1`, leaving only order zero.
`Basho.xml` uses Basic's evidence policy and sets `eventLevelSpeech=true`.
[Paradox](../data/Paradox.xml) inherits Basic’s settings except for
`architecture.ramsifiedOrders=false`. A positive-order concept can read
its own activation from the previous tick. This keeps the dependency
out of the current tick.
A generic sentence can use abstractions during thought. Its final conceptual
field descends through the learned reverse connections before the event-level
field is read for speech. A configuration with `collapseEveryOrder=optional`
starts open. Calling `model.set_optional_collapse(True)` selects reduction
for subsequent reads, and passing `False` restores the open read. The held-out questions in
`data/math/personality-comparison.json` are scored during final transfer.
The report records the generated answer, clause evidence, the two evidence lanes of each grounded probe meaning at each reading, and the available
idea and byte reconstruction costs from the same read. An empty probe mapping means no grounded reading was available. Final transfer also
writes `speech-for-rating.json`, containing paired contexts, free responses,
and blank fields for an outside reader’s kindness rating and rationale.
Comparing trained profiles requires a separate course run for each profile.
