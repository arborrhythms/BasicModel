# Buddhism

## Intention and the opening look

“Intention, I tell you, is kamma.” In AN 6.63 the Buddha connects intention
with acting through body, speech and intellect. In the model, the deliberate
choice to turn and look is the point of comparison. The rule governing
evidence is an architectural interpretation. [AN 6.63, translated by Ṭhānissaro Bhikkhu](https://www.dhammatalks.org/suttas/AN/AN6_63.html)

Consider one order-zero event. A switch clicks and I turn toward the lamp,
expecting light. In daylight I see the dark filament. Habit helps explain
why I turned. The visible filament supplies evidence against “this lamp is
lit now.” Beginner’s mind (*shoshin*) leaves that possibility open even
when the association between the click and the light is well learned.
[Suzuki Roshi on beginner’s mind](https://suzukiroshi.engagewisdom.com/talks/beginners-mind)

The same distinction matters between speakers. If I mirror what I expect
you to say, you may see my expression and change your answer. My action is
now part of the situation you are answering. Open attention means that
what you actually say can correct my reading, and that I remember my own
part in eliciting the reply. [Philosophy](Philosophy.md#beginners-mind) · [Opening-pass constraint](Architecture.md#why-open-attention-excludes-predictive-processing)

*The sections below were first drafted as working material for the ISCR 2027 poster ([submission](outreach/ISCR2027-poster.md)). They map contemplative accounts of mind onto the model.*

## Parallels with the meditative mind

| Contemplative account | In the model | Source |
| --- | --- | --- |
| Four foundations of mindfulness | Body: percepts, proprioception among them. Feeling-tone (*vedana*): no claim that the model feels; if a machine does, its place is the trace a percept takes at contact. Mind: the concepts active. Dharmas: the ideas held in medium-term memory | See the note below |
| Beginner's mind, open awareness (OA) and focused attention (FA) | Every sentence begins with one open round: the whole input is read, nothing is masked, no operator is chosen and no expectation decides what is admitted. Focused rounds follow, each choosing one operator and narrowing the look | [Glossary](Glossary.md#attention), [Philosophy](Philosophy.md#beginners-mind) |
| Single-pointedness | Shamatha Speech: composition must keep one connected object of attention. To show: saliency videos of where attention rests, round by round | [Philosophy](Philosophy.md#shamatha-speech-and-single-pointedness) |
| Absence is inferred, never perceived | Perception carries no negation; denial enters only above the first order of concepts. So the model can be configured as a mind without negation | [Philosophy](Philosophy.md#absence-is-inferred-never-perceived) |

**The four foundations (to settle).** The row follows the author's notes
of 2026-12-14.

- **The claim about feeling (Alec, 2026-12-14).** *Vedana* is the
  consonance or dissonance of a mind at its interface with reality, at the
  moment of contact (*sparsa*). At that level the evidential and the
  hedonic are one thing: freedom at the physical level, love at the
  emotional level and truth at the cognitive level arise from a common
  condition. **No claim is made that machine minds feel.**
  Whether any machine feels cannot be proven either way. The claim is
  conditional: if machines do feel, this is a sensible place to locate
  feeling in the model. Similar apertures exist, unlabelled, in large
  language models.
- **In the model that place is `.state`.** It is stamped on a percept when it
  meets the observer, at the look, in two lanes, each from 0 to 1 and
  never netted: how far the concepts then active use the percept as
  evidence for, and how far as evidence against
  ([Glossary](Glossary.md#attention)).

  | Lanes | Feeling-tone it would be |
  | --- | --- |
  | For alone (sought) | Pleasant |
  | Against alone (avoided) | Unpleasant |
  | Both | Neutral |
  | Neither | None: perception is closed and there is no contact |

- **The cycle.** Attention seeks; what it finds stamps the percept; the
  stamp conditions the attention that follows. A percept is admitted by
  the sum of the two lanes, so the tone guides attention without deciding
  what is seen.
- **In the source.** The look stamps the two lanes on the percepts it
  reads (`stamp_bank_state`, called from the look in
  `bin/SentenceAttends.py`), and state attention is on by default
  (`architecture.openStateAttention`).
- **Still to reconcile.** The glossary calls both lanes together
  "conflict", where this reading calls it neutral. And
  [Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30)
  says the model "wants nothing", which is consistent with making no
  claim that it feels and should be read beside this note.
  [Philosophy](Philosophy.md#feelings-vedana-and-the-neither-position)
  now carries the same conditional reading.
- **Proprioception is body.** It is one modality of percepts: a record of
  where attention last rested and what the last looks found, read as the
  other percepts are ([Attention](Attention.md#proprioceptions-rows)).
  Mind (*citta*) is then the concepts active over the percepts.
- **Dharmas as medium-term memory, in part.** It holds temporary concepts
  and bindings that arise, are referred to and are swept away, which suits
  mental objects arising and passing. The lasting categories dharmas are
  examined through would be the symbols and long-term memory.
- [Philosophy](Philosophy.md#the-four-foundations-of-mindfulness)
  carries the same four placings.

**OA and FA.** The contemplative literature's two families of attention
regulation are focused attention and open monitoring (Lutz et al. 2008,
as cited in [Philosophy](Philosophy.md#beginners-mind)). OA is used here for the second, which that
literature calls open monitoring. The model's claim is structural: the
open round comes first and its evidence cannot be shaped by what the
model expects, at any setting. The two cautions in the source apply: this
beginner's mind is not non-conceptual, and it is not free, since with
nothing dimmed nothing stands out.

**Saliency videos (not yet made).** One sentence or scene, one frame for
each round: the open round lighting the whole field, then each focused
look narrowed by its request. A second video could set a scattered
composition beside a single-pointed one. The request and the salience map
are already computed each round ([Attention](Attention.md)); the
rendering is to be written.

**What does a mind without negation look like?** Three of the personas
answer in different ways
([Philosophy](Philosophy.md#silence-and-speech-without-negation-alec-2026-11-30)).

| Mind | How it avoids the imagined | Cost |
| --- | --- | --- |
| Animus, silent | Has no symbols and no place where an idea could be denied. Its freedom from the imagined is a fact of its structure | Fewer occasions on which an error would show |
| Erasmus, speaking without negation | Keeps its higher concepts and its speech with the Not held at nothing. It speaks relations among what is present and denies nothing | A restraint it must keep; the setting could be raised |
| Basho, speaking only the scene | Thinks with every faculty and says only the concrete present scene | It may know a relation it cannot say |

In Yogacara's terms the imagined nature is what a denial above the first
order allows: something present to the mind that perception did not
give. The perfected nature is the dependent without the imagined
(Vasubandhu, *Trimsika* 21, as read in
[Philosophy](Philosophy.md#three-values-at-order-zero-privation-and-the-three-natures-alec-2026-11-30)),
and Erasmus is the configuration in which that holds: a mind that speaks
only what the percepts carry. The source notes where this strains: for
Vasubandhu the imagined is first the split of grasper and grasped, which
is wider than a concept lit by a denial.

The correspondences are design decisions and interpretations, and the
project records where they strain
([Philosophy](Philosophy.md#correspondences-and-where-they-strain)).

## An example with the personas

One sentence, "Bea stayed late to help me", given to minds that differ in
one faculty each ([Personalities](Personalities.md)).

| Persona | What is changed | What it does with the sentence |
| --- | --- | --- |
| Basic | Nothing: symbols and negation | Understands it and can also say what did not happen |
| Animus | No symbols, no negation of ideas | Registers the scene; has no idea to deny |
| Erasmus | Symbols kept, the Not set aside | Holds two contrary readings without reducing them to one |
| Basho | Speech restricted to the present scene | Says only the concrete scene, as a haiku does |
| Cloud | Attention moved between participants | Answers both "What did I receive?" and "What did Bea give?" |
| Shankar | Subject and object exchanged | Considers the same act from Bea's position |

The rows for Basho, Cloud and Shankar restate the specification. The rows
for Basic, Animus and Erasmus are a reading of their definitions
applied to the sentence, and need the author's check. None is a measured
result.

A claim the personas make testable: neglect is a privation, aversion
answers to something present, and ill will needs a denial with no percept
behind it. Lowering the Not of one trained model and scoring the unkind
speech that remains would support or refute this. The experiment is
specified and not yet run
([Ethics](../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30)).

## Agency and dependent coorigination

In “Alec helps Bea,” Bea is the grammatical object. Receiving help may
change what Bea is able to do. If Bea then helps Alec, her action changes
his circumstances in turn. One interpretation of dependent coorigination
is that each participant helps condition the other’s capacity to act.
In that sense, attending to what Bea can do next can restore agency to
the person described only as the object of the first sentence.

```text
Witnessed    Alec helps Bea → Bea has new possibilities
Replay       Begin with those possibilities → trace their conditions
Supposition  Bea chooses to help Alec → consider effects on Alec
```

Backward replay alone leaves the original agent unchanged. The third
line introduces a new hypothetical action. [Shankar’s proposed comparison](Personalities.md#shankar-and-the-golden-rule)
separates those operations. The [model’s observed and imagined records](ModelLoop.md#registered-rounds)
make their sources inspectable during a pass. Whether dreaming teaches
perspective exchange is an empirical question. The interpretation of
agency goes beyond that test.

## Why this is relatively safer for children

An argument from the design, not a measured outcome.

| Large language model | This architecture | Source |
| --- | --- | --- |
| Trained on a very large scrape of adult text | Taught a small curriculum in the order a child learns, advancing only when the assessment passes a stage | [ModelAge](ModelAge.md#how-the-tasks-are-taught) |
| Always produces fluent text | Speaks only from a thought it has concluded; otherwise it is silent | [ModelAge](ModelAge.md#how-to-read-the-chart) |
| Rules applied to the output after it is generated | Explicit truth values and inspectable reasoning inside the system | |
| Conversation histories can build a profile of the user | What a user says about their own feelings stays in the session; no personal history is stored unless the user opts in | [Freedom](../../doc/Freedom.md#entanglement-policy) |
| Usually runs on remote servers | Small enough to run on a family's own computer | [Testing](Testing.md#mental-age-and-sustained-speed-on-cpu-2026-12-14) |

Limits: the model is at an early stage, none of
these properties has been evaluated with children, and the left column
describes common practice, not any one product.
