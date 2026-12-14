# ISCR 2027 poster submission (draft)

Draft for the International Society for Contemplative Research conference,
Kyoto, 2027 ([ISCR](https://iscrsociety.org)). The three fields under
"Submission" are plain text within the form's limits. Everything under
"Poster outline" is working material for the poster itself.

## To settle before submitting

- Settled 2026-12-14: sole author, affiliation ArborRhythms, no funding.
- The results sentence. It states today's position: the model is at an
  infant stage on its chart and no persona comparison has been run
  ([ModelAge](../ModelAge.md#metal-babys-age-today),
  [Personalities](../Personalities.md)). Update it if that changes.

## Submission

**Authors.** Alec Rogers (primary), Researcher, ArborRhythms. The email is entered in the form and not recorded here.

**Title** (max 250 characters).

A Machine Mind Raised Like a Child: Contemplative Models of Attention, Feeling and Speech as the Design of a Small, Inspectable AI

**Submission details** (max 250 words and 1,500 characters).

BACKGROUND AND AIMS: Contemplative traditions describe the mind by function: bare perception before concepts, attention resting on one object, feeling-tone at contact, and thought that can be observed. Today's large AI language models are built without reference to any of this. We ask whether these descriptions can serve as a design for a small artificial mind, and what such a model offers contemplative research.

METHODS: Theoretical and computational work in progress. BasicModel is an open-source system whose objects of attention follow the four foundations of mindfulness. Each sentence begins in open awareness, with no expectation deciding what is seen, before focused attention. It is taught like a child, from a small age-ordered curriculum, and tested against a developmental chart. Variants each remove one faculty, such as negation or abstract speech.

RESULTS: The system is built and openly available; it remains at an infant stage on its chart. We present the mapping between contemplative categories and its parts, worked examples of the variants, and design features relevant to use with children: age-gated teaching, silence when nothing is concluded, and no stored personal history.

CONCLUSIONS: Contemplative maps of mind can act as engineering specifications and yield testable questions, such as whether ill will depends on negation. We make no claim that machines feel.

ACKNOWLEDGEMENTS AND FUNDING: Independent research; no external funding.

**Summary for the program book** (max 500 characters).

Can contemplative descriptions of mind serve as the design of an artificial one? BasicModel is a small open-source AI whose objects of attention follow the four foundations of mindfulness and which begins each sentence in open awareness. It is taught like a child from an age-ordered curriculum and stays silent when it has concluded nothing. We present the mapping, variants that each remove one faculty, and design features relevant to children. No claim is made that machines feel.

## Poster outline

### 1. Parallels with the meditative mind

| Contemplative account | In the model | Source |
| --- | --- | --- |
| Four foundations of mindfulness | Body: percepts, proprioception among them. Feeling-tone (*vedana*): no claim that the model feels; if a machine does, its place is the trace a percept takes at contact. Mind: the concepts active. Dharmas: the ideas held in medium-term memory | See the note below |
| Beginner's mind, open awareness (OA) and focused attention (FA) | Every sentence begins with one open round: the whole input is read, nothing is masked, no operator is chosen and no expectation decides what is admitted. Focused rounds follow, each choosing one operator and narrowing the look | [Glossary](../Glossary.md#attention), [Philosophy](../Philosophy.md#beginners-mind) |
| Single-pointedness | Shamatha Speech: composition must keep one connected object of attention. To show: saliency videos of where attention rests, round by round | [Philosophy](../Philosophy.md#shamatha-speech-and-single-pointedness) |
| Absence is inferred, never perceived | Perception carries no negation; denial enters only above the first order of concepts. So the model can be configured as a mind without negation | [Philosophy](../Philosophy.md#absence-is-inferred-never-perceived) |

**The four foundations (to settle).** The row follows the author's notes
of 2026-12-14, with this draft's suggestions marked.

- **The claim about feeling (Alec, 2026-12-14).** *Vedana* is the
  consonance or dissonance of a mind at its interface with reality, at the
  moment of contact (*sparsa*). At that level the evidential and the
  hedonic are one thing: freedom at the physical level, love at the
  emotional level and truth at the cognitive level arise from a common
  condition. **The poster does not claim that machine minds feel.**
  Whether any machine feels cannot be proven either way. The claim is
  conditional: if machines do feel, this is a sensible place to locate
  feeling in the model. Similar apertures exist, unlabelled, in large
  language models.
- **In the model that place is `.state`.** It is stamped on a percept when it
  meets the observer, at the look, in two lanes, each from 0 to 1 and
  never netted: how far the concepts then active use the percept as
  evidence for, and how far as evidence against
  ([Glossary](../Glossary.md#attention)).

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
  [Ethics](../../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30)
  says the model "wants nothing", which is consistent with making no
  claim that it feels and should be read beside this note.
  [Philosophy](../Philosophy.md#feelings-vedana-and-the-neither-position)
  now carries the same conditional reading.
- **Proprioception is body.** It is one modality of percepts: a record of
  where attention last rested and what the last looks found, read as the
  other percepts are ([Attention](../Attention.md#proprioceptions-rows)).
  Mind (*citta*) is then the concepts active over the percepts.
- **Dharmas as medium-term memory, in part.** It holds temporary concepts
  and bindings that arise, are referred to and are swept away, which suits
  mental objects arising and passing. The lasting categories dharmas are
  examined through would be the symbols and long-term memory.
- [Philosophy](../Philosophy.md#the-four-foundations-of-mindfulness)
  carries the same four placings.

**OA and FA.** The contemplative literature's two families of attention
regulation are focused attention and open monitoring (Lutz et al. 2008,
as cited in [Philosophy](../Philosophy.md#beginners-mind)). The poster
uses OA for the second; say on the poster that OA is used for what that
literature calls open monitoring. The model's claim is structural: the
open round comes first and its evidence cannot be shaped by what the
model expects, at any setting. The two cautions in the source apply: this
beginner's mind is not non-conceptual, and it is not free, since with
nothing dimmed nothing stands out.

**Saliency videos (not yet made).** One sentence or scene, one frame for
each round: the open round lighting the whole field, then each focused
look narrowed by its request. A second video could set a scattered
composition beside a single-pointed one. The request and the salience map
are already computed each round ([Attention](../Attention.md)); the
rendering is to be written.

**What does a mind without negation look like?** Three of the personas
answer in different ways
([Philosophy](../Philosophy.md#silence-and-speech-without-negation-alec-2026-11-30)).

| Mind | How it avoids the imagined | Cost |
| --- | --- | --- |
| Animus, silent | Has no symbols and no place where an idea could be denied. Its freedom from the imagined is a fact of its structure | Fewer occasions on which an error would show |
| Erasmus, speaking without negation | Keeps its higher concepts and its speech with the Not held at nothing. It speaks relations among what is present and denies nothing | A restraint it must keep; the setting could be raised |
| Basho, speaking only the scene | Thinks with every faculty and says only the concrete present scene | It may know a relation it cannot say |

In Yogacara's terms the imagined nature is what a denial above the first
order allows: something present to the mind that perception did not
give. The perfected nature is the dependent without the imagined
(Vasubandhu, *Trimsika* 21, as read in
[Philosophy](../Philosophy.md#three-values-at-order-zero-privation-and-the-three-natures-alec-2026-11-30)),
and Erasmus is the configuration in which that holds: a mind that speaks
only what the percepts carry. The source notes where this strains: for
Vasubandhu the imagined is first the split of grasper and grasped, which
is wider than a concept lit by a denial.

The correspondences are design decisions and interpretations, and the
project records where they strain
([Philosophy](../Philosophy.md#correspondences-and-where-they-strain)).

### 2. An example with the personas

One sentence, "Bea stayed late to help me", given to minds that differ in
one faculty each ([Personalities](../Personalities.md)).

| Persona | What is changed | What it does with the sentence |
| --- | --- | --- |
| Basic | Nothing: symbols and negation | Understands it and can also say what did not happen |
| Animus | No symbols, no negation of ideas | Registers the scene; has no idea to deny |
| Erasmus | Symbols kept, the Not set aside | Holds two contrary readings without reducing them to one |
| Basho | Speech restricted to the present scene | Says only the concrete scene, as a haiku does |
| Cloud | Attention moved between participants | Answers both "What did I receive?" and "What did Bea give?" |
| Shankar | Subject and object exchanged | Considers the same act from Bea's position |

The rows for Basho, Cloud and Shankar restate the specification. The rows
for Basic, Animus and Erasmus are this draft's reading of their definitions
applied to the sentence, and need the author's check. None is a measured
result.

A claim the personas make testable: neglect is a privation, aversion
answers to something present, and ill will needs a denial with no percept
behind it. Lowering the Not of one trained model and scoring the unkind
speech that remains would support or refute this. The experiment is
specified and not yet run
([Ethics](../../../doc/Ethics.md#three-kinds-of-unkindness-and-two-experiments-alec-2026-11-30)).

### 3. Why this is relatively safer for children

An argument from the design, not a measured outcome.

| Large corporate language model | This architecture | Source |
| --- | --- | --- |
| Trained on a very large scrape of adult text | Taught a small curriculum in the order a child learns, advancing only when the assessment passes a stage | [ModelAge](../ModelAge.md#how-the-tasks-are-taught) |
| Always produces fluent text | Speaks only from a thought it has concluded; otherwise it is silent | [ModelAge](../ModelAge.md#how-to-read-the-chart) |
| Rules applied to the output after it is generated | Explicit truth values and inspectable reasoning inside the system | [Ethics](../../../doc/Ethics.md#architectural-ethics-vs-policy-ethics) |
| Conversation histories can build a profile of the user | What a user says about their own feelings stays in the session; no personal history is stored unless the user opts in | [Freedom](../../../doc/Freedom.md#entanglement-policy) |
| Runs on a company's servers | Small enough to run on a family's own computer | [Testing](../Testing.md#mental-age-and-sustained-speed-on-cpu-2026-12-14) |

Limits to state on the poster: the model is at an early stage, none of
these properties has been evaluated with children, and the left column
describes common practice, not any one product.

### 4. Status

Open source. The architecture is implemented with a large test suite. The
assessed mental age is under one year, with single-word speech still open
([ModelAge](../ModelAge.md#metal-babys-age-today)).
