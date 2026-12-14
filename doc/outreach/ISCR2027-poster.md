# ISCR 2027 poster submission (draft)

Draft for the International Society for Contemplative Research conference,
Kyoto, 2027 ([ISCR](https://iscrsociety.org)). The three fields under
"Submission" are plain text within the form's limits. Everything under
"Poster outline" is working material for the poster itself.

## To settle before submitting

- Author email and affiliation, and any secondary authors.
- The acknowledgements line: the draft says no funding.
- The results sentence. It states today's position: the assessed age is
  under one year and no persona comparison has been run
  ([ModelAge](../ModelAge.md#metal-babys-age-today),
  [Personalities](../Personalities.md)). Update it if that changes.

## Submission

**Authors.** Alec Rogers (primary). Email and affiliation to be entered.

**Title** (max 250 characters).

A Machine Mind Raised Like a Child: Contemplative Models of Attention, Feeling and Speech as the Design of a Small, Inspectable AI

**Submission details** (max 250 words and 1,500 characters).

BACKGROUND AND AIMS: Contemplative traditions describe mind by function: perception before concepts, attention resting on one object, feeling-tone, and thought that can be observed. Large language models predict text and expose none of this. We ask whether a small machine mind built on these distinctions can serve contemplative research and be safer for children.

METHODS: BasicModel is an open-source architecture whose attention addresses four stores (percepts, feeling-tone, working memory, symbols) matching the four foundations of mindfulness. Its first look at a scene is open, without prediction. It learns from a small curriculum ordered by a child-development chart and is assessed for a mental age. Personas each change one faculty: Animus has no negation or symbols, Basho speaks only of the present scene, Cloud rereads an event from each participant's side.

RESULTS: The system is built and tested. Its assessed age is still under one year, and persona comparisons are specified, not yet run. We present worked examples and a safety analysis: age-gated teaching, silence where nothing is concluded, no stored personal history, local operation.

CONCLUSIONS: Contemplative maps of mind can serve as engineering specifications and yield testable claims, such as whether ill will depends on negation.

ACKNOWLEDGEMENTS AND FUNDING: Independent research; no external funding.

**Summary for the program book** (max 500 characters).

Can a machine mind be designed from contemplative accounts of mind and raised like a child? BasicModel is a small open-source AI whose attention, feeling-tone, memory and symbols follow the four foundations of mindfulness. It learns from an age-ordered curriculum and is silent when it has concluded nothing. We show personas that each change one faculty and argue that such a design is safer for children than large corporate language models.

## Poster outline

### 1. Parallels with the meditative mind

| Contemplative account | In the model | Source |
| --- | --- | --- |
| Four foundations of mindfulness: body, feeling-tone, mind, mental objects | Four stores that attention can address: percepts, the sign of trust, short-term memory, symbols | [Philosophy](../Philosophy.md#the-four-foundations-of-mindfulness) |
| Beginner's mind | The first look at a scene is open: an expectation does not decide what is seen | [Buddhism](../Buddhism.md#intention-and-the-opening-look) |
| Single-pointedness | Shamatha Speech: composition must keep one connected object of attention | [Philosophy](../Philosophy.md#shamatha-speech-and-single-pointedness) |
| Absence is inferred, never perceived | Perception carries no negation; denial enters only above the first order of concepts | [Philosophy](../Philosophy.md#absence-is-inferred-never-perceived) |
| Emptiness of inherent existence | Existence is a relation supplied by the grammar, never an attribute of a noun | [Philosophy](../Philosophy.md#implicit-existence-and-svabhava) |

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
| Conversation histories can build a profile of the user | Feelings stay in the session; no personal history is stored unless the user opts in | [Freedom](../../../doc/Freedom.md#entanglement-policy) |
| Runs on a company's servers | Small enough to run on a family's own computer | [Testing](../Testing.md#mental-age-and-sustained-speed-on-cpu-2026-12-14) |

Limits to state on the poster: the model is at an early stage, none of
these properties has been evaluated with children, and the left column
describes common practice, not any one product.

### 4. Status

Open source. The architecture is implemented with a large test suite. The
assessed mental age is under one year, with single-word speech still open
([ModelAge](../ModelAge.md#metal-babys-age-today)).
