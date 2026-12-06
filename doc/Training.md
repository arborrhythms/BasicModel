# Training

This document describes how the model is trained: the objectives in use, the
order of the lessons and their corpora, the two training phases and the
training loop. Which objective trains which parameters, where gradients stop
and how optimizer ownership is audited are in
[Gradient flow across the architecture](GradientFlow.md). The ownership of the
training lifecycle in code (launch resolution, corpus cursors, host
orchestration, compiled tensor steps, objectives and checkpoints) is in
[Runtime Architecture and Componentization](Componentization.md).

## Relation to LLMs, Formal Concept Analysis, and DisCoCat

Training keeps the LLM-like objectives of prediction and reconstruction, but
does not make next-token likelihood the whole story. Early objectives shape the
embedding and codebook substrate; later objectives train the Formal Concept
Analysis-like concept order, the DisCoCat-like grammar composition path, and the
truth/reasoning machinery that tests composed meanings. This is why the staged
curriculum treats prediction as substrate-building and question answering as a
separate deliberate objective.

## Overview

Two phases: **embedding pretraining** and **network training**. Embedding
pretraining builds word vectors from a large corpus. Network training uses
those vectors as input representation and learns to predict and reconstruct
sentences.

The two phases can overlap: `<trainEmbedding>` controls whether and how
embeddings continue to evolve during network training.

---

## The staged objective curriculum

Network training climbs five objectives, from substrate-building reconstruction
to deliberate question answering. The order follows the architecture's **two
learning rules** in their developmental order:

- **Exposure** places the concept dictionary's meanings: concepts form by
  being *seen*, with no gradient and no goal
  ([the concept dictionary](#the-concept-dictionary)). This is *prediction as
  substrate*. You cannot ask "why did the empire fall?" until *empire* and
  *fall* are codebook rows, placed by exposure.
- **Gradient on a task error** moves attention's request and the relation
  store: the model learns *where to look* and *what relates to what* by being
  *tested*, with credit assigned.

So "bootstrap with prediction, then answer questions" is the exposure rule
building the substrate first and the gradient rule working on top of it
(*prime subsymbolically from what you see, then pump symbolically*).
Reconstruction (stages 1 and 2) is the **gate**: a question can only be
*answered* once an idea can be turned back into words, so the grammar-operation
inverses those stages need are the prerequisite for the whole curriculum.

| stage | objective | trains | dominant rule |
|---|---|---|---|
| 1 | reconstruct, **keep syntax**, fill the missing **words** | the lexical/leaf inverse and the codebook (word to slot and back) | exposure |
| 2 | reconstruct with **no syntax / no words** (from the idea alone) | the full generative inverse and abstraction | mixed |
| 3 | withdrawn: predict the **next sentence** ("we are not doing predictive processing, we are doing input reconstruction") | nothing; no sentence is estimated | none |
| 4 | answer a question by **reasoning** (no search) | relations, modus ponens (`consequents()`), the tetralemma and trust | gradient |
| 5 | answer a question by **LTM search** | global attention (the typed `.where`), the read fed back, and exploration | gradient |

Plain next-token or next-sentence prediction under-trains this architecture's
retrieval and relation machinery (the local window usually suffices, so the
separate global attention gets no reward); that is why reconstruction of the
input is the **substrate** here, and prediction is no goal. Stages 4 and 5 train the deliberate layer,
and stochastic exploration earns its keep in stage 5: search has only a distal
reward, so it must explore to break symmetry.

These two rules are not System 1 and System 2. System 1 is everything the
loop needs to close without thinking and System 2 is the higher-order logic
that symbols allow, which the three grammars carry out, and both are trained
by gradient
([Architecture](Architecture.md#dual-process-system-1-knowing-and-system-2)).

## The generated supervised curriculum, in order

The objectives above are what is trained; this is the order in which the
model is taught, by **generated corpora** whose targets name parts of the
input — a word, a word's turn, a sentence's part, an answer — and never an
attention action, an operator or an order rule. What a stage teaches is a
learned prior a later corpus can revise; nothing here is built into the
architecture (word order in particular is not universal across languages,
so reading order is taught, not wired). Each stage is a gate: the enabled
model against its disabled control, one fresh unseeded run per mode, no
retries, the corpus generated from a small declared vocabulary. A stage is
read as a result only when its control passes it.

What the curriculum orders is the operations learned. The
order in force is the ten lessons of
[Concept hierarchy learning and curriculum order](#concept-hierarchy-learning-and-curriculum-order):
clauses and questions come before determiners and modifiers, so stage 4b's NP
lessons follow 4c and 4d. The stages below keep their corpora and gates.

| # | stage | generated corpus | what the lesson names | gate | trains |
|---|---|---|---|---|---|
| 1 | **Identity** | one percept whole (a letter run) presented, re-presented, and re-presented after an intervening item | *same* — the second occurrence reconstructs from the first's concept and row | after `conceptMintCount` readings the percept has one basic percept and one concept (the identity audit: no duplicate rows); the item is recognised again after the intervening one | identity by construction (a form's code is the set of its parts, with no end marks and no length); MTM's nomination of the row on recurrence, never on a first reading; the row as the item's persistence. Object permanence *across sentences* is stage 5, not here |
| 2 | **Identifying words** | one-word fields, known and novel words | the word — its reconstruction, and *which* word (the symbol) | readback 100 % for known words; a novel word is perceived at once, and `interpret` finds it once MTM has nominated its basic percept, after `conceptMintCount` readings | the read from a word's basic percept to its concept; the support mask of one candidate |
| 3 | **Reading words in order** | fields of two, then more, words; the lesson gives the words in turn | the part whose turn it is — "the first word", then "the second": the request `attend` should give, which asks for the word level and moves the location it asks for, from the state of STM, to the next available word, and the grammar decision to interpret it; no place is given as a number and no step is taught; the order is the lesson's, from the data | a fresh model whose rounds are supplied (each look, then the `push` of its word) reads every word of each sentence once, none twice and none left; after training every read supports one word in the lesson's order on permuted fields; control = source order; this test gates the grammar tests; list reconstruction is reported alongside, not used as this gate | `attend`'s request, the concepts' weights on the where, and grammar interpretation at the returned word |
| 4a | **Simple sentences: identities** | `x is three.` `a cat is an animal.` — two words joined by `is`, generated over variables/values and kinds | the sentence; the supplied answer to `what is x ?` | reconstruction 100 %; the question answered 100 % on held-out pairs | the one relation as a verb (`is`); the `what` question bound from supplied answers only |
| 4b | **Simple sentences: NP** | `the red ball`, `a big cat` — determiner, adjective, noun | the phrase; its asked parts ("the middle word", "the noun"); the supplied answer to `what is red ?` | reconstruction of the compound 100 %; asked parts; the property question | composition within a role and its inverses (adjective ∧ noun, sub-typing); the determiner as the bind-or-mint cue; word → operator learned, never anchored |
| 4c | **Simple sentences: NP + VP** | `the cat sleeps.` `a dog runs.` — subject and intransitive verb | the sentence; the supplied answer to `what sleeps ?` | reconstruction and the question 100 % | the verb as a pattern of change, categorically apart from nouns (a noun names an individual; a verb is one fixed change that maps the individual before to the individual after); the clause's idea, NP and VP fused to one point |
| 4d | **Simple sentences: relations** | `the cat is on the mat.` `x is bigger than y.` `the dog chases the cat.` — two NPs and a relation | the sentence; supplied answers on either role — `what is on the mat ?`, `what chases the cat ?`, `what does the dog chase ?` | reconstruction; both role questions 100 %; `the dog chases the cat` and `the cat chases the dog` answered differently | the two noun roles distinguished by order; relation operators |
| 4e | **Constituents** | the 4b–4d sentences with their brackets: `[the black cat] [runs] .`, `[the dog] [chases [the cat]] .` | the constituents — a cross-entropy on the compose chooser toward the bracketed reading, as stage 3 does for order; the NP operators (mint/bind) applied at each bracketed NP | free reading reproduces the brackets on held-out sentences of the same kinds; every singular NP writes an occurrence | constituency, taught by lesson, never wired; the NP event that mints an anonymous individual |
| 5 | **Tying sentences together: object permanence by reference** | `the cat sleeps. it is black.` `a dog runs. the dog is brown.` — a pronoun or a definite re-mention referring to an earlier occurrence, with and without an intervening sentence | the referent (which earlier occurrence); the supplied answer to a question about the first sentence asked after the second (`what is black ?` → `the cat`) | the reference resolves to the right occurrence 100 %; the repeated noun reuses its row, `a dog` mints a new one; the question across sentences answered | identity is its occurrences tied by references in slots; the row persists when not being read — object permanence proper; "identity is an expectation" |
| 6 | **Graded composition** | the standing fixtures' vocabulary arranged so each item needs one more round than the last — clauses and embedding after the simple kinds — read in order and shuffled | reconstruction; the surprise at every level | the ordered set beats the shuffled on derivation optimality (the share of items that end on the optimal derivation) | expectation at every level; one departure per sentence |
| 7 | **Context as content** | several documents in parallel sharing vocabulary; a document split by another; a fact stated in one needed in another; a word whose referent differs between documents | the answer, which only the right context gives | batch differentiation; return after interruption (stage 5's permanence at the document level); shared truth; priming as a prior; expectation from the right history | the document as content, recalled by what it says, since no read is scoped to a document; retrieval as a candidate entertained into a slot |
| 8 | **Thinking** | one-step problems first (`x is three. what is x plus one ?`), then chains, worked steps scored as intermediate answers | the answer and the worked steps | the math-chain measurement under four conditions (one-step problems first; worked steps scored as intermediate answers; an episode that can bind a found candidate; the budget counted in steps, with each query's record charge bounded separately); decomposition demonstrated at the closing | the thought loop and its credit |
| 9 | **The age-appropriate corpus** | Wordbank → `interpret` → AO-CHILDES by age band ([FutureWork, gradual training](FutureWork.md)) | text; supplied answers where the corpus has them | the stall diagnostic flat per level | everything above, at scale |
| 10 | **The full train** | [the staged training corpus](#the-staged-training-corpus) | — | the standing gates unchanged or better | — |

**Word classes in order.** Parts of
speech are learned "in virtue of learning certain words first (proper
nouns, then nouns (mass and non-count), then count nouns (for languages
that have them)". Proper nouns come from demonstratives, which point at
events: "this is Felix, that is Felix" makes Felix the class of two
events, an individual at order 1. Count nouns come from definitions over
individuals: "Felix is a cat, Ciao is a cat" makes cat a kind at order 2.
This refines stages 4a and 4b; the mechanism, a raise by equivalence
class, is [Orders §10](Orders.md#10-orders-are-learned-definitions-raise-three-compositions-lower).
Until a part of speech is learned, unit tests force it
([Testing](Testing.md#rules-for-tests-and-measurements)).

**Identity from data.** Identity is learned from the data
wherever the data can teach it, and a rule is kept only where a lesson shows
it is needed. This lesson design governs the stage 1 and stage 5 identity
lessons: vary object, property and verb factors independently; grow support
from one to three; counterbalance pronoun candidates' recency, role and order;
include imperfect determiner cues, held-out cue/content conflicts, later
distinguishing properties for same-kind individuals and document-dependent
referents. In stage 5, `a` and `the` are evidence for identity choices, not
unconditional mint/bind instructions. A pronoun carries almost no content, so
content cannot decide among its candidates; its choice is credited by what
follows from it. Two individuals of one kind with the same content cannot be
told apart by content; the determiner and later distinguishing properties are
the only evidence. The lessons measure the declared candidate-count, recency
and role strata and two controls: a follow-up that neither candidate predicts
leaves binding at chance, and training on a recency-biased set and testing on
the reversed set exposes a positional shortcut. Pronoun lessons place each
candidate in each position equally often ("the cat saw the dog. it barked."
beside "... it purred."), so that only content the follow-up predicts decides.
A rule is retired only when its lesson passes without it; a rule whose lesson
fails without it stays, with the failure reported, and a retired rule is
removed, not kept beside its learned replacement. The determiner rules and
their declared referent mode are not in the grammar: determiners and number
words are modifiers, and minting and binding are the operators `mint` and
`bind`, chosen at run time like any operator, with the word as a cue.

The [first text corpus](../data/identity_from_data/README.md) implements this
lesson inventory. Its grader keeps missing and colliding candidates in the
denominator, separates resolved coverage from conditional accuracy, and counts
semantic rows rather than word rows. Its known-policy controls check the
grader; native errors and unreached evaluations do not constitute a learned
binding or a chance result.

Why this order. Stages 1 to 3 teach what a word is and how to take one at a
time; 4a to 4d teach sentences by the operations they need, one more at each
step (a relation between two atoms, composition within a role, a verb against
a noun, two roles told apart by order); only then, in 5, are sentences tied to
one another, because a reference needs sentences to refer to and a row to
persist. Stage 7's "return after interruption" is stage 5's permanence raised
to the document. In stages 1 to 3 the supervision names the part to
reconstruct and never the attention: a one-word field; two words reconstructed
in turn, so that each look must return one word and the request move; then the
sentence under the time budget. Stage 4b's asked parts are the fourth such
lesson. Stage 3 is the lesson that failed when reading order was left to
sparse credit alone: the scorer learned content, not position. It gates on
reads and the lesson's cross-entropy instead of list reconstruction.

**Attention is taught by successive approximation** ("Animals are taught via successive approximation under behavioral
conditioning paradigms, I imagine the same might work here; we can't teach
focus directly, but we can reward behaviors that require a successively
narrow focus"). No rule says where to look, no rule forbids a walk an act,
and no cost is put on a look as such. The lessons are ordered so that each
can be done only with a narrower focus than the one before: the sentence,
then its words in order, then a word's parts. What is rewarded is the
behaviour, by its outcome.

**A sequence is sung over the output.** A test of sequence learning is
"singing a song over the output": a learned sequence is
produced over the output, each item from the one before, with no input
between. The first song is counting, which "might be simpler than moving
focus reliably over words".

**One departure, read at the end.** The order also follows from how choices
are credited. A path departs once from the greedy derivation, completes the
rest greedily, and its cost $R + A$ is read at the end of the sentence; a chain
of random choices would be rolling for all sixes. The comparison measures
$Q(s, a)$, the cost of choice $a$ in state $s$ followed by the greedy
completion, which is the right credit, $Q(s, a) = V^*(s')$, exactly when that
completion is already optimal. The last choice is always credited exactly,
since its completion is empty, and each earlier choice is credited exactly once
every choice after it is optimal: backward induction, Viterbi's principle of
optimality. One draw per derivation therefore suffices, on four conditions.
The completion must be near-optimal, which a graded corpus supplies one step at
a time: each item needs one more operation than those before it, added at the
bottom of the derivation (phrases before clauses before sentences; for
thinking, a question answered by a premise, then one successor step, then
two). Credit is first-order: a better derivation that differs at two choices
at once shows no gain to a single departure, so each stage adds one new
decision. Coverage is about one over the derivation's depth, since the
departure lands uniformly over the eligible choices. And the signal is the
outcome, $R + A$, never predictability, with the uniform floor $\varphi$
(`explorationUniformFraction`, 0.5 by default) keeping every alternative reachable; the temperature and the floor set only
how far the departure's alternative draw looks, while the exactness comes from
comparing two derivations of one input that differ in one choice. Without the
graded order, completions off the greedy path are never learned and early
departures are credited against untrained suffixes. The stall diagnostic reads
this per level: an explore-win rate at zero while the level's surprise stays
high says the data step is too steep there. A shuffled order is the control.

### The generated math suite: what it exercises and what it cannot

"mathematical equations written as English sentences offer one of
the best automatically-generated testbeds for helping a model learn stage
by stage." Every sentence has a checkable meaning, the difficulty is a
dial, and the corpus is free — which is what the Viterbi order needs. It
runs under `RUN_SLOW` ([Testing](Testing.md#fast-regression-and-slow-experiments))
and doubles as the compiler test at scale. Its coverage:

| exercised, often better than anywhere else | consumed by |
|---|---|
| identity by name: variables as proper nouns, re-mention, equality as singleton membership, definitions, substitution of equals | `bind` |
| composition and roles: `NP VP`, `VP -> VP NP` twice, nesting, "x minus one" against "one minus x" | the grammar operators ([Language](Language.md)) |
| the verb as a group element with exact ground truth: plus/minus inverses, plus commutes, times/divided-by a second group; translation along the successor chain of opaque numerals is diagonal in the chain's Fourier basis, so the additive and multiplicative bases are an exact target for joint diagonalization | the verb groups |
| relations and chaining: conditionals, premises in either order, one- and two-step decomposition, sub-questions | the thought loop ([Reasoning](Reasoning.md)) |
| questions, answers, binding: `what` opened and bound, the answer line as supervision, yes/no on the truth lanes | `bind`, `R + A` |
| modality and counterfactuals: a world differing in one restriction with a computable consequent | the second difference ([Philosophy](Philosophy.md#two-differences-the-verb-across-time-the-modal-across-possibility-alec-2026-10-19)) |
| ellipsis and coordination: "x is three and y four"; "x and y are three"; "x or y" in the both/neither corners | the elided site; the lanes |
| generics against particulars; quantifier scope | ideas and relations; the relation stratum |
| attribution with conflicting sources and known truth | attribution, a relation over a relation; trust in the lanes |
| surface variety under one meaning: "equals", "is", "sums to", the marker as word or affix | one operation over any surface carrier |
| perceptual identity of word forms: letters and letter-wholes are percepts (PartSpace, WholeSpace), so a form's code as the set of its parts, the part added where two forms would be the same, and the wholes it lies in are exercised; the referent's quantity has no percept, and under textual grounding it needs none — object-concepts are minted and learned through the definitions and kind statements the corpus supplies | word identity and minting |

| not reached | why |
|---|---|
| space, motion, prepositions, and most verb classes | arithmetic yields two or three of the two dozen verb groups |
| aspect: activities, progressive, perfect, durations | the corpus has states and instantaneous changes only |
| lexical ambiguity, garden paths, pragmatics, metaphor | math English is unambiguous by construction |
| vocabulary growth and morphology beyond ordinals and plurals | a closed vocabulary |
| desire and the social channel | nothing wants anything |

Two cautions: the model can learn the sublanguage's template distribution
rather than English, so the graded math corpus is interleaved with the
developmental corpus rather than run alone; and since
numerals are opaque words it tests the mechanisms, never arithmetic
competence, which is what it is for.

**Mathematics enters only as language**. The runtime has
no arithmetic primitive, lookup or substitution operation: numerals are
opaque number words with arbitrary concept addresses, `plus` and `minus` are
ordinary transitive verbs, and addition is iterated succession. The counting
grade states the successor, `n plus one`, for every numeral; a larger sum is
reached by chaining it in thought, each intermediate result an LTM row.
`bin/exact.py` parses, generates and scores problems for the corpus and for
evaluation only. Its oracle answers and traces are scoring targets and never
reach the learner as inputs, answer seeds or a calculator;
`test_arithmetic_isolation.py` checks that a supervised update cannot reach
the exact arithmetic or a fallback code.

### Examples by stage, and the construction each introduces

Every example uses only the constructions of its own stage and the stages
before it. The ledger at the end says where each construction first appears,
so that containment can be checked at a glance. Vocabulary is small and
declared: variables `x y z`, numerals as opaque words `three seven nine`,
colours `red blue green gold`, nouns `cat dog ball mat`, adjectives `big
black`, verbs `sleeps runs eats chases`, and the function words each stage
admits.

**1. Identity** — single percept wholes; no words as concepts yet, no
sequence, no sentence.

    cat          cat          dog          cat
    red          red          blue         red

**2. Identifying words** — one word per field; a novel word (`zib`) minted
once, recognised the second time.

    red          blue         cat          zib          zib

**3. Reading words in order** — lists of content words, no function words,
no verb, no punctuation; the lesson names "the first word", "the second".

    red blue
    blue red
    cat dog red
    gold green blue red

**4a. Identities** — two atoms and `is`; the period; the `what` question.
No determiners, no adjectives, no action verbs.

    x is three .          what is x ?      → three
    y is seven .          what is y ?      → seven
    z is nine .           what is z ?      → nine

**4b. NP** — determiners and attributive adjectives; the phrase as a unit;
asked parts and the property question. No verb other than the question's
`is`.

    the ball              the red ball          a big cat
    the black dog         a red ball

    the red ball          the middle word ?     → red
    the red ball          what is red ?         → the ball

**4c. NP + VP** — an intransitive verb after an NP of 4b; the subject role.
One noun role only.

    the cat sleeps .      what sleeps ?         → the cat
    a dog runs .          what runs ?           → a dog
    the black cat eats .  what eats ?           → the black cat

**4d. Relations** — a second noun role: transitive verbs, prepositions,
comparatives, and kind identity between two NPs. Order tells the roles
apart.

    the dog chases the cat .     what chases the cat ?        → the dog
                                 what does the dog chase ?    → the cat
    the cat chases the dog .     what chases the dog ?        → the cat
    the cat is on the mat .      what is on the mat ?         → the cat
    x is bigger than y .         what is bigger than y ?      → x
    a cat is an animal .         what is an animal ?          → a cat

**4e. Constituents** — the 4b–4d sentences again, with their brackets
supplied as the lesson (the generator knows them). The lesson names the
constituents the way stage 3 names the order: a cross-entropy on the
compose chooser toward the bracketed reading. At each bracketed singular
NP the reading applies the NP operator (mint, or bind for a re-mention)
and captures the NP's own meaning before the sentence fold. Its occurrence
row is written at the kept close. The lesson's CE teaches the waits
as well as the folds; it never replaces the student's kept program.
Adjective descriptions use `intersection`; this corpus contains no
noun–noun `compound` and requires no case lesson.
The gate is free
reading on held-out sentences of the trained kinds: **≥90% exact brackets**,
**one occurrence for ≥95% of singular NPs with zero duplicate writes**, and
**one order-1 occurrence at every lowered NP**. Mint and bind construct an
order-1 member from either an order-0 type or a raised description, and kind
constructs order 2, so the description's stamp is reported, not required to
be 2. The bare-description control (no occurrence for an unlowered
description) is reported, not gated. Missing NPs still fail, and a
green mechanism sweep does not pass this gate.

    [the black cat] [runs] .
    [the dog] [chases [the cat]] .
    [the cat] [is on [the mat]] .

**5. Tying sentences together** — two or three sentences; a pronoun or a
definite re-mention refers to an earlier occurrence; a question about the
first sentence is asked after the second. Every sentence is a 4c/4d
sentence; the only new thing is the reference.

    the cat sleeps . it runs .                         what runs ?   → the cat
    a dog runs . the dog sleeps .                      what sleeps ? → the dog   (one row)
    a dog runs . a dog sleeps .                                                   (two rows)
    the cat sleeps . a dog runs . the cat eats .       what eats ?   → the cat   (same row as the first)
    the cat is on the mat . it sleeps .                what sleeps ? → the cat

Also at stage 5: the change lesson for verbs — the same
individual mentioned before and after a VP, so that the VP's operation
can be learned as the difference between its occurrences:

    the cat runs . the cat is tired .          (runs: → tired)
    the dog sleeps . the dog is rested .       (sleeps: → rested)

No separate teacher trains a verb: it learns through memory, its action
mapping an identity's earlier order-0 state to its later one
([GradientFlow](GradientFlow.md#memory-readers-and-state-errors)).

**6. Graded composition** — one more round per item: coordination,
relative clauses, embedding; read in order and shuffled.

    the cat and the dog run .
    the cat that sleeps is black .
    the dog chases the cat that runs .

**7. Context as content** — documents in parallel, interrupted, sharing
facts. A corpus whose questions cannot be answered unless context is kept,
kept apart or recalled teaches context as content, in place of explicit
context management. Each of its five lessons forces one thing. *Batch
differentiation*: documents read in parallel share vocabulary (`x is three` in
one, `x is seven` in another) and each question is answerable only from its own
document, so streams are told apart by what the model knows, not by row.
*Return after interruption*: a document split by another asks in its second
half about its first, so the document is recalled from LTM by what it says,
object permanence at the document level. *Shared truth*: a fact stated in one
document is needed in another, so the model learns which rows are situated (a
variable's value, a referent) and which hold everywhere (`two plus one is
three`), decided by credit and never by a flag; this pulls against batch
differentiation. *Priming as a prior*: a word whose referent differs between
documents, so retrieval must favour the current document's referent.
*Expectation from the right history*: the predictor reads the current
document's rows, as the return-after-interruption corpus tests.

    A: x is three .   B: x is seven .      A: what is x ? → three   B: what is x ? → seven
    A₁: the cat sleeps .   B: a dog runs .   A₂: what sleeps ? → the cat

**8. Thinking** — `plus` and chained identities, one step first; the
successor is a verb, numerals stay opaque words.

    x is three . what is x plus one ?             → four      (three plus one is four . given)
    y is x . x is three . what is y ?             → three

| construction | first appears |
|---|---|
| a single percept whole; repetition | 1 |
| a novel word; a word as a concept | 2 |
| several words; order; a named position | 3 |
| `is` between two atoms; the period; `what … ?`; variables and numerals | 4a |
| determiners `the`, `a`; attributive adjectives; the phrase as a unit; asked parts | 4b |
| an intransitive verb; the subject role | 4c |
| a second noun role; transitive verbs; prepositions; comparatives; kind identity between NPs; `does` | 4d |
| a pronoun; definite re-mention; a document of several sentences; a question across sentences | 5 |
| coordination; relative clauses; embedding | 6 |
| parallel documents; interruption; facts shared across documents | 7 |
| `plus`; identities chained across sentences; worked steps | 8 |

---

## Concept hierarchy learning and curriculum order

The architecture groups words and their classes through `ConceptHierarchy`, each in its own order's space: a word draws its classes together, a class its words. Kept grammar applications supply members to prebuilt formal-argument concepts, using this general mechanism. Each argument starts at zero radius and learns confidence by the ordinary views-and-agreement rule. Part-of-speech learning has no special centroid, count distribution or feedback rule. No position crosses an order, and no grouping changes a perceptual form or a trust radius.

What the curriculum orders is the operations the model learns; the parts of speech follow from the operations, as the occupant classes of their formal arguments. An operation's arguments presuppose what earlier operations produce: an object before a predicate over objects, a clause before a question about it, a predicate before its modifiers. Once word concepts are stable, object concepts are learned through `interpret`; every word then occupies `interpret`'s one input, so all words share one class, and the clause and verb operations' arguments divide them into noun and verb classes. Questions come early, because testing comprehension teaches syntactic category: the answer to "who ran?" is a subject noun. Intransitive comes before transitive, and simple before complex as far as possible. Nouns and verbs are therefore learned first by the curriculum, not by a grammatical-class prerequisite in the learning algorithm. The architecture enforces no order: every operator a grammar file declares is open from the first sentence, and no operator is gated inside the model ("Operators are "a priori" concepts that we are using for the control of the architecture itself. Lets not do that; the gating of those operators might be able to be done *in the tests*, which would act like piagetian stages signalling that the test suite can move on to the next stage."). The order is the corpus presentation's, which models child development and the Piagetian stages: each lesson is such a stage, and a later lesson waits for the artifact of the one before it. A kept application records members whatever its operator's definiteness, and incidental learning from an example met before its lesson is never suppressed. The mechanism is described in [Architecture](Architecture.md#hierarchical-conceptual-context); demonstrating transfer and stable category distinctions belongs to the lesson evidence.

**Words, objects, then their ties.** A word
generalization and an object generalization are each learned from their own
occurrences, each a row that MTM nominates on recurrence with its concept;
the object may be of another modality than the word. An occurrence keeps its
place and time, and so does its concept of order zero; the noun, a symbol of
the Pi of order one, holds neither ([Orders](Orders.md)). Then the tie of
the two, each reading the other at a raised rung of its ladder, is learned
from their consistent association, when the word's concept and the object's
have been present together on enough occasions; after it a word that is found raises its
object, and an object that is met raises its word. "There isnt a statistic
that will magically produce identity across independent tokens": likeness of
codes joins nothing, and two words ("Alec" and "he") are joined through what
both are joined to, a perceptual basis or a concept, which may be of another
modality. The example is Helen Keller's at the well-house, as Walker Percy
cites it: she learns the identity between the word water, spelled into one
hand, and the object only when she feels the water running over the other at
the same time. Until a word is tied to an object, `interpret` finds no
object for it and the word stands for itself ([Orders](Orders.md)). Teaching begins with minimal sentences and grows a step
at a time, so that a parse that fails differs from a shorter one that
succeeds by one step.

The ten lessons of `data/lessons/parts-of-speech.json`:

| lesson | operations learned | parts of speech that follow | the lesson ends when |
|---|---|---|---|
| 0 words | none | none: forms are kept and gain trust by views | a set fraction of admitted forms have a trust radius at least `definitionTrust` |
| 1 interpret | `interpret`, with `sign` beside it | one class: every word occupies the same argument | a set fraction of defined words have a denotation |
| 2 clause | `change` (intransitive: "Bill ran.") | nouns (subject occupants) and verbs (VP occupants) | the two occupant classes are definite |
| 3 ask | `ask` with the question words ("who ran?") | interrogatives; the answers test lesson 2's classes | the answers to the held-out questions |
| 4 verb | `verb` (transitive: "Bill chased Felix.") | object nouns; whether subject and object collapse into one class is read, never declared | the object class is definite, and the answers |
| 5 modifiers | `intersection`, `modifier` | adjectives | the modifier class is definite |
| 6 determiners | `lower`, `modifier` | determiners | the determiner class is definite |
| 7 adverb | `modifier` | adverbs | the adverb class is definite |
| 8 prepositions | `preposition`, `surface`, `compound` | prepositions and the remaining function words | the class is definite |
| 9 relations | `part`, `whole`, `implies`, `query`, `infer`, `isTrue` | none: a clause has no word occupant | the relation groups |

The verb lessons use names and bare plurals as subjects and objects, so that no untaught operation is needed; an article met before its lesson is a form that occupies no argument yet. A class is definite when its members fit it strictly better than the other populated arguments and it has enough views: definiteness is separability times view evidence, and an operation's definiteness, the minimum definiteness of its inputs, is reported and gates nothing ([Architecture](Architecture.md), "Argument fit, separability and boundary conditioning").

**Readiness is a measurement.** Each lesson ends on a measurement, never on an age or a sentence count, and its threshold is data beside the corpus: the `criterion` of each stage in `data/lessons/parts-of-speech.json`, declared in that file (null until it is set). `ConceptualSpace.trust_measurements()` supplies the values to the lesson runner (`bin/corpus_lessons.py`). Each lesson's budget is declared before it runs, and no lesson extends its budget to pass. A lesson produces an artifact that the next lesson restores as its fixture.

**Gates are behaviors.** "In writing a UG [a universal grammar], we do not demand which operators must be chosen, only which behaviors must be exhibited." No lesson gate names an operator. A lesson's gates are the behaviors its sentences exhibit: the held-out constituents, the answers to its questions, one individual per singular noun phrase with no duplicate or colliding occurrence, and the measurements its manifest declares. The kept operators, order stamps, unexpected occurrences and meaning norms are reported beside the gates, never required; whether a bare description licenses a later reference is measured by a later sentence, not demanded of a reading.

---

## Corpora

### The developmental corpus

The pinned recipe is `data/corpus-sources.json`. Assemble it in a fresh
directory:

```sh
.venv/bin/python bin/prepare_corpus.py --recipe data/corpus-sources.json --output data/corpus/assembly-01
```

The recipe pins its inputs: Wordbank's public response slices and the
AO-CHILDES transcript tables by immutable git object hashes, the FineWeb shard
by SHA-256. `bin/prepare_corpus.py` assembles three groups in order. Wordbank
contributes each word at the earliest month at which at least half of the
responses report production (`production_threshold` 0.5; a missing response
counts as negative); questionnaire annotations are removed, slash variants are
kept, and no lexical category reaches the learner. AO-CHILDES contributes
adult utterances to children under six years (`max_age_days` 2190) in annual
bands (`band_days` 365), ordered by age, transcript and utterance, with their
original wording and with end punctuation taken from each utterance's recorded
type. Written FineWeb text follows. Stage and age metadata schedule input;
they supply no grammatical classes, object definitions or answers. Splits are
document-disjoint, 8/1/1 by document index, and each keeps its chronology.
Assembly is bounded in memory by SQLite. The source tables, the SQLite
assembly and the generated shards are ignored artifacts; the manifest records
every source fingerprint, the filtering counts, the stage sizes and the hashes
of the recipe and the assembler.

`data/BasicModel_corpus.xml` is the sizing candidate for a million training
sentences. Its full constructor exceeds the 24 GiB guard on a 36 GiB host, so
it is not yet a production configuration; its loader and fixed word-identity
inventory are audited independently with `bin/corpus_audit.py` and
`bin/corpus_capacity.py`. `maxSentenceUnits` excludes a whole sentence by a
unit bound that holds under every learned cut (one unit per maximal letter
word, plus at most one per remaining byte, the joining space included); it
never clips text or changes the assembly, and the run's source manifest counts
the exclusions.

Training and evaluation finish each corpus stage across all streams before
advancing; within a stage each stream reads contiguous whole documents, and
packs stop at document boundaries. No training vocabulary is declared ahead
of reading: a form becomes a basic percept only when MTM nominates it on
recurrence, as in any reading. A mid-presentation checkpoint saves the consumed stage and
stream positions, including with prefetch, the source-manifest and
stream-layout fingerprints, and the priming, identity, live STM and
expectation continuation state; a changed source or stream layout rejects it.
Replaying a tick count under a later learned tiling is not a safe resume
method, since a learned cut can change a sentence's unit count. Native update
parity (one native update after a reload equal to the same update in memory,
in model state and cursor alike) is a separate measurement; cursor equality
alone does not establish it.

**Capacity trials** declare their grid,
28 GiB aggregate process-tree RSS guard, host swap/pressure samples and one-hour
limit before launch. On macOS the same limit also guards charged physical
footprint, including compressed memory and lifetime peaks between samples.
`corpus_capacity.py --train-brick` loads the selected metadata, reads
through the first native stage with all 28 document windows nonempty, and
enters that native cursor without training the skipped prefix.
It touches reservations, allocates the configured dense optimizer state,
and runs a populated B28/W256 forward/backward/step. `--search-grid` brackets and
refines inventories, relations, witnesses, bridge and recurrence in that order;
a timeout or non-memory error stops that search as inconclusive or failed. A
constructor-only result never establishes a fit. The selected full-prefix run
uses stage boundaries, ordinary checkpoint continuation and the same guard.
The B28/W256 capacity search and the selected corpus prefix belong to the
`RUN_SLOW` run registered in `test/test_corpus_large_slow.py`; partial capacity measurements do not select a production size.

### The staged training corpus

The staged training corpus is named by one manifest,
`data/training-corpus.json`: part A (words only; simple sentences and
synthetics; math) as tracked, frozen files, and part B (the developmental
assembly, which is built locally, and the web shard, which the preparation
command downloads and verifies)
recorded by hash. Every held-out
set is listed there: the lesson held-out records, the games' validation,
test and transfer splits, the math validation, test and beyond splits, the
next-word gate and the held-out cost set. Part A's files: the ten lesson
stages in `data/lessons/parts-of-speech.json`, the games under
`data/games/` and the graded math rows under `data/math/`, each with its
manifest, generator command and seed.

Separate image evaluation data lives under `data/images/`: 28 by 28 binary
shapes, with integer labels 0–9 for a horizontal bar, vertical bar, falling
diagonal, rising diagonal, plus, X, square outline, filled square, ring and
filled disc. Each class has 100 train, 20 validation and 20 test images,
globally distinct, with seeded position, size and stroke variation and no
words in the images. Rebuild the packed JSONL files and their manifest with
`.venv/bin/python bin/image_corpus.py freeze --seed 20261112 --out data/images`.
The same module's `load(name, split)` returns float32 `[N,28,28]` pixels and
int64 `[N]` labels for `shapes` or `mnist`. MNIST is the first 1,000 train
and 200 test rows, thresholded at 128 of 255 and derived only in memory;
prepare its source CSVs with `.venv/bin/python bin/prepare_data.py`, then
rebuild only its hash manifest with
`.venv/bin/python bin/image_corpus.py freeze-mnist --out data/images`.
Part A's schema has no evaluation-set slot, so these images are not added
to the staged training manifest.

Sentences read beside small images live under `data/felt/`. An image is
pixel values on a plane of 8 by 8 places: nine values, each a band of seven
steps of intensity, over a background of zero. A thing is a set of touching
places of one value, and a digit's word names a value: "three is above
four." says that the pixel value 3 is above the pixel value 4. A document is
a list of entries, each a text, which may be empty, with one image or none.
Successive entries are successive moments, so a movement is shown by the
images before the sentence that tells it. A document seen with no image
(`null`) is told from one whose image holds nothing (`[]`).

The 27 categories are constructions of English, from a word alone to a
clause inside a phrase, and counting. Each has a recipe under
`data/felt/recipes/` that holds its frames, and `cast.json` there holds
every word; `bin/felt_world_corpus.py` holds none. It draws a world until
every statement of a document is true of its images, and records each
statement's meaning so that `verify` can evaluate it again on the frozen
row. The splits of a category:

| Split | What it is |
|---|---|
| `train`, `validation`, `test` | 100, 20 and 20 documents, true of their images |
| `generalization` | a cast held out of the category |
| `witness` | one statement false of its image, marked so |
| `inference` | said with no image; the answer follows from what is said and is not among it |
| `contrast` | for the place of two things: sets of twelve that exchange two things in one column and ask of both orders |
| `haystack` | a construction of train in a crowded image, six things or more |

One step of intensity and eight places are kept back for each value from
every split but the naming category's `generalization`, which shows each
value there and asks its name. Of six and of seven, that it is not of the
other kind is said nowhere but in an `inference` split, where it is asked
after "six is even.": the answer has to come through the kinds, which are
said of each other ("no even is odd."). Of the sums said in words, four
are kept back in one order and taught in the other, and four are kept back
in both with their differences; a row's `probe` says which it asks. Rebuild the files and their manifest with
`.venv/bin/python bin/felt_world_corpus.py freeze --seed 20261118 --recipes data/felt/recipes --out data/felt`.
The same module's `load(category, split)` returns the documents with their
images, and `rows(document)` gives a document as the rows a model takes, one
for each entry in order, each its `text` and its `scene`, with the
document's question and answer. A model that declares a scene's box
(`architecture.sceneShape`) takes every such row at `prepInput`, reads its
image with its sentence at the opening, and is charged for putting the
image back. No loader of the model
reads these files, and they are not in the staged training manifest.

Learning is judged by four measurements, each reported per epoch: the cost
on the held-out cost set (`data/eval/heldout-cost.json`, the union of part A's
validation splits); acquisition, by each lesson's criterion; answers, bound and
exact text, on the held-out questions; and each chooser's departure win rate,
the fraction of its departures whose complete path is kept over the greedy
path. Chooser gradient variance is reported, not a criterion.

**The small-stage rehearsal.** `data/eval/stage-models.json` declares the
unchanged small configuration, a bounded document and epoch budget, and the
held-out readings for the frozen sequence. Run
`.venv/bin/python bin/stage_models.py --output <new-local-directory>` (also
available through `bin/corpus_lessons.py --stage-protocol`). The producer saves
M0 and each completed stage on the same live model. A standalone
`--only-lesson` run is a diagnostic and cannot register a stage. All lesson
thresholds remain undeclared; completed exposure alone cannot register one.

`bin/eval_operators.py::operator_table` restores each saved checkpoint in an
isolated process, verifies tensor bytes, and reads the same full validation
manifest. It reports selected-rule use, each existing layer's own parameter
change and held-out game production. Unavailable readings remain null;
parameter-only readings after failed validation are explicitly incomplete.
The 31 game variants are frozen under `data/games/`, with coverage in
`inventory.json`. Their intended rules are diagnostic labels, never required
learner choices. Game training remains stopped at the two whole-sentence
signal nulls.

The H9/H10 task recipe, files and protocol live in `data/eval/studies/`.
`bin/study_corpus.py` reproduces their recorded hashes. Small diagnostics use
`bin/eval_studies.py smoke --arm <name> --output <new-directory>` or
`--gate <name> --side treatment|control`. Missing runtime controls are reported
before training; there is no substitute learner. Order/determiner controls
share ordinary held-out text, and vocabulary controls transform the text and
answer together. Recorded query-work charges include discarded trials but are
not total compute. These small diagnostics do not satisfy the million-sentence
qualification, three-seed comparisons, or undeclared acceptance bars.

### The corpus lessons: ideas before relations

The version-2 `data/corpus-lessons.json` has two curriculum phases. Four distinct
idea documents name both measured objects with demonstratives and supplied-answer
questions. Four relation documents state their kind and a kind-level sentence,
then ask for the kind and yes/no membership. Each phase runs four epochs, each
document once per epoch. Each epoch begins with the epoch boundary's
forgetting pass (`Forgetting.model_boundary`); experience and MTM carry over
from one epoch to the next, and a document has no row of its own.
The corpus checkpoint still preserves an incomplete epoch on resume.

`corpus_lessons.py` uses the math corpus's `ChainDocument`/`ReferentTarget` path;
answers are loss-side data. No order, grammatical operation or part of speech is
supplied. Every epoch reports objects and their orders, classes and members,
candidate counts/symbols/support/both status, and scored answers. The ideas exit
requires two order-1 objects; relations requires an order-2 kind containing both.
The relations phase is the registered producer of `copular_identity`. It writes a
qualified artifact only on acquisition success; a failed acquisition remains the
reported result.

**The final curriculum.** `corpus_lessons.py --curriculum
lesson-13` preserves the original two phases and 160 training sentences.
`--curriculum final` selects the separately frozen proper, mass, count-kind and
kind-verb documents in `data/corpus-lessons.json`, four documents and four epochs
per phase, with supplied answers through `MathChainTraining.present`. Read-only
measurements inspect kept meanings, references, witnessed orders, candidates,
answer scores and class both-corner fractions. Per-phase held-out recombinations
run without an optimizer; their answers never enter the
training vocabulary union. A failed acquisition remains the result. Only an
unforced passing relations phase can write `copular_identity`.

### Annotated grammar wording curriculum

`MM_grammar_wording.xml` selects `dataset=grammar` and the shipped JSON text
curriculum. `Data.loadGrammarLessons` retains separate train/validation/test
annotations, while normal text enters the forward and output paths without
those annotations. Afterwards, `runBatch` adds `grammarLessonWeight` times the
compose/generate lesson loss to the real trained total. It requires matching
unpacked source rows and captured words; evaluation, missing annotations and
prediction-only trials receive no such term. It fabricates no ordinary answer
labels. Both choosers are the existing grammar MLPs, and numerical generation
learning belongs to declared operators. This loss is supervised structural
credit, not a second thought-policy objective. See [SelectedMeaning](SelectedMeaning.md)
for the bounded wording result and its limits, and [GradientFlow](GradientFlow.md)
for the detach and ownership boundaries.

---

## Education notebook

Run `make` to prepare the environment, `make test` to run the tests, and `make train` to execute `train.ipynb`. The notebook records the selected device and writes its executed copy, log, assessments and checkpoints under `output/education/`. To exercise the wiring with one scene-based training step and one held-out answer, use `make train TRAIN_ARGS=--smoke`. After an early lesson exhausts its budget, pass its `working.ckpt` with `TRAIN_ARGS="--resume-early /path/to/working.ckpt"` to continue training in a fresh run directory.

For a hosted GPU, run `make colab_bundle`. Open `train.ipynb` in VS Code, select the official Google Colab kernel and a GPU runtime, right-click `output/colab/trainer.tar.gz` in VS Code Explorer, choose **Upload to Colab**, and run all cells. The archive contains this checkout and the recorded AO-CHILDES shards. The notebook uses the GPU runtime's PyTorch installation. Select persistent storage for outputs if you need to keep a run after the runtime disconnects. A terminal invocation of Make uses the machine running Make.

The notebook uses `data/MM_education.xml`. It starts with the native cut lesson and then uses held-out answers to gate recall, form recognition and word echo. Early teaching also uses the youngest AO-CHILDES band and named scenes. Later lessons interleave six bands of real speech with synthetic sentences, games, perceptual arithmetic, the nine frozen math grades, and academic and literary transfer. Wordbank production counts provide a separate month-specific comparison for elicited vocabulary. The chart records attained model age.

During delayed recall, the trainer checks immediate echo, form recognition and recall on familiar names. It exercises the explicit previous-input request, then teaches a supervised choice between the same two names after each was heard. It removes the choices and asks the ordinary recall question. The age assessment reserves four other names. On exhaustion, `early/report.json` records the returned words and whether the model retained the preceding name in a completed sentence field. A checkpoint can pass the older identity test on a familiar name and still score zero on spoken recall.

Run `make train TRAIN_ARGS=--cut-only` to reproduce the native cut measurements without the rest of the course. For an interrupted Colab run, retain the output directory on mounted persistent storage. Set the notebook's arguments to `["--resume-course", "/path/to/prior/course"]` before running the last cell. In a terminal use `make train TRAIN_ARGS="--resume-course /path/to/prior/course"`. Continuation checks the configuration and corpus hashes, restores the last completed cohort and replays an interrupted cohort. Early training saves working weights after preparation and each reinforcement block. A restart before the first working checkpoint requires a fresh run. Keep the earlier run directories with their checkpoints when continuing.

At A3 the trainer records a restored-model transfer assessment and the M0/A1/A2/A3 operator table for review. The final transfer questions cover specific math and reading skills. Human-equivalent age and unrestricted literary comprehension remain separate empirical questions.

## Phase 1: Embedding pretraining with `bin/train.py`

Produces a static embedding artifact (e.g. `BasicModel.kv`). Output path from
`<embeddingPath>`. When invoking `bin/train.py`, Phase 1 runs **only**
when the artifact is absent or `--force-embeddings` is passed (byte-lexer
configs skip it entirely); Phase 2 always runs.

Phase 1 is a legacy path for word-level lexicons. Under the byte lexer it does
not run, `model.xml` leaves `embeddingPath` empty, and `MereologicalCodes.derive`
writes every row's meaning from its placement, so pretrained vectors would not
survive. Conceptual meaning is learned online, by placement at kept closes.

### Pipeline

```
FineWeb-EDU parquet shards
    -> Pass 1: stream documents, lex + parse, count words, build vocabulary
    -> Pass 2: stream documents again, train SBOW per sentence, discard examples
    -> Save WordVectors to sentence.pt
```

### SBOW (Sentence Bag of Words)

The current streaming SBOW trainer uses a `Lexicon` embedding table only: no
vocabulary projection head and no full softmax. Given a sentence of $N$ words,
it builds a Gaussian-weighted leave-one-out in-group center (`pode`) for each
word, samples a same-power random out-group, and trains two attractive terms:

- the word vector is pulled toward its in-sentence pode;
- random out-group vectors are pulled toward the pode's torus antipode.

Implementation: `StreamingSBOWTrainer._train_sentence()` (private) in
`bin/embed.py`. `sim(...)` below is `Lexicon.similarity`, the wrapped-MSE
torus similarity in $[-1, 1]$ --- not a dot product.

```python
vecs = embeddings(idx)              # [N, D]
pode = inner_kernel @ vecs           # [N, D], diagonal excluded
antipode = Lexicon.antipode(pode)
loss = -logsigmoid(sim(pode, vecs)).mean()
loss -= logsigmoid(sim(antipode, out_vecs)).mean()
```

### CBOW (Continuous Bag of Words)

CBOW predicts each target word from its context; every in-vocab word in the
sentence takes a turn as the target ($N$ examples per sentence), with a
leave-one-out padded context mean:

$$\bar{c}_i = \frac{1}{|C_i|} \sum_{j \in C_i} v_j$$

Loss applies the same negative-sampling objective per-word to the padded
context mean rather than the leave-one-out centroid:

$$\mathcal{L}_{\text{CBOW}} = -\log \sigma\big(s(\bar{c}_i, v_{w_i})\big) - \frac{1}{K}\sum_{k=1}^{K} \log \sigma\big(-s(\bar{c}_i, v_{w_k^-})\big)$$

where $s(a, b)$ is the wrapped-MSE torus similarity (`_wrapped_mse_score`,
$1 - 2\,\mathrm{mean}(\delta_{\text{wrap}}^2)$ in $[-1, 1]$ --- not a dot
product), $K = 64$ is the negative-sample count, and $w_k^-$ are uniformly
sampled words. No full-softmax vocabulary head is involved. Implementation:
`PretrainModel.train_step` $\to$ `_neg_sampling_loss` in `bin/embed.py`.

### Two-Pass Architecture

- **Pass 1 (vocabulary):** Stream all documents, count every word. Words
  meeting `min_count` are promoted; the model (a `Lexicon` embedding table
  only --- no vocab-projection head) is allocated once at final vocab size.
- **Pass 2 (training):** Stream documents again. Per sentence, run one SBOW
  step and discard examples. Multiple epochs re-stream the data.

### Configuration (train.py / environment overrides)

| Variable | Default | Description |
|----------|---------|-------------|
| `BASIC_DATASET` | XML default | Dataset/data source selector |
| `BASIC_MAX_DOCS` | XML default | Max documents to process |
| `BASIC_NUM_SHARDS` | XML default | FineWeb-EDU shard count |
| `BASIC_NUM_EPOCHS` | XML default | Phase 2 epoch override |
| `BASIC_BATCH_SIZE` | XML default | Phase 2 batch-size override (`--batch-size`) |
| `BASIC_MAX_TOKENS` | XML default | Token budget |
| `BASIC_MAX_BATCHES` | XML default | Phase 2 batch cap |
| `BASIC_RANDOM_SHARDS` | `0` | `1` = randomize FineWeb shard order (`--random-shards`) |
| `BASIC_CHECKPOINT_EVERY_BATCHES` | XML `checkpointEveryBatches` (0) | Mid-epoch periodic checkpoint cadence in batches; 0 disables |
| `BASIC_RUN_TEST` | unset | Enable test passes; optional value caps test batches |

### Memory Considerations

For SBOW, dominant cost is the `Lexicon` table plus optimizer state. With 200K
vocab and 100 dims:

- Embedding: 200K $\times$ 100 $\times$ 4 bytes = ~80MB
- Optimizer state depends on the chosen optimizer and device

Streaming SBOW trains per sentence and normalizes the Lexicon after each step.

---

## Phase 2: Network Training (`Models.py`)

The network learns to predict and reconstruct sentences. Word-level
configurations start from the pretrained embeddings of Phase 1.

### Within-sentence reconstruction objective

Every sentence read with a grammar reconstructs its input twice, through one
decoder, `BasicModel.reverse` (`SentenceField.reconstruct`; BasicModel enables
`teacherReconstruction` and `reconstructInLoop` in
[BasicModel.xml](../data/BasicModel.xml)). The **input reconstruction**
reverses the parallel field of the open attention pass, with no grammar,
against the detached native events of the presented input
(`reconstruction_reverse.what/where/when`). The **order-zero reconstruction**
runs the generate walk on the sentence's untransformed end slots, places the
emitted terminals as new occurrences, and reverses that order-zero field
through the same decoder against the same events
(`reconstruction_order_zero.what/where/when`). Both are event errors per band,
weighted by `reconstructionScale`: the first trains perception, definitions
and basic percepts; the second trains compose, the grammar inverse and the
definitions it selects. The decoded bytes' identity and missing positions
against the input are audits, not trained (`reconstruction.free_bytes`,
`reconstruction.coverage`). A sentence with no admitted surface candidate
contributes no reconstruction term and increments
`reconstruction_unavailable_sentences`. The targets never supply candidate
spellings or reconstructed ideas. [Architecture](Architecture.md), "The three
stages: input, thinking, output", gives the loop.

**The reconstruction teaches location.** "Reading in order
will create location concepts as long as we are teaching location." The bytes
put back are built through a conjunction of the what pathway and the where
pathway: on the way back each percept recreated is given a band of where
wires through the entries of the first Pi that read its where; the band is
matched against the code of every place of the out buffer by a softmax over
the places, and the match is the percept's weight at that place. What is put
back at a place is the sum over the recreated percepts of what each is, times
its weight there. No location concept is declared, and no concept has a
weight on a where wire: the where enters at the first Pi, as a look's match
of place.

The owned `InputReconstruction` retains the recovered ideas, the realized
input event, the costs per sentence and truncation. Ownership is established
during understanding, before later staging can overwrite the carriers.
`reverseReconstruct` returns that completed event; an explicitly supplied
target only changes its optional diagnostic event score
([Models.py](../bin/Models.py)).

Observed targets are detached. A choice is credited by its whole path: a
departure's reward is its complete path's change in $R + A$
([What questions and the two primary costs](#what-questions-and-the-two-primary-costs)).
Compose lessons update only their chooser. The parameter ownership and
concluded-answer cut are specified in [GradientFlow](GradientFlow.md).

Separate reconstruction compilation caches its backward and disables donation
of saved buffers. This permits repeated gradient reads for per-objective
diagnostics even when the first backward used the cache only once. The compiler
normalizes this PyTorch build's disabled-donation metadata without permanently
changing its global setting ([Models.py](../bin/Models.py)).

Every retained meronomy reading with a grammar, in either binding, uses tied
reconstruction; `reconstructInLoop=false` cannot disable it. Whole-slab/non-grammar
configurations
retain masked-LM reconstruction: `create_ir_mask` replaces selected WHAT
positions with `NULL_PERCEPT`, retains `_ir_pre_mask_input`, and scores those
positions. Supplied-answer learning remains a separate objective; reconstruction
does not manufacture answer labels.

Reconstruction is unconditional and is seeded from the understanding: the open
attention pass's field and the sentence's end slots. There is no knob for a
target space role; the
terms are weighted by `reconstructionScale`.

**Percept expectation and residual reconstruction.** Each
learner has one teacher. `PerceptExpectation` predicts each word's percept
form from the prior percept context at its arrival and learns only from its
own local arrival error. The forecast made before arrival is frozen for every
path of the sentence, and the decoded percepts are compared with the detached
`observed - expected_at_arrival` target (`reconstruction.free_percept`), so
the inverse of the understanding learns only the part the predictor missed.
`expected + correction` is still compared with the observation, so
reconstruction keeps its meaning
([GradientFlow](GradientFlow.md#parameter-owners-and-sides)).

**Adaptive omission.** In training, part of each sentence is hidden before
it is read, and reconstruction must restore it (`bin/Omission.py`).
Two rates are kept, one for whole words and one for percept slots within the
kept words, and one word per sentence is always kept whole. Omission is out of
band: a hidden slot keeps its place, bracket and time and has no content,
rather than a corrupted value, since a good model reproduces the corruption it
sees. With $v$ the long-term reconstruction accuracy on visible content, $a$
the accuracy on hidden content and $r$ = `omissionTarget`, each rate is
$m = \mathrm{clip}\left(\frac{v - r}{v - a}, 0, m_{\max}\right)$, with
$m_{\max}$ = `omissionLimit` (and $m_{\max}$ once $a \ge r$): nothing is hidden
until visible accuracy passes the target, and the rule limits itself because
$a$ falls as more is hidden. The accuracies are running averages over
`omissionHorizon` sentences, updated once per present sentence from the kept
reconstruction (`Omission.observe`). The order-zero reconstruction is scored
against the input before omission at every place; the input reconstruction,
which has no grammar, is scored only where content was observed. Only
reconstruction restores hidden content; output stays silent on text that asks
nothing. `omissionTarget = 1` disables omission and its random draws.

Hiding part of an input for the reader to restore is the cloze procedure
([Taylor, 1953](https://doi.org/10.1177/107769905303000401)). It is the rule
of denoising autoencoders
([Vincent et al., 2008](https://doi.org/10.1145/1390156.1390294)) and of
masked-word training, whose authors name the cloze task as its source
([Devlin et al., 2019](https://doi.org/10.18653/v1/N19-1423)); and listeners
restore a speech sound that a noise has replaced without noticing that it
was missing
([Warren, 1970](https://doi.org/10.1126/science.167.3917.392)). Omission is
also a teacher of expectation, through the reconstruction's error, and it
teaches expectation alone
([Reasoning](Reasoning.md#system-1-two-networks-and-a-read-to-a-point)).

| Knob | Effect |
|------|--------|
| `maskRate` | Bernoulli mask probability at the subsymbolic (PS) (BERT default 0.15) |
| `reconstructionScale` | Independent priority of each relative reconstruction term. It does not subtract from the answer's weight. |
| `reconstructInLoop` | Historical fixture opt-in; retained meronomy grammar readings always reconstruct their understanding. Training/evaluation use the owned byte objective once. |
| `reconstructionBasisLimit` | Positive count, default 16: the sentence bank adds up to this many most-primed other symbols to its own rows. It also bounds free-inverse candidates per side (at most its square in pairs). Independent of word, STM and field capacity. Missing candidates/inverses report incompleteness. |
| `grammarLessonWeight` | Priority for explicit compose/generate lessons; each lesson updates only its own chooser. `forwardGrammarWeight` is rejected. |

### Construction trace and derivation pressure

The serial reading records its concluded root and slots, rule choices,
operand positions and per-word references. No witness offsets or operation
frames enter the shared understanding. Sentence-local journals use the loop's static word-capacity bound,
so changing the sentence length does not create a new capture shape. Each
path freezes these fields and the post-seen-write priming snapshot into one
`SentenceUnderstanding`. The tied inverse and the detached answer consume the
same object; the public inverse returns its completed reconstruction rather
than trying to replay a discarded journal.

The primed bank contains the sentence's own symbols plus the most activated
other symbols, per batch row. Surface-bearing symbols are reconstruction
candidates; all valid symbols supply detached answer context. The priming of
the next read is `expect`'s expected field, computed once at the open pass
(`ConceptSpread.open_prediction`) and read detached
([Expectation](ExpectationRetention.md)); nothing diffuses along concept
store edges. The bank and all record fields are described in
[GradientFlow](GradientFlow.md).

The compose chooser is credited by the whole-path comparison: a score-function
term, the departure's probability times the detached difference between the
complete paths' costs (`output.compose_score_function`). Explicit grammar
lessons, where configured, train only the corresponding compose or generate
chooser. On loading a checkpoint, reader Adam state is preserved by name, and
reconstruction starts momentum SGD when the checkpoint is an older Adam one.

The following references describe composition and reconstruction objectives;
they do not establish fidelity or stability of this implementation:

- Original DisCoCat lifts grammatical reductions to semantic morphisms that
  compose constituent meanings into a whole; it does not require those
  generally information-losing maps to be invertible
  ([Coecke, Sadrzadeh, and Clark, 2010](https://arxiv.org/abs/1003.4394)).
- Functorial language models obtain a probability distribution over word
  sequences from a grammar-to-meaning monoidal functor, suggesting grammatical
  likelihood as a generative objective
  ([Toumi and Koziell-Pipe, 2021](https://arxiv.org/abs/2103.14411)). A recent
  DisCoCat tensor encoder also found that contrastive training over explicit
  derivations improves sensitivity to word order and predicate roles
  ([Lo et al., 2025](https://aclanthology.org/2025.starsem-1.25/)).
- FCA defines concepts as fixed points of the Galois connection, and formal
  concepts are sufficient optimal factors for reconstructing Boolean
  object--attribute incidence matrices
  ([Denniston, Melton, and Rodabaugh, 2013](https://arxiv.org/abs/1309.5134),
  [Belohlavek and Vychodil, 2010](https://doi.org/10.1016/j.jcss.2009.05.002)).
  For graded activations, fuzzy Galois connections extend the same construction
  to complete residuated lattices
  ([Belohlavek, 1999](https://belohlavek.inf.upol.cz/publications/Bel_Fgc.pdf)).

### The concept dictionary

Concept codes are optimizer parameters owned by reconstruction; by default the
answer side reaches them less its component that opposes reconstruction
([GradientFlow](GradientFlow.md#current-gradient-boundaries-and-loss-normalization)).
No unit-sphere constraint applies to them. After each optimizer step a
projection restores the length of each tracked concept's meaning to its trust
radius (`ConceptTrust.project`), so the gradient trains the direction.
The canonical configurations set `conceptualContextLearningRate=0`: no
contextual rotation and no VQ EMA refresh writes the dictionary, and admission
does not replace a reserved code with a normalized feature/part composition.
Distributional pressure enters as placement rather than as a gradient on these
codes: at each kept close every row of the close takes one detached meet-ratio
step toward the placed codes of its own order that the sentence's field
activates, at every order and before any weighting by likeness of places, and
away from a few sampled negatives, as index state saved with the checkpoint
(`MereologicalCodes.place_rows`). A class is placed by its context like any
concept, and a row above the basic percept carries no perceptual form.

### `<trainEmbedding>`: Embedding Update Mode

Controls whether and how embeddings evolve during network training. When
enabled (CBOW, SBOW, or BOTH), implements EM-like alternation:

- **E-step (network):** Forward + masked prediction + backward + optimizer.
- **M-step (CBOW/SBOW):** Run one embedding update on the same sentence.

| Value | Embedding | Model layers | Description |
|-------|-----------|-------------|-------------|
| `NONE` | Frozen | Trained | Only model layers train |
| `CBOW` | CBOW (padded context, own optimizer) | Trained | Model layers train separately |
| `SBOW` | SBOW (centroid, own optimizer) | Trained | Faster variant |
| `BACKPROP` | Backprop only | Trained | Codebook trained purely via model loss |
| `BOTH` | SBOW post-batch | Trained | Two optimizers |
| `JOINT` | Single backward | Trained | Single optimizer: combined model + SBOW loss |

### Gradient Flow Through Perceptual Embeddings

This section concerns perceptual embeddings, not the concept
dictionary above. `<trainEmbedding>` determines whether embedding parameters
appear in the
**main optimizer** --- that is the whole freezing mechanism. There is no
mode-conditional `detach()` of the codebook weight anywhere:
`optimize_embedding = train_embedding not in ("NONE", "CBOW", "SBOW")`, and
`getOptimizer` filters embedding params out of the main param list when it is
False. Under NONE/CBOW/SBOW gradients may still flow through the lookup, but
no main-optimizer step ever moves the rows:

| `trainEmbedding` | In main optimizer | Embedding rows moved by |
|------------------|-------------------|-------------------------|
| `NONE` | No | Nothing (frozen) |
| `CBOW` | No | CBOW pretrainer (own optimizer) |
| `SBOW` | No | SBOW pretrainer (own optimizer) |
| `BACKPROP` | Yes | Model loss only |
| `BOTH` | Yes | Model loss + post-batch SBOW step |
| `JOINT` | Yes | Single combined loss |

- **`NONE`** is recommended for constrained hardware (Apple MPS <16GB).
- **`CBOW`/`SBOW`** maintains clean EM separation.
- **`BACKPROP`** is the simplest trainable mode. Embedding shaped entirely
  by the task; best for small vocabularies.
- **`BOTH` risks gradient interference** --- reconstruction pulls embeddings
  apart (distinguishability); SBOW pulls co-occurring words together. These
  forces can conflict because they use separate optimizers.

After each optimizer step the training loop calls `normalize()` on the
`Embedding` basis (`perceptualSpace.subspace.what`). That call is a periodic
unit-cell wrap into $[-1, 1)$ (`embed._wrap_unit_ball`, torus geometry), not an
L2 ball projection, and keeps embedding vectors from drifting out of the unit
cell under `JOINT` and `BACKPROP`.

### `JOINT`: Single Combined Loss

At batch end, JOINT adds embedding error to the registered model objective
in the same optimizer update:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{model}} + \lambda \cdot \mathcal{L}_{\text{SBOW}}$$

where $\lambda$ is `<embeddingScale>` (default 0.1).

The sentence's own objectives are combined in one backward and one optimizer
step per sentence. By default (`separateChooser=false`) the reconstruction
side and the answer side are each differentiated over all optimizer
parameters, the answer gradient loses only its component that opposes
reconstruction in each optimizer unit, and the two are summed, so that to
first order answer learning does not undo reconstruction. With
`separateChooser=true` each cost trains only its declared owner's parameters.
`reconstructionJitter` (default 0) scales reconstruction by one `U[1-j,1]`
draw per sentence. Each epoch reports the R and A gradient norms reaching the
understanding, the projection's cosine and the fraction of the answer gradient
it removed, the per-operator dissonance and the per-group chooser variance;
diagnostic work is excluded from the training-step time, and
`branchDiagnosticsEvery` reports the actual objective writers per optimizer
parameter. [GradientFlow](GradientFlow.md#current-gradient-boundaries-and-loss-normalization)
gives the owners, the sides and the complete term inventory.

Meronomy is the only retained text mode. Every retained serial grammar reading
reconstructs through its understanding. Grammar-free configurations retain
perceptual reconstruction. A sentence with no admitted surface candidate has
no reconstruction term and is counted. Keep and credit read $R + A$ over whole
paths: each stream keeps its strictly cheapest complete path, ties keeping the
greedy one, and expectation is excluded from the comparison and trains only
its own maps. The answer cost has one exposure per sentence, given to the
kept path and shared with the paths whose departure is in compose and their
greedy path.

### Why MSE over Embeddings (not Cross-Entropy)

- "cat" prediction when target is "kitten" incurs less loss than "democracy"
  --- embedding space captures semantic similarity.
- Output dim is the embedding dim (~100) vs. vocab size (~200K).

### Training Loop

The concepts of order zero are the Sigma of the first layer
(`SelectedSigma`): for a concept $c$, $y_c = \tanh(\sum_i w_{ci} s_i)$ in
-1..1, the sum over its entries, $w_{ci}$ at zero or above and $s_i$ the
presence of basic percept row $i$, from 0 to 1, or its not-value, as the Not
gives them; there is no bias, and one concept for
each basic percept ([Architecture](Architecture.md#sigma-and-pi-layers)). A
concept reads at most `sigmaInputs` rows, chosen through the wiring space:
its own row at a weight starting at one, and the others at a small random
start, as at every order; the network then learns its weights. The gradient
makes a denial where it raises the weight of a not-value the wiring
proposed. A concept gains or
loses inputs only between sentences, with consolidation. The Sigma of order
zero takes no sparsity penalty. Entries above it are learned under a penalty
on the entries of the Pi and of the Sigma alike, which thins the values of
entries that exist and does not make a matrix sparse. A promotion above order zero writes an entry at one
into capacity allocated beforehand. There is no second optimization step.

Data flows through `SentenceStreamDataset` wrapped in `DataLoader`. The
ordered training list is split into `B = batchSize` contiguous slabs of
length `L = len(split) // B`; at step `t`, row `b` is item `b * L + t`.
Temporal context is coherent across steps. No per-epoch global shuffle.

When `<packSentences>true</packSentences>`, the real `runEpoch` optimizer
loop advances each contiguous row until the next complete sentence would
exceed `serialWordCapacity`, the raw byte slab, or the fixed sentence-root
FIFO. Thus one B-wide optimizer brick can contain a different number of
sentences in every row while preserving each row's corpus chronology. A
sentence never crosses a brick. Under the canonical `<analysis>meronomy
</analysis>` the brick budget and the word-to-sentence layout are counted
in the analysis ladder's units (whitespace and digit units included; the
joining space belongs to the sentence it follows), the same cut the stem
stages, so the packed layout and the staged unit mask agree by
construction (`WholeSpace.unit_spans_of_bytes`,
`InputSpace.sentence_unit_count`). The packer runs on the prefetch
thread, so the unit tiler reads a host copy of the boundary predicates,
primed when the predicates are built or updated and refreshed by every
main-thread tiling (never the accelerator parameters; a worker thread
without the copy fails loud); a boundary update between packing and
staging is caught by the stem's alignment check. Explicit word-to-sentence IDs drive the
row-local soft resets inside CSLang; the final sentence in each row remains
live through loss, backward, discourse, and the contextual concept update,
then resets at the eager brick boundary. The log reports complete sentences
per second at epoch or wall-clock-cap exit.

For each B-wide batch:

1. `_start_spaces_for_forward()` calls `Start()` on every Space
   (`runBatch` pre-invokes it before the compiled step; `forward()`
   self-invokes when not externally started).
2. `InputSpace.forward()` lexes/embeds once into `[B, N, D]`
   (left-aligned, right-padded to N). No K axis, no cursor unfold.
3. In whole-slab, grammar-free configurations `create_ir_mask` replaces a
   `mask_rate` fraction of WHAT positions with `NULL_PERCEPT`; the pre-mask
   event is stashed on `_ir_pre_mask_input` and the position mask on
   `_ir_mask_positions`. A reading with a grammar uses adaptive omission
   instead.
4. `_forward_body` runs T stages on B rows.
5. `_forward_head` produces `[B, N, predDim]` (a side channel --- IR
   loss is computed at the subsymbolic (PS), not at the head).
6. `runBatch` reads the trained sum from `Error.total()`; the registered
   terms are listed under
   [Relative errors and their owners](#relative-errors-and-their-owners).
   Raw fidelity metrics remain available but do not duplicate them.
7. Each sentence runs one greedy path and `explorePaths` alternatives, each
   reusing the greedy prefix and departing once. All are costed under the same
   parameters; each stream keeps its strictly cheapest $R + A$ path (ties keep
   the greedy one), and input and thought effects commit only after the
   comparison. The sentence then takes one optimizer step, in either ownership
   mode. The batch-end step runs only when a remaining registered term
   differentiates. Diagnostics observe these updates without adding one.
   Percept expectation's context and moments adapt at each arrival as loop
   state, and its predictor takes its accumulated arrival error in the
   sentence's step.
8. Embedding training (`CBOW`/`SBOW`/`BOTH`) runs once per batch.

---

## What questions and the two primary costs

### Relative errors and their owners

`Layers.Error` stores every constituent's numerator, detached uninformed
baseline, active count, configured priority and owner, and divides each named
term once by its baseline
([the normalization contract](GradientFlow.md#the-normalization-contract-and-the-generation-exception)).
Every error defaults to weight 1; explicit priorities in the merged
configuration, including `model.xml`, remain in place, and
`reconstructionScale` weights reconstruction independently of the answer. The
[complete term inventory](GradientFlow.md#trained-total-and-diagnostic-objectives)
specifies each comparison, baseline, weight, placement and gradient reach.

In registry names, the trained families are: the answer cost (`answer`, side
A); `reconstruction_reverse.what/where/when`, the input reconstruction through
the System 1 decoder, scored at observed places;
`reconstruction_order_zero.what/where/when`, the order-zero reconstruction
through compose, the generate walk and the same decoder, scored against the
input before omission; `reconstruction.free_percept`, the decoded percepts
against the percept forecast's residual; the walk residuals and departure
credits of reconstruction and output; the expectation maps' own terms
(`expectation.*`, source and target detached), among them expectation's
stage of the concepts, `expectation.concepts`, taught where units were
hidden, and the read from a field to
one point, `expectation.idea`, taught by the kept sentence's idea; and the explicit
grammar lessons (`grammarLessonWeight`). `reconstruction.free_bytes`, the decoded
bytes' identity against the input, and `reconstruction.coverage`, the missing
positions, are audits with `trained=False`.

Generation's walk residual is the one exception to a target baseline: three
absolute chart errors (form, for and against), each registered with baseline
one ([GradientFlow](GradientFlow.md#the-generation-residual)). Term balancing
is avoided where possible: the projection protects reconstruction from
the answer side without a scale balance, and both ownership settings compare
paths by $R + A$.

`definition_sparsity` (soft-L0), `gate_l1` (the `modifier` eigenvalue edit's L1), and
`truth.falsity/balance` have no targets and retain their configured penalty
strengths without normalization.
A batch without a batch-end backward stages no additional update.
These terms, and zero-target squared penalties, are reported separately from relative errors. `Error.total()` sums trained terms;
`total(kind='relative')`, `total(kind='penalty')` and `breakdown()` expose
the distinction. Raw fidelity metrics and missing-candidate counts have
`trained=False`.

A path is scored from one immutable understanding record, shared by
reconstruction and the answer reader. Its primed symbols are the sentence's
own rows plus the most activated others, with a separate priming surface for
each batch row. Every path of a sentence is scored before the sentence's one
optimizer step, and the kept path is the strictly cheapest by $R + A$.
Reconstruction uses momentum SGD (0.9), and the readers and expectation
predictors use Adam. The configured learning rate is unchanged; there is no
adaptive normalization of reconstruction steps. The audit records code and
chooser-anchor displacements against their gradients and each sentence's
modal derivation over training epochs.
[GradientFlow](GradientFlow.md#one-understanding-record-two-consumers)
describes the record, and its [ownership audit](GradientFlow.md#ownership-audit)
lists every optimizer parameter, including inactive ones.

Every training batch is a batch of `WhatQuestion`s (`bin/What.py`), not a bare
input/output tensor pair. `runBatch` derives them from the cursor rows
(`_questions_for_batch`: supervised when the dataset has outputs, present
otherwise, future on `predict` trials, inference at runtime) or from the
`<whatCurriculum>` schedule, and scores two independently weighted,
independently normalized primary costs recorded before `backward()`:

| Cost (`primary_costs()`) | Compares | Trains |
|---|---|---|
| `input_reconstruction` (+ `input_reconstruction_reverse`, `reverseReconstruct()`'s own cost) | the reconstructed input with the presented (or clean) input | the bottom-up understanding and its input-associated inverse |
| `answer_construction` | the realized response from `reverseOutput()` against an available, separately supplied `Data.what(What.supervised(...))` answer; automatic temporal targets are evaluation metrics only ([Models.py](../bin/Models.py)) | the generate chooser, the question conditioner and OutputSpace's percept adapter; on shared parameters its gradient is projected against reconstruction's (with `separateChooser=true`, shared operators transmit it without an answer update) |

The desired answer enters loss preparation only after the model response is
fixed.

**Answers, silence and referents.** In the complete grammar, each executed
`output(meaning)` contributes its operand to the answer in execution order.
The writer realizes the resulting sequence. A closing with no emission
returns silence. An operand may be a witnessed symbol held in STM or a
conclusion the thought reached. A thought grammar without the production
operator retains the accepted-conclusion rule. The perception-only echo
curriculum reads the sentence's own concluded meaning. `Data.what` distinguishes
three cases. A split that supplies no outputs, or an inference presentation,
has no desired answer and is masked out, so text that supervises no output
trains through reconstruction only. A row with a supplied answer is scored
against it. A row of a supervised split with no supplied answer, or a sentence
for which no question is supplied, has `WhatAnswer.silence`: an available
target whose text is the empty surface and whose tensor value is the zero vector.
Producing words where nothing was asked therefore costs A, and an empty
construction against silence costs zero, which teaches both answering and not
talking. A loss-side `_answer_silence_mask`, one flag per stream and sized at
construction, records which rows carry silence; it never enters model context.
For a text answer, the writer retains graded byte activity at native output
places, including the spaces it inserts. After production, both this activity
and the target bytes are encoded through the same percept store. Each place
carries its byte's content and the content of the stored forms covering it.
A one-dimensional pyramid compares those channels at individual places and
then in successively wider adjacent intervals. If their shared mass is
`K` and their combined mass is `M`, the row costs `(M - 2K) / (1 + M)`.
A substitution, a displacement, and a missing or extra mark can each cost
the answer. Both sides empty costs zero. Target encoding admits no percept.
Input reconstruction keeps its own pyramid at the open field. A sampled look receives credit when a subsequent
distinct occurrence arrives. The model forecasts that same observation using
the evidence before and after the sampled look. The change in squared error
multiplies the log probability of the occurrence that was sampled. Lower
error increases its probability under gradient descent. Both forecasts and
the arrived observation are detached. Singleton choices, equal errors and
the final look with no following observation supply no policy gradient.
When the supplied answer names a referent (`ReferentTarget`) rather than a
sentence, the answer cost adds a binding term to the surface comparison
(`BindingAnswers.cost`): the exact identity costs 0; an unbound answer, a
thought not accepted or a target with no concept costs 1; any other binding
costs one minus the best coverage of its content by the target's concepts. The
term is chosen by the kind of the supplied answer, never by a configuration
flag.

**The cost of operators, and of taking none.** A path's cost is the error
of its answer and reconstruction, a production cost, and a cost for taking
no operator, ERR = (T − A)² + numOperators × C(O) + MAX_N × (numOperators < 1),
with the last term graded. The production cost
(`WholePaths.operator_count`, term `operator.application`) is C(O),
`operatorCost` where `minimalWFF` is on and zero where it is off (a model
is asked for the least formula once it gets the right answer), for each
operator the path took: each look of the compose
loop, `attend` or a fragment, a look that found nothing among them (where no
look reads, each word that arrived), each compose application, each
generated one, and the `done` that ends the loop, which every sentence
pays, chosen or forced at its last action. A STOP costs nothing. MAX_N
(`LanguageSpace.not_trying_cost`) is the least power of two above MAX_O ×
C(O), where MAX_O (`Language.operator_ceiling`) is the most operators a
sentence's path can count, read from the budgets that bound them: the more
of `attentionBudget` (a round of the compose loop, a look or a rule) and
`occurrenceCapacity` (a word arriving where no look reads it), one for
`done`, and `generateBudget` for the output. With the shipped settings MAX_O is 289
and MAX_N 512. The term `compose.not_trying`
(`WholePaths.not_trying`) is MAX_N on a path that took no operator but `done` and zero
on one that took one; its gradient is that of MAX_N × the probability the
compose loop's first round put on `done`, the expected value of the term,
so the gradient lowers the choice of taking nothing and a path that tries
and misses is kept before one that takes nothing. Where `done` does not run
the first round has no choice and the term has no gradient. A sentence that
read a word and whose trees did not reduce is charged its silence,
`compose.silence`, one a sentence; a sentence that read no word is not.

---

## Epoch report: throughput and word units

`runEpoch` closes a packed epoch with one line, e.g.
`Packed training throughput: 412 complete sentences in 61.2s = 6.73
sentences/s (16 optimizer bricks, B=8, W=64; word units 99.6% of 5,120
words)`.  The per-batch `batch = k (Δ=…s)` lines give the steady-state
rate once compilation has warmed up.  `word units` is the assurance that
the model operates over words now that the analysis tiling is learned
rather than fixed (`<boundaryTypes>`, doc/Mereology.md): the fraction of
whitespace-delimited words of the epoch's presentations that were staged
as exactly one unit (`BaseModel.word_unit_fraction()`; counters reset per
epoch).  Under the canonical boundary types plain text reads 100%; a
numeral under `<digitWholes>` is deliberately several digit units, so it
counts as a word that is not one unit; the atomic cold start
(`<boundaryTypes>none</boundaryTypes>`) reads 0% until the boundary
learner has acquired the whitespace boundary (test/test_meronomy_ladder.py).

## SBOW vs CBOW

| Property | CBOW | SBOW | Masked Prediction (Phase 2) |
|----------|------|------|----------------------------|
| Targets per sentence | N (every in-vocab word) | N (every word) | N (one per masked pos) |
| Context | Padded LOO mean of other in-vocab words | LOO centroid of N-1 | All unmasked |
| Positive updates | N per step | N per step | N per step |
| Repulsive force | K=64 random negatives pushed from the context mean | random out-group to torus antipode | Implicit via MSE |
| Signal density | High | High | High |
| Loss | two `-logsigmoid` negative-sampling terms (wrapped-MSE scores) | two `-logsigmoid(sim(...))` terms | MSE over embeddings |
| Updates embeddings | Yes (own optimizer) | Yes (own optimizer) | Only for `BACKPROP`/`BOTH`/`JOINT` |
| Used in (`<trainEmbedding>`) | `CBOW` | `SBOW`, `BOTH`, `JOINT` | `BACKPROP`, `BOTH`, `JOINT` |

Both embedding trainers now make every in-vocab word a target under negative
sampling; neither uses a full-softmax projection head. The remaining
difference is geometric: CBOW queries a uniform padded context mean and
pushes $K = 64$ random negatives away from it, while the streaming SBOW
builds a Gaussian-weighted leave-one-out pode and pulls random out-group
vectors toward its torus antipode.

---

## Integrated checkpoint architecture

| Artifact | Example | Contents | Updated by |
|----------|---------|----------|-----------|
| XML config | `data/BasicModel.xml` | Architecture, objectives, corpus and checkpoint path | Hand-edited |
| Checkpoint | `output/BasicModel.ckpt` | Model and embedding state, vocabulary/BPE extras, optimizer, counters, RNG and corpus manifest | Phase 2 |

The integrated checkpoint is resumable. Mid-epoch resume requires the same
corpus manifest and batch size; mismatches fail loudly instead of replaying a
different cursor. `--force-embeddings` remains a deliberate Phase-1 rebuild,
not a separate model artifact contract.

Every owner's checkpoint state carries a version. Loading an older layout, or
state in retired coordinates, raises and names the owner; nothing is
converted lossily or backfilled with defaults. Where old content maps exactly
onto the new layout, an explicit migration converts it and reports every key
or column it drops. A lesson artifact that cannot be loaded is regenerated by
running its producing lesson again; a test treats an artifact as a
prerequisite and never trains to produce one. Modules built on first
use, such as the question conditioners, are instantiated from the shapes
saved in a checkpoint before the strict key audit
(`_materialize_answer_path_from_checkpoint`), so a fresh model loads them with
`require_match=True`; a module created after the optimizer exists joins it
before the first backward that uses it, never twice.

---

## Embedding Space Geometry

`Lexicon` defaults to projective unit-ball lookup in the model, while the
streaming SBOW trainer still constructs its training table with `ball=False`
for the legacy torus pode/antipode objective. See [Lexicon.md](Lexicon.md) for
the current geometry and the migration note.

---

## Profiling

`--profile` wraps Phase 2 in `cProfile`:

```bash
python bin/train.py --model data/BasicModel.xml --profile --max-docs 500
# make train_micro is the capped micro run (no --profile flag of its own;
# invoke bin/train.py directly to add it). make bench_remote profiles the
# recon bench on ArborStudio via torch.profiler, not cProfile.
```

Output: a `.prof` file in `output/profiles/` plus a top-30 summary to stdout.
View with `snakeviz`:

```bash
pip install snakeviz
snakeviz output/profiles/train_20260319_111441.prof
```

For live profiling, `py-spy` can attach by PID (requires root on macOS):

```bash
pip install py-spy
sudo py-spy record -o profile.svg --pid <PID> --duration 30
```

## Category utility and chunk admission

At the training path's sentence boundary `ConceptualSpace` commits the
presentation's utility observations (one per resolved unit: the concept with
its constituent rows and property rows as features) and the chunk proposals
made by the reduce step; nothing is committed while online learning is frozen,
as in evaluation. The estimator of the basic level is category utility
(Corter & Gluck 1992),
$\mathrm{CU}(c) = P(c)\left(\sum_f P(f \mid c)^2 - \sum_f P(f)^2\right)$
over the concept's features, Laplace-smoothed by `utilitySmoothing` and
withheld below `utilityMinCount` presentations (`category_utility`); a concept
and a concept-feature pair count at most once per presentation. A proposal
that has recurred `admissionCount` times is admitted as a concept over its
member concepts only if the phrase's utility exceeds the best utility of its
members. That gain also moves the learned `chunk_prior` logit by
`utilityPriorRate`, so phrases that predict their parts better than their
parts do become easier to chunk.

An admitted phrase also gets a row of its own in the concept dictionary,
initialised from the additive composition of its members; when the
reduce pass chunks a pair that matches an admitted phrase, the folded
parent's STM reference is set to that row, so later reads and the
answer path use the phrase's row and the losses train it. The utility
counts, the phrase hits, admissions, rows and gains, and the acquired
predicates of split property rows ride the structural extras of the
checkpoint.

## Mechanisms that add no objective

Several mechanisms run during training with no loss and no optimizer parameter
of their own. Their contracts are in their own documents; what matters here is
what stays live and what is detached.

- **Existence evidence.** The three forward observation writers retain
  canonical role presence, including the depth-two VP. Existence is read from
  rows of nonzero trust: a conversation's rows, written at zero, and a high
  activation alone support nothing. The lookup preserves both signed degrees
  and adds no gradient objective or trainable parameter ([Existence evidence](ExistenceEvidence.md);
  [observation adapter](../bin/Models.py), [admission](../bin/Layers.py),
  [lookup](../bin/reasoning.py)).
- **Given truths.** A given truth (`<truthSet>`, `store_truths`) is a plain
  sentence with a trust value; nothing out of band says what kind of sentence
  it is. The grammar decides whether it is an idea or a relation, as for any
  input, and the truth store supplies only its trust: a row keeps no origin
  and no source text.
  Provisioning therefore waits for training: an untrained chooser cannot be
  expected to read a given truth in the right form. Who sets the trust: "this should be something that wiki oracle sets when
  training, and users set in the truth store. Conversations go in at zero,
  so truth statements have their trust evaluated." A value from the truth
  store is written as given. A sentence read in training is written at the
  model's trust (`<trust>`, 1.0 in `data/model.xml`) times its words'
  certainty, and a conversation's sentence at zero. Afterwards "facts can be
  forgotten, but changing trust values has to be done by proof (establishing
  contradiction within the existing truth store)"; proof governs a change of
  trust only where two claims contradict each other, and a valid source, an
  authority or a speaker's trusted definition, may add trust
  ([Philosophy](Philosophy.md#the-three-sources-of-trust-in-the-model-alec-2026-11-13)).
- **Checked queries.** Checked query contracts, shared VP binding and checked
  taxonomy queries add no objective or optimizer parameter. A successful
  taxonomy query preserves its native proof sources and cannot materialize
  world facts. Captured answer programs retain the native concept IDs selected
  by forward's OBJECT/WORD row decision, and an unknown referent stays
  unknown; these addresses remain separate from numerical semantic features
  and survive later staging. Pure grammatical formation retains live operand
  gradients; hard lookup is nondifferentiable, and durable descriptions stay
  detached ([Thought-operator contracts](QueryContracts.md),
  [Taxonomy queries](TaxonomyQueries.md), [SelectedMeaning](SelectedMeaning.md)).
- **Thought history.** Ordinary history supports same-level continuation,
  strictly nested descent and return, explicit finish, and one shared work
  budget. Episode-mode meanings and selected thought-occurrence reads stay
  live through the sentence's optimizer step; after a finished episode its
  owner detaches them, and a restored history is detached and cannot refresh
  prior budget or pressure. Storage adds no loss or optimizer parameter, and
  a thought's choices are credited by the whole path like every other choice
  ([Thought history](ThoughtHistory.md)).
- **Query work.** Selected query accounting is a transient host meter, not a
  trainable feature or a loss. It charges the same allowance before selected
  preparation, executor calls, native reads and nested callbacks, while
  preserving live operand gradients and the detachment of durable records.
  The controller creates it from the episode allowance, propagates it and
  commits its final cost once ([Query work](QueryWork.md)).
- **Query permission.** When tied reconstruction is enabled, it must be owned
  by the `Understanding` before `resolveAnswer()` opens completed rows for
  checked reasoning. Supplied executors in `understand()` and `what()` run
  under the same sentence mask, and output realization cannot start a query.
  Permission restores on error and does not change optimizer ownership or
  gradient balancing ([Query phases](QueryPhases.md)).
- **Restored occurrences.** A restore withdraws nothing: restored rows keep
  their trust and activity. Checkpoint content is detached; a live
  episode retains its gradient route ([Nested retention](NestedRetention.md)).

Superseded training mechanisms and their measurements are recorded in
[DevelopmentHistory](DevelopmentHistory.md).
