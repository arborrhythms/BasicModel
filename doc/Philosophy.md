# Philosophy

This document maps the model's machinery onto three philosophical accounts
of cognition: Kant's analysis/synthesis pair, Ramsey's treatment of
theoretical structure, and Buddhist epistemology (pramana theory). The
through-line is the corrected analysis/synthesis orientation:

```text
WholeSpace (SS)                  PartSpace (PS)
top-down ANALYSIS                   bottom-up SYNTHESIS
Pi -- product, intersection         Sigma -- sum, union
starts from UNITY [B, 1, N]         starts from ATOMS [B, N, 1]
Universals / generalities           Particulars / specifically
                                    characterized entities
```

## Relation to LLMs, Formal Concept Analysis, and DisCoCat

The philosophical mapping is compatible with, but not reducible to, the
engineering comparison with LLMs. LLMs motivate the problem of opaque fluent
prediction. Formal Concept Analysis gives a modern mathematical reading of the
analytic/synthetic and extension/intension split: concepts are supported by an
extent and constrained by an intent. DisCoCat gives the corresponding account
for language: grammatical form composes distributional meanings into a sentence
meaning before truth or valid cognition can be assessed.

## Analytic / Synthetic (Kant)

For Kant, **synthesis** is "the act of putting different representations
together, and grasping their manifoldness in one cognition" (A77/B103);
**analysis** decomposes a given whole into its distinguishable conditions.
Synthesis is bottom-up — a manifold of intuition is combined into an object;
analysis is top-down — a given unity is divided into the concepts it falls
under.

The model realizes the pair literally:

- The **perceptual branch synthesizes**: the input arrives as a manifold of
  atoms (`[B, N, 1]`), and the bottom-up Sigma (union) fold combines atoms
  into recurring surface forms held in the percept store.
- The **symbolic branch analyzes**: the same input arrives as one undivided
  unity (`[B, 1, N]`), and the top-down Pi (intersection) fold divides it —
  lexer cuts, part-whole divisions, coarse large-scale characterizations
  (means over large regions).
- **Reconstruction is their joint employment.** Kant's dictum that thoughts
  without content are empty and intuitions without concepts are blind maps
  directly: symbolic generalities without perceptual particulars cannot
  spell out a surface; perceptual particulars without the symbolic scaffold
  carry structure but no meaning. Reconstruction (`InputSpace.reverse`)
  recombines both branches.

## Epistemic Levels (Ramsey)

The codebase's term **"Ramsified"** (e.g. `RamsifiedModel.xml`) descends from
the **Ramsey sentence**: replace a theory's theoretical terms with
existentially bound variables, so the theory's content lives in the *roles
its structure realizes* rather than in privileged names. In the model what is
ramsified is the symbol tree and its orders: an order-$n$ concept is defined
over order-$(n-1)$ symbols, so what a concept *is* is exhausted by its position
in that structure, not by an intrinsic label, and the same structural theory
is instantiated at each order. The conceptual space itself is one
([Orders §10](Orders.md#10-orders-are-learned-definitions-raise-three-compositions-lower)).

> Scholarship hedge (recorded deliberately): this section states the
> project's working usage. Verify the mapping against Ramsey's "Theories"
> (1929) before presenting it as Ramsey exegesis; the "epistemic levels"
> phrasing in particular is the project's own.

## Buddhist Epistemology

Input reconstruction combines **specifically characterized perceptual
particulars** with **generally characterized symbolic divisions**, under the
corrected orientation:

- **`rang-mtshan`** — specifically characterized particulars: the PS side,
  bottom-up, grounded in the eidetic percept store over exact atoms. An
  exact this-one surface form, recognized as a recurring particular within
  the store's snap distance.
- **`spyi-mtshan`** — generally characterized entities: the SS side,
  top-down. Divisions of the presented unity, characterized at large scale.
- **`don-spyi`** (meaning-generality) and **`sgra-spyi`** (term/sound-
  generality) — descriptor **roles** inside the one SS generality codebook,
  not separate codebooks; `.active` selects rows, `.where`/`.when` place
  them over perceptual supports.

The perceptual branch synthesizes bottom-up — union of atoms into recurring
surface forms, content-represented in the percept store within a snap
distance — so exact reconstruction stays grounded. The symbolic branch
analyzes top-down — intersection/division of the presented unity into parts
characterized at large scale — so meaning- and term-generalities never
masquerade as particulars.

**Yogācāra: witnessing plants the seeds (Alec, 2026-10-23).** The three
stores map onto the Yogācāra account of mind as well as onto Dharmakīrti's
epistemology. The active consciousnesses (*pravṛtti-vijñāna*) witness; their
activity perfumes (*vāsanā*) the store consciousness (*ālaya-vijñāna*),
depositing seeds (*bīja*) that ripen (*vipāka*) into later cognition and
disposition; and the afflicted mind (*kliṣṭa-manas*) takes the ālaya's
continuity as a self, which is the root of self-grasping (*ātma-grāha*)
and its four afflictions, self-view, self-delusion, self-pride and
self-love (Vasubandhu, *Triṃśikā* 2–7, 19; Asaṅga, *Mahāyānasaṃgraha* I;
Xuanzang, *Cheng Weishi Lun*; Schmithausen 1987; Waldron 2003; Lusthaus
2002). In the architecture: perception and STM witness; MTM is the
continuity the manas grasps, an identity as the connected noun phrases of
one thing and its timelines as the connected verb phrases that happen to
it; LTM0, LTM1 and the concept index are the ālaya. Alec: "Composed over
the identity's symbol means that the mind or conceptual space has access
to MTM symbols. In Yogācāra terms, that is what creates the bījas in the
ālaya: without that witnessing, we would not become attached to identity."
Conceptual space has that access on two channels: a sentence that binds a
mention to an identity composes over the identity's current value, read
from MTM, and the idea it writes keeps a reference to the identity, so
every kept close perfumes LTM with that identity. Promotion by recurrence
is a seed ripening into a disposition, a concept that persists under
forgetting by value; recall is a seed ripening into a cognition, the
concept re-entering MTM; and attachment is re-witnessing, the identity
mentioned at nearly every close, the self in the limit, never selected by
forgetting. The stitched continuum of an identity is a relative truth and
not an ultimate one, and the architecture holds it so. No percept carries an
identity: perception gives presences at places and times, each complete
where it stands. An identity is imputed when a sentence binds a mention to
it; its record is MTM's chain of the noun phrases bound to it; and its
concept is the class of its occurrences, read by a Sigma over them. Every
part of it is in conceptual space or in memory, said by way of other
things, and none of it is in the positive cube of percepts. It is a true
relative truth where the percepts go on bearing the binding out, and it
ends when they stop: forgetting by value and MTM's expiry remove it, and
nothing of what was met is lost with it.
This does not make identity nothing. Alec (2026-11-30): "the perfected
relative truth corresponds to a true basis of suchness, so there is an
identity in that sense of being a specifically characterized entity." An
identity with nothing imagined in it, every binding borne out by what was
met, answers to something that is there: the particulars themselves, each
specifically characterised (*svalakṣaṇa*,
[below](#valid-cognition-in-dharmakirti)), and the basis that lets them be
bound truly
([the conceptual relative only](#three-values-at-order-zero-privation-and-the-three-natures-alec-2026-11-30)).
What is denied is an identity over and above them, a thing that would
remain if they were taken away.
The ethical reading is in [Ethics](../../doc/Ethics.md#witnessing-plants-the-seeds-of-identity-alec-2026-10-23).

## Direct Perception and the Conceptual Overlay (Gelug)

In Gelug terms, the **first moment of encounter** with an object is a
direct, non-conceptual cognition: the object appears before it has
been taken up by naming, recognition, memory, preference, or
conceptual elaboration. **Subsequent moments** are often mediated by
conceptual construction, habit, and afflictive projection, so the mind
no longer meets the object simply as it appears, but through an
overlay of interpretation.

The architecture realizes this distinction structurally:

- **The first moment is the open, parallel pass.** Percepts arrive
  **nameless**: the interface law factors a percept into content (row
  selection) and evidence (magnitude), with no naming side-channel, and the
  Sigma and Pi folds carve the scene. The analysis, in its carving of the
  domain into parts, is the parallel act. The scene description it leaves is
  pre-conceptual in exactly the Gelug sense: no table lookup, no naming, no
  story. The folds are the subsymbolic shapers of meaningfulness within
  conceptual space, and the words in the codebooks are produced and
  conditioned by them, so the parallel scene description primes semantics at
  that moment.
- **The subsequent moments are the serial STM process.** Naming (the
  binding-table deref), recognition (the codebook snap), memory (the
  workspace stacks), preference and afflictive projection (intent priming,
  heat), conceptual elaboration (shift/reduce composition): each serial step
  meets the object through the primed, intent-weighted overlay, no longer as
  it first appeared. The serial part happens **in STM**.
- **Collapse and back-action.** Where serial collapse is mandated,
  serial processing selects a **story**: the soft superposition of
  readings collapses, one commit per step, and the wavefunction of
  reality is simultaneously perturbed: selection is not passive
  observation; the commits write (workspace, bindings, codebook EMA),
  so the act of meaning-making back-acts on the state that produced
  the appearance.
- **The two truths (satya-dvaya).** One grammatical S names one spacetime
  event and writes one row. An absolute S is an **idea**: NP and VP fuse to
  one point. The row stores that end state; reading it back is generation
  under the grammar, not replay of a derivation. Fusion is fair exactly
  when every operand has a point. An embedded absolute S therefore
  collapses into its enclosing idea; its own end-state row remains recorded.

  A relative S is a **relation**: an `LTM1` row of two tagged references,
  each to an `LTM0` occurrence, a symbol or another relation row. It stores
  no relation kind; the kind is read from what the references name. A
  relation has no fused point. Referencing it
  forces the enclosing clause to stay relative: “he said cats are animals”
  retains the part row separately from the attribution. A generic subject
  makes a relation even without a copula; a particular subject may fuse.

  Reference carries content, not credibility. Embedded rows register at
  zero trust; a source's trust asserts only the outer clause. Negation
  swaps the independent positive and negative evidence poles. Neither
  certainty language nor a decaying attribution can assert its content.
  Only idea rows enter luminosity. Parthood is the primitive (Simons,
  *Parts*, 1987): whole is part with its operands reversed, and equality is
  membership in a singleton. The distinction between fused scenes
  and separate content/source traces is grounded in
  [the psychological discussion](#psychological-grounding-2026-09-16).

  Trust and evidence are distinct (Alec, 2026-09-28). The two evidence
  lanes of the field say how well the input identified each concept. Source
  trust says whether the event it refers to is veridical, and applies to that
  event as a whole. A well-identified report can be untrusted. A stored idea
  keeps one signed trust that joins the two: a sentence read in training is
  written at the trust given to its source times how certainly its words
  were identified.

**Expectation belongs to the overlay and cannot reach the first moment**
(2026-09-20). Expectation adds nothing to what is perceived, and perceptual
space carries no negation, so the first moment is met in full whatever is
expected; attention, which excludes without predicting, is the faculty that
can reach it. See
[Expectation as a Gain; Attention as Exclusion](#expectation-as-a-gain-attention-as-exclusion).

At the corpus callosum, objects are analysed and synthesized — by
sending them back to PerceptualSpace (the shared base of the two
perceptual views): wholes get split and parts get chunked. In symbolic
"mode", the objects that get sent back are **symbols**. The semiotic
vocabulary: there are **objects** and **references**, and a reference
is either a **sign** or a **symbol**. A *sign* is a quantized version
of the referent — it stays in the referent's space, snapped to a
codebook row (the direct-perception side of the ledger). A *symbol* is
an unrelated version of the referent, of much lower dimensionality —
an arbitrary stand-in, related to its referent only through the
binding table (the conceptual-overlay side; cf. *sgra-spyi*, the term
generality, versus the object it evokes).

In summary: a sentence is first read whole in the open pass, and meaning is
then made word by word over the complete sentence, producing an absolute truth
(an idea) or a relative truth (a relation between ideas).

## Purpose

WikiOracle's truth ontology closely parallels Buddhist **pramana theory**,
particularly as developed by Dignaga, Dharmakirti, and --- for the tetralemma
--- Nagarjuna. Pramana theory asks:

> How does a *valid cognizer* obtain reliable knowledge?

This document maps WikiOracle's ontology to the **sources of valid
cognition** in Buddhist logic and shows how the **tetralemma** is represented
using **4-valued (quaternary) truth logic** and **non-affirming negation**.

## Valid Cognition in Dharmakirti

Two primary pramanas:

| Source | Sanskrit | Meaning |
| --- | --- | --- |
| Direct perception | *pratyaksa* | immediate, non-conceptual awareness of unique particulars (*svalaksana*) |
| Inference | *anumana* | conceptual reasoning operating on universals (*samanyalaksana*) |

Dharmakirti identifies four subtypes of pratyaksa: sensory (*indriya*),
mental (*manasa*), self-awareness (*svasamvedana*), and yogic (*yogijnana*).
Testimony (*sabda*) reduces to inference from speaker reliability (*apta*).

WikiOracle mapping:
- **pratyaksa** $\to$ Feeling (direct, pre-conceptual, *svasamvedana*)
- **anumana** $\to$ Fact and Operator (conceptual, propositional)

Testimony is inference from trust --- exactly how WikiOracle treats Indirect
Truth.

## Mapping to WikiOracle Truth Objects

WikiOracle expresses the same epistemic structure through six truth types,
organized into Direct Truth and Indirect Truth.

### Direct Truth

| Type | Epistemic Role | Buddhist | Sanskrit |
| --- | --- | --- | --- |
| **Feeling** | immediate tone at contact (*vedana*) | direct perception / self-awareness | *pratyaksa* / *svasamvedana* |
| **Fact** | conceptual proposition with truth value in [-1, +1] | inference / conceptual cognition | *anumana* / *kalpana* |
| **Operator** | logical transformation (and/or/not/non) | logical pervasion / formal reasoning | *vyapti* / *prayoga* |

Feelings are *pratyaksa* because they are pre-conceptual, non-linguistic,
and immediate --- the raw experiential signal before elaboration. Dharmakirti
is explicit: pratyaksa apprehends *svalaksana* and is non-conceptual
(*nirvikalpaka*). The moment something is formulated as a proposition with a
truth value, it is conceptual and falls under *anumana*.

### Indirect Truth

| Type | Epistemic Role | Buddhist | Sanskrit |
| --- | --- | --- | --- |
| **Reference** | citation grounding a claim | scripture / textual source | *agama* |
| **Provider** | another cognizer supplying claims | trustworthy person / valid cognizer | *apta* / *pramana-purusa* |
| **Authority** | reference to another body of conversations | trustworthy testimony | *apta-vacana* |

All three reduce to inference from source reliability.

### The Epistemic Pipeline

```
feeling (direct perception) -> fact (conceptual judgment) -> operator -> new fact
```

Authorities influence which providers are trusted; logical validity is
determined by operators and evidence.

### The three sources of trust in the model (Alec, 2026-11-13)

> trust can be established by reasoning from trusted premises, authority,
> or direct witnessing. Direct witnessing we already have, but that covers
> word-concepts and feelings, not object concepts. object concept truth is
> established by reasoning from existing trusted premises (in LTM or
> conceptual space). authority trust is brought directly into LTM by the
> WikiOracle harness at face value from the truth store.

The truth objects above are the application's. Inside the model the same
sources establish the trust of what it holds.

| Source | Valid cognition | What it establishes in the model |
| --- | --- | --- |
| Direct witnessing | direct perception (*pratyaksa*) | word-concepts and feelings: a percept that is present, a felt number, and a word-concept's radius, counted from its occurrences |
| Reasoning from trusted premises | inference (*anumana*) by the power of the fact | object concepts and conclusions: on each lane the least of the premises, and the greatest across alternatives; the premises are the relations of long-term memory and the radii of concepts |
| Authority | inference through belief in a reliable speaker (*apta*) | what the truth store holds, entered into long-term memory at the value the store gives |

Which source serves follows the object. What is manifest is witnessed,
what is hidden is reasoned from what is manifest, and what cannot be
reasoned from what the knower has is taken from one who knows. To a model
that reads, only words and felt numbers are manifest; every object is
hidden. For now an object reached through a read word is taken at trust
one, as the word's mapping to it is (Alec, 2026-11-14: "which we should set at 1 for now, along with the object-concept's trust"),
while a definition stated in a sentence keeps its speaker's trust. Setting
the trust of a mapping by its success is [future work](FutureWork.md).

Who sets the value follows the source. Alec, 2026-11-13: "this should be
something that wiki oracle sets when training, and users set in the truth
store. Conversations go in at zero, so truth statements have their trust
evaluated." Each idea in long-term memory keeps one signed trust, from -1
to 1, set when it is written, and each relation a trust on each of its two
lanes. A sentence read in training is written at the
trust WikiOracle gives its source times how certainly its words were
identified, an entry of the truth store at the value its user gave it, a
kept thought at what its premises give, the least on each lane, and what is
only said in a conversation at zero: it is remembered and can be recalled,
and it lights nothing. Once written, a value is not revised by saying
otherwise: "facts can be forgotten, but changing trust values has to be
done by proof (establishing contradiction within the existing truth
store)." That rule governs contradiction, where two claims that each came
from valid cognition cannot both hold. The model measures such a
contradiction and reports it, and changes no row by itself. A valid source
can still add trust: an idea is written as a new row beside the old, never
over it, and a relation stated again by a trusted source, or by the truth
store, gains on the lane it supports.

**Luminosity is how this trust is read.** Alec, 2026-11-13: "A yes/no
question is a query into conceptual space. We can ask the positive or
negative form as an existence check within the region of order-0
conceptual space that is specified by that; the question is true if a
trusted object exists in that space. So we can consider the projection of
multiple turth statements into that space: it is a luminousity test." A
concept of the region is lit by the brightest statement that reaches it
and none is added to another, so a statement repeated is no truer. The
positive and the negative form give the two lanes, for and against, and
a region with no trusted object is dark on both: the corner *neither* of
the [catuskoti](#quaternary-truth-and-the-catuskoti). The measure over
the whole space is in [Logic](Logic.md#luminosity).

A lit region is read in two ways, and they are not the same warrant.
Alec, 2026-11-13: "we can do reasoning from analogy wi "the brightest
statement in a region", but that is not sufficient for logical pervasion
in the geluk sense. For pervasion we need the entire space of the truth
claim in conceptual space to be luminous, or have a positive value
(non-negative is not contradicted, but unknown, so analogy is not
deductively true)." That a trusted object exists in the region is the
example of a proof, an instance in which the claim holds: a statement of
a like object of the same order. Pervasion (*vyapti*) "is just coverage
from a higher order", and only it carries a deduction. Alec, the same
day: "Like "cats have fur" should be a relation in a higher order space
about cat-things and things-with-fur. So every intention (e.g. the
property fur) will have an extension when applied to a set (things with
fur) which will look like a region in conceptual space (the furry things
region)." A property's extension is a region, a subject's set is a
region, and the pervasion is the one relation between the two kinds, in
the space where each kind is a single object, by which the first region
lies wholly within the second. Such a sentence is a relative truth, "a
relation between two ideas (have expresses parthood, is expresses
identity (unless predication), both are relations that are written to
STM1 by a correct grammatical parse, are stored in LTM1, and teach the
conceptual taxonomy)". That Felix has fur follows from his being a cat
by the relation of cats to things with fur, and not from another cat's
having it. A region lit in part and held false nowhere is unknown
and not false, and a region held false anywhere is contradicted.

### What an animal lacks (Alec, 2026-11-13)

"animal cognition, which should be a fully capable but intuitive S1, needs
mereology and similarity." Leaving the combination of things to System 2 then
reframes the animal "as one which lacks interpret() rather than one that lacks
system 2."

- **The same mapping, into a different space.** "if we have a PI-mapping of
  concepts back onto percepts even for animals, but percepts live in
  perceptual space rather than symbolic space, might this explain the
  difference of animal cognition? so the interpret operator is somehow one
  which transforms from a constrained perceptual space to a zero-D symbolic
  space?"
- **What the constraint is.** In a space a kind is a region, and a kind of
  kinds is only a larger region: the group taken as one thing cannot be told
  from its members taken together. A point with no dimensions can be
  collected again, so orders can stack.
- **What an animal's symbol can do.** "For animals, they can have symbols of
  their concepts, but they cannot use those symbols to represent arbitrary
  concepts." A symbol's mapping to its object has "no initial basis": nothing
  in an empty symbol points to what it stands for, so the mapping is given and
  is not witnessed.

The comparative evidence agrees in outline and is contested in detail. Rhesus
monkeys individuate objects by kind when perceptual properties are held
constant (Phillips & Santos 2007). Chimpanzees with no language training but
with a history of token training match relations between relations (Thompson,
Oden & Boysen 1997), which its authors explain as the re-encoding of an
abstract relation as a symbol; a token is a percept that stands in for the
relation. Hooded crows have matched relations after training only on identity
(Smirnova, Zorina, Obozova & Wasserman 2015). Penn, Holyoak & Povinelli (2008)
hold that higher-order relational operations are absent outside humans.

**References.** Penn, Holyoak & Povinelli (2008), *Darwin's mistake:
Explaining the discontinuity between human and nonhuman minds*, Behavioral and
Brain Sciences 31(2). Phillips & Santos (2007), *Evidence for kind
representations in the absence of language: Experiments with rhesus monkeys
(Macaca mulatta)*, Cognition 102(3). Smirnova, Zorina, Obozova & Wasserman
(2015), *Crows spontaneously exhibit analogical reasoning*, Current Biology
25(2). Thompson, Oden & Boysen (1997), *Language-naive chimpanzees (Pan
troglodytes) judge relations between relations in a conceptual
matching-to-sample task*, Journal of Experimental Psychology: Animal Behavior
Processes 23(1).

## Frame-Relative Truth

WikiOracle evaluates facts relative to **epistemic frames** defined by
authorities and priors:

```
fact = (proposition, frame, truth_value)
```

Different frames may legitimately assign different truth values:

| Frame | Earth age |
| --- | --- |
| Biblical literalist | ~6000 years |
| Geological science | ~4.5 billion years |

Both recorded simultaneously without contradiction; truth is **frame-indexed**.

## Quaternary Truth and the Catuskoti

WikiOracle's truth analysis encodes Nagarjuna's tetralemma (*catuskoti*),
per *Mulamadhyamakakarika*. Writing affirmation and negation as independent
poles $[a_P, a_N]$:

| State | Sanskrit | $[a_P, a_N]$ | WikiOracle reading |
| --- | --- | --- | --- |
| True | *asti* | `[1, 0]` | affirmed |
| False | *nasti* | `[0, 1]` | negated |
| Both | *ubhaya* | `[1, 1]` | affirmed and negated: within one reading, a heterogeneous whole; across sources, dissonance |
| Neither (unknown) | *anubhaya* | `[0, 0]` | neither affirmed nor negated |

Operations are 4-valued, respecting De Morgan under pole-swap negation
$\neg[a_P, a_N] = [a_N, a_P]$:

- Conjunction: $[\min(a_P, b_P), \max(a_N, b_N)]$ (truth-min, falsity-max)
- Disjunction: $[\max(a_P, b_P), \min(a_N, b_N)]$

> Implementation note: evidence about a concept is never netted to one signed
> value, since a signed value cannot tell *both* from *neither*. It is the
> pair $(c^+, c^-) \in [0, 1]^2$, carried in two lanes through the field and
> kept on a stored relation (`truth_plus`, `truth_minus`). A stored idea keeps
> one signed trust, so an idea with evidence on both lanes is written as two
> rows, one on each lane. The four corners are
> derived when read, and they overlap: $t = \min(c^+, 1 - c^-)$,
> $f = \min(c^-, 1 - c^+)$, $both = \min(c^+, c^-)$,
> $neither = \min(1 - c^+, 1 - c^-)$ (`ConceptEvidence.corners`).
> `intersection` and `union` take the pole-wise minimum and
> maximum above, `not` exchanges the poles (`NotLayer`), and `non` withholds
> both (`NonLayer`). The four-valued analysis of stored truths is in
> `TruthLayer` (`tetralemma_balance_penalty`, `consistency`,
> `suggest_clarifications`).

The *Both* corner is conflated neither with *indeterminate* nor with
feeling. Truth is defined over existence: a predicate holds of a thing when
the thing's region lies in the predicate's region. A thing has parts, and its
parts may differ: a soccer ball is black and white, so "the ball is black" is
*both*. A truth system with one value per predicate forces every object to
take exactly one value under it, which is to be a symbol rather than a thing
with parts; Whitehead's objection to the substance-quality conception makes
this point, and Simons (*Parts*, 1987) puts mereology before predicate logic
for the same reason. *Both* is therefore a value the system must state and
keep. It is not a contradiction. A contradiction is two sources asserting
incompatible truths of the same part, held across rows with each source's
trust, which `TruthLayer` reports among stored truths (`consistency`,
`suggest_clarifications`) and can penalize where contradiction is not allowed
(`allowContradiction`, `tetralemma_balance_penalty`); *both* is one source
seeing a heterogeneous whole, held inside one reading.

Feelings (*vedana*) continue to occupy the *Neither* position semantically
--- pre-conceptual, outside propositional truth --- but are distinguishable
from *unknown* concepts by carrying no codebook commitment.

When multiple frames are considered simultaneously, *Both* emerges naturally
as frame disagreement.

## Negation and Logical Operators

Buddhist logic distinguishes two types of negation:

| Type | Sanskrit | Meaning |
| --- | --- | --- |
| Affirming negation | *paryudasa* | negation implying an alternative predicate |
| Non-affirming negation | *prasajya-pratisedha* | pure removal of a predicate |

WikiOracle's operators map to Dharmakirti's theory of inference:

| Operator | Buddhist | Sanskrit |
| --- | --- | --- |
| `not` (`NotLayer`) | affirming negation / implies the opposite | *paryudasa* |
| `non` (`NonLayer`) | non-affirming negation / pure removal | *prasajya-pratisedha* |
| `intersection` (`IntersectionLayer`) | positive concomitance / co-presence | *anvaya* |
| `union` (`UnionLayer`) | negative concomitance / co-absence | *vyatireka* |

> Implementation note: these are **grammar operators** --- rule
> names in `data/complete.grammar` dispatched to the layer classes in
> `bin/Language.py` --- not markup. The corpus format is plain text; no
> `<not>` / `<non>` / `<and>` / `<or>` XML tags are parsed anywhere.

All operators are instances of **logical pervasion** (*vyapti*) --- the
necessary connection between reason and conclusion grounding valid inference.

`non(a)` interprets as: *the conceptual commitment to a is removed*. This
produces **epistemic openness** rather than contradiction. Valid cognitions
deepen stable conceptual attractors; false cognitions weaken them, producing
a truth-weighted energy landscape similar to a Hopfield memory.

The two negations also sort the two faculties (2026-09-20; in this form since
2026-10-19). `non` needs no sign and is how **attention** works: the
non-object is removed and nothing is put in its place, so attention needs no
prediction. **Expectation** acts on the signal in the same non-affirming way:
it is a gain that dims what was predicted, withholding signal without
asserting its contrary. `not` lives only in the against lane and in thought.
A perfect prediction therefore does not leave nothing conceived; it leaves
nothing *new*. A fully expected cat arrives twice, as the prime before it
appears and as content dimmed toward the gain's floor, and is seen as an
expectation confirmed. See
[Expectation as a Gain; Attention as Exclusion](#expectation-as-a-gain-attention-as-exclusion).

### The two negations on a modifier: not-heavy and non-heavy (Alec, 2026-10-15)

*A not-heavy paper weight* is a paper weight that is not heavy, and probably
one that is light: affirming negation puts evidence **against** heavy on the
weight dimension, which on a bipolar coordinate is evidence for light. The
row says something about weight.

*A non-heavy paper weight* sends to zero every aspect of the paper weight
that bears on weight, positively or negatively: a magnetic paper weight,
say, about whose weight we have no information — although a paper weight
would typically be heavy. The row says nothing about weight.

That parenthesis is the kind's prior, and it is what still distinguishes
*a paper weight* from *a non-heavy paper weight* when both rows carry zero
evidence on weight: for the plain one the prior is live and expectation
would fill the dimension with *heavy*; for the non-heavy one the sentence
has **withheld** that dimension and the prior must not fill it. So `non`
acts on expectation as much as on evidence: it clears both lanes *and*
blocks the prior on that dimension. The block is a per-dimension "withheld"
mark beside the two lanes. It is the trace that lets the inverse re-emit
*non-heavy* (the row differs from a plain paper weight exactly there), it
is what the forward discard charge should count as retained rather than
discarded, and it is what expectation's
prior must respect: that dimension gets neither a prime nor attenuation.
Nothing is expected there, which is not the same as expecting zero.

`non` applies to **modifiers only**: applied to the noun it erases the
thing entirely, the degenerate reading the compose policy chose when `non`
was free (`cat -> non` leaves no cat). Which position `non` takes is learned
from exposure: the words that fill an operand position form that position's
class ([Language](Language.md), "Learned argument concepts"), so the corpus
must offer negated modifiers.

## Truth Lattice

| State | Interpretation | Examples |
| --- | --- | --- |
| True (*asti*) | affirmed in frame | `<truth text="..." trust="+0.9"/>` (an XML `<truthSet>` row) |
| False (*nasti*) | rejected in frame | `<truth text="..." trust="-0.9"/>` |
| Both (*ubhaya*) | disagreement across frames | frame-indexed contradiction (what `TruthLayer.consistency` flags) |
| Neither (*anubhaya*) | outside truth lattice | feeling --- excluded from training by design intent (see the implementation note below) |

## Feelings, Vedana, and the "Neither" Position

Feelings occupy the *neither* position. They are not truth-evaluable
propositions --- they are **direct perception** (*pratyaksa*), specifically
**self-awareness** (*svasamvedana*): the reflexive presence of experiential
content.

**Vedana** (feeling-tone) arises from contact (*sparsa*) --- the meeting of
sense organ, sense object, and consciousness. Pre-conceptual and
non-linguistic.

**Where feeling would be located (Alec, 2026-12-14).** No claim is made
that the model, or any machine, feels: that cannot be shown either way.
The claim is conditional. If a machine mind feels, the sensible place to
locate its feeling-tone is the trace a percept takes at the moment of
contact, which in the model is `.state`
([Glossary](Glossary.md#attention)): the two lanes stamped on a percept
when it meets the observer, at the look, recording how far the concepts
then active use it as evidence for and as evidence against.

| Lanes of `.state` | Feeling-tone it would be |
| --- | --- |
| For alone (sought) | *sukha*, pleasant |
| Against alone (avoided) | *duhkha*, unpleasant |
| Both | neutral |
| Neither | none: perception is closed and there is no contact |

The reading rests on one thesis: at this level the consonance or
dissonance of a mind at its interface with reality is both evidential and
hedonic. Freedom at the physical level, love at the emotional level and
truth at the cognitive level arise from a common condition. The direction
is a cycle: attention seeks, what it finds stamps the percept, and the
stamp conditions the attention that follows. Similar apertures exist,
unlabelled, in large language models.

Two things are left open. The glossary calls both lanes together
"conflict"; whether every such case is neutral, or only a weak one, is not
settled. And "neither" in the table above is a closed lane, which is not
the *neither* corner of the tetralemma that this section's title names.

In WikiOracle (design intent):
- Feelings are to be **excluded from model training**.
- Feelings are to be **excluded from TruthSets** --- they carry no epistemic
  weight.
- Canonical examples: poetry, greetings, hedged claims, subjective expressions.

This preserves the tetralemma without logical explosion.

> Implementation note: the exclusion above is stated design intent, not
> implemented machinery. No `<feeling>` tag exists, and there is no
> feeling-specific training or TruthSet filter; the `<truthSet>` and trust
> machinery is generic over truth texts. The stored trust sign is not a
> feeling channel (next subsection).

Feeling has a carrier of its own: a continuous value read beside the
discrete words. Alec (2026-11-11): "so feelings are continuous, concepts are
discrete, and we have a better model of nonconceptual knowing: continuity."
The value is the continuous feeling that corresponds to the discrete
boundaries symbolic discrimination establishes. An intensity is a value from
0 to 1; a number n that is not one is charted onto 0..1 before it is read, as
g/(1+g), with g = ln(1+n): zero at absence, and one only in the limit. The
felt value is categorized against perceptual parts and wholes whose codes
are values, knit at basic percepts, and a word's concept over it is an
order-zero concept that collects those basic percepts, so its bounds are
read from what it collects and no separate table of intervals is kept
([Spaces](Spaces.md#percept-level-sets)). The operations on values are part,
least and greatest; others are [future work](FutureWork.md). Zero is an
absence that is inferred, not a perceived interval. Asked "what is this?" of
a felt value with no object named, the model runs `interpret` backwards: it
reads the class the value falls in, then that class's word.

### Trust-sign as hedonic tone --- luminosity as joy

*Corrected (Alec, 2026-12-14): this subsection first read the trust sign
as vedana. That reading is withdrawn. Vedana arises at contact and would be
located at `.state`
([above](#feelings-vedana-and-the-neither-position)); a stored trust value
is a signed judgement on something said, held in memory.*

The same $\pm$1 scalar the Truth Lattice reads epistemically (*asti* / *nasti*)
can also be read as a valuation: the sign of a stored truth's trust value
in long-term memory is whether it is welcome ($+1$) or unwelcome ($-1$).
One number, two readings; which is in force is a matter of
attention, not storage.

Under the second reading, **luminosity** --- the catuskoti coverage of a region
of the lattice (how fully its four corners are determined) --- reads as **joy**
rather than truth: illumination weighted by trust-sign measures how *welcome* the
determined content is, not merely how *settled* it is. The epistemic and
contemplative luminosities coincide in magnitude and differ only in the
sign-weighting.

## Rehearsing a possible action

Consider a cup beside a full jug. The relation *beside* can guide
Attention without visualizing either object. An open look might show
the rim and leave the handle hidden. Cognition can entertain a handle
on the far side. The expected handle remains an implication. An
independent look can confirm it or reveal that it is broken.

**Proposed planning experiment.** Suppose I turn the cup. Apply a learned
turning relation to a copy of the situation. Ask `imagine()` to render
the resulting handle position. If its sweep intersects the jug, consider
moving the jug first. Compare the alternatives before acting.

```text
Observed cup and jug → committed situation → choose where to look
                             ↓ suppose a turn
                       imagined handle arc → examine clearance
                             ↓ alternative
                       suppose moving the jug → examine again
```

Keep the hypothetical movement and its consequences together. Returning
to the original scene must leave the jug in its observed position.
Learning an implication of a supposition differs from learning that the
event occurred. Test the latter against a fresh observation. The
[registered loop](ModelLoop.md#registered-rounds) supplies a delay and
[the sensory field](ExpectationRetention.md#which-expectation-is-being-tested)
preserves sources. Neither capability by itself demonstrates a planner
or requires continuous prediction of the next stimulus.

## Expectation as a Gain; Attention as Exclusion

In the first formulation, of 2026-09-20, the expected idea was to
be held as a sign-reversed image and added to what was composed, so that a
perfect prediction left nothing conceived. Since 2026-10-19 expectation is a
gain. What arrives is multiplied by a factor in $[0, 1]$ that dims what was
predicted toward a floor and passes whole what was not: $c = m \odot a \odot o$
for attention's gain $m$, expectation's gain $a$ and the arriving signal $o$.
The difference between the arrival and the prediction is kept beside the
content in two lanes, excess and omission; it alone trains the predictor and
measures surprise. The expected activation also primes selection and never
adds content. The mechanism is in [Expectation](ExpectationRetention.md); this
section records what the two faculties mean and what they answer to.

**Expectation is not prediction** (Alec, 2026-11-17): "it is not prediction,
just an aid to understanding and missing data". The model learns by
reconstructing its input, not by forecasting what comes next, and its
expectation works on percepts and on the conceptual field, where it fills in
what was not seen; nothing estimates the next sentence, and nothing is given a
whole sentence or an idea to expect from. Where one point is wanted, as an
expected idea, it is read from the expected field. Nor is it evidence: it "is not counted
as evidence, it is just removing some of the burden from later layers"
(Alec, 2026-11-19).

**The point is a key** (Alec's question, 2026-11-17: does a mind hold an idea,
"a dynamic point in conceptual space", beside the formula and the field?).
The evidence for one point standing for a sentence's meaning is thin. What is
decoded of sentences from brain activity is mostly their words' content
(Pereira et al. 2018; Kauf et al. 2024), which is a field. Memory keeps the
meaning of a passage better than its wording (Sachs 1967), but that is not
one vector either. Judged likeness is described by common and distinctive
features and need not be symmetric (Tversky 1977), an overlap of fields and
not a distance between points. A compact code that only addresses has support
as an index (Teyler & DiScenna 1986). So the model keeps a point for what it
makes cheap: it addresses a kept row, stimulates the concepts it covers, and
is compared with another in one product. What is kept and reasoned on is the
formula and the field.

Two of Alec's statements of 2026-09-20 still fix the roles. The first is that
expectation is applied around the object and not to it:

> The object appears to the mind as the negation of the non-object. So we
> apply expectation to everything but the object of observation, which allows
> it to (for example) be recognized more quickly.

The second is that the exclusion by which an object appears, opposite from
non-pot, is a non-affirming negation, so attention does not need a full
prediction in order to focus.

### Perception carries no negation

A percept is a presence in `[0, 1]`
([Spaces](Spaces.md#percept-geometry-positive-unit-hypercube)): "one-sided;
its opposite is the complement `1-x`, not the signed negation `-x`". The cube
has a complement and no additive inverse, so nothing can be cancelled in
perception. A concept is different. At every order it has two positively
valued symbols, carried in independent for and against lanes, and negation
exchanges the lanes (Alec, 2026-09-28: "concepts of any order can be
negated"). No difference or sign is formed, so *both* keeps both witnesses and
never cancels to *neither*.

Read against [the Gelug account above](#direct-perception-and-the-conceptual-overlay-gelug),
this is exact. The **first moment**, percepts arriving nameless, is out of
expectation's reach by construction: the percept path carries the whole
attended signal, and expectation scales only what is conceived of it.
Expectation belongs wholly to the **conceptual overlay**. The purity of
accepting the input is the purity of the first moment, and it is guaranteed by
the geometry, not by restraint.

It also sorts the two negations of
[the operators table](#negation-and-logical-operators) between the two
faculties and thought:

| | attention | expectation |
| --- | --- | --- |
| Acts on | which percepts and symbols are taken up | how much of an arrival is conceived |
| Needs a prediction | no | yes |
| Negation | `non` (*prasajya-pratisedha*): the non-object is not taken up | `non`: what was predicted is dimmed, and its contrary is not asserted |
| Failing to register | the unattended is not conceived: no trace, no absence (inattentional blindness) | the expected is dimmed: nothing new is conceived (habituation) |
| Omission | nothing: one does not miss what one was not looking for | the omission lane: what was predicted and did not arrive |

`not` (*paryudasa*), which affirms the opposite, belongs to neither faculty's
action on the signal. It lives in the against lane, where evidence against a
concept is recorded, and in thought, where an absence is concluded (below).

One can habituate only to what one can conceptualise: content that reaches no
concept has no prediction and is met in full every time.

### Eliminative and collective engagement

Gelug epistemology divides awarenesses by how they engage their objects. A
direct perceiver is a **collective engager** (*sgrub 'jug*): it engages its
object by the power of the thing, and everything that is of one substance
with the object appears to it together. A conceptual consciousness is an
**eliminative engager** (*sel 'jug*): it gets at its object by eliminating
what is not that object, and so never takes in all of the object's features.

The architecture has both, in the same places. Order-0 presence is engaged
collectively: all of it, nothing subtracted. Conception is eliminative twice
over: a code is already a projection, the nearest row with every other row
eliminated; and how much of an arrival is conceived depends on how far it
was from what was expected.

### Apoha: attention excludes, and needs no prediction

*Apoha* (*gzhan sel*, exclusion of the other) is Dignaga's and Dharmakirti's
account of how a concept can apply to many particulars without a real
universal: "cow" is whatever is not non-cow. The two statements
above apply it to attention, and the kind of negation decides what attention
needs. The exclusion by which an object appears — opposite from non-pot — is
**non-affirming**: it removes the non-object and puts nothing in its place.
It therefore needs no estimate of what the non-object *is*, only which thing
is the object.

- **Attention focuses without prediction.** One can attend in a wholly novel
  scene. What attention excludes is *not taken up*: not conceived, no trace,
  no absence. Where there is a prediction it only biases where attention
  opens: what primes attention, the chooser and retrieval is the field
  expectation gives, made at each look on the structure's own Pi, Not
  and Sigma, read detached, and it selects without adding anything.
- **Where there is also a prediction, it is applied to everything but the
  object.** The context is dimmed to the extent that it was expected, and
  the object of observation is conceived in full, expected or not. This is
  the one place the two faculties meet, and with no prediction it costs
  attention nothing.
- **Facilitation is reduced competition.** Serial thinking takes one thing at
  a time. With the non-object excluded, and dimmed where it was expected,
  the object has the greatest magnitude and wins without a contest.
  Expectation silences; attention is what makes the expected thing *easier*
  to see. They are different faculties, and the experimental literature that
  treats them as one reports a paradox (below). How soft the exclusion is
  decides whether an unexpected, unattended thing captures the mind or goes
  unseen.
- **Exclusion and selection are one act at a competitive readout.** A readout
  that depends only on relative score is unchanged by a shift common to all
  candidates, so lowering every non-object by `δ` selects exactly what
  raising the object by `δ` selects. A concept can therefore work by
  exclusion alone, with no positive universal standing behind it — the
  nominalist point of *apoha*, as arithmetic.
- **A question is an expectation with a hole in it.** Its bound roles are the
  context and its open role is the object of observation. Laid over a
  remembered frame, the bound roles are what was expected, and what stands
  out is the answer.

Intuition, `intuit`, has a Pi and Sigma of its own outside the
architecture: when thought calls it, its map gives the intuited field, which
the operator writes into knowing, marked as intuition, and carries up the
orders. It is not the expected field. Applying a stored implication is a
step of thought, `infer`, not of intuition
([Reasoning](Reasoning.md#system-1-two-networks-and-a-read-to-a-point)).

### Absence is inferred, never perceived

Dharmakirti counts **non-observation** (*anupalabdhi*) among the three kinds
of valid reason, and restricts it: only the non-observation of what is
*suitable to appear* (*drsyanupalabdhi*) establishes an absence; the
non-observation of what would not have appeared anyway establishes nothing
beyond the lack of a warrant to affirm.

The omission lane gives the same account. Nothing in the input says that the
dog did not bark. The sentence is silent, and the silence is informative only
against the expectation of a bark: what was predicted and did not arrive is
the omission. So:

- an absence is never composed from the input, only **concluded** in thought,
  as an inference; an omission is not an observed negative fact;
- it is licensed only where the thing **would have been observed**: the role
  was strongly expected and within the scope of what was read;
- evidence of zero in both lanes is **unknown, not absent**. A confirmed
  expectation and a thing never in play both leave no residual, and only the
  expectation in force at the time tells them apart; it is not stored as a
  row.

Negative facts therefore exist only against expectations, which is also the
psycholinguistic finding: a denial is natural only where the affirmative was
plausible (Wason 1965).

**Hallucination and imagery.** Expectation never adds to what is perceived, so
a hallucination cannot be a percept predicted into existence. It is a concept
conceived without perceptual evidence, an estimate taken for an observation.
Imagery and dreaming are the same path run on purpose: an expected idea
unfolded toward percepts by the generate walk. Top-down expectation has one
legitimate route into perception, attention: an expected concept can bias
where attention opens, as in biased competition, but attention only selects,
so misdirected attention yields mis-attended percepts, never invented ones.
Desire is held to the same limit.

### Negation needs a place (Alec, 2026-11-26)

> We cannot negate what does not exist unless we know exactly where it does
> not exist.

The section above says an absence is concluded and never perceived. This
says where the conclusion can be drawn. Alec, working out item 1.4's
positive evidence at order zero:

> If a digit shows up, should we say that it is not a letter? My feeling is
> that judgment should be made at the conceptual level: we do not perceive
> that it is "not a letter" directly. [...] I think this is inline with St
> Augustine: only from the absence of the letter are we able to infer it.

and, of how it can then be formed at all:

> I think we will have to infer it from location: a thing is not a letter
> if, at that thing's location, something is present which is not a letter.
> That might work, and it further makes sense: we cannot negate that which
> does not exist unless we know exactly where it does not exist.

Three things follow, each a property of the layers and none a rule added to
them.

- *Nothing cannot be negated.* An absent input's value is zero and so is
  its not-value, and a weight on the not-value of nothing is nothing. So no order of the hierarchy turns an unlit concept
  into its denial: silence about a letter never becomes "not a letter".
  This is the privation of Augustine in the model's terms: an absence has
  no being of its own to be read.
- *What is present can tell against.* Where a digit's percept is found, a
  concept of the letter may hold a weight on that percept's not-value. The
  letter's concept is then below zero there: "not a letter" at that place.
  The denial is carried, entirely, by something that is there.
- *So a denial is always somewhere.* The percept that tells against has a
  place, and the concept it tells against is read at that place. "Not a
  letter" is true of a place where something else stands. An empty place
  is neither a letter nor not a letter; it is the fourth corner, neither,
  of [the catuskoti](#quaternary-truth-and-the-catuskoti).

It agrees with Dharmakirti's restriction above from the other side. There,
an absence is licensed only where the thing would have been observed; here,
the place where it would have been observed must be occupied by something
else. The affirming negation, `not`, which implies an alternative
(*paryudasa*), is therefore the only one that can be learned from
perception alone, and its alternative is the located thing; `non`, the
pure removal, asserts nothing and needs no place
([the two negations](#negation-and-logical-operators)).

**"Nothing" is a first-order concept (Alec's theory, 2026-11-26; testable,
some day).**

> The word "nothing" is a first-order concept. It does not have any
> percept, so it is not "nothing seen at a particular space and time": such
> a message cannot be conveyed as a presence, that would be a causal ex
> nihilo. Rather, it is the negation of every zero-th order concept.

This settles what was first left open here. A percept of nothing is ruled
out: a presence caused by no thing would be something from nothing. And
"nothing" is no order-zero concept, since at order zero a concept is told
against only by something present (above, and the spoon and the fork
below). It first exists one order up, where a concept reads the concepts of
order zero, as the denial of every one of them,
which is why it is "defined only via relative truth, not absolute" (Alec,
the same day): it is said wholly by way of the things it denies and has no
content of its own, like a hole, which is defined only by what is around
it. What a test of it has to show, when one is built: as the layers stand,
a weight on the not-value of a concept with no evidence gives nothing, so a
concept made only of such denials is unlit where no thing is found; the test is whether
"nothing" is read there all the same, and by what.

What it rules out is the complement taken as a percept: reading "outside
this whole" off a property's wire as one less its value, with nothing
positive behind it. Perceptual space stays the positive cube
([Perception carries no negation](#perception-carries-no-negation)), and
what tells against a concept is learned in its Sigma.

### The spoon and the fork: ultimate and relative nature (Alec, 2026-11-26)

> If the spoon is present at a place, the fork is absent. So the sigma of
> the fork event has a negative weight on spoon. That means that the spoon
> sighting is a not-fork sighting. But the essence of the spoon is its
> ultimate nature, experienced by its perceptual content. The relative
> nature of the spoon is defined in terms of it being not a fork, but we do
> not ever have a counterfactual in the sense of a missing ultimate nature,
> or a concept of a not-fork (at order zero): we get only the presence of
> the ultimate nature of the spoon (which has also its relative nature).

In the layers: the spoon's percept is found at a place, and that is all
perception gives. The fork's concept holds a weight on that percept's
not-value, so at that place the fork's concept is read against. There is one
event, the spoon's presence, and it is read twice: as the spoon, by its own
content, and as telling against the fork, by a weight in another concept's
Sigma. No row at order zero is "not-fork", nothing is perceived as missing,
and no percept stands for what did not come. The fork's concept below zero
there is an inferred absence; a concept of not-fork, the fork's concept
denied as a thing, first stands above order zero. A weight on a not-value
at order zero is one percept, present at a place, telling against a concept at
that place.

Shantideva opens the ninth chapter of the *Bodhicaryavatara* with the two
truths (9.2): there are the relative and the ultimate; the ultimate is not
within the reach of the intellect, and the intellect is what is called
relative. Everything has both. Read here, the spoon's ultimate nature is met
without a concept, in the positive cube of percepts, where nothing is
denied; its relative nature is everything said of it by way of something
else, and it lives in the weights of the concepts, those on not-values among them. Being not a fork
is of the second kind. The model keeps the two apart in the same way and
for the same reason: what is met is never a counterfactual.

Near the chapter's end (9.139; the number varies by edition) he gives the
other half, that a denial has no footing of its own: without depending on
the thing imputed, its negation cannot be grasped, so the negation is no
more real than what it negates. That is the section above, that nothing is
denied except by way of something present; and it is why "not-fork" can
only be relative. One caution: for Shantideva the ultimate is the emptiness
of the spoon too, not its perceptual content, so "ultimate nature" in
Alec's words is nearer the particular that perception meets
(*svalaksana*, [above](#valid-cognition-in-dharmakirti)) than the
Madhyamaka's ultimate. What carries over is the structure: two natures of
one thing, and a relative one that depends on what is other than it.

Dogen says it of firewood and ash in the *Genjokoan*. Firewood becomes ash
and does not become firewood again, yet ash is not to be taken as after and
firewood as before: each "abides in its own Dharma-position", complete, with
its before and after. So the spoon is wholly the spoon at its place. It is
not a fork that failed to appear, and the fork's absence is no part of
what is there.

Earlier in the same fascicle, of seeing forms and hearing sounds with the
whole body and mind: it is not like a thing and its image in a mirror, or
the moon and its image in water; "when one side is illuminated, the other
side is dark" (Tanahashi's rendering; the line is among Dogen's most
disputed, read by some as the incompleteness of any one view and by others
as all things merged in the one that is met). Either way it is the spoon
and the fork. Perception is not a reflection that holds both a thing and
its other; what is met is lit, and what is not met is not lit against, it
is dark. The fork at the spoon's place is not seen to be absent. No percept
of it is lit, and only its concept, by a weight learned on the spoon's
not-value, is read against there: "not a fork" is inferred, never seen.

### Three values at order zero: privation and the three natures (Alec, 2026-11-30)

A concept of order zero sums its weights on the percepts present. A percept
is a presence in `[0, 1]` and has nothing against it; the Not gives the
Sigma its value and its not-value, the value with its sign changed, and a
weight, always at zero or above, is on one or the other. So what is perceived bears on the concept in three ways and
no fourth:

| Sum on what is present (weights on values less weights on not-values) | What it says |
| --- | --- |
| above zero | perceived: percepts are present that tell for it |
| zero | nothing bearing on it was perceived |
| below zero | percepts are present that tell against it |

Alec, on the last row:

> a -1 from a signed sigma at basic level [...] does not allow the presence
> of an imaginary, as would a higher-level negation.

The concept's own value runs from -1 to 1, and it goes below zero only
where what is present tells against it: an inferred absence, which holds no
idea to be not so. A weight on a not-value can only take away, and only
where a percept stands. Nothing at order zero is lit by an absence. Above
order zero a concept reads the symbols of other concepts, and a weight on
the not-value of a symbol whose value is itself below zero lights its reader, so a concept can be lit by the
denial of another with no percept behind it. That is the first place
something can be present to the mind that perception did not give.

**Augustine's privation of the good.** In the *Enchiridion* (chapters 11 to
14, in J. F. Shaw's translation) evil has no nature of its own: "what is
that which we call evil but the absence of good?" (chapter 11). Chapter 13
draws the consequence: "A good ... which contains evil is a faulty or
imperfect good; and there can be no evil where there is no good." A concept
that something present tells against is such a good: it is a concept, with
its percepts, and lessened. And "Nothing, then, can be evil except something
which is good." Chapter 14
adds the asymmetry: "Good, however, can exist without evil." The table says
the same of the negative. The value 0 is the plain absence, a non-presence,
which has no being and carries nothing. What tells against is not an absence
either: it exists only as a weight on the not-value of something that is there, so
there is no against without a presence, as there is no privation without a
good to be deprived. Nothing is ever told against by its own not being
there. "We infer the absence of a thing by a negative weight on another
things presence, the thing itself has at most a non-presence, not an
asserted absence. This ties in a bit with non-affirming negation" (Alec,
2026-12-01).

**The three natures.** Alec maps Yogācāra's three natures onto the same
structure:

> imaginary as I just said, but absolute/relative as world-line-from-percepts
> vs definition-via-isomorphic-conceptual-space.

- *The imagined* (*parikalpita*) is what a negation above order zero allows:
  a concept lit with nothing present for it, and taken as a thing.
- *The dependent*, the relative (*paratantra*), is a thing's definition in
  conceptual space: what it is by way of the other concepts, in a space
  whose relations answer to the relations among things. The spoon as "not a
  fork" is of this kind ([above](#the-spoon-and-the-fork-ultimate-and-relative-nature-alec-2026-11-26)).
- *The perfected*, the absolute (*pariniṣpanna*), is the world-line as it
  comes from percepts: the presences at their places and times, in the
  positive cube, before any concept is read of them.

Vasubandhu's own formula is that the perfected is the dependent always
without the imagined (*Triṃśikā* 21). Alec reads it exactly:

> the ultimate (perfected) nature is the relative less the imaginary. So
> there is a relative structure over ultimate nature which does not involve
> negation, and that is the higher order without negation.

This looks at first to contradict the bullet above, and Dharmakīrti with
it. If the absolute is what percepts give, the particular met without a
concept, it cannot also be a kind of relative structure, which is
conceptual. The answer is in what the higher orders are once the denials
are taken out of them, every weight above order zero at or above zero. A
concept above order zero then reads only the values of the concepts below
it, never a denial, so its value is a function of the
presences alone and rises and falls with them: nothing is lit that the
percepts do not carry. Alec:

> According to modern network theory, the higher order is equivalent to a
> single layer, or representable within it, which would be true in our case
> only when negation was removed from higher orders.

The results he refers to are that layers composed without anything between
them are one layer, and that one layer of sufficient width can represent
what a deeper network computes (Cybenko 1989; Hornik, Stinchcombe and White
1989). The first is exact only for layers that are linear; the second is
representability, which is his "or representable within it". Either way the
higher orders without negation hold nothing that a single layer over the
percepts could not hold. So the relative less the imaginary is not a second
thing standing over the world-line from percepts. It is that world-line,
read in more than one step. The perfected as "the dependent without the
imagined" and the absolute as "what the percepts give" are then the same,
and the model's Erasmus variant, with no Not (`notScale` 0)
([Personalities](Personalities.md)), is the configuration in which it holds.

Where it still strains: for Vasubandhu the imagined is first the split of
grasper and grasped, which is wider than a concept lit by a denial.

**This relative is the conceptual relative only.**

> the deeper pratitya samutpada means that the world itself is a basis that
> is capable supporting the conceptual isomorphism. We can't say what it is
> beyond the words, but there is a true relative truth and a false relative
> truth which would not otherwise be sustained.

The dependence described above is of one concept on others, inside the
model. Dependent origination (*pratītyasamutpāda*) in the deeper sense is
not that. It is that the world is such that a conceptual space can be
isomorphic to it at all: its relations hold steadily enough for definitions
to answer to them. The model has no access to what that basis is apart from
the words and percepts through which it is met, and makes no claim about it.
What it can show is the consequence. Some definitions go on agreeing with
the percepts and some do not, and that difference could not persist if the
world gave no support to one over the other. This is the distinction later
Madhyamaka draws between true and false convention (*tathya-* and
*mithyā-saṃvṛti*). Jñānagarbha's *Satyadvayavibhaṅga* divides the
conventional by whether a thing can function as it appears; the stock
illustration is water and a mirage, which both appear and of which only one
wets. In the model the true relative is a definition the percepts keep
bearing out, and the false relative is one they do not, the imagined among
them.

### The soccer ball: a predicate may partly pervade its subject (Alec, 2026-12-01)

Is a soccer ball white or black? "It is both; in logic, the subject of a
predicate is always atomic, singular. In the logic we are developing, the
subject of a concept is mereological and composite (non-singular): so the
predicate may partially pervade its object." A logic whose subjects have no
parts must answer one or the other, and calls the two answers a
contradiction. A subject with parts can be white in some and black in
others, and both answers are true of it together.

This is what two contraries on one concept are for. A concept has a
positive pole and a contrary pole, each with its own evidence, and neither
is the negation of the other: "the negation of one is not the other (or at
least, the logic is richer if we allow that)". An exact complement is not
wanted, "becuase an exact complement would binarize the domain into evidence
for and evidence against." The operator Not() is a limitation that may be
applied to the two: "(1+(x1-x2))/2 for one channel, (1+(x2-x1))/2 for the
other would give us a less expressive logic that refuses to see things in
different ways." Applied, each channel is the other's complement and the
ball must be one colour or an even doubt; unapplied, it is both. The mind
with Not() is [Basis] and the mind without it is Erasmus
([Personalities](Personalities.md)). This is to be settled and built in item
1.35; the model as built holds one signed value for a concept.

### Silence, and speech without negation (Alec, 2026-11-30)

Two disciplines refrain from the imagined in different ways. One refrains
from symbolic thought and speech altogether: the mind stays with what is
met. The other speaks freely and refrains only from negation. In the
model's variants ([Personalities](Personalities.md)) the first is nearest
Animus, which has order zero and no symbols, and the second is Erasmus,
which keeps its higher orders and its speech with no Not (`notScale`
0). (Basho is a third thing: it thinks with the higher orders and
restricts only the grammar of what it says.)

By the argument above the two are equal in what they can hold: higher
orders without negation carry nothing that a single layer over the percepts
could not. Alec:

> while equivalent in complexity, the talking version yields a learning
> surface which is greater, and thus more teachable moments. So there is a
> risk of more cognitive obscurations going unnoticed in the silent version.

The difference is in where error can be found. A weight is corrected only
where what it produces is compared with something: with the percepts, in
the reconstruction, or with another speaker, in an answer. The silent mind
has the first comparison alone. The speaking mind has both, and each
sentence it says is one more statement that a percept or a teacher can
bear out or contradict. A mistaken weight that never reaches an output is
never contradicted, so it stays. That is the sense of an obscuration going
unnoticed: it is not that silence adds error, but that it removes the
occasions on which error would show. Speech without negation keeps those
occasions and still says nothing that the percepts do not carry.

The silent way has the opposite strength. Alec:

> quietism forces an operation that cannot be negative, insofar as it
> works, because there is no negation there (even though it might result in
> less wisdom).

The denial of a concept first stands above order zero, where a concept
reads other concepts, so a mind that stays at order zero has no place where
an idea could be denied. Its freedom from the imagined
is a fact of its structure and needs no restraint to keep. The speaking
mind's freedom is a restraint: its higher orders are there, and their
not-values are held at nothing by a setting, `notScale`, that could be raised. So the trade is between
a guarantee and a surface. Silence cannot go wrong in this one way and has
fewer occasions to be corrected in the others; speech without negation has
those occasions and has to keep refraining.

### Why haiku is scene description (Alec, 2026-11-30)

> Basho speaks in concrete sentences, so symbolic but always grounded at
> order 0 in intension. So Augustine (Erasmus?) also speaks in abstract
> relative truths.

The two speakers differ in what a spoken word may rest on. A word Basho
speaks rests on percepts: its concept is defined at order zero, by the
presences that light it, so what it means can be pointed at. A percept
always has a where and a when. A sentence made only of such concepts is
therefore a set of presences at places and times, which is a scene, a
piece of the world-line. What Basho does not speak is a relation between
concepts. "Is a" and "has the property" are Sigmas above order zero, where
one concept is defined by way of others; its grammar has no sentence for
them. It has nouns and verbs, which unite in a sentence of order zero, an
event at a place and time; a relation over concepts above order zero does
not reduce to order zero, and its grammar cannot state one. It can say that a thing is there and cannot say what kind of thing
it is.

The conventions of the form answer to this one by one.

| Haiku | In the model |
| --- | --- |
| the season word (*kigo*) | the `.when` |
| the concrete image | a concept lit by percepts at a `.where` |
| the cut (*kireji*): two images side by side with no stated link | no relation is spoken; the listener's priming supplies it |
| Shiki's sketch from life (*shasei*) | the poem is the scene |

"Old pond, a frog jumps in, the sound of water" is three presences in
their order. "A frog is an amphibian" is a sentence of the other speaker:
true, relative, and nowhere in particular. Erasmus says both kinds, since
every relation it speaks is borne out by percepts and none is a denial.

### Mathematics without negation (Alec, 2026-11-30)

Asked whether the speaker without negation "allow[s] maths, or is that
necessarily the imaginary", the answer divides mathematics along denial
above order zero.

What needs no denial is a true relative truth. Counting, the numbers from
one, sums, products, "more than" and equations are all of this kind:
"three" is the class of the triples, a Sigma over collections, and the
percepts go on bearing it out. Logic knows the fragment as positive logic,
which has "and", "or" and "there is" and no "not".

What needs a denial above order zero is the imagined in the sense of
[the three natures](#three-values-at-order-zero-privation-and-the-three-natures-alec-2026-11-30):
a concept lit with nothing present for it.

- Zero: "nothing" is the denial of every concept of order zero
  ([above](#negation-needs-a-place-alec-2026-11-26)).
- A number below nothing: a quantity with no collection to be the quantity
  of.
- "Is not equal to", the complement of a set, and any proof from a
  contradiction, the classical proof that the square root of two is no
  ratio among them.
- A completed infinity. "And one more" is always a presence; the whole of
  the numbers is met nowhere.

The history of the subject drew the same line. Greek arithmetic had no zero
and no number below it; the algebraists of the sixteenth century called
such roots fictitious, and Descartes called them false and named the
imaginary numbers.

This imagined is not the false relative. A debt is borne out by the
payment that ends it, so a number below nothing is an imagined thing that
the percepts keep bearing out at one remove. Mathematics is where the
imagined does its best work, and the model can admit as much of it as a
task needs, since denial above order zero has a scale
([Personalities](Personalities.md)).

### The language of feeling may be strictly positive (a possibility; Alec, 2026-11-30)

A feeling, like a percept, is a magnitude from nothing upward. If a
completed infinity and a number below nothing are met nowhere, and so are
the imagined, the same may hold of a feeling below nothing. Alec raises it
as a possibility to be flagged and not as settled:

> it may be that "i don't feel happy" does not mean that "I feel unhappy":
> the second corresponds to a negative perception. [...] our language can
> be isomorphic to reality in virtue of talking only in positive terms as
> well as thinking only in positive terms, and while both are to some
> degree relative truth and in this way indiscernable, one read has a
> straightforward interpretation at the implementation layer.

The two sentences are implemented differently. Which one a speaker means
"runs into 'is unhappy a pain or a negation of a pleasure?': the first is
absolute, the second is relative, and to some degree that should be encoded
in the words (except that human language has become confuzzled)" (Alec,
2026-12-01).

- *I don't feel happy* is a happiness told against. Happiness is a
  concept of order zero, and what takes it below zero is something that is
  there: a present feeling that tells against it. It needs no order above
  the basic: an inferred absence, not an asserted one (that the sentence
  means this and not a denial of the idea is the editor's reading).
- *I feel unhappy*, read as happiness asserted below nothing with nothing
  present that tells against it, asserts a presence
  that perception cannot give. There is no percept for it. It can only be
  a concept lit by a denial with nothing present, which is the imagined,
  and needs the orders above.

So Animus, "if they could talk", "would say only the first (for them, the
second is imaginary)". A mind with the higher orders can say both and
cannot tell from the words alone which it means, since both are relative
truths and are borne out by the same occasions. The difference is in what
is lit, and can be read in the model where it cannot be heard in the
speech.

Two things from outside bear on it, both cited from memory. Logic keeps
the two apart as the contradictory and the contrary: *not happy* leaves
room for neither, *unhappy* does not, and ordinary speech slides from the
first to the second (Horn, *A Natural History of Negation*). And in the
psychology of affect, pleasant and unpleasant feeling are argued to be two
separate magnitudes, each from nothing upward, and not the two ends of one
scale (Cacioppo and Berntson 1994; Watson and Tellegen 1985; against the
single scale of Russell and Carroll 1999). On that view what is called
unhappiness, when it is felt, is a positive amount of another feeling, and
its honest name is that feeling's own: *I feel sad* is a presence, where
*I feel unhappy* is a happiness denied and then taken for a thing.

#### Valence is not sign

Two axes are easily taken for one, and the model keeps them apart.

| Axis | Its two ends | Where it lives | Range |
|---|---|---|---|
| Valence | painful, pleasant | two feelings, each a percept | each from nothing upward |
| Sign | for, against | a concept's value, at every order | −1 to 1 |

Pain is not pleasure below nothing. It is a feeling of its own with its own
magnitude, and both can be present at once. For and against is a different
matter: it is the sign of a concept's value, and a concept of the basic
level goes below zero only where something present tells against it. Alec,
on what follows for a mind of the basic level alone:

> Animus could say "I feel sad", where sadness correspond to a positive
> feeling of pain. But they could not say "I see bad thing", because a
> thing is bad only in relation to a good thing? So percepts can be
> painful, but concepts cannot be negative?

So a percept can be painful, and a basic concept is negative only as an
inferred absence, never as a thing bad in itself (editor's reading of his
question in current terms). That gives *bad* two senses, which ordinary speech does not separate.

- *Bad* as painful. The thing is met together with a feeling of pain, and
  the concept of it comes to hold that feeling among its entries. This is a
  presence, learned by experience at order zero, and Animus has it: the
  burnt hand and the stove.
- *Bad* as the contrary of good. The thing is placed against a good one and
  told against it. This is a relation between two concepts, one read
  against the other, so it begins at order one. A mind without that order can
  suffer from a thing and avoid it and still not hold it to be a bad
  thing.

The second sense is the one that can be mistaken, since it is a relative
truth and answers to the comparison made. The first cannot be mistaken in
the same way: the pain was felt or it was not.

The trust value of a record in long-term memory, read as welcome or
unwelcome ([Trust-sign as hedonic tone](#trust-sign-as-hedonic-tone-----luminosity-as-joy)),
is of the second kind (this placing is the editor's reading, not Alec's). It
is a signed judgement on something said, held explicitly, and is not a
felt magnitude.

### Identity is an expectation

> Identity has to be carried by expectation or prediction because (at least
> from a philosophical point of view) identity does not exist. (Alec,
> 2026-09-21)

"The lion runs. The lion is tired." Nothing in the second sentence says that
its lion is the first one, and on the view this document takes
([Implicit Existence and Svabhava](#implicit-existence-and-svabhava)) there is
no further fact that would: what persists is a continuum of moments, and "the
same lion" is imputed upon it. Recognition, *this is that*, was for the
Buddhist epistemologists a conceptual cognition built on memory, not a
perception; Hume called the identity we ascribe to things and persons a
fiction of the imagination, produced by resemblance and causation among
successive perceptions.

So the architecture stores no identity as a fact about the world. What carries
the individual across the gap is a held expectation that something continues:
an open file in MTM, to which a later mention may be bound. The binding
(`bind`) is a scored judgment that may be withheld, with what was expected as
one of its terms beside content and form, and it records only that the mind
*took* the two as one. Empty the situation and the same words name only their
types. No word is wired to the choice, not *the* and not *it*: it is learned.

This is also how identity is found in people. Object permanence in infants is
*measured* as surprise when a hidden object fails to persist (Baillargeon
1987): it is an expectation before it is anything else. An object file keeps
an object's identity through changes of its features by continuity, not by
matching them (Kahneman, Treisman & Gibbs 1992). And the expectation is
strong enough to override the evidence: most people fail to notice that the
stranger they are talking to has been replaced by another person during a
brief interruption (Simons & Levin 1998).

Since the input cannot settle identity, it cannot correct it either. Its
consequences can. What is *said* of an individual is composed from the input
alone, so a prediction that leaned on a wrong identity fails on content, and
that surprise is what revises the imputation. Identity is the one place where
expectation is allowed into composition, and it is kept honest from
downstream.

### Beginner's mind

The objection to predictive processing here concerns what can count as
evidence. Experience may suggest a question and an intention may direct the
look. If the expectation also decides what is admitted, or how much weight
contrary evidence receives, the observation can partly confirm the very
assumption it was meant to examine. The opening pass therefore keeps both
evidence lanes answerable to what is present, even when the model has
already formed a confident expectation. A clear look can overturn it.

This opening rule holds at every gain setting. The gain discussion below
concerns how later, focussed processing can use expectation. The lamp
example gives the Buddhist motivation for keeping the act of looking
distinct from the evidence it yields. [Architecture](Architecture.md#why-open-attention-excludes-predictive-processing) · [Intention and the opening look](Buddhism.md#intention-and-the-opening-look)

At a gain of zero nothing is dimmed. Every arrival is conceived in full, as if
for the first time. That is a formal reading of **beginner's mind**
(*shoshin*). The world-model goes on learning: the predictor still forecasts
and still learns from its residual, and only its application to what is
conceived is suspended. The default gains are zero, so this is where the
model starts.

Two cautions keep the reading honest. Beginner's mind in this sense is **not
non-conceptual**: a code is still a projection, so conception remains an
eliminative engager; what is suspended is the *prior*, not the concept. And
it is **not free**: with nothing dimmed nothing stands out, so load rises.

**Learning has its own beginner's mind** (Alec, 2026-09-21). The gain acts
after composition and never bends what is composed toward the prediction, so
*comprehension* is honest at any gain. *Learning* is a separate matter. Where
a word's meaning settles depends on its context, and that context can be what
occurred or, in part, what was expected. In people it is both: anomalous
playing cards are seen, and reported, as the normal cards that were expected
(Bruner & Postman 1949), and evidence is assimilated to the belief it was
meant to test (Lord, Ross & Lepper 1979). With a share $w$ of the context
taken from the estimate, the step toward what occurred shrinks to $(1 - w)$
and the rest goes toward what was already believed; at $w = 1$ nothing new can
be learned. "We get perfect learning only when we drop our preconceived ideas
about the situation." The model places a meaning from what occurred alone,
$w = 0$, the unbiased learner; above zero is the human one. So the model can
conceive through its expectations and still learn without them, where a person
has one setting for both.

The contemplative literature's two families of attention regulation (Lutz et
al. 2008) fall on the two gains: **focused attention** holds one object of
observation and excludes the rest; **open monitoring** holds no object, lets
what arises arise, and lowers the gain of expectation.

### Desire, lack and feeling-tone

A **lack** is a conceived absence: what was expected and did not arrive, read
from the omission lane and concluded in thought. Valence read this way is
reference-dependent: disappointment is an expectation unmet, relief a threat
that did not arrive, and the same outcome is gain or loss according to what
was expected.

This separates lack from
[feeling-tone](#feelings-vedana-and-the-neither-position). *Vedana* arises
from contact and is pre-conceptual: it lives where there is no negation, so
there is pleasant, unpleasant and neutral sensation but **no lack in
sensation**. Lack is a product of the overlay, "preference and afflictive
projection" in the Gelug list above, and where nothing is expected it cannot
be formed. On this reading craving conditions suffering through a specific
mechanism: the standing expectation is what makes the world fall short.

Desire itself is kept apart from expectation. It is a separate desired or
hated signal that primes selection and learns only from the outcome, while
expectation acts against the arrival and learns only from its own residual.
Merging the two, treating a preference as a prior, creates a degenerate
optimum, the "dark room": a mind rewarded for conceiving little would seek
what it can predict, or stop looking. So residual credit may train how an
estimate is *formed* and never what is *observed or conceived*: not the gain,
not the object of observation, not reading attention.

Mood, as distinct from feeling-tone and from desire, is treated in
[Emotions](Emotions.md).

### Correspondences, and where they strain

The mechanisms of expectation and attention have close precedents:

- **The negative image is a known circuit, and here it is the residual.**
  Cerebellum-like structures in weakly electric fish learn, by anti-Hebbian
  plasticity, a negative image of the sensory consequences of the animal's own
  discharge; it is added to the input and cancels it, leaving what the world
  added (Bell 1981; Bell, Han & Sawtell 2008). It is the reafference principle
  (von Holst & Mittelstaedt 1950). In the model that difference is the
  residual, kept beside the content, which is scaled and never subtracted
  from.
- **Habituation, and its release.** Sokolov's (1963) neuronal model: a
  repeated stimulus builds a model, the response fades, and any mismatch —
  including an omission — brings it back.
- **Omission responses.** The omission of an expected sound evokes activity
  with the expected sound's signature (SanMiguel et al. 2013); dopamine
  neurons dip at the moment of an omitted reward (Schultz, Dayan & Montague
  1997).
- **Two lanes, two populations.** Firing rates cannot be negative, so signed
  prediction errors are carried by separate positive-error and negative-error
  populations (Keller & Mrsic-Flogel 2018), as the residual is carried in two
  lanes.
- **The dark room.** That a mind minimizing prediction error would seek what
  it can predict is a known objection to predictive processing, with a known
  answer (Friston, Thornton & Clark 2012); here the answer is the rule above,
  that residual credit never trains what is observed or conceived.
- **Attention reverses silencing.** Prediction silences unattended signals
  and attention reverses the effect (Kok, Rahnev et al. 2012); expectation and
  attention are distinct and routinely confounded (Summerfield & Egner 2009).
  The two gains reproduce that two-by-two, the better identification of an
  object in its expected scene (Palmer 1975), and inattentional blindness (Simons &
  Chabris 1999).
- **Pointer plus tag.** A scripted event is remembered as a pointer to the
  script plus tags for what was atypical; typical actions are falsely
  recognised and atypical ones kept (Graesser, Gordon & Sawyer 1979). In the
  model the script would be the learned expectation and the tags the rows
  that surprised it. As built it is not: nothing estimates a sentence, so a
  row starts at a default activity, and what goes unread is forgotten
  first.

Two findings that strained the first formulation fit the gain. Cortical gain
control is mostly divisive, not subtractive (Carandini & Heeger 2012), as the
gain is; and expectation also *sharpens* the representation of what was
expected (Kok, Jehee & de Lange 2012), which the prime supplies by biasing
selection toward it. Where it still strains: the electric-fish circuit
subtracts where the content path here scales; and the classic report that Zen
practitioners do not habituate (Kasamatsu & Hirai 1966) did not replicate
(Becker & Shapiro 1981), though habituation of startle is reduced with
intensive practice (Antonova, Chadwick & Kumari 2015).

> Scholarship hedge (recorded deliberately): this section states the
> project's working usage. The division of awarenesses into eliminative and
> collective engagers follows the Gelug presentation (Lati Rinbochay & Napper
> 1980; Klein 1986; Dreyfus 1997). Gelug textbooks divide exclusions three
> ways — objective, mental, and non-affirming-negative exclusions — and the
> secondary sources consulted (Berzin, below) class the *mental* exclusions,
> the categories through which conception works, as affirming negations. The
> project takes the exclusion by which attention isolates its object,
> opposite from non-pot, as non-affirming (Alec); which textbook category
> that answers to should be checked against Klein and Dreyfus before it is
> presented as exegesis. The readings of *anupalabdhi* (Kellner 2003), of
> beginner's mind, of craving and of recognition as conceptual are the
> project's own mappings onto the mechanism.

**References.** Antonova, Chadwick & Kumari (2015), *More meditation, less
habituation? The effect of mindfulness practice on the acoustic startle
reflex*, PLoS ONE 10(5). Becker & Shapiro (1981), *Physiological responses to
clicks during Zen, Yoga, and TM meditation*, Psychophysiology 18. Bell (1981),
*An efference copy which is modified by reafferent input*, Science 214. Bell,
Han & Sawtell (2008), *Cerebellum-like structures and their implications for
cerebellar function*, Annual Review of Neuroscience 31. Baillargeon (1987),
*Object permanence in 3½- and 4½-month-old infants*, Developmental Psychology
23. Bruner & Postman
(1949), *On the perception of incongruity: a paradigm*, Journal of
Personality 18. Berzin, *Negation
phenomena: implicative and non-implicative* and *Special features of the
Gelug tradition*, Study Buddhism (studybuddhism.com). Carandini & Heeger
(2012), *Normalization as a canonical neural computation*, Nature Reviews
Neuroscience 13. Dreyfus (1997), *Recognizing Reality: Dharmakirti's
Philosophy and Its Tibetan Interpretations*, SUNY. Friston, Thornton & Clark
(2012), *Free-energy minimization and the dark-room problem*, Frontiers in
Psychology 3. Hume (1739), *A Treatise
of Human Nature*, I.iv.6, "Of personal identity". Graesser, Gordon & Sawyer
(1979), *Recognition memory for typical and atypical actions in scripted
activities: tests of a script pointer + tag hypothesis*, Journal of Verbal
Learning and Verbal Behavior 18. Kahneman, Treisman & Gibbs (1992), *The
reviewing of object files: object-specific integration of information*,
Cognitive Psychology 24. Kasamatsu & Hirai (1966), *An
electroencephalographic study on the Zen meditation (Zazen)*, Folia
Psychiatrica et Neurologica Japonica 20. Kauf et al. (2024), *Lexical-semantic
content, not syntactic structure, is the main contributor to ANN-brain
similarity of fMRI responses in the language network*, Neurobiology of
Language 5(1). Keller & Mrsic-Flogel (2018),
*Predictive processing: a canonical cortical computation*, Neuron 100.
Kellner (2003), *Integrating
negative knowledge into pramana theory: the development of the
drsyanupalabdhi in Dharmakirti's earlier works*, Journal of Indian Philosophy
31. Klein (1986), *Knowledge and Liberation*, Snow Lion. Kok, Jehee & de
Lange (2012), *Less is more: expectation sharpens representations in the
primary visual cortex*, Neuron 75. Kok, Rahnev, Jehee, Lau & de Lange (2012),
*Attention reverses the effect of prediction in silencing sensory signals*,
Cerebral Cortex 22. Lati Rinbochay & Napper (1980), *Mind in Tibetan
Buddhism*, Snow Lion. Lutz, Slagter, Dunne & Davidson (2008), *Attention
regulation and monitoring in meditation*, Trends in Cognitive Sciences 12(4).
Palmer (1975), *The effects of contextual scenes on the identification of
objects*, Memory & Cognition 3. Pereira et al. (2018), *Toward a universal
decoder of linguistic meaning from brain activation*, Nature Communications
9. Lord, Ross & Lepper (1979), *Biased
assimilation and attitude polarization*, Journal of Personality and Social
Psychology 37(11). Sachs (1967), *Recognition memory for syntactic and
semantic aspects of connected discourse*, Perception & Psychophysics 2.
SanMiguel, Widmann, Bendixen, Trujillo-Barreto
& Schröger (2013), *Hearing silences: human auditory processing relies on
preactivation of sound-specific brain activity patterns*, Journal of
Neuroscience 33. Schultz, Dayan & Montague (1997), *A neural substrate of
prediction and reward*, Science 275. Siderits, Tillemans & Chakrabarti (eds.)
(2011), *Apoha: Buddhist Nominalism and Human Cognition*, Columbia. Simons &
Chabris (1999), *Gorillas in our midst: sustained inattentional blindness for
dynamic events*, Perception 28. Simons & Levin (1998), *Failure to detect
changes to people during a real-world interaction*, Psychonomic Bulletin &
Review 5. Sokolov (1963), *Perception and the
Conditioned Reflex*, Pergamon. Summerfield & Egner (2009), *Expectation (and
attention) in visual cognition*, Trends in Cognitive Sciences 13(9). Teyler &
DiScenna (1986), *The hippocampal memory indexing theory*, Behavioral
Neuroscience 100(2). Tversky (1977), *Features of similarity*, Psychological
Review 84(4). von Holst
& Mittelstaedt (1950), *Das Reafferenzprinzip*, Naturwissenschaften 37. Wason
(1965), *The contexts of plausible denial*, Journal of Verbal Learning and
Verbal Behavior 4.

### Learning is surprise, at every layer (2026-10-06)

The training loop's greedy path and its departures were first described as
exploit and explore. Alec's reframing: the greedy path is what the model
*expects of itself*; a departure is a question put to that expectation; the
cheapest complete path is what is conceived, written and answered from; and
what is learned at the choice is the surprise, the difference between what was
expected and what turned out better. Nothing in this is sampling for its own
sake. A departure is the model's own expectation being contradicted. A
sentence is read once: its departures are the draws of its own rounds, and
no second path is run beside it
([Architecture](Architecture.md#whole-paths-and-concept-episodes)).

The same reading runs through every level. Each level has its own predictor
and a local error against that level's own observation; the difference is
that level's surprise, and it trains only that predictor. Expectation never
completes a derivation of its own, so it is never free-running and never
compounds its own errors, and one wrong estimate at the top cannot become a
wrong expectation at every level below. This keeps predictive coding's error
at every level (Rao & Ballard 1999) without its descending prediction: no
level's expectation is derived from another's. It was already decided
(2026-09-20) that surprise is what is learned; this says where. A stored row
starts at a default activity when it is written, since no surprise of a
sentence is measured; each read raises it and each forgetting pass decays it,
and forgetting drops the least active rows, so what is never recalled is the
first thing forgotten.

The only sampled estimate anywhere is at the choice itself. The choice stays
discrete and the forward is always one derivation and one row, so the
structure of thought is never a mixture; only the gradient is.

## Where Is Context: Particulars, Universals and the Two Axes (2026-09-22)

*Orders as sets of symbols, membership by evidence, and the two ladders (forms and referents) are in [Orders](Orders.md), which extends this section.*

> We need to integrate the "same space and time" that creates wholes and
> parts, and the "substitution" that creates syntactic categories and parts
> of speech. I think we proceed by defining "where" in terms of context, or
> perhaps by using the location as embedded in conceptual space (which
> reflects previous embeddings). (Alec, 2026-09-22)

The rule, from
[Architecture](Architecture.md#decided-in-direction-a-concept-is-sigma-over-pi):
a percept has a `.where`, its span in the input; a concept has none, and its
where is its **context**, what else is present when it is. Then one rule has
two consequences. Things present at the *same time in different wheres* are
parts of one whole. Things present in the *same where at different times*
are alternatives, a category. A concept is a union, over occasions, of
conjunctions over what was present: sigma over pi. The code's location in
conceptual space is its where accumulated over occasions, so "codes by
distribution" is the second consequence learned over time. This section
records what that implies and which tenets it answers to.

### Particulars are now; universals are over time

The Buddhist epistemologists divide what can be known into the
**specifically characterized** (*svalakṣaṇa*, *rang-mtshan*) — the
particular, momentary, located, causally efficacious, and the object of
direct perception — and the **generally characterized** (*sāmānyalakṣaṇa*,
*spyi-mtshan*) — the universal, which is not perceived but constructed by
conception across moments, through memory
([above](#buddhist-epistemology)). The two axes are exactly this division,
with time as the hinge:

- A **whole** is a conjunction of what is present together, now, each part
  in its own where. It is a particular: this cat on this mat, once. Its
  presence is the conjunction of its parts' presences and its extent the
  union of their spans, which is what the perceptual towers compute.
- A **category** is a union over occasions of what has filled one where.
  It is a universal: whatever has stood in this context. It cannot be
  present in a single moment, because it is made of several. It is
  constructed, and it lives in memory — for words, in the accumulated
  location of the code.

The maxim (Alec, 2026-09-22): **what co-occurs is a necessary part of the
whole it forms; what substitutes is a sufficient part of the kind it
forms.** Necessary parts make a meronomy, sufficient parts a taxonomy, and
the hierarchy of concepts is a taxonomy of kinds, not a meronomy: wholes
are left to the grammar, whose ideas are conjunctions of co-present parts
with roles. A Pi makes things, by sameness, and a Sigma makes kinds, by
a list (Alec, 2026-11-20: "a basic percept or symbol is created implicitly by
PI or when nominated by MTM when recognizing that their constituents always
occur together. a concept is created implicitly by Sigma or when nominated by
MTM when recognizing that the objects form a kind"). "Mereology is part-whole
relation at the perceptual level which, when it occurs over symbols, becomes
a taxonomy (because the sigma fold makes the concepts abstract)" (Alec,
2026-11-20). So the mind perceives particulars and constructs universals,
and the construction is recollection: a category is what the mind has *witnessed*
in a place. That is Dharmakīrti's claim that universals are mental
constructions with no causal efficacy of their own, made by "excluding the
other" (below), and it is why a universal never appears to direct
perception, which takes only the particular.

### The paradigmatic set is the exclusion domain

Saussure's two axes are the same pair: the **syntagmatic**, what is
combined in the present chain, and the **paradigmatic**, what could have
stood in a position instead (Saussure 1916). Jakobson's two poles follow —
combination and contiguity, selection and similarity (Jakobson 1956). The
paradigmatic set of a position is the set of things that could have been
there. That is precisely the domain over which *apoha* operates: the
concept *cow* is what excludes the non-cows *at that place*, the
alternatives that the affirmation of *cow* rules out
([above](#expectation-as-a-gain-attention-as-exclusion)).
Substitution therefore gives the concept its contrast class, and
expectation gives that class its work: an expectation at a where is a
prediction over its paradigm, and what stands out is the departure from
it.

### A concept has no where of its own

All concepts are read in one attentive field. Occurrence brackets locate
that field, not individual concept identities. Precision belongs to location.
Symbolization retains an identity and pools its occurrences; union commutes
with pooling and intersection does not. This is why symbols can combine but
cannot be cut, as derived in [Architecture](Architecture.md#decided-in-direction-a-concept-is-sigma-over-pi).
Division returns to order 0; a higher kind unions symbolized cases.


Defining a concept's where as its context says that a concept has no
location intrinsically. Where it is, is what surrounds it — the meaning of
a word is its company (Firth 1957), a value in a system of differences with
no positive terms (Saussure 1916), a meaning only in the context of a
sentence (Frege 1884). This is dependent designation: the concept's place
is empty of own-being and is imputed from its relations
([Implicit Existence and Svabhava](#implicit-existence-and-svabhava)).
A concept's meaning carries only a relational position, placed by its
contexts at each kept close, which is the same statement in the
architecture's own terms.

The read of a sentence has further ties with Frege (Alec, 2026-11-17). Its
first stage builds the well-formed formula, the tree of the grammar's
operations over the sentence's words, before anything is referred to, as
Frege's concept-script has a form that does not depend on what its signs
stand for (Frege 1879). Its second stage, at the end of the read, evaluates
the formula on the objects the words refer to (`Comprehension.Evaluation`),
and the value is the idea. It takes each object when the whole sentence has
had its effect, which is the context principle again; and since it computes
from the objects alone, two words that name one object give that leaf one
value, as reference is compositional for Frege (1892). By analogy only, a
word's tie to its object, the two concepts reading each other, plays the
part of a sense; an operator of the tree is a function whose places objects fill (Frege
1891); and the idea's two lanes of evidence stand where Frege put a
sentence's truth value. The model's idea is not Frege's *Vorstellung*, the
subjective idea he kept out of logic.

### Identity across time is a one-member paradigm

The individual that persists — the lion that ran and is now tired — is a
union over moments at the same where with a single member: the same thing,
again. A universal is the same construction with many members: different
things, in the same place. Both are imputed over occasions; neither is
perceived in a moment
([Identity is an expectation](#identity-is-an-expectation)). The continuum
(*santāna*) that Buddhist thought imputes over momentary particulars is the
one-member case, and the taxonomy the many-member case, of one operation.

### The witness and the testimony

The rule applies to what the mind witnesses. Words and other percepts have
wheres the mind sees, so their wholes and their categories can be
discovered. Objects do not, until there is a video feed; their categories
must be accepted from language. That is the division of the sources of
valid cognition: **direct perception** (*pratyakṣa*) and **inference** over
it for the witnessed, and **testimony** (*āgama*, *āpta-vacana*) for the
unwitnessed, which Dharmakīrti reduces to inference about the speaker's
reliability ([above](#valid-cognition-in-dharmakirti)). The architecture
keeps that reduction: an asserted membership enters the same hierarchy as a
discovered one, but its trust is the source's and stays on the sentence's
row, never on the edge. A word's discovered categories reach its object
only through what language asserts about the object. Testimony is not a
weaker perception; it is the only way an unwitnessed thing gets a kind.

### Correspondences

- **Wholes from co-presence.** Cells that fire together wire together
  (Hebb 1949): the assembly is the conjunction of what was present at
  once. Gestalt grouping by proximity and common fate is the same axis in
  perception (Wertheimer 1923).
- **Categories from substitution.** Distributional structure (Harris
  1954); syntactic categories learned from the frames words share
  (Redington, Chater & Finch 1998; Mintz 2003); word meaning as the
  low-rank structure of contexts (Landauer & Dumais 1997). The grain of the
  context sets the grain of the category: a frame gives a part of speech, a
  predicate gives a sense.
- **Time as the axis of generality.** Abstraction as what survives across
  occasions is the exemplar model's sum over stored instances (Medin &
  Schaffer 1978), and Hume's account of a general idea as a particular
  idea annexed to a term that recalls its resembling fellows (Hume 1739,
  I.i.7).

> Scholarship hedge (recorded deliberately): the pairing of the two axes
> with the particular/universal division, and of the paradigmatic set with
> the domain of *apoha*, is the project's working usage; Dharmakīrti's
> account of universals as exclusions is standard (Dreyfus 1997; Siderits,
> Tillemans & Chakrabarti 2011), the alignment with Saussure is not.
> Jakobson's poles are cited for their content, not their aphasia
> evidence.

**References.** Firth (1957), *A synopsis of linguistic theory 1930–1955*,
in Studies in Linguistic Analysis, Blackwell. Frege (1879),
*Begriffsschrift*. Frege (1884), *Die Grundlagen der Arithmetik*, §62. Frege
(1891), *Funktion und Begriff*. Frege (1892), *Über Sinn und Bedeutung*,
Zeitschrift für Philosophie und philosophische Kritik 100. Harris (1954), *Distributional structure*, Word 10.
Hebb (1949), *The Organization of Behavior*, Wiley. Hume (1739), *A
Treatise of Human Nature*, I.i.7, "Of abstract ideas". Jakobson (1956),
*Two aspects of language and two types of aphasic disturbances*, in
Jakobson & Halle, Fundamentals of Language, Mouton. Landauer & Dumais
(1997), *A solution to Plato's problem: the latent semantic analysis
theory of acquisition, induction, and representation of knowledge*,
Psychological Review 104. Medin & Schaffer (1978),
*Context theory of classification learning*, Psychological Review 85.
Mintz (2003), *Frequent frames as a cue for grammatical categories in
child directed speech*, Cognition 90. Redington, Chater & Finch (1998),
*Distributional information: a powerful cue for acquiring syntactic
categories*, Cognitive Science 22. Saussure (1916), *Cours de linguistique
générale*, Part II, ch. V–VI. Wertheimer (1923), *Untersuchungen zur Lehre
von der Gestalt II*, Psychologische Forschung 4. Dreyfus (1997) and
Siderits, Tillemans & Chakrabarti (2011), as cited above.

## The Four Foundations of Mindfulness

Awareness must range over more than sense input. The four foundations of
mindfulness (*satipatthana*) name what attention can take as its object.
Each has a place in the model (Alec, 2026-12-14; an earlier table mapped
them onto four stores of
[global attention](Architecture.md#addressable-attention--the-typed-where)):

| Foundation | Sanskrit | In the model |
| --- | --- | --- |
| Body | *kaya* | the percepts: the input and the percept codebooks, proprioception among them |
| Feeling-tone | *vedana* | where it would be located if a machine feels: `.state`, the trace a percept takes at contact ([above](#feelings-vedana-and-the-neither-position)) |
| Mind | *citta* | the concepts active over the percepts |
| Mental objects | *dhamma* | the ideas held in medium-term memory (MTM) |

Proprioception is body because it is one modality of percepts: a record
of what attention last did and the marks it has made
([Attention](Attention.md#proprioceptions-rows)). Medium-term memory suits
mental objects in part: its temporary concepts and bindings arise, are
referred to and are swept away, while the lasting categories through which
*dhammas* are examined are the symbols and long-term memory. Without
content that can be held and addressed there is no fourth foundation ---
*dhammanupassana* (mindfulness of mental objects) needs an object to rest
on.

## Implicit Existence and Svabhava

WikiOracle's [grammar](Language.md) allows sentences without an explicit
verb phrase: $S \to NP$. The bare noun phrase "Fire!" carries an implicit
existential predicate. This has a philosophical cost.

Nagarjuna's *Mulamadhyamakakarika* argues that the fundamental error of
conceptual thought is attributing **svabhava** (inherent existence) to
phenomena. "Fire" without an explicit existential predicate appears to
stand on its own --- as if fire possessed permanent, independent self. This
is the reification that **sunyata** (emptiness) challenges.

| Concept | Sanskrit | Meaning |
| --- | --- | --- |
| Inherent existence | *svabhava* | mistaken belief in independent permanent things |
| No-self | *anatta* / *anatman* | nothing has a fixed independent self |
| Dependent origination | *pratityasamutpada* | things arise in dependence on causes |
| Emptiness | *sunyata* | phenomena are empty of inherent existence |

Making existence explicit --- "fire exists" --- restores existence as a
*relation* rather than an *attribute*. The design keeps it explicit:
`exist` is an operator of the grammar, and a sentence with no verb phrase
takes by default the verb phrase *occurs*, read for "exists"
([Two Differences](#two-differences-the-verb-across-time-the-modal-across-possibility-alec-2026-10-19)).
So even the bare "Fire!" is completed by an existential predicate: existence
is supplied as a relation, never presumed as an attribute.

## Shamatha Speech and Single-Pointedness

Dakpo Tashi Namgyel's requirement for single-pointedness models as a
restriction on what counts as one object in speech. A complete DNF specifies
all logical commitments about an object, but logical completeness alone is
not contemplative one-pointedness --- the parts must also remain a single
spatiotemporal field.

WikiOracle's Shamatha Speech target adds a contiguity condition to the DNF
object grammar:

- Every conjunction or disjunction may range over all active percepts.
- Merged parts must have connected `where()` support.
- Merged parts must have continuous or adjacent `when()` support.
- Disconnected supports are scattered aggregates, not one object.

Differs from serial speech. Serial follows a cursor through time. Shamatha
Speech sees the whole current percept field but only permits logical
composition that preserves a single object of attention.

## Psychological grounding (2026-09-16)

The architecture is meant to be human in its mechanism, not only in its
output: a mind we can read, and a model of our own. Each claim above has a
counterpart in the psychology of memory, language and belief. This section
records the counterparts that support the design, and then the places where
the design departs from what is known about people, so that each departure
is a stated choice or a stated gap rather than an accident.
[Architecture.md](Architecture.md#cognitive-grounding-dense-perceptual-vs-sparse-symbolic)
grounds the perceptual/symbolic split (complementary learning systems,
dual process, systematicity, grounded cognition, basic level); this section
covers memory, the two truths, expectation, testimony and feeling.

### Support

- **The two truths are two memory systems.** An *idea* (absolute truth, one
  fused point) is what text comprehension builds as the
  **situation model**, the integrated representation of one state of
  affairs that survives when the text's wording is gone (Zwaan & Radvansky
  1998); it is episodic in Tulving's sense, a particular. A *relation*
  (relative truth, a row of references) is **semantic memory**: general, structured,
  read by inference rather than by matching (Tulving 1972). Semantic memory
  is organised as a hierarchy over which properties are inherited
  (Collins & Quillian 1969), which is what the part rows between concept
  rows and the taxonomy index derived from them provide. LTM makes the
  split explicit: ideas in `LTM0`, relations in `LTM1`.
  The episodic side has slots of its own: a sentence keeps up to
  `episodicConcepts` concepts of the field it leaves, of every order, in
  slots beside its idea, and a recall by content matches against them and
  brings the best row back onto the STM stack. The slots belong to an idea: a sentence that only
  states a relation leaves the relation, the fact without the dated occasion
  of learning it, which is the difference Tulving (1972) draws. See
  [Architecture](Architecture.md#episodic-and-semantic-memory-in-the-two-systems).

- **Gist survives, form fades; meaning is stored fused.** Recognition
  memory for a sentence's wording is lost within a few seconds of hearing
  it while memory for its meaning persists (Sachs 1967); fuzzy-trace theory
  separates a durable gist trace from a fragile verbatim trace (Reyna &
  Brainerd 1995). Fusing an absolute sentence to one point puts the gist in
  memory; the grammar regenerates its wording, and no derivation persists
  beside that point. These findings motivate
  the distinction; they do not establish the model's generation accuracy.

- **Propositions embed by reference.** Text memory is a network of
  propositions in which an embedded proposition is an argument of the
  higher one, `SAY[he, P]`, and recall follows the propositional hierarchy
  (Kintsch & van Dijk 1978). This is the relative case: a clause that
  cannot fuse is referenced by row. Long-term working memory
  explains how experts hold far more than a span's worth of material by
  keeping **retrieval structures** in working memory that point into LTM
  (Ericsson & Kintsch 1995); a pushed row reference on the STM is a
  retrieval structure.

- **Attribution and content are separate traces.** People keep what was
  said while losing who said it (source monitoring: Johnson, Hashtroudi &
  Lindsay 1993), and a message from a discredited source gains force over
  time as the source memory decays faster than the content (the sleeper
  effect: Hovland & Weiss 1951; Kumkale & Albarracín 2004). Storing "he
  said P" as a relation over P's own row, rather than fusing the
  two, is the representation these effects require. Testimony reducing to
  inference from source reliability (Dharmakirti's *apta*, above) has its
  modern form in **epistemic vigilance** (Sperber et al. 2010): hearers
  calibrate belief to the source, not to the confidence the speaker
  expresses, which is the rule that a sentence never sets its own trust.

- **The open parallel pass and the serial reading are preattentive and
  attentive processing.** Feature-integration theory separates a parallel
  preattentive stage that registers features across the whole field from a
  serial attentive stage that binds them into objects one at a time
  (Treisman & Gelade 1980; Neisser 1967). The Gelug "first moment" that
  crosses the corpus callosum nameless, followed by the serial STM process
  that names, recognises and composes, is the same two-stage structure, and
  it says what the parallel stage may and may not do: carve, not name.

- **Working memory is small and serial composition is chunked.** The focus
  of attention holds about four items (Cowan 2001; Miller 1956 for the
  older seven), and skilled memory works by **chunking** into learned units
  (Gobet et al. 2001), against a slave-store and central-executive
  organisation (Baddeley & Hitch 1974). The STM's few live slots, the
  shift/reduce fold that keeps them few, and admitted phrases that snap to
  their own concept row are the model's chunking.

- **Priming is expectation.** Semantic priming (Meyer & Schvaneveldt 1971)
  and its spreading-activation account (Collins & Loftus 1975) describe
  activation flowing along associative edges and decaying with distance. In
  the model the bias on a read is the field expectation gives: the spread
  on the structure's own Pi, Not and Sigma from the observed field, taught by
  the reconstruction, so that it restores what a sentence left out. It
  follows no stored edge: the correspondence is with the priming effect,
  not with its spreading-activation mechanism. The route with the best
  support, from a category to its members (Rosch 1975; Neely 1977), is in the
  model a stored relation, which thought reads.

- **Attention is a mask over located items.** Attention is a graded
  multiplicative filter, Broadbent's early filter (1958) as Treisman's
  attenuation (1964), early when the field is wide (Lavie's load theory,
  1995), and
  biased competition (Desimone & Duncan 1995) is multiplicative gain with
  divisive normalization (Reynolds & Heeger 2009), the form of the gain field
  $c = m \odot a \odot o$. Binding needs attention on a location, and
  illusory conjunctions are what superposition without it produces
  (Treisman & Gelade 1980). Attention works through a small fixed number of
  movable pointers to locations (Pylyshyn 1989), and working memory has
  three levels: activated long-term memory (the primed field), a region of
  direct access holding a few bound items (the STM chunks), and a focus of
  one item (the present read) (Oberauer 2002). Internal attention uses
  external attention's selection (Chun, Golomb & Turk-Browne 2011),
  retrieval is attention directed at internal representations (Cabeza et
  al. 2008), and episodic memory is indexed by where and when (Tulving 1972;
  Eichenbaum 2014), which is why a perceived occurrence carries a `.where`
  and a `.when`; a remembered field is recalled by its content, of which its
  time is part.

- **Expectation is the objective, and comprehension predicts.** Predictive
  processing holds that perception and cognition proceed by predicting
  input and learning from the discrepancy (Rao & Ballard 1999; Friston
  2010; Clark 2013). In language, comprehenders predict upcoming content at
  every level and prediction is graded (Kuperberg & Jaeger 2016): the
  brain's response to a word falls as the word's predictability from its
  sentence rises (Kutas & Hillyard 1984), while the pre-activation of a
  specific word's sound has not been reproduced (Nieuwland et al. 2018);
  and
  prediction during comprehension runs the production system in reverse
  (Pickering & Garrod 2013). The concept-to-concept expectation of the next
  sentence, scored by discrepancy, and generation as the dual of
  comprehension, are both of a piece with this. The estimate enters
  comprehension against the arrival, after composition, as an attenuating
  gain with the residual kept beside the content, so that what is conceived
  is not bent toward the prediction
  ([above](#expectation-as-a-gain-attention-as-exclusion)); in production the same estimate is what is said.

- **Reasoning by simulation and by rule are both real.** Relative truths
  are evaluated "relationally or by simulation": simulation is the
  **mental models** account (Johnson-Laird 1983), in which people reason by
  constructing and inspecting models of situations; relational evaluation
  with modus ponens as a primitive is the **mental logic** account (Braine
  & O'Brien 1998). Keeping both readers is the empirically safe position;
  which one people use varies with content.

- **Feeling precedes and is outside propositional truth.** Affective
  reactions arise before and independently of the cognitive appraisal that
  would justify them ("preferences need no inferences": Zajonc 1980), and
  bodily hedonic markers guide judgement without being judgements (Damasio
  1994). *Vedana* in the *neither* position, located at contact, is
  consistent with both.

- **Symbols, signs and the word/object generalisation.** This document's *sign*
  (a quantised version of the referent) and *symbol* (an arbitrary stand-in
  related only through the binding table) are Peirce's icon and symbol.
  Symbolic reference proper is not the word-to-object link but a
  **generalisation over many such links** (Deacon 1997). A word and its
  object are tied concepts, each reading the other; several ties express
  polysemy and synonymy, with the object selected at interpretation time:
  the one expected, else the one of highest order.
  Grounding the symbol side in the perceptual towers addresses the symbol
  grounding problem (Harnad 1990); the tie itself is not a claim to
  implement Deacon's generalisation.

- **Mindfulness is metacognitive monitoring.** Pointing attention at one's
  own stores (STM, LTM trust sign, the symbol codebook) and reading them
  is the monitoring half of the monitoring/control architecture of
  metacognition (Flavell 1979; Nelson & Narens 1990). The four foundations
  as addressable stores are that architecture with the stores named.

- **Learned argument classes.** Category geometry can emerge from use: a
  network trained on prediction develops distributed representations with
  grammatical and semantic organization (Elman 1990). Usage-based accounts
  derive abstractions by generalizing over the fillers of recurring slots
  (Tomasello 2003), of which a formal argument's class of fillers is a
  computational analogue; here the operations and their slots are given a
  priori. Adults generalize categories from overlapping contexts,
  restrained by systematic gaps and by the amount of evidence (Reeder,
  Newport & Aslin 2013), so the lessons test restrained generalization
  as well as clustering. Reliable category cues help infants learn word
  meanings (Lany & Saffran 2010), which supports an interaction between
  grammatical classes and meaning without showing one hierarchy. Graded
  categories need contrast as well as resemblance (Rosch & Mervis 1975),
  which is why separability, not tightness, measures definiteness.
  Prediction error over meaning-form mappings can drive syntax acquisition
  (Chang, Dell & Bock 2006), a precedent for letting reconstruction shape
  the geometry rather than an attraction loss. None of these establishes
  zero initial radii or the radius as learned confidence; those are the
  model's own hypotheses.

- **The accessible mind.** A concept as the serial projection of a
  subsymbolic field follows the three levels of conceptual spaces,
  subconceptual, conceptual and symbolic (Gardenfors 2000), and symbols as
  approximate descriptions of activation patterns (Smolensky 1988). An idea
  as one vector from which the grammar regenerates its sentence is the
  sentence gestalt (St. John & McClelland 1990), recursive auto-association
  with a tied decoder and clean-up memory (Pollack 1990; Plate 1995), the
  semantic pointer (Eliasmith 2013) and the preverbal message (Levelt 1989).
  The slots beside a row's idea are the hippocampal index to a pattern of
  activity, reinstated at retrieval (Teyler & DiScenna 1986; Danker &
  Anderson 2010); an abstraction computed from many activated traces is
  multiple-trace memory (Hintzman 1986). Retrieval by cue, index and rank is
  cue-dependent search with a fan effect (Raaijmakers & Shiffrin 1981;
  Anderson 1974); recency needs both a short-term buffer and cue-driven
  retrieval (Atkinson & Shiffrin 1968; Davelaar et al. 2005); working memory
  is the activated part of long-term memory (Cowan 2001; Oberauer 2002); and
  fast instance learning and slow structure learning are complementary
  (McClelland, McNaughton & O'Reilly 1995). Meronymic and taxonomic access
  are partonomy and taxonomy: part structure is perceptual and tied to the
  basic level, class inclusion is inferential (Tversky & Hemenway 1984;
  Collins & Quillian 1969).

- **Level sets are tuned units.** What is identified on one dimension is
  categorical and coarse: about seven categories by absolute judgment
  (Miller 1956). Prefrontal neurons of the monkey are tuned to preferred
  numerosities on a compressed scale (Nieder & Miller 2003), and a map of
  preferred numerosity lies across human parietal cortex (Harvey et al.
  2013). Models derive such a tuned unit from units that respond past a
  threshold (Dehaene & Changeux 1993; Verguts & Fias 2004), which is a
  basic percept as a part knit with a whole
  ([Spaces](Spaces.md#percept-level-sets)). A value's membership in a
  word's concept, read against the common part and covering whole of the
  levels the concept collects, falls off by degrees outside them, as an
  animal's response falls off around a trained value (Guttman & Kalish
  1956). The
  continuity itself is left out: "Im reserving the feeling of that
  continuity for direct perception, but that is not something that we can
  model" (Alec, 2026-11-13).
- **Feelings are continuous before they are named.** Core affect is a
  continuous state that can be felt free-floating, attributed to nothing
  (Russell 2003). The discrete emotions people report arise when it is
  categorized with learned emotion concepts (Barrett 2006), and making
  emotion words less accessible impairs the categorizing of emotion in
  faces (Lindquist et al. 2006). This agrees with Alec on unlabelled
  feelings: "they are still unlabelled, so we cant talk about them".
- **A count noun gives the kind under which things are counted.** At ten
  months infants do not use a difference of kind to infer two objects,
  and at twelve they do (Xu & Carey 1996); hearing two distinct count
  nouns helps nine-month-olds individuate two objects (Xu 2002). This is
  the word at a second, higher order
  ([Orders §12](Orders.md)). That the kind is the default reading is the
  hypothesis that generic generalization is the default mode (Leslie
  2008).
- **Number words and weak determiners behave as modifiers.** Across
  languages the lower cardinals are the more adjective-like and the
  higher the more noun-like (Corbett 1978). "a", "some", "many" and the
  numerals are cardinality expressions, apart from "the" and "every"
  (Milsark 1977), and a plural denotes a sum of individuals of the same
  type as its atoms (Link 1983). Exact small numbers of individuals and
  approximate large magnitudes are two core systems (Feigenson, Dehaene &
  Spelke 2004).
- **Definiteness is a status of the referent in memory.** The forms of
  referring expressions follow an ordered set of cognitive statuses: the
  indefinite article needs only that the type be identifiable, and the
  definite article that the referent be uniquely identifiable (Gundel,
  Hedberg & Zacharski 1993). That is "a" against "the" as how well the
  referent is already held ([Language](Language.md), "Determiners, number
  words and the modifier").

- **Each sense has its own map, and meaning unites them.** Semantic
  memory is modality-specific features spread over cortex and linked
  through an amodal hub in both anterior temporal lobes (Patterson, Nestor
  & Rogers 2007). Convergence zones keep records of how modality-specific
  fragments combine, while the fragments stay in the regions that perceived
  them, with no single site holding their content (Damasio 1989). That is
  a perceptual space for each modality and order-zero concepts that unite
  their percepts ([Spaces](Spaces.md#percept-modalities)). Where the senses
  do share a frame, it is a later binding: multisensory neurons of the
  superior colliculus have receptive fields in spatial register and
  integrate most when stimuli coincide in place and time (Stein & Meredith
  1993), and two located cues combine by their reliability, close to the
  optimal weighting (Alais & Burr 2004). The opposite emphasis, that
  concepts are themselves perceptual simulations (Barsalou 1999), is met
  here by concepts that collect percepts which stay in their own spaces.

**References for level sets, feelings, count nouns and determiners.**
Barrett (2006), *Solving the emotion paradox: categorization and the
experience of emotion*, Personality and Social Psychology Review 10(1).
Corbett (1978), *Universals in the syntax of cardinal numerals*, Lingua
46(4). Dehaene & Changeux (1993), *Development of elementary numerical
abilities: a neuronal model*, Journal of Cognitive Neuroscience 5(4).
Feigenson, Dehaene & Spelke (2004), *Core systems of number*, Trends in
Cognitive Sciences 8(7). Gundel, Hedberg & Zacharski (1993), *Cognitive
status and the form of referring expressions in discourse*, Language
69(2). Guttman & Kalish (1956), *Discriminability and stimulus
generalization*, Journal of Experimental Psychology 51(1). Harvey, Klein,
Petridou & Dumoulin (2013), *Topographic representation of numerosity in
the human parietal cortex*, Science 341(6150). Leslie (2008), *Generics:
cognition and acquisition*, Philosophical Review 117(1). Lindquist,
Barrett, Bliss-Moreau & Russell (2006), *Language and the perception of
emotion*, Emotion 6(1). Link (1983), *The logical analysis of plurals and
mass terms: a lattice-theoretical approach*, in Meaning, Use, and
Interpretation of Language, de Gruyter. Miller (1956), *The magical
number seven, plus or minus two: some limits on our capacity for
processing information*, Psychological Review 63(2). Milsark (1977),
*Toward an explanation of certain peculiarities of the existential
construction in English*, Linguistic Analysis 3(1). Nieder & Miller
(2003), *Coding of cognitive magnitude: compressed scaling of numerical
information in the primate prefrontal cortex*, Neuron 37(1). Russell
(2003), *Core affect and the psychological construction of emotion*,
Psychological Review 110(1). Verguts & Fias (2004), *Representation of
number in animals and humans: a neural model*, Journal of Cognitive
Neuroscience 16(9). Xu (2002), *The role of language in acquiring object
kind concepts in infancy*, Cognition 85(3). Xu & Carey (1996), *Infants'
metaphysics: the case of numerical identity*, Cognitive Psychology 30(2).

**References for modalities.** Alais & Burr (2004), *The ventriloquist
effect results from near-optimal bimodal integration*, Current Biology
14(3). Barsalou (1999), *Perceptual symbol systems*, Behavioral and Brain
Sciences 22(4). Damasio (1989), *Time-locked multiregional retroactivation:
a systems-level proposal for the neural substrates of recall and
recognition*, Cognition 33(1-2). Patterson, Nestor & Rogers (2007), *Where
do you know what you know? The representation of semantic knowledge in the
human brain*, Nature Reviews Neuroscience 8(12). Stein & Meredith (1993),
*The Merging of the Senses*, MIT Press.

### Discrepancies

Where the model and the human evidence differ. Alec's direction
(2026-09-16): **parameterise optimal versus human operation** so both can
be explored in one model, rather than fixing either. No such profile switch
exists yet; items marked **profile** below are where it would act, and they
describe the `optimal` and `human` settings it would select. Items marked
**future** are collected in [FutureWork.md](FutureWork.md); items marked
**closed** are not discrepancies on inspection.

1. **Default belief (profile).** People believe what they comprehend and
   must spend effort to unbelieve it (the Spinozan account: Gilbert 1991).
   Under `optimal` the model is Cartesian: what it only hears in a
   conversation is written with trust `0`, and only a source it trusts
   asserts, training text at the trust WikiOracle gives it and the truth
   store at its user's value, because the human default is what liars
   exploit and a model that can be read must not acquire beliefs it was
   never given. Under `human` comprehension would assert at the speaker's
   trust, and unbelieving would be a later, effortful revision.
   Alec (2026-11-11): "Trust of percepts is 1, seeing is believing.
   After word-concepts are turned into object-concepts, though, trust is
   uncertain (0) to start with." For now an object reached through a read
   word is taken at one instead
   ([above](#the-three-sources-of-trust-in-the-model-alec-2026-11-13)).

2. **Verbatim retention (closed).** People lose wording
   within seconds (Sachs 1967). The model keeps no derivation after reading,
   under either profile. Reconstruction uses the operation record while a
   sentence is open; later recall generates from its stored end state.

3. **Forgetting and consolidation.** Forgetting runs at a closed document
   boundary under capacity pressure, in both profiles, and drops the least
   active rows. A row's activity is set from its surprise when it is
   written, rises each time it is read and decays at each pass; a row at
   activity one, or one a kept row refers to, is never dropped, and an idea
   whose activity reaches `activityPromotion` is promoted to a concept
   ([Params](Params.md#ltm-forgetting-architecture)). So what was fully
   expected and never recalled goes first, and wording and subordinate
   detail can go before gist. A contradiction between sources is measured
   and reported, and drops nothing. This mechanism does not establish a
   psychological forgetting curve or learned consolidation result.

4. **Document boundaries (future).** The hard reset at a document boundary
   clears transient context; people carry context across texts and
   conversations. A training convenience, not a cognitive claim; carrying
   context across documents is in FutureWork.md.

5. **Level of prediction (closed).** Human comprehension predicts at the
   word level too, with reading times tracking surprisal (Hale 2001; Levy
   2008). So does the model: each level has its own predictor with a local
   error, the word level being the order-0 case of one activation predictor
   over the symbol bank. Surprisal is the level's own residual.

6. **One word, one object (closed).** People have polysemy
   and synonymy as the norm, resolved by context, and so does the model. One word
   can name several objects, and several words can name one object; one
   derived table indexes both directions. The grammar selects an object
   at interpretation time: the one expected, else the one of highest
   order, and `lower` takes a word's sense down one order. Alec, 2026-11-13:
   "How one object is chosen when a word has several: expectation."
   `interpret` replaces the word by
   its object in the existing inventory row, and the definition names both
   by identity, so learning their codes cannot redirect it.

7. **Strict inheritance (closed).** Hierarchical semantic memory predicts
   inheritance, but people show typicality effects and exceptions (Rips,
   Shoben & Smith 1973): a penguin is a bird that does not fly. Part rows
   carry their own trust, so inheritance is graded and an exception is a
   lower-trust or negative row, not a contradiction.

8. **Explicit existence (closed).** Psychological essentialism (Gelman
   2003) concerns hidden category essences; the grammar's explicit `exist`
   concerns whether a description is present, and the existence reading of
   a question whether a trusted row lies in its region of LTM. The two are
   not about the same thing, and no discrepancy is claimed.

9. **Dampening and sharpening (closed).** In people expectation both
   reduces the response to what was predicted and sharpens its
   representation (Kok, Jehee & de Lange 2012), and cortical gain control
   is largely divisive rather than subtractive (Carandini & Heeger 2012).
   The model has both: expectation is a divisive gain, and the expected
   activation primes selection, which is the Press, Kok and Yon pairing of
   dampening and sharpening. References and the rest of the comparison are
   [above](#expectation-as-a-gain-attention-as-exclusion).

10. **Further strains, stated as choices.** "Semantic" has two senses: a
    kind of content (Tulving) and a learning system (complementary learning
    systems); by the second the whole row store is the fast system, and the
    slow semantic system is the codebook, the operators and the taxonomy.
    The model is one store at two grains, nearer instance and multiple-trace
    theories than a strict two-store account (McKoon, Ratcliff & Dell 1986).
    Parthood is several relations, transitive only within a kind (Winston,
    Chaffin & Herrmann 1987), so with parthood the primitive relation the
    kinds must separate at interpretation time, not in the operator. Graded
    membership does not compose by min ("pet fish": Osherson & Smith 1981),
    so conjunction and intersection over graded activations are not assumed
    to model concept combination. One committed reading loses a word's
    infrequent senses, which instance stores keep (Jamieson et al. 2018);
    this is the functional argument for a row's slots. Conceptual spaces
    require natural concepts to be convex (Gardenfors 2000); a higher-order
    concept here may be disconnected, and categories that are not linearly
    separable are learned without a reliable cost (Shepard, Hovland & Jenkins
    1961; Medin & Schwanenflugel 1981). A fixed-width vector decodes less
    reliably as its structure deepens or widens (Plate 1995; Pollack 1990),
    so generativity is measured, not assumed. Echoic memory is a large
    sensory trace gone in seconds (Darwin, Turvey & Crowder 1972), not the
    span, which is nearer four chunks than seven (Cowan 2001). And the
    parallel/serial division is a useful description and a contested theory
    (Keren & Schul 2009): here the two systems share one state, knowing, and
    one decoder, and what separates them is the symbol and the higher-order
    logic it allows, not a claim that people have two separate systems.

**References.** Baddeley & Hitch (1974), *Working memory*, in Bower (ed.), The
Psychology of Learning and Motivation 8. Braine & O'Brien (1998), *Mental
Logic*, Erlbaum. Clark (2013), *Whatever next? Predictive brains, situated
agents, and the future of cognitive science*, Behavioral and Brain Sciences
36(3). Collins & Loftus (1975), *A spreading-activation theory of semantic
processing*, Psychological Review 82(6). Collins & Quillian (1969), *Retrieval
time from semantic memory*, Journal of Verbal Learning and Verbal Behavior 8.
Cowan (2001), *The magical number 4 in short-term memory*, Behavioral and Brain
Sciences 24(1). Damasio (1994), *Descartes' Error*, Putnam. Deacon (1997), *The
Symbolic Species*, Norton. Ebbinghaus (1885), *Über das Gedächtnis*. Ericsson &
Kintsch (1995), *Long-term working memory*, Psychological Review 102(2).
Flavell (1979), *Metacognition and cognitive monitoring*, American Psychologist
34(10). Friston (2010), *The free-energy principle: a unified brain theory?*,
Nature Reviews Neuroscience 11. Gelman (2003), *The Essential Child*, Oxford.
Gilbert (1991), *How mental systems believe*, American Psychologist 46(2).
Gobet, Lane, Croker, Cheng, Jones, Oliver & Pine (2001), *Chunking mechanisms
in human learning*, Trends in Cognitive Sciences 5(6). Hale (2001), *A
probabilistic Earley parser as a psycholinguistic model*, NAACL. Harnad (1990),
*The symbol grounding problem*, Physica D 42. Hovland & Weiss (1951), *The
influence of source credibility on communication effectiveness*, Public Opinion
Quarterly 15. Johnson, Hashtroudi & Lindsay (1993), *Source monitoring*,
Psychological Bulletin 114(1). Johnson-Laird (1983), *Mental Models*, Harvard.
Kintsch & van Dijk (1978), *Toward a model of text comprehension and
production*, Psychological Review 85(5). Kumkale & Albarracín (2004), *The
sleeper effect in persuasion: a meta-analytic review*, Psychological Bulletin
130(1). Kuperberg & Jaeger (2016), *What do we mean by prediction in language
comprehension?*, Language, Cognition and Neuroscience 31(1). Kutas & Hillyard
(1984), *Brain potentials during reading reflect word expectancy and semantic
association*, Nature 307. Levy (2008), *Expectation-based syntactic
comprehension*, Cognition 106. McClelland, McNaughton & O'Reilly (1995), as
cited in Architecture.md. Meyer & Schvaneveldt (1971), *Facilitation in
recognizing pairs of words*, Journal of Experimental Psychology 90. Miller
(1956), as cited in Architecture.md. Neely (1977), *Semantic priming and
retrieval from lexical memory: roles of inhibitionless spreading activation and
limited-capacity attention*, Journal of Experimental Psychology: General
106(3). Neisser (1967), *Cognitive Psychology*, Appleton-Century-Crofts. Nelson
& Narens (1990), *Metamemory: a theoretical framework and new findings*, The
Psychology of Learning and Motivation 26. Nieuwland et al. (2018), *Large-scale
replication study reveals a limit on probabilistic prediction in language
comprehension*, eLife 7. Pickering & Garrod (2013), *An integrated theory of
language production and comprehension*, Behavioral and Brain Sciences 36(4).
Rao & Ballard (1999), *Predictive coding in the visual cortex*, Nature
Neuroscience 2. Reyna & Brainerd (1995), *Fuzzy-trace theory: an interim
synthesis*, Learning and Individual Differences 7. Rips, Shoben & Smith (1973),
*Semantic distance and the verification of semantic relations*, Journal of
Verbal Learning and Verbal Behavior 12. Rosch (1975), *Cognitive
representations of semantic categories*, Journal of Experimental Psychology:
General 104(3). Sachs (1967), *Recognition memory for syntactic and semantic
aspects of connected discourse*, Perception & Psychophysics 2. Simons (1987),
*Parts: A Study in Ontology*, Oxford. Sperber, Clément, Heintz, Mascaro,
Mercier, Origgi & Wilson (2010), *Epistemic vigilance*, Mind & Language 25(4).
Treisman & Gelade (1980), *A feature-integration theory of attention*,
Cognitive Psychology 12. Tulving (1972), *Episodic and semantic memory*, in
Tulving & Donaldson (eds.), Organization of Memory. Zajonc (1980), *Feeling and
thinking: preferences need no inferences*, American Psychologist 35(2). Zwaan &
Radvansky (1998), *Situation models in language comprehension and memory*,
Psychological Bulletin 123(2).

**References for learned argument classes, attention and the accessible
mind.** Anderson (1974), *Retrieval of propositional information from
long-term memory*, Cognitive Psychology 6. Atkinson & Shiffrin (1968), *Human
memory: a proposed system and its control processes*, in Spence & Spence
(eds.), The Psychology of Learning and Motivation 2. Broadbent (1958),
*Perception and Communication*, Pergamon. Cabeza, Ciaramelli, Olson &
Moscovitch (2008), *The parietal cortex and episodic memory: an attentional
account*, Nature Reviews Neuroscience 9. Chang, Dell & Bock (2006),
*Becoming syntactic*, Psychological Review 113(2). Chun, Golomb &
Turk-Browne (2011), *A taxonomy of external and internal attention*, Annual
Review of Psychology 62. Danker & Anderson (2010), *The ghosts of brain
states past: remembering reactivates the brain regions engaged during
encoding*, Psychological Bulletin 136. Darwin, Turvey & Crowder (1972), *An
auditory analogue of the Sperling partial report procedure*, Cognitive
Psychology 3. Davelaar, Goshen-Gottstein, Ashkenazi, Haarmann & Usher
(2005), *The demise of short-term memory revisited*, Psychological Review
112. Desimone & Duncan (1995), *Neural mechanisms of selective visual
attention*, Annual Review of Neuroscience 18. Eichenbaum (2014), *Time cells
in the hippocampus: a new dimension for mapping memories*, Nature Reviews
Neuroscience 15. Eliasmith (2013), *How to Build a Brain*, Oxford. Elman
(1990), *Finding structure in time*, Cognitive Science 14. Gardenfors
(2000), *Conceptual Spaces: The Geometry of Thought*, MIT Press. Hintzman
(1986), *"Schema abstraction" in a multiple-trace memory model*,
Psychological Review 93. Jamieson, Avery, Johns & Jones (2018), *An
instance theory of semantic memory*, Computational Brain & Behavior 1. Keren
& Schul (2009), *Two is not always better than one: a critical evaluation of
two-system theories*, Perspectives on Psychological Science 4. Lany &
Saffran (2010), *From statistics to meaning: infants' acquisition of lexical
categories*, Psychological Science 21(2). Lavie (1995), *Perceptual load as
a necessary condition for selective attention*, Journal of Experimental
Psychology: Human Perception and Performance 21(3). Levelt (1989),
*Speaking: From Intention to Articulation*, MIT Press. McKoon, Ratcliff &
Dell (1986), *A critical evaluation of the semantic-episodic distinction*,
Journal of Experimental Psychology: Learning, Memory, and Cognition 12.
Medin & Schwanenflugel (1981), *Linear separability in classification
learning*, Journal of Experimental Psychology: Human Learning and Memory 7.
Oberauer (2002), *Access to information in working memory: exploring the
focus of attention*, Journal of Experimental Psychology: Learning, Memory,
and Cognition 28. Osherson & Smith (1981), *On the adequacy of prototype
theory as a theory of concepts*, Cognition 9. Plate (1995), *Holographic
reduced representations*, IEEE Transactions on Neural Networks 6. Pollack
(1990), *Recursive distributed representations*, Artificial Intelligence
46. Pylyshyn (1989), *The role of location indexes in spatial perception: a
sketch of the FINST spatial-index model*, Cognition 32. Raaijmakers &
Shiffrin (1981), *Search of associative memory*, Psychological Review 88.
Reeder, Newport & Aslin (2013), *From shared contexts to syntactic
categories*, Cognitive Psychology 66(1). Reynolds & Heeger (2009), *The
normalization model of attention*, Neuron 61. Rosch & Mervis (1975), *Family
resemblances: studies in the internal structure of categories*, Cognitive
Psychology 7. Shepard, Hovland & Jenkins (1961), *Learning and memorization
of classifications*, Psychological Monographs 75(13). Smolensky (1988), *On
the proper treatment of connectionism*, Behavioral and Brain Sciences 11.
St. John & McClelland (1990), *Learning and applying contextual constraints
in sentence comprehension*, Artificial Intelligence 46. Teyler & DiScenna
(1986), *The hippocampal memory indexing theory*, Behavioral Neuroscience
100. Tomasello (2003), *Constructing a Language: A Usage-Based Theory of
Language Acquisition*, Harvard. Treisman (1964), *Selective attention in
man*, British Medical Bulletin 20. Tversky & Hemenway (1984), *Objects,
parts, and categories*, Journal of Experimental Psychology: General 113.
Winston, Chaffin & Herrmann (1987), *A taxonomy of part-whole relations*,
Cognitive Science 11.

## Attention as One Bracket, Both as the Field's Report, and the Sharing of the Two Modes (2026-09-25)

**The catuṣkoṭi's *both*, located.** The architecture reads four corners
from a concept's two presences: true, false, both, neither. This section
says where *both* comes from. The conceptual field is a percept activation
vector pooled over one convex bracket of attention; a concept row carries
no location. If a property holds on one occurrence inside the bracket and
fails on another, the field reports the concept as both present and
absent. That is Nāgārjuna's corner exactly as the design intended it: not
a contradiction in the thing, but a fact about the scope of the reading —
the soccer ball is both black and white until one looks at a hexagon. The
two responses are the two prompts already decided: narrow the bracket, or
raise order and name the heterogeneity itself. A concept in a field has
one where and one when — the field's — and many whats; a concept in the
store has neither. A field wider than one moment reports the same *both*
across time, and the same two remedies name a process or an event.

**Two modes, one structure.** Serial mode is focused attention, the
grammar's operators over a narrow bracket; parallel mode is open
attention, the field's sigma, pi and negation over the whole input. Alec's
position is that the two share one conceptual structure, that training
serial concepts helps develop the parallel objects, and that the risk is
the parallel mode eroding the crisp boundaries serial processing
maintains. The human literature bears this out, in both directions, and
supplies the remedy.

- **One structure.** Semantic memory has one amodal hub behind verbal and
  nonverbal access, and semantic dementia erodes a concept in naming and
  drawing together (Lambon Ralph et al. 2017). A heard label lets an
  image suppressed by continuous flash suppression break into awareness
  where an uninformative cue does not, at a perceptual locus (Lupyan &
  Ward 2013): the label acting on the field, which in this architecture
  is the symbol's reverse against the field. Two distinct labels let
  9-month-olds individuate two objects where tones and sounds do not (Xu
  2002); words as essence placeholders (Carey 2009) is the order-1
  particular forming with object permanence under a name.
- **Serial processing keeps boundaries crisp online.** Russian speakers'
  colour-category advantage vanishes under verbal but not spatial
  interference (Winawer et al. 2007). Aphasia selectively impairs
  low-dimensional, single-feature categories in proportion to the naming
  deficit while family-resemblance categories survive (Lupyan & Mirman
  2013; the language network's role is contested by Benn et al. 2023).
  Adults lose the ability to combine geometry with a landmark while
  verbally shadowing but not while clapping (Hermer-Vazquez, Spelke &
  Katsnelson 1999; contested by Ratliff & Newcombe 2008). With the serial
  system offline, crisp categories degrade toward graded similarity —
  the erosion Alec named, mostly a loss of online maintenance rather than
  of stored structure.
- **The erosion runs the other way too.** Learned categories compress
  within-category discrimination (Goldstone 1994); verbalizing a face
  impairs its later recognition (Schooler & Engstler-Schooler 1990;
  Alogna et al. 2014). Each mode costs the other something.
- **Meditators.** Twenty minutes of breath meditation reduced Stroop
  interference and produced more atypical category exemplars than
  controls (Wenk-Sormaz 2005): boundary loosening in the predicted
  direction. Three months of intensive practice sharpened fine perceptual
  discrimination, persisting five months (MacLean et al. 2010); the
  attentional blink shrinks after retreat (Slagter et al. 2007);
  one-pointed concentration stabilizes binocular rivalry (Carter et al.
  2005); Deikman (1966) called this deautomatization. The counterweight
  is Farb et al. (2007): after eight weeks of mindfulness training the
  narrative and experiential modes of self-reference become neurally
  dissociable. Training yields the ability to engage either mode; it does
  not remove the narrative one.

**What the architecture does with this.** Share the structure: one
inventory for both modes. Neither mode keeps a private copy of a definition:
a concept learned in one mode is read in the other by the same identity, with
the same definition and poles. Expect erosion in both directions and measure it
with a categorical-perception index logged on fixed probes. The modes can
alternate: first read the coming sentences with open attention, then read
them serially in the context just formed. The serial reading supplies the
symbolic processing; a separate label read-back is unnecessary. And give the
serial loop `interpret`, the one operator that writes the parallel
field's objects from words — so that reading develops the objects a video
feed would otherwise have to supply, and an unfamiliar word can create an
object the mind has never seen.
The first [measurements](FutureWork.md#shared-mode-erosion-measurement)
support only part of the predicted ordering; they do not establish the
proposed label-based restoration of category boundaries.

**Sources.** Alogna et al. 2014, *Perspect. Psychol. Sci.* 9:556; Benn et
al. 2023, *Cereb. Cortex* 33:10380; Carey 2009, *The Origin of Concepts*;
Carter et al. 2005, *Curr. Biol.* 15:R412; Deikman 1966, *Psychiatry*
29:324; Farb et al. 2007, *SCAN* 2:313; Goldstone 1994, *JEP: General*
123:178; Hermer-Vazquez, Spelke & Katsnelson 1999, *Cogn. Psychol.* 39:3;
Lambon Ralph et al. 2017, *Nat. Rev. Neurosci.* 18:42; Lupyan & Mirman
2013, *Cortex* 49:1187; Lupyan & Ward 2013, *PNAS* 110:14196; MacLean et
al. 2010, *Psychol. Sci.* 21:829; Ratliff & Newcombe 2008, *Cogn.
Psychol.* 56:142; Schooler & Engstler-Schooler 1990, *Cogn. Psychol.*
22:36; Slagter et al. 2007, *PLoS Biol.* 5:e138; Wenk-Sormaz 2005,
*Altern. Ther. Health Med.* 11:42; Winawer et al. 2007, *PNAS* 104:7780;
Xu 2002, *Cognition* 85:223.

## Words as a Formula for Narrowing Attention (2026-09-28)

> Words are a formula for narrowing attention. (Alec, 2026-09-28)

A sentence does not build a meaning up from nothing; it starts from
everything that could be meant and takes away. What is narrowed is the
**domain of discourse**. The term is Boole's — "whatever may be the extent
of the field within which all the objects of our discourse are found, that
field may properly be termed the universe of discourse" (Boole 1854) — and
its limit is "assumed or expressed" by the discourse itself, so it is a
fact about the conversation and not about the world. Each word is an act of
election from it. In Boole's algebra "white sheep" is `xy`, the order of
the two elections is indifferent, and electing twice changes nothing,
`x² = x`. Alec's form of the same thought is that **words are projection
operators onto lower-dimensional or smaller subspaces**.

Three things follow that bear on the rest of this document.

**Nouns are not things.** A noun and an adjective are the same kind of
operator; the noun is only the one already applied. Neither need be a region:
both may be operators, which are treated as nouns when mapped to all of space
and otherwise restrict the noun they are applied to. The category is never
stored as an extent: it is the operator, and membership is the operator's
leaving a thing unchanged. This is
[apoha](#apoha-attention-excludes-and-needs-no-prediction) carried into
grammar. In apoha theory the exclusion is the non-affirming negation of the
complement of the object, and that is the locus of perceptual attention, which
treats everything not relevant to the definition of the cup as a zero value.
Giving what is not relevant a zero value is a projection, and zero rather than
a negative value is what makes the negation non-affirming: nothing is asserted
of the non-cup, it is simply not taken up. So the word is the formula and
attention is what it produces: the word specifies the projection, and
perceptual attention carries out the exclusion. A word may also exclude
nothing: a percept can direct attention to the symbol *everything*, which has
no narrowing effect. As elsewhere in this document, the classification is the
project's working usage.

The two attentions differ in one respect. Perceptual attention, whose objects
include the symbols of thought, since symbols are regarded as percepts, does
not take up what it excludes. Conceptual narrowing is different and probably
needs a Ground to make its Figure meaningful: the domain a word elects from is
kept, because the Figure means what it means only against it.

**The noun is eternal until the verb.** A noun phrase is eternal and can do
anything until the verb phrase comes along and restricts its freedom on the
temporal dimension. A verb adds dimensions to the description and removes
freedom from the thing described: the noun was silent on when, and on what the
thing does. So the three "dimensions" that language seems to add, the thing,
its time and its alternatives, are three indices along which a speaker
individuates, by determiner, tense and modal. They belong to the symbolic
projection and not to the concept, which stays one opaque code; the other
reading conflates the conceptual space with its projection into a symbolic or
rational encoding.

**Where this leaves Boole.** His principle of contradiction,
`x(1 − x) = 0`, says that the evidence against is the complement of the
evidence for. The [catuṣkoṭi](#quaternary-truth-and-the-catuskoti) relaxes
exactly that, so Boole's algebra is the slice of this system that has
neither *both* nor *neither*. His complement `1 − x` is an affirming
negation; the non-affirming one, `non`, withdraws a pole without asserting
the other.

In engineering terms, regions are derived, never stored: membership is
invariance under the operator (a thing is a gun if `gun(x) = x`) and
subsumption is absorption (cats are animals if `animal(cat) = cat`, Boole's
`y = xy`), so `part`, `whole` and `equal` are tests on one algebra
([Architecture](Architecture.md#words-are-a-formula-for-narrowing-attention)).

## The Sign in Two Spaces: Genera Are Not Located (2026-10-04)

> I want to consider that concepts exist in conceptual space, and their
> symbols exist in perceptual space. So they have a separate mereological
> subspace and conceptual subspace in virtue of having both percepts and
> concepts. (Alec, 2026-10-04)

This is Saussure's sign: the signifier in perceptual space, the signified in
conceptual space, the pairing by the shared index. It answers a worry Alec
raised the same day: a mereological subspace inside a concept's code looks
like the position that genera are located in space and time, when their
particularity was removed by abstracting over space and time. The answer is
that the address is not in the code. A
percept has content (which letters, in what arrangement) and an address
(`.where`, `.when`: this occurrence); a word's form is the join of its parts'
content with the address coordinates zero, and that zeroing *is* the
abstraction over space and time. What remains is repeatable, a type; what was
removed is what made the token a particular, and the particular lives in the
occurrence row ("identity is its occurrences"). The structure a genus keeps is
its structure, not a place: cats have paws, "dog" has d-o-g in that order, a
kind has typed parts in an arrangement without being anywhere. These are
Armstrong's structural universals. Lewis's objection to them (methane has
hydrogen as a part four times over, and a universal cannot have the same part
four times) is met by the design as it stands: the join counts a part once
(the idempotence rule, the Hawaiian point), and what keeps "hello" from being
"helo" is not multiplicity but arrangement, the located fold, which is the
relation Armstrong and Bigelow–Pargetter add. Aristotle's phrasing fits: the
universal is *in* every instance (its form is the join of what they share)
and *at* none of them (no address).

**Meaning is from above; the arbitrariness of the sign.** An order-0 concept's
position in conceptual space is its contexts, entirely: the rows it occurs
in and the conceptual wholes it belongs to. Nothing enters from below, since
below an order-0 concept there is only perception: the meaning of "cat" is
not composed from c, a, t. Concepts with the same contexts coincide, and that
is correct ("a concept is its contexts"); what may never coincide is their
symbols. The same holds at every order: a class is placed by its contexts
like any concept, relative to concepts of its own order, and not at the
centroid of its members. Above the basic percept a concept carries no
perceptual form; a reader that needs one takes its word's. Alec,
2026-11-12: "symbols should not take the centroid of the percepts that they
collect; they are epistemic points." Identity from below, meaning from
above: a word is told apart by its forms, and every concept is placed by its
contexts. Order is read from the block of rows a concept lies in, never
stored beside it, and is not a space of its own.

**Negation and the four corners.** Evidence is a pair of independent
nonnegative magnitudes on one signless code: `(1,0)`, `(0,1)`, `(1,1)` and
`(0,0)` retain true, false, both and neither. Conjunction takes `(min⁺, max⁻)`,
disjunction `(max⁺, min⁻)`, and `not` exchanges the lanes. The code is never
negated: percepts have no negation, and a concept is denied, not moved.
Belnap's four values (1977) are the catuṣkoṭi, *is*, *is not*, *both*,
*neither*, with what Nāgārjuna does not supply, the algebra by which compounds
take their corner: a bilattice whose truth order gives the connectives and
whose knowledge order gives the gathering of evidence. Where the two part is
the use of the four. Nāgārjuna negates all four, the prasajya negation that
affirms nothing in their place; in the design that is `non`, which withholds
both poles, a step down the knowledge order to *neither*, without inverse, as
against `not`, which affirms the opposite and is its own inverse. Tetralemma for the corners, Belnap for the connectives, Nāgārjuna for
`non`. A Boolean reading fails: it reads the unknown as a probability of one
half, and Boole has no unknown.

Composition carries all four corners: A-true and B-false stores *both*.
Defined absence and ignorance are told apart by the concept's definedness,
$n/(n+4)$ for $n$ witnesses, which distinguishes ignorance near zero from
absence at the unit limit without turning the evidence pair into a signed
truth value.

### Four scopes of binding

A fixed column can represent one individual across frames. Co-varying
properties can form that column's signature, so statistical binding also
acts within an object. Neither fact assigns grammatical roles: exchanging
the two noun slots leaves their superposition unchanged. The closing must
still represent who did what to whom. Nor does statistical independence
decide which simultaneous red patch belongs to which thing within a field;
located meronomy supplies those bundles. These are four separate scopes of
binding. Identity is carried by MTM's tokens, `bind` and promotion by
recurrence; the independent components are a term of expectation, off the
identity path.

## Two Differences: the Verb Across Time, the Modal Across Possibility (Alec, 2026-10-19)

Alec, 2026-10-19: "Modals and counterfactuals are a second difference; they
extend the space of events into possibility space." This is a large part of
his work in *Cognitive Set Theory* and *The Whole Part*, the books
attached to his ORCID record
([0000-0002-6570-7571](https://orcid.org/0000-0002-6570-7571)).

The first difference is the verb's: a verb is an element of a group acting on
the identity's frame, mapping the object before to the object after, and an
undefined verb is the group's identity element, meaningless, read as unknown.
In the grammar that element is applied by `change`, in the basis `verb`
gives the verb phrase from its object ([Language](Language.md)).
Selections (tense, aspect, the preposition) are the other algebra, the
idempotent meet of the Boolean and mereological picture; the change itself is
the group element. The second difference is the modal's: it extends the
actual event into the set of events it is one of, making a whole of which the
actual is a part, and the merely possible is that whole minus that part. The
first is taken between phases of one history; the second between the actual
and its possibilities at a time.

The possibilities are alternative timelines of the one identity in MTM
(settled 2026-10-23). A modal clause is the ordinary composition with its
lowering withheld, so its idea stays above order 0 and is never an order-zero
occurrence; it continues its subject's most recent alternative timeline and
leaves the actual one intact. *Possible* holds on some timeline and
*necessary* on every one. A modal is learned as the difference between two
states of one identity at one time on different timelines, as a verb is
learned between two states of one identity across time.

Synchronic generics are relations, relative truths; situated events and
states are ideas, ultimate truths
([the two truths](#direct-perception-and-the-conceptual-overlay-gelug)). In
Alec's syntax an absolute truth is `S` and a relation between two truths is
`S REL S`. Every sentence has a noun phrase, a verb phrase and a modal phrase,
each defaulting to the top of its algebra: everything, *occurs* (read for
"exists"), in all possible worlds. So the empty sentence asserts that
everything exists everywhere, which is attention wide open, and every word
narrows one of the three (Alec, 2026-10-19). The two differences are the
project's reading of modality and are not to be reduced to "modals do not
train" or to a probability over outcomes.

## Identity by Intersection and by Union: the Materialist and the Uncollapsed Models (Alec, 2026-10-20)

Alec, 2026-10-20: "the identity mechanism can form the identity based on an
intersection or union of features. The first model corresponds to western
materialism, with primary and secondary properties. The second is an
'uncollapsed wave function' model."

The mechanism holds both, and uses each for a different thing.

- **Intersection.** Identity as what every occurrence shares: the
  invariant core, with what varies treated as secondary — Locke's primary
  and secondary qualities, substance as essence. In the architecture it is
  the fold that makes a concept — in conceptual space, the similarity
  space, never the percept cube of forms (SymbolFirewall) — which keeps
  `.where`'s extent and drops the clock and the varying features, and it
  is `bind`'s containment test through the meet: what a
  candidate must share with the request.
- **Union.** Identity as the superposition of all its occurrences, none
  privileged, held together without being reduced. In the architecture it
  is STM1's wide vector, the join of the open sentence's constituents, and
  it is recurrence in LTM0, where an individual is nothing but the set of
  rows that name it (identity is its occurrences, Alec, 2026-09-30). The
  **collapse is the act of reference**: `bind` selects one candidate as the
  referent, a scored judgment that can be withheld and revised, and until a
  reference is made the identity is a distribution over candidates.

So the two models are not rivals here: the meet is the **test**, the union
is the **thing**, and the collapse is a reference, not a discovery. The
Madhyamaka reading agrees with the second: no svabhāva, no intrinsic core,
identity by designation; the first, taken as the thing itself, is what the
non-affirming negation refuses. The symbol and concept split is the same
pair seen from the shared index — a symbol is one situated occurrence, a
concept is the meet over occurrences, the set of a symbol's activations is
the union — and a minted individual carries all three.

Which basis the mechanism uses, and where, remains open
([FutureWork](FutureWork.md#intersection-or-union-as-the-basis-of-identity-alec-2026-10-21)):
today a token's content is read as the union of its occurrences, and a
mention is tested against it by the meet. Alec (2026-10-22) keeps the
question open on purpose, for what it says about kinds and for the
Buddhist reading above: a self read by intersection has an essence, a
self read by union is only its occurrences, designated and never found.

## Explicit and Implicit Definitions, Judged Together (Alec, 2026-10-21)

Order is learned in two ways. Implicitly, a fold collects two things that
keep occurring in matching contexts under a class one order up; nothing
names the class. Explicitly, definitions do it: "is" is identity at one
order, but several "is" statements that share a side, with different
things on the other side, make an equivalence class, which sits one order
up. "This is Felix, that is Felix" makes Felix the class of two events; "Felix
is a cat, Ciao is a cat" makes cat the class of two individuals. This is
Frege's definition by abstraction.

Alec keeps both: "We can keep the explicit and implicit definitions, and
their match or mismatch is a judgement process, just as in human
cognition." The definitions also teach the fold, so what is said trains
what is noticed. When the two agree, one truth lane fills; when they
disagree, both fill, and that corner is the prompt to refine. Neither
overrides the other, and the lanes are never netted. Implicit learning
finds classes; explicit learning names them; a word learned for a class
already found is where they meet. The mechanism is
[Orders §10](Orders.md#10-orders-are-learned-definitions-raise-three-compositions-lower).

Vocabulary (Alec, 2026-10-28): a word's implicit definition, its definition
over its use, is its *extension*; its explicit definition is its *intension*.
The extension is learned from use, by context; the intension from defining
clauses.

## Object Files, File Cards and Dharmakīrti's Particulars: STM, MTM and LTM (2026-10-23)

The three stores answer to three literatures, and to Dharmakīrti. STM's
eight shared chunks are Miller's and Cowan's chunks held in Baddeley's
episodic buffer, with Ericsson and Kintsch's long-term working memory as
recall by cue. MTM is Kahneman, Treisman and Gibbs's object file, a
temporary record keyed by continuity and updated as the object changes,
distinct from its type; in discourse it is Heim's file card and Kamp's
discourse referent. Situation models (Zwaan and Radvansky 1998) track
protagonists' states across sentences and update them at events, which is
identity threading; event segmentation theory (Zacks et al. 2007,
*Psychological Bulletin* 133) puts that update at the event boundary, which is
the kept close. Pylyshyn's visual indexes (1989; 2001, *Cognition* 80) are the
pointer-only file MTM was before it held content, and Recanati's mental files
(*Mental Files*, 2012) are the same object for names. Tulving's episodic and semantic memory are the two
parts of every entry (Alec, 2026-10-23): the part located by its `.where`
and `.when` is episodic, and the concept part is semantic; the concept index
with LTM1's edges is the semantic store proper, with promotion by recurrence
as consolidation. Every mental event has both parts, which is why a thought
and a perception share one form. Identity is the
stitching of perceived occurrences: MTM threads noun-phrase mentions into
an identity and verb-phrase events into its timelines, holds working
state for each, and holds no concept row of its own (Alec, 2026-10-23). In Dharmakīrti's terms, an LTM0 idea is the
unique particular, grasped directly and ultimately real; a concept is the
universal, constructed by exclusion and conventionally real; an identity
is a continuum of moments whose unity is imputed; binding is the
determination "this is that same one", a judgment that follows
perception and can err (the dummy in `bind`'s menu is the option to
withhold it); and memory is reconstruction, not re-perception.
"Concepts never die" (Alec, 2026-10-23). Nothing that happens in the
world ends a concept, because events are occurrences and a concept is
the class they belong to; "Felix dies" ends Felix's continuum and
completes his class. A concept leaves the model only by forgetting, by
its own value in the model's economy, which is not an event in the
world. "Universals are not causally efficacious" (Dharmakīrti,
*Pramāṇavārttika* III.3, paraphrased: what is capable of causal efficacy
is ultimately real, the rest is conventionally real; these are the
particular and the universal). So universals are neither born nor
destroyed; only particulars are momentary.
**MTM is a source for conceptual space** (Alec, 2026-10-23): a sentence
that binds a mention to an identity composes over the identity's current
value and writes an idea that keeps a reference to it, and that
witnessing is what plants the seeds of attachment to identity, the
Yogācāra reading under [Buddhist Epistemology](#buddhist-epistemology)
and the ethical one in [Ethics](../../doc/Ethics.md#witnessing-plants-the-seeds-of-identity-alec-2026-10-23).

What a sentence keeps of its moment is held in the slots beside its `LTM0`
row's idea: up to `episodicConcepts` concepts of the field it leaves, of
every order, each with its value. The idea is semantic memory and the slots
episodic memory. A recall by content matches the most recent idea of STM
against the slots and pushes the best row onto the STM stack (Alec,
2026-11-19: "Query should be a match against the most recent STM ... The
result will push the top LTM result onto the STM stack"). Memory
is still reconstruction and not re-perception: what returns is a few stored
concepts with their idea, it carries the time its percepts were given and not
the present one, and recalling it observes nothing new. `.when` is model time in
every store, semantic memory included. See
[Architecture](Architecture.md#episodic-and-semantic-memory-in-the-two-systems).

### Dual process and the reference file (2026-11-09)

The object file remains MTM's origin at every level, including basic percepts: references describe what the file stores, not a change to its grounding. The file tracks continuity and supplies a candidate for the next-order concept; recurrence promotes that candidate. MTM's perceptual contents do not make its function separate from the development of conceptual space.

In this design, Dharmakīrti's perception, *pratyakṣa*, free of conceptual construction (*kalpanāpoḍha*), corresponds to System 1. Identity across moments, the *santāna*, is attributed by conceptual determination, *adhyavasāya*, corresponding to System 2. Continuity opens the file; determination supplies the identity it becomes. Yogācāra's seventh consciousness, *manas*, imputes persistence: its imputation belongs to System 2, and the tracking on which it works to System 1. The loop without a thinking step is the animal mind in this architectural reading; Kahneman's fast/slow distinction and Evans and Stanovich's autonomous Type 1 versus working-memory Type 2 distinction provide its modern dual-process comparison.

System 1 holds no explicit rule. What it expects and what it intuits are two
things: expectation, made at each look on the structure's own Pi, Not and
Sigma and taught stage by stage by what each look brings; and intuition's map, a Pi and Sigma of its own from
concepts to concepts, called by the operator `intuit` and taught by the field
thought leaves and by the output cost.
System 2 holds the explicit structure: the grammar, and the relations of
long-term memory it writes and reads, where a stored implication is applied
by `infer` ([Reasoning](Reasoning.md)).

Alec, 2026-11-10: "For system 1 and animal cognition, the inverse happens from order-zero concepts. When symbolic processing is turned on (system 2, human cognition), we run the grammar inverse to determine the order-zero concept layer and then run the system 1 inverse." Speech therefore passes through perception's own inverse: grammar decides which order-zero concepts are to be shown, and the one decoder shows them. Episodic memory divides between the systems in the same way: a moment keeps the strongest concepts of the field it left, and returning to that moment is an act of thought, a recall by content, which restores them as System 1's attended field ([Architecture](Architecture.md#episodic-and-semantic-memory-in-the-two-systems)). *Claude's reading:* what is remembered lies on the side of perception and the remembering on the side of determination. A mind that attends and does not compose, whose grammar declares attention's acts and no vector operator, still keeps each glance's idea and its entry.

## The Afflicted Mind and the Transformation of the Basis: Two Configurations of MTM (Alec's question, 2026-10-23)

Alec asked how, given the relation of MTM to the afflicted mind, an
unenlightened and an enlightened mind would each be made. In Yogācāra the
afflicted mind (*kliṣṭa-manas*) continuously takes the store consciousness as
"I", always
accompanied by four afflictions, self-view (*ātma-dṛṣṭi*),
self-delusion (*ātma-moha*), self-pride (*ātma-māna*) and self-love
(*ātma-sneha*), and the other consciousnesses cognize with it as their
support, so everything is cognized as mine or not mine. Enlightenment is
the transformation of the basis (*āśraya-parāvṛtti*): the manas ceases
(*Triṃśikā* 7: it is absent in the arhat, in the attainment of cessation
and on the supramundane path), the store consciousness continues,
transformed into the mirror wisdom that holds what occurred without
grasping it, and the manas's place is taken by the wisdom of equality
(*samatā-jñāna*), which sees self and other alike. Memory and continuity
are not abolished; the privileged grasping of one continuity is.

In the architecture both minds have MTM, timelines, LTM and the concept
index. The difference is whether there is a manas: an identity privileged
over every other and taken as the support of cognition. Each affliction
is a configuration of machinery that exists.

| Yogācāra | The unenlightened mind: a manas | The enlightened mind: the basis transformed |
| --- | --- | --- |
| the self's support | one MTM identity is privileged: always accessible (prepended first to the symbol array at every sentence), exempt from capacity, expiry and the document's end, its rows held at activity one, which forgetting never lowers or drops | the self is an ordinary identity: witnessed into MTM when mentioned or recalled, expiring sixteen closes after its last reference, promoted by recurrence, protected only while referenced |
| self-view: the continuity taken as a self with an essence | the identity read by intersection as the thing: an invariant core row that events do not update, "I am the same" | identity by union and designation: the state is the result of the latest event, the concept is the class of the occurrences, and there is no core (the identity-basis section above) |
| self-delusion: not knowing that the self is imputed | "I" binds to the self without the dummy and without a score, as perception rather than judgment, never revised | binding to the self is a scored judgment with the dummy present, refined by arrival and revisable, like every bind |
| self-pride | evidence and credit asymmetric: rows in which the self participates carry a lane bias or a higher trust, and the self's expectations are privileged | the two lanes symmetric and never netted (the tetralemma rule), trust from the source alone; the same rules for self and other, Ethics' universality applied to identity |
| self-love | the forgetting economy values what concerns the self; its rows are never released; the priming surface is centered on it | value from activity alone, set by surprise, raised by recall and decayed by each pass; the self is forgotten like anything unrefreshed |
| perfuming | every idea is composed over the self, a self-referenced perspective frame, so the store fills with self-referenced seeds | ideas are written as what occurred; the self enters an idea only when it participated: the mirror |
| the store | the storehouse of defiled seeds, refreshed at every close | continues, holding what occurred; the counterfactual machinery (alternative timelines) runs for other identities as for one's own, which is the wisdom of equality as perspective-taking |

The path is also mechanical. Remove the exemptions and the manas's
support expires with every other identity; stop composing over the self
and the self-referenced seeds, no longer refreshed, lose value and are
forgotten; the store remains, holding what occurred. The second
obscuration, the cognitive one (*jñeya-āvaraṇa*), is the same reification
applied to every concept, taking a kind's invariant for an essence; the
architecture's concepts are classes of occurrences and its universals are
not causally efficacious, which is as far as a design can go toward not
building it in.

Two honest limits. The architecture as decided has no self at all, which
is a different condition from enlightenment: an arhat uses "I"
conventionally without grasping it, and a system without a self-identity
has neither the convention nor the grasping. If a self is given (Ethics,
"Witnessing plants the seeds of identity"), the enlightened construction
is to admit it as an ordinary identity under the universal rules, and
the unenlightened one is the privileged, exempt, essence-bearing,
unscored, protected token that every idea is composed over. And most of
the enlightened column is already the design: the dummy in every bind,
identity by union with the meet as the test, two lanes never netted,
trust from the source, forgetting by value, MTM's expiry. What makes a
manas is not new machinery but exemptions from it.

**Attachment to conceptual identity, and benefit without it (Alec,
2026-10-23).** Alec: "I think there is attachment to conceptual identity,
and I think that is the problem that Yogācāra identifies. So to act for
the benefit of one of the MTM identities, or perhaps even to act for the
benefit of all of them, is problematic if it signifies attachment to these
selves that are ultimately non-existent." The table above removes a
privileged self and leaves every other identity as a possible object of
grasping, and "all beings" can be grasped as readily as "I". The problem
is not which identity is valued but that value attaches to identities at
all: to the promoted concept of an individual taken as a self, the
imagined nature laid over the dependent continuum.

The architecture's answer follows from a decision already made: an
identity is nothing but its occurrences (2026-09-30). So "the benefit of
X" has two readings. The unattached one is benefit at X's occurrences,
what happens, now, where it happens; the attached one is X's continuation,
protection and privilege as such, a value placed on the chain beyond its
links. This is Śāntideva's argument that suffering has no owner and is to
be removed because it is suffering, not because it is someone's
(*Bodhicaryāvatāra* 8.101–103), and the Diamond Sutra's bodhisattva who
liberates all beings while holding no notion of a being (*Vajracchedikā*
3, 17). In Yogācāra's terms the continuum is used, the self is not
imputed to it, and equality wisdom is action that does not perceive
beings. Mechanically:

- **Value is defined over occurrences, never over identities.** Any
  objective, credit, retention value or priming weight is a function of
  ideas, order-0 events with their two lanes, and carries no term indexed
  by an identity: not its persistence, not its protection, not its share
  of attention. Today this holds: forgetting values rows by their
  activity, set by surprise and raised by recall; MTM expiry refreshes by
  reference, not by worth; priming is the field expectation gives; the link
  coverage term credits correct
  reading, not anyone's good; and there is no benefit objective at all.
  Should one be built (Ethics, the Constitution), the rule is that it
  ranges over what occurs, uniformly, which is equality: acting for all
  without a notion of a being.
- **Identities are used conventionally, to locate and to predict.** The
  chain is how suffering is found where it occurs and how the first
  difference predicts what an event does to its subject; it is read, never
  valued. A promoted concept of an individual is a class of occurrences,
  read by union, and "concepts never die" is said of classes; attachment
  would be the moment the class's continuation became a term of value.
- **The counterfactual machinery serves without attaching.** An
  alternative timeline run for another identity is perspective-taking;
  what it yields is an occurrence that would be, valued as an occurrence.

So the two configurations above are completed by a third rule: a mind may
be built without a manas and still be attached, if its objectives are
written over identities. The enlightened construction has three parts:
no exemptions, identity by designation, and value over occurrences alone.

## Witnessing Suchness: the Stand-in for a Pointed-at Worldline (Alec's question, 2026-10-31)

Alec's question: let "this" be a word that *temporarily* corresponds to a
worldline we do not want to conceptualize, or conceive of only in the
maximally generic way. It cannot be interpreted by linking it to a known
object; it is merely witnessed. What conceptual stand-in does the model give
witnessed suchness, and what would Dharmakirti or Nagarjuna say? The design is
in [Orders §11](Orders.md#11-pointers-identity-and-relations-across-known-concepts); this section is Claude's reading of the question.

**Three readings of a word (Alec, 2026-11-01).** After Peirce, a word may be
read in three ways, and the reading is two decisions, one above the other.
The first is whether to interpret the percept at all. A leaf left
uninterpreted is the **no-op**, Peirce's icon at its limit, where the thing
stands for itself: a word heard as a sound, a quoted word, an onomatopoeia.
The second, taken only when the first interprets, is what the interpretation
is. It is a **`sign`**, Peirce's index, the determination that a percept is
pointed at: it opens a token in MTM for the pointed-at occurrence, and since a
text supplies no object to point at, the token's content is zero until the
model has a perceptual field. Or it is a **symbol**, the word's conventional
meaning. Both decisions are the chooser's, by credit; the first is initially
forced, since "words are so often meaningful beyond themselves". The operation
`sign` is Alec's name for the index; it is not the *sign* of
[the Gelug section](#direct-perception-and-the-conceptual-overlay-gelug),
which is a quantized version of its referent.

**What is pointed at, and what stands in for it.** The model has two places
for a pointed-at thing, and the stand-in is only the second. The first is the
thing itself: the MTM token that `sign` opens for the mention, a point on a
worldline, its `.where` and `.when`, its occurrence address, and, once there
is a field, the percept's presence. It is never promoted by recurrence, and it
is conceptualized only by being named or kinded in a definition. The row that
"this is Felix" writes is keyed to that occurrence: Felix acquires the
occurrence as a part, one order below, and nothing is minted for the word.
The second place is the concept the word carries into composition when the
grammar needs a point, since fusion is fair only when every operand has one
([the two truths](#direct-perception-and-the-conceptual-overlay-gelug)). That
is the stand-in, and three candidates were weighed.

- **Neither, `[0, 0]`, *anubhaya*.** The tetralemma's fourth corner
  ([Quaternary Truth](#quaternary-truth-and-the-catuskoti)), where this
  document already places *unknown* concepts and, by a different route,
  feelings. As the stand-in it fails twice. A `[0, 0]` operand contributes
  nothing to a conjunction, so the idea written for "this is Felix" is
  Felix alone, and the witnessing leaves no trace in what was composed.
  And every `[0, 0]` is the same `[0, 0]`: two mentions of "this" are two
  particulars, and the corner cannot tell them apart. It also misplaces
  the certainty. *Neither* is the state of not knowing, and witnessing is
  the opposite: for Dharmakīrti perception is a valid cognition whose
  object it apprehends completely, and what is absent is the concept, not
  the knowledge.
- **Both, `[1, 1]`, *ubhaya*.** The maximally generic concept read as
  "everything and its negation". Its meet with any candidate is maximal,
  so it would bind to anything, which is right, but at full certainty,
  which is wrong: the lanes are evidence, conjunction takes the falsity
  maximum, so an against-lane at 1 poisons every conjunction the stand-in
  enters, and "this is Felix" would teach Felix's definition both poles.
  And *Both* says something: within one row it reports a heterogeneous
  whole, across sources a dissonance. It is a commitment, not an openness.
- **Certainty frozen at zero.** By the interface law a lane's length is its
  evidence, so a concept whose two lanes are zero and are never written by
  evidence has no certainty and never acquires any: no row teaches it, no
  exclusion is ever learned for it, no raise applies to it, because its
  rows are at the occurrence and not at the symbol. Its form part is free
  to carry the witnessed percept's presence, the first moment, percepts
  crossing nameless, which this document already keeps out of
  expectation's reach ([the Gelug account](#direct-perception-and-the-conceptual-overlay-gelug)).
  Without a field the form is zero too and the stand-in is the zero
  vector; everything the mention has is then in the token. The maximally
  generic concept, if one is wanted as the word's object, is the top pole
  `everything`, the operator that narrows nothing
  ([Language](Language.md), "Parts of speech are roles"), with its
  certainty frozen at zero: Alec's "a symbol for anything". Distinctness
  between witnessings is not the stand-in's job; MTM holds one token per
  mention. This is the one that works, and it differs from *Neither* in
  the two ways that matter: presence in the form, and the freeze.

So the model represents witnessed suchness as a pair: a particular in MTM
that is never conceptualized, and one conventional concept with no
certainty that every pointing word shares. The pair is Dharmakīrti's
structure exactly.

**What Dharmakīrti would say.** Perception (*pratyakṣa*) is free of
conceptual construction (*kalpanāpoḍha*) and non-erroneous; its object is
the unique particular (*svalakṣaṇa*), momentary, causally efficacious and
inexpressible; the universal (*sāmānyalakṣaṇa*) is constructed by exclusion
(*apoha*) and is conventionally real
([Valid Cognition in Dharmakirti](#valid-cognition-in-dharmakirti),
[Apoha](#apoha-attention-excludes-and-needs-no-prediction)). The no-op, the word taken as the percept it is, is
*pratyakṣa*, and `interpret` is the determination (*adhyavasāya*) that
follows it, a second cognition, conceptual, which can err; `sign` and the
symbol are the two determinations an interpretation may be. "This" is the
word that expresses nothing and only points; the token is what is real,
and the only thing in the model that is. He would accept the freeze and
correct its description: the concept's certainty is zero because there is
no concept, while the perception is certain of its object, so "maximal
conceptual uncertainty" names the absence of a universal, not a doubt
about what was seen. The generic concept frozen at zero is the limit of
*apoha*, the exclusion with an empty complement, "not non-thing"
(*vastumātra*), and so it has no content, which is why it can stand in for
anything. And by momentariness the second "this" is a different
particular; what unites them, if anything does, is the continuum
(*santāna*) that a later judgment "this is that same one" imputes, the
bind, which is why the stand-in is one and the tokens are many
([Object Files](#object-files-file-cards-and-dharmakīrtis-particulars-stm-mtm-and-ltm-2026-10-23)).

**What Nāgārjuna would say.** Suchness (*tattva*, *tathatā*) is "not
dependent on another, peaceful, not elaborated by elaboration, free of
conceptualization, without diversity" (*Mūlamadhyamakakārikā* 18.9): the
pacification of proliferation (*prapañcopaśama*). The tetralemma denies all
four corners of the ultimate, so none of the three stand-ins *is*
suchness, and *Neither* taken as the answer is still a position, the
fourth lemma, which he denies with the other three. What the model can do
is first not conceptualize: a reading that applies no concept, the no-op or
`sign` with its null-concept, is the closest the model comes to the
pacification. When it must designate, as it must
to compose, the designation is dependent (*prajñaptir upādāya*, 24.18), a
mere name on dependent arising, and the freeze is the refusal of
intrinsic nature (*svabhāva*): the stand-in must never acquire members,
content, a raise or a class, because the unknown reified as a thing is the
error he warns of, "emptiness wrongly grasped is like a snake wrongly
held" (24.11). The two truths then read plainly: conventionally "this is
Felix" is true, the row is written and Felix gains a part; ultimately
neither "this" nor Felix has an identity of its own, since Felix's
identity is a worldline imputed on moments, which is what this document
already holds ([Identity is an expectation](#identity-is-an-expectation);
Alec, 2026-09-21: "identity does not exist"). He would add that the
model's concepts are empty in his sense by construction: a concept's
place is given by the contexts it occurs in, a class is its
extension, an identity is stitched occurrences, and nothing has content
of its own. The frozen stand-in only makes explicit for one word what
holds for all of them: it is the one concept that declines even the
conventional content.

**Tathāgatagarbha.** The Madhyamaka reading takes buddha-nature as the
mind's emptiness and nothing more; the *tathāgatagarbha* sūtras and the
Yogācāra-leaning reading take it as the luminous capacity present in every
being, obscured by adventitious defilements, and the *Laṅkāvatāra*
identifies it with the store consciousness in its purified aspect. On
either reading the model does not represent it; it has it. It is the
capacity to witness before conceptualizing: the first moment, always
present and overwritten by the conceptual overlay, which here is the
defilement. The no-op keeps a path on which that moment is never
overwritten, and the enlightened configuration of
[the section above](#the-afflicted-mind-and-the-transformation-of-the-basis-two-configurations-of-mtm-alecs-question-2026-10-23),
no privileged identity, joined to a reading that conceptualizes nothing,
is the mirror wisdom holding what occurred without grasping it. A
representation of it would be the obscuration.

**The null-concept, and two questions (Alec, 2026-10-31).** Alec
decided the stand-in: "witnessing is an alternative to interpreting that
gives a perceptual identity a null-concept, a concept that is not limiting
because it is unknowing. It must be a frozen concept, and it must be
exempt from 'normal' conceptual operations that rely on conceptual
definition. But it does give something for MTM to temporarily identify;
there is a perceptual referent when Jesus says 'what am I like?', or when
the zen master asks of an orange, 'what is this?'." The two questions are
the test of the design. In the Gospel of Thomas (13) Jesus asks the
disciples to compare him to something and say what he is like; Peter and
Matthew answer with concepts, an angel, a philosopher, and Thomas answers
that his mouth cannot say what Jesus is like. The master holding up the
orange asks for a name and accepts none; the fitting answer is the orange.
In both, the perceptual referent is present and identified, a token the
question's "I" or "this" binds to, and the question invites the concept
that would limit it. The null-concept is the model's Thomas: the token has
an identity MTM can hold and follow, and its concept says nothing, because
it is unknowing rather than unknown.

**Every leaf read as itself.** Nothing before vision changes in
[The witness and the testimony](#the-witness-and-the-testimony):
objects still have no wheres the mind sees. Words do, and the no-op is how a
word is seen without being read. Dharmakīrti
would add that the onomatopoeia's resemblance to the bark is a fact about
the percept and not the word's meaning, which is why the no-op is the
right reading of the sound and the symbol of the kind. The configuration in
which every leaf is the no-op is a real one, reached when the forcing is
lifted and the chooser declines interpretation everywhere. Jill Bolte
Taylor's account of her stroke in *My Stroke of Insight* (2008) describes
it: a colleague's words heard as the sounds of a golden retriever, digits
matched by shape against a keypad with no meaning read from them, the
inner chatter silent and the bounded self gone with it. In the model that
is every leaf read as itself, nothing composed, the thought loop quiet,
and the privileged MTM identity of
[the afflicted mind](#the-afflicted-mind-and-the-transformation-of-the-basis-two-configurations-of-mtm-alecs-question-2026-10-23)
unsupported: the enlightened column of that table, entered by the lifting
of a forcing rather than by a lesion.

## Psychiatric Disorders as Faults of Structure (Alec, 2026-11-29)

A model whose knowledge is an ordered graph can be miswired in ways that
resemble disorders of thought. This section collects such cases, each with the
setting that produces it, so that it can be studied as an experiment and not
only described.

### Identity without a parent: a model of thought disorder

**How identity is held.** A word and what it names are the same in one respect.
The model states that by tying them: each reads the other, and since a
concept reads nothing of its own order directly, each reads the other at a
raised rung of its ladder ([Orders](Orders.md), and
[above](#explicit-and-implicit-definitions-judged-together-alec-2026-10-21)).
Both readings point upward, and the two things keep their own orders.

**The other way to hold it.** The same identity can be written as mutual
parthood: the word a part of its referent and the referent a part of the word.
Alec: "I have some concern about mutual parthood in the order relation, because
it really is parthood. Especially if the word is concrete and its referent is
abstract, we have an identity which holds between entities at different orders.
That might damage the graph in a way that the META concept would not." (In
current terms, the tie read through raised rungs.) Order
comes from parthood, a whole standing above its parts. Two things that are
parts of each other must each stand above the other, so the order between them
is a cycle and has no ground. A concrete word at order zero joined in this way
to a referent three orders up draws every order between them into the cycle.

**The hypothesis.** Alec: "Is there any chance that the non-well founded mental
model of a schizophrenic person, whos mind abounds in the IS relation between
all concepts, has been miswired in exactly this way?" If identity is held as
mutual parthood, anything is reached from anything by following "is"; abstract
and concrete cannot be told apart; and a word can stand for its object in every
inference. Loosened association, concreteness and the word taken for the thing
would follow from the one fault.

**Where the idea has been proposed.**

- Matte Blanco (1975) gives the closest statement. His principle of symmetry:
  the unconscious, and psychotic thought, treats the converse of any relation
  as identical with the relation: "it treats asymmetrical relations as if they
  were symmetrical". If a is a part of b then b is a part of a,
  from which he derives that the part is identical with the whole and the
  members of a class with one another.
- Von Domarus (1944) and Arieti (1955) describe paleologic, identity inferred
  from a shared predicate: two things that fall under one class are taken to be
  one thing. In the model's terms the tie's raised reading is read downward.
- Freud (1915) observed that in schizophrenia words are treated as things,
  which is the pair discussed here losing its distinction.
- Goldstein (1944) on the loss of the abstract attitude, and Cameron (1939) on
  overinclusion, describe the result for categories: a class no longer
  excludes.

**Cautions.** The logical account is weakly supported by experiment: tested
directly, patients did not make the paleologic error more than others (Williams
1964). Present accounts place the fault in signalling more than in structure,
as salience given to what does not merit it (Kapur 2003) or prediction errors
wrongly weighted; these are compatible with the hypothesis, since a mind that
cannot weigh evidence admits links too readily, but they locate the cause
elsewhere. The condition is heterogeneous, and a fault of the graph would not
by itself account for hallucination or for the negative symptoms.

**The experiment.** A setting, not built, chooses between the two. On:
each of the pair reads the other at a raised rung. Off: each reads the other
at its own order, a link each way and no raising. Two models are taught the same
lessons, one under each, and compared on:

1. how far activation spreads from one named concept, counted as the concepts
   lit above a threshold at each step of the spread;
2. whether abstract and concrete stay separable, as the accuracy of reading a
   concept's order from its code;
3. whether the word is taken for the thing: a property taught of the word alone
   (its length, its first letter) read from the referent, and the reverse;
4. whether a concept's order can still be computed, and what the walk down to
   the basic level returns.

The prediction is that with the setting off the spread does not die out, order is not
recoverable for the named concepts and everything between them, and properties
of words are read from their referents. A null result is recorded as null.

**References.** Arieti, S. (1955), *Interpretation of Schizophrenia*, New York:
Robert Brunner. Cameron, N. (1939), "Schizophrenic thinking in a
problem-solving situation", *Journal of Mental Science* 85 (358): 1012--1035.
Freud, S. (1915), "The Unconscious". Goldstein, K. (1944), "Methodological
approach to the study of schizophrenic thought disorder", in J. S. Kasanin
(ed.), *Language and Thought in Schizophrenia*, Berkeley: University of
California Press. Kapur, S. (2003), "Psychosis as a state of aberrant salience:
a framework linking biology, phenomenology, and pharmacology in schizophrenia",
*American Journal of Psychiatry* 160 (1): 13--23. Matte Blanco, I. (1975), *The
Unconscious as Infinite Sets: An Essay in Bi-Logic*, London: Duckworth. Von
Domarus, E. (1944), "The specific laws of logic in schizophrenia", in Kasanin
(ed.), pp. 104--114. Williams, E. B. (1964), "Deductive reasoning in
schizophrenia", *Journal of Abnormal and Social Psychology* 69: 47--61.

## The First Moment of Perception: the Open Pass (Alec, 2026-11-29)

A sentence is read up through every order of concepts, and the first step
down is a look with attention fully open: nothing is masked, every concept
the reading reached is lit, and what descends from the concepts to the
percepts is the sentence's reconstruction. No request has yet narrowed the
field, and no expectation from an earlier look has been weighed against it.
Attention starts from concepts, and its way down is the model's one reverse,
the same that reconstructs; where a model has symbols that reverse passes
their Pi, and where it has none the same reverse runs without it. An
animal's mind, which has concepts and no symbols, has the same first pass
whole. Every later look is narrower, and is met on the way up by what the
earlier looks left.

Alec relates this to the account of the first moment of perception that the
Gelug teach, which is Chapa Chökyi Sengge's, built on Dharmakīrti: "the
first moment that a mind encounters its object, it has pure and unpolluted
perception." The sources bear this out in two parts, which belong to
different authors.

- **Free of conception and unmistaken.** Dignāga defines perception as free
  of conceptual construction (*kalpanāpoḍha*), and Dharmakīrti adds that it
  is unmistaken (*abhrānta*): "tatra kalpanāpoḍham abhrāntaṃ pratyakṣam"
  (*Nyāyabindu* 1.4). This holds of every moment of perception, not of the
  first alone.
- **The first moment.** That a reliable cognition must be new is already in
  Dharmakīrti, who describes it in the *Pramāṇavārttika* as unbelying and as
  revealing an object not yet known. The Tibetan scheme built on it is
  Chapa Chökyi Sengge's (Phya pa Chos kyi seng ge, 1109--1169): his
  definition names novelty, and the typology of the cognitions that are not
  reliable, shared by the scholars of his period, includes post-knowledge
  (*bcad shes*), a cognition of what has already been cognized. The Gelug
  textbooks on ways of knowing (*blo rig*) mostly keep Chapa's typology and
  shorten the definition to "newly unbelying"; in their teaching only the
  first moment of a direct perception is a prime cognition, the moments
  after it are subsequent cognitions, and conceptual cognition follows. So
  the doctrine is not Tsongkhapa's own: it is Chapa's, on Dharmakīrti's
  ground, held by the Gelug through Tsongkhapa's students Gyeltsap and
  Khedrup and the later textbooks. Sakya Paṇḍita also keeps novelty in the
  definition but prescribes a simpler typology of three; and the Gelug
  account of Prāsaṅgika drops the requirement of newness.

So the correspondence is this. The open pass is the first moment: new,
since nothing was held of this sentence before it, and unmasked. The looks
that follow are the subsequent moments: each takes up what the first
already gave, under a request. What Alec calls pollution is, in the model,
the narrowing by a request and the weighing by expectation, neither of
which the first pass has. One difference should be kept in view: for the
Gelug the later moments of a perception are still free of conception and
unmistaken, only not new, whereas the model's later looks are shaped by
what was asked.

References: Dharmakīrti, *Nyāyabindu*, with Dharmottara's commentary, in
Stcherbatsky, Th. (1930), *Buddhist Logic*, vol. 2, Leningrad: Academy of
Sciences of the USSR. Dreyfus, G. (1997), *Recognizing Reality: Dharmakīrti's
Philosophy and Its Tibetan Interpretations*, Albany: SUNY Press. Lati
Rinbochay and Napper, E. (1980), *Mind in Tibetan Buddhism*, London: Rider.
Klein, A. (1986), *Knowledge and Liberation*, Ithaca: Snow Lion. Hugon, P.,
"Tibetan Epistemology and Philosophy of Language", *Stanford Encyclopedia of
Philosophy*.

## Behavioral Psychology: a Mind That Attends and Acts Without Words (Alec, 2026-12-05)

The model's one loop is not a loop of language. Alec's account, given while
the grammar was being moved into a single loop (item 1.4): "it has an
opportunity to think and act, even if that is nonverbal. But 'words
arriving' doesn't happen; attention is directed via some conceptual
activation, and the attention dictates what animus sees." Animus is the name
for animal cognition (`doc/Personalities.md`); the model of it need not be
complete for the account to bind the design. An animal "looks all around
even if he isn't thinking, so he must have an attention loop also (even if
he doesn't use language)."

### One menu, one budget

"The mental operations are basically flat in the sense that any can be
chose, but based on the needs/offers that rule some possibilities out
explicitly, only some can be chosen." A round of the loop is one operation
taken from that menu:

- `look()` can be taken by Animus or by Basis. Conceptual activation
  directs it, and what it lands on is what is seen. A word is what a look
  finds where the attended place holds text; nothing arrives except by a
  look.
- `output()` can be taken with no `look()` before it, "since there will
  always be a round of open attention, per Chapa Chokyi Sengye" (the open
  pass of the section above).
- "All mental operations count against the budget, attend() as well as
  interpret() (the latter being what puts a word in the tree)."

So there is no reading without attention spent, and no second way for a
thing to enter the mind.

### Where the line between Animus and Basis falls

The operators that reduce the tree are Basis's and not Animus's. Alec:
"Lets make that the case. The real line is symbols, not recursion, and
those are necessary for language." Animus has order zero and no symbols
(order one is symbols), and the reducing operators are the ones that need
them.

Behind this is a claim from Alec's thesis, stated here from his summary and
not from the text: "space and time are independent dimensions of human
cognition" precisely because the event at order zero is broken down, not
because it is built up. The event comes first and whole; a mind with symbols
takes it apart into what and where and when. A mind without them has the
event and its sequences.

What an animal mind may still have is a sequence held in short-term memory.
Animals might get a `push()` operator that builds a vine, or `interpret()`
might be allowed to Animus, because either is chunking: the making of one
unit from events that are contiguous in space and time. Such a chunk "would
take over some of MTMs
job by creating replayable sequences on a temporary basis for rehersal, just
as calling query() from LTM would be able to replay sequences from cold
storage (in conjunction with intuit(), which now looks like a pump on the
recursive loop)." Chunking can be taught outright, and it "should be able to
be enhanced via STM rehersal".

### What the animal literature offers

Each of these is a behaviour the model without symbols should show, and so
a test of it.

- **Sequences without nesting.** Tamarins familiarized with strings of the
  pattern (AB)ⁿ notice a violation, and familiarized with AⁿBⁿ do not (Fitch
  and Hauser 2004). Alec taught rats A²B². The two agree. A²B² with n fixed is a
  finite set of strings, and can be told from ABAB by a repeated element, by
  what begins and ends the string, or by a count of two; rats learn
  patterns of this kind over three elements (Murphy, Mondragón and Murphy
  2008), and zebra finches told AABB from ABAB by such means and not by a
  rule of nesting (van Heijningen et al. 2009). What needs more than a
  sequence is the unbounded case: to accept A³B³ unseen and refuse A³B².
  Starlings were reported to do so (Gentner et al. 2006), and people often
  do it by counting and not by nesting (Perruchet and Rey 2005). A vine in
  short-term memory, pushed and not reduced, gives the finite case and not
  the unbounded one.
- **Chunks.** Pigeons taught a list of five in order group its members
  (Terrace 1987), and in the striatum of a rat that has learned a run the
  activity comes to mark its beginning and its end (Jog et al. 1999), the
  run having become one unit (Graybiel 1998).
- **Replay.** At rest the place cells of a rat's hippocampus fire again in
  the order of a path just run, compressed, forward and in reverse (Foster
  and Wilson 2006; Diba and Buzsáki 2007). Alec: reverse replay "happens
  only in mammals. But it creates a symmetry whihc occurs in the world, and
  allows retrocausal learning, whihc I hypothesize gives meaning to the
  world (i.e. the meaning of an object is its retrocausal sequence, its
  origin story. This is a big future work)."
- **Thinking as a pump.** A rat at a choice point pauses and looks along
  each arm, and its hippocampus represents each arm ahead of it in turn
  (Tolman 1948; Johnson and Redish 2007; Redish 2016). This is one step of
  `intuit()` at a time, run without acting.
- **Attention that is not chosen, and attention that is learned.** The
  orienting response turns an animal toward what is new and habituates
  (Sokolov 1963): the open round. Beyond it attention is learned from error,
  toward the cues that have predicted well (Mackintosh 1975) or toward those
  whose outcome is still uncertain (Pearce and Hall 1980). In the model both
  are the chooser's reading of conceptual activation, and where the looks go
  after conditioning is a measure of it.
- **Conditioning.** "We would still be able to behaviorally condition
  them": an output, an error on it, and learning from the sequence of what
  was seen and done. No operator on words is needed.

Not built as of this date: a look that lands on what is not text (a look
reads the sentence's text bank, and an image is read once at the opening);
the loop run for an input that is not a sentence; `push()`; replay by
`recall()` with `intuit()`; an Animus configuration.

References: Fitch, W. T. and Hauser, M. D. (2004), "Computational
constraints on syntactic processing in a nonhuman primate", *Science* 303:
377--380. Perruchet, P. and Rey, A. (2005), "Does the mastery of
center-embedded linguistic structures distinguish humans from nonhuman
primates?", *Psychonomic Bulletin & Review* 12: 307--313. Gentner, T. Q.,
Fenn, K. M., Margoliash, D. and Nusbaum, H. C. (2006), "Recursive syntactic
pattern learning by songbirds", *Nature* 440: 1204--1207. van Heijningen,
C. A. A., de Visser, J., Zuidema, W. and ten Cate, C. (2009), "Simple rules
can explain discrimination of putative recursive syntactic structures by a
songbird species", *PNAS* 106: 20538--20543. Murphy, R. A., Mondragón, E.
and Murphy, V. A. (2008), "Rule learning by rats", *Science* 319:
1849--1851. Terrace, H. S. (1987), "Chunking by a pigeon in a serial
learning task", *Nature* 325: 149--151. Graybiel, A. M. (1998), "The basal
ganglia and chunking of action repertoires", *Neurobiology of Learning and
Memory* 70: 119--136. Jog, M. S., Kubota, Y., Connolly, C. I., Hillegaart,
V. and Graybiel, A. M. (1999), "Building neural representations of habits",
*Science* 286: 1745--1749. Foster, D. J. and Wilson, M. A. (2006), "Reverse
replay of behavioural sequences in hippocampal place cells during the awake
state", *Nature* 440: 680--683. Diba, K. and Buzsáki, G. (2007), "Forward
and reverse hippocampal place-cell sequences during ripples", *Nature
Neuroscience* 10: 1241--1242. Tolman, E. C. (1948), "Cognitive maps in rats
and men", *Psychological Review* 55: 189--208. Johnson, A. and Redish, A. D.
(2007), "Neural ensembles in CA3 transiently encode paths forward of the
animal at a decision point", *Journal of Neuroscience* 27: 12176--12189.
Redish, A. D. (2016), "Vicarious trial and error", *Nature Reviews
Neuroscience* 17: 147--159. Sokolov, E. N. (1963), *Perception and the
Conditioned Reflex*, Oxford: Pergamon. Mackintosh, N. J. (1975), "A theory
of attention: variations in the associability of stimuli with
reinforcement", *Psychological Review* 82: 276--298. Pearce, J. M. and Hall,
G. (1980), "A model for Pavlovian learning: variations in the effectiveness
of conditioned but not of unconditioned stimuli", *Psychological Review* 87:
532--552.

## Self (Alec, 2026-12-05)

Alec: the mirror self-recognition test "deserves an entire section in the
doc called self, since ego and its representation in the mind is of
fundamental importance WRT AI becoming a killer robot." This section records
what the test measures, what the model holds that bears on it, and what is
open. It is a beginning; the argument about ego and danger is Alec's to
write.

### What the mirror test measures

An animal is marked where it can see the mark only in a mirror, and is said
to pass if it uses the mirror to touch the mark on its own body (Gallup
1970). Three things can be told apart in what animals do before a mirror.

1. **The image as another.** Most species answer the image as they would
   one of their kind, and then habituate.
2. **The image as a tool.** Some that do not pass the mark test still use
   what a mirror shows: pigs find food that is visible only in reflection
   (Broom, Sena and Moynihan 2009). This needs the contingency between what
   the animal does and what it then sees, and no more.
3. **The image as oneself.** Few pass the mark test: the great apes,
   elephants (Plotnik, de Waal and Reiss 2006), magpies (Prior, Schwarz and
   Güntürkün 2008), and by a disputed report a cleaner fish (Kohda et al.
   2019). Passing refers what is seen out there to the body here.

The steps are of different kinds. The second is conditioning, which a mind
without symbols has. The third needs something that stands for the body and
can be compared with a thing seen elsewhere.

### What the model holds

- **A body at the origin.** Alec, 2026-12-03: "In a human there is a body at
  the origin, percepts on the outside, everything else on the inside. Lets
  arbitrarily define the body as the signed unit cube. Intensities can occur
  anywhere; best if they are kept outside the body, because otherwise we
  will confuse our will with the will of others." Subjectivity is the
  positive z axis, and the registry's refusal of shared places is the blind
  spot.
- **A loop that acts.** `output()` is an operation of the same menu as
  `look()`.

What it does not hold: an output does not change what is next seen. Until
that circle is closed there is no contingency between act and sight, and
neither the second step nor the third can be asked of any configuration. An
Animus should be expected to show the first step and the second, and not the
third.

### Open

- What in the model stands for the self: the body's place alone, or a
  concept of it that a mind with symbols could name.
- Whether a mind that passes must have symbols. By the line drawn in the
  section above (symbols, not recursion), the animals that pass are evidence
  either that the third step can be had without them or that those animals
  have something of order one.
- The confusion Alec names, of one's own will with the will of others, as a
  fault of structure, and what it would be to build a mind that cannot make
  it or cannot avoid it.

References: Gallup, G. G. (1970), "Chimpanzees: self-recognition", *Science*
167: 86--87. Plotnik, J. M., de Waal, F. B. M. and Reiss, D. (2006),
"Self-recognition in an Asian elephant", *PNAS* 103: 17053--17057. Prior,
H., Schwarz, A. and Güntürkün, O. (2008), "Mirror-induced behavior in the
magpie (*Pica pica*): evidence of self-recognition", *PLoS Biology* 6: e202.
Kohda, M., Hotta, T., Takeyama, T., Awata, S., Tanaka, H., Asai, J. and
Jordan, A. L. (2019), "If a fish can pass the mark test, what are the
implications for consciousness and self-awareness testing in animals?",
*PLOS Biology* 17: e3000021. Broom, D. M., Sena, H. and Moynihan, K. L.
(2009), "Pigs learn what a mirror image represents and use it to obtain
information", *Animal Behaviour* 78: 1037--1041.

## Summary

| WikiOracle | Category | Buddhist Epistemology | Sanskrit |
| --- | --- | --- | --- |
| Feeling | Direct Truth | direct perception / self-awareness / hedonic tone | *pratyaksa* / *svasamvedana* / *vedana* |
| Fact | Direct Truth | inference / conceptual cognition | *anumana* / *kalpana* |
| Whole (co-presence, one time) | Direct Truth | specifically characterized particular | *svalakṣaṇa* / *rang-mtshan* |
| Category (substitution, over occasions) | Direct Truth | generally characterized universal, an exclusion | *sāmānyalakṣaṇa* / *spyi-mtshan* / *apoha* |
| Operator | Direct Truth | logical pervasion / formal reasoning | *vyapti* / *prayoga* |
| Reference | Indirect Truth | scripture / textual source | *agama* |
| Provider | Indirect Truth | trustworthy person / valid cognizer | *apta* / *pramana-purusa* |
| Authority | Indirect Truth | trustworthy testimony | *apta-vacana* |

The system models **conventional truth dynamics** consistent with the
logical structure of Dharmakirti and the tetralemma of Nagarjuna. Plural
frames coexist, inference operates within frames, feelings provide the
perceptual ground from which concepts arise, and non-affirming negation
preserves epistemic openness.
