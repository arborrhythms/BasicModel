# Future work

Directions that are decided but not yet specified or built, each with the
decision that opened it and the reasons that constrain it. The current design
is in the other documents; what is scheduled, and in what order, is in
[todo](../todo.md). The main training run is the full training session,
where the learning measurements named below are taken. Section-local future-work lists elsewhere
([nouns from PartSpace, adjectives from WholeSpace](DevelopmentHistory.md#future-work-nouns-from-partspace-adjectives-from-wholespace),
[SymbolFirewall](SymbolFirewall.md#future-work-out-of-scope-for-this-pass))
stay where they are.

## After the Item 1.0 device gates

- Stabilize [MTM as a resident cache of LTM ideas](Testing.md#mtm-as-the-resident-cache-of-ltm-ideas-experimental-2026-12-16).
  Verify eviction, pending sweeps and checkpoint recovery before changing authority.
- Extend device selection to typed interactive thought. Preserve the existing
  executor as a reference for choices, receipts and work spent.
- Move remaining cold vocabulary, chunk, concept and relation growth, ledger
  expansion, pair reads and Space catalog maintenance to the brick boundary.
  Any operation shown to stall the measured brick or retain its buffers under
  the 0.35 watermark remains an [Item 1.0 blocker](../todo.md).
- **Cross-order 1-tick Sigma/Pi pipelining (Alec, 2026-12-21).** Today ascent
  (`_compose_at_rows`) and descent (`Salience.imagine`) loop serially over
  geometrically tapering orders (`room >> order`), producing small Metal GEMMs
  at upper orders (`64–256` rows at `L=1`). Reading order `k - 1` from one tick
  ago removes the intra-tick dependency so all orders can be stacked into one
  large Pi GEMM and one large Sigma GEMM per direction (roughly `4x` fewer
  kernel launches and higher Metal occupancy), at the architectural cost of
  `K`-tick propagation latency across `K` orders. Deferred until after Item 1.0
  because it changes single-tick semantics and round budgets.
- **[Intension/Extension Duality, Explicit `project()` (`k:k`) & Imagination](plans/2026-12-21-intension-extension-duality-and-imagination.md) (Alec, 2026-12-21).**
  Aligns word-tree and object-tree orders (`k:k` above flat lexical leaves) via
  `interpret`/`symbolize`, adds an explicit `project()` (`1 → 1`, `orders="k:k"`)
  operator for per-lane sparse von Neumann neighbor projection so `extend()`
  unfolds naturally, pairs intension and extension forms of mereological
  operators under a commuting-square homomorphism, and handles empty-extension
  ideas ("ice in a hot climate") via Project → Imagine → Examine on a marked
  imagined surface (waking `alpha = 0` unchanged). **Scheduled as Item 0.9 in
  [todo.md](../todo.md) (next item after Item 1.0 closes).**
- **[Online Critic, Zero `CostTape` & Full-Bandwidth Chooser](plans/2026-12-21-online-critic-zero-tape-and-full-bandwidth.md) (Alec, 2026-12-21).**
  Retires `CostTape` via online 1-step $\text{TD}(0)$ (optional parameter-shaped
  $\text{TD}(\lambda)$) with `lag`-slot online `network.downward` control `dx`,
  and removes the frozen `AttentionNetwork.encoder` trunk while preserving full
  `SharedEncoding` bandwidth (Option A). **Scheduled with Item 0.9 in
  [todo.md](../todo.md).**
- <a id="the-removal-of-obscurations"></a>**The removal of obscurations (Alec, 2026-12-22).**
  See [FormalSpec §0.2](FormalSpec.md#the-removal-of-obscurations),
  [§3.1.1](FormalSpec.md#modal-state-equation),
  [stateEquation.md](stateEquation.md),
  [SpiritualProblems.md](SpiritualProblems.md), and
  [Local Freedom under Global Constraint](background/lfgc.pdf)
  ([markdown](background/lfgc.md), DOI `10.5281/zenodo.18644302`), whose
  two-boundary TSVF/ABL formulation supports deterministic two-boundary waking
  `.state` (without hidden random variables) and ABL-style global normalization
  via `DividingNeuron`. Measure global luminosity
  under the simultaneous projection of all memories into cognitive space to
  detect dark, interfering regions where conflicting properties or verbs
  conflate onto the same conceptual coordinates, and contextualize them
  without collapsing into false objectivity or nihilism. Concrete deliverables:
  1. **Interaction-based `.state` equation:** Replace raw top-down attention
     on `.state` with the realized encounter and signed boundary discrepancy
     $s(I, O) = (z(I, O),\ e_{\text{mind}})$, where
     $z(I, O) = \frac{\alpha_{\text{world}} I + OI + \alpha_{\text{mind}} O}{\alpha_{\text{world}} + 1 + \alpha_{\text{mind}}}$ and
     $e_{\text{mind}} = z - O$. This incorporates our known $(O, \alpha_{\text{mind}}, \alpha_{\text{world}})$
     and cleanly separates fulfillment, frustrated will, unsought arrival, and
     quiet absence while keeping waking `.state` deterministic (routing
     unobserved external cause into the unexplained-mass channel $u_j$).
     *(Deferred code/XML rename: align `b = world_weight(beta)` and `alpha`
     in `SensoryField.py` / `model.xml` after Codex's active branch lands.)*
  2. **Ergodicity in imagination (`imagine()`):** When live external input
     $I$ is absent during mental simulation, model unobserved external
     will/determination with a bounded ergodic random process drawing
     $\tilde{I}$ within the $(\alpha_{\text{world}}, \alpha_{\text{mind}})$ / unexplained-mass envelope,
     evaluating $s_{\text{imag}} = (z(\tilde{I}, O),\ e_{\text{mind}}(\tilde{I}, O))$
     so counterfactual simulation tests plans across plausible external wills
     rather than a single deterministic echo.
  3. **`.state` parsimony pressure (anti-relativism guard):** Prevent
     `.state` over-splitting by splitting perspective only when both
     conflicting observations consistently survive world reconstruction, rather
     than inventing new perspectives to compartmentalize away real factual
     contradictions.
  4. **Multi-agent dyadic stability tests (beyond single-step activation
     contraction):** Empirically test two coupled adapting BasicModel instances
     ($I_A = T(O_B)$, $I_B = T(O_A)$) over long horizons to verify
     **weight-level and policy-level** stability (checking for limit cycles,
     lock-in, or manipulative drift beyond single-step $z(x, x) < x$
     contraction).

## Learned identity components: the gates still owed

The mechanism is built: gradient sparse coding for the change columns, with
individuals as native concept rows
([Gradient flow](GradientFlow.md#trained-total-and-diagnostic-objectives)).
Learned identity, verb reuse and natural determiner cues remain unproven until
the trained checkpoint of the main training run, on all declared seeds. The
gates that would show them: held-out anaphora against the earlier rule-based
binding at matched exposure; verb reuse, one change column for one event kind
across held-out streams; prediction error against a detached-target control;
shuffled-order and renamed-vocabulary controls; and the determiner cue, `bind`
preferring a new referent after an indefinite determiner and an earlier one
after a definite, against a shuffled-determiner control. The harness for them
is the test development pass's.

Two limits stand whatever the gates show: the components say which individuals
are present and which change occurred, not who did what to whom, which stays
with the closing's role slots (and co-variation cannot separate two things in
one frame); and they read only the conceptual content band, never the `.where`
and `.when` bands. The detached role view carried beside the native occurrence
anchor is transitional and is retired in the final housekeeping.

<a id="placement-from-the-registered-priming-surface-one-metric-for-sbow-diffusion-and-bind-alec-2026-10-20-proposed-with-the-objective-to-decide"></a>

## Placement from the registered priming surface: the second-order context (Alec, 2026-10-20)

Alec: "can the priming surface be used to do the SBOW after registering
the context on that surface? I think there is a shared metric here that we
are not taking advantage of." The objective was decided as proposed on
2026-10-22 and is built: at each kept close a word's meaning code takes one
step that raises its meet ratio with the placed codes of its own order that
the field activates and lowers it against sampled negatives, in the one
conceptual space of [Orders
§10](Orders.md#10-orders-are-learned-definitions-raise-three-compositions-lower)
(`MereologicalCodes.place_rows`), so the overlap that drives `bind`'s content
term and placement is one quantity.

What remains is the second-order context. Skip-gram with negative sampling
factorizes the shifted co-occurrence PMI (Levy & Goldberg 2014); random-walk
embeddings factorize the *diffused* co-occurrence, the sum of powers of the
normalized adjacency (Qiu et al. 2018, NetMF). A registered surface that
diffuses is that object, and reading it would give placement the words that
never co-occur but share neighbours. As built the context of placement is
the field at every order, what is present and what the folds give from it (a
token's types among them), read before any weighting by likeness of places;
it does not diffuse, and placement never reads the predicted spread, so its
context is first-order co-occurrence carried up to the types. Two constraints
hold for any return of the diffused context:

- Placement reads what was observed, never a prediction computed from the
  codes it places, and in conceptual space's own metric, never the percept
  cube's: forms and meanings do not share a metric
  ([SymbolFirewall](SymbolFirewall.md)).
- Collapse is the risk: a code that is everything overlaps everything. The
  negatives are the brake, and the measurement is the collapse diagnostic: the
  mean meet ratio against random codes must not rise while the ratio against
  context rises.

## 1. Operation profile: optimal versus human

**Decision (Alec, 2026-09-16).** Parameterise optimal versus more-human
operation so that both can be explored in one model. One `<operation>`
element in `model.xml` (`optimal` | `human`, default `optimal`) selects the
human-like behaviour for every item that
[Philosophy.md](Philosophy.md#discrepancies) marks **profile**:

| Item | `optimal` | `human` |
|---|---|---|
| Default belief | Cartesian: comprehension registers at trust `0`; provenance asserts | Spinozan: comprehension asserts at provenance trust; unbelieving is a later revision |
| Verbatim retention | generation from stored structure | generation from stored structure |
| Forgetting | the least active rows under pressure (§2) | same pressure-driven pass (§2) |

The profile is a switch over documented behaviours, never a hidden
heuristic; each behaviour has its own test under both settings. Params.md
gains the element when the first profile-dependent behaviour lands. The
element is not built, in `model.xml` or in code.

The default belief does not wait for it. Alec, 2026-11-11: "Trust of percepts
is 1, seeing is believing. After word-concepts are turned into
object-concepts, though, trust is uncertain (0) to start with." That is the
`optimal` column, and it is built for a sentence: a sentence of a
conversation is written at trust zero, and nothing changes a stored trust
after. The object a read word reaches is at one for now (Alec, 2026-11-14: "which we should set at 1 for now, along with the object-concept's trust"); a
better algorithm for it is
[future work](#the-certainty-of-a-words-mapping-to-its-object-from-a-second-modality-alec-2026-11-11-future-work).

## 2. Forgetting and consolidation

The forgetting pass is built: under pressure the rows of least activity are
dropped, in one pass that reads one column and sorts, with compaction of
deleted entries and conservative concept reclamation
([STM §10](STM.md#10-ltm-as-the-chain-of-stm-end-states), "Forgetting").
What remains:

- *Sizing for the long run*, and the learning measurements at a mature
  checkpoint (the main training run). Sizing must leave room for a whole
  document between passes, because admission raises at capacity rather than
  write part of a sentence's graph or forget inside a document.
- *Consolidation.* Nothing merges near-duplicate entries, and concept
  reclamation takes only exact redundancies. Learned consolidation is not
  decided, and no learned-consolidation claim follows from the mechanism
  tests.

## 3. Lossy reconstruction trace; inversion as learning

**Decided (Alec, 2026-09-28).** A completed row stores its end state, never a
derivation. The operation record serves reconstruction and exploration only
while the sentence is open, then is discarded, so there is no durable trace to
decay under either profile, and reading back is generation from the stored
structure. The earlier proposal to drop derivation detail gradually is
superseded.

What remains is detail before rows, in the order wording, then structure,
then gist (Sachs 1967; Reyna & Brainerd 1995). The first stage holds by
construction: a row keeps no source text, and its wording is regenerated from
its stored structure. Coarsening a row short of deleting it is not built; §8 has the `human` profile's form of
it. Experiments that make reconstruction harder while a sentence is open would
need a separate learning specification.

## 4. Context across documents

The hard reset at a document boundary clears transient context. People
carry context across texts and conversations. To specify: what survives a
document boundary under the `human` profile (the expectation observation
view, priming heat, the What interaction slots), how a new document's
first sentences are scored against a carried context without penalising a
genuine topic change, and whether the boundary becomes a learned soft
signal rather than a cursor fact. The clause-scoped reset is the base.

**Direction (Alec, 2026-10-08).** Context is content to be learned, not state
to be managed; the LTM is shared, with identifiers that separate rows. What
survives a boundary under the `human` profile is then what the learning
stages teach, not a specification here. The stages are the five lessons of
stage 7, "Context as content", of
[the generated supervised curriculum](Training.md#the-generated-supervised-curriculum-in-order):
batch differentiation, return after interruption, shared truth across
documents (situated against absolute rows, decided by credit and never by a
flag), priming as a prior, and expectation from the right history. Their
learning gates are read at the checkpoint of the main training run.

## 5. Definition rows and interpretation-time discrimination

A word's definitions are `word DEF object` rows, several of them expressing
synonymy and polysemy, and the grammar selects among a word's objects from
context at interpretation time
([STM §10](STM.md#10-ltm-as-the-chain-of-stm-end-states), "Definitions";
decided 2026-09-29, in place of an n-ary META row). Interpretation reads the
object whose expected knowing is greatest (Alec, 2026-11-13: "How one object
is chosen when a word has several: expectation"), and where none is expected
the highest order. The remaining learning question is whether that
choice comes to follow context, and how a wrong selection is credited through
expectation and reconstruction. The math corpus does not exercise it:
numerals are opaque number words and it writes no definition rows. A
forgotten definition leaves its word new when it is next read.

## 6. English arithmetic Q/A curriculum

**Proposal (Alec, 2026-09-20).** Generate English questions and answers from
bounded mathematics to supply output-training data and reproducible held-out
evaluation, for example "What is two plus two?" answered "Four." The first part
exists: the graded math rows (`data/math/`; number words zero to
twenty, counting facts, worked successor steps, and questions whose answer is
a chain), in which mathematics enters only as language
([Training](Training.md#the-generated-math-suite-what-it-exercises-and-what-it-cannot)).
Whether the model learns the chain is measured in the main training run.
Addition that reaches unseen pairs is thinking: the recursion
$a + S(b) = S(a + b)$ is a policy the chooser learns from worked steps, not a
stored rule, and two controls isolate what thinking adds, the answer line
withheld (expectation credit alone) and a zero attention budget (the verb
phrase alone).

What stays here is the larger curriculum, once the chain is learned:
multiplication, multi-digit numbers, subtraction and word problems.

- Compose addition from succession and multiplication from addition. Common
  sums and products may be memorized through ordinary learned associations
  and memory; evaluate that separately from deriving unfamiliar combinations.
  These are grammatical meanings selected by the existing MLPs.
  Arithmetic on concept coordinates or symbol addresses does not implement
  numerical addition.
- Beyond the initial vocabulary, build number NPs compositionally using
  decimal place value and carry, with addition and multiplication as compound
  VPs. Teach English number names alongside this structure, including
  irregular forms such as "eleven" and "twelve"; English spelling is not
  itself the place-value algorithm. Do not allocate an independently
  memorized atomic NP for every larger result. Variable binding and algebraic
  identities need their own later lessons; decimal notation alone does not
  establish those abilities.
- The desired answer and the oracle calculation ([exact.py](../bin/exact.py))
  are scoring targets, never an answer seed or a runtime calculator, and no
  arithmetic controller or interpreter runs in the model. What thought hands
  to generate is an idea composed over existing concepts, never a free answer
  vector, so the output loss never trains the inverse on ideas that compose
  cannot produce. A lesson that supplies an already encoded, on-manifold idea
  to train realization is useful too, but is identified separately from a
  test of answering the question.
- Generate separate training and evaluation sets with fixed seeds and
  partitions over mathematical problems before applying wording templates.
  Keep equivalent commuted problems together when evaluating unseen
  arithmetic, and keep memorized-fact and paraphrase-only results
  identifiable. Reserve new operand combinations, complete question wordings,
  larger composed numbers, carry patterns and derivation depths for distinct
  evaluations. All base successor facts may be taught; repeating them in
  evaluation measures acquisition, not generalization. Score answer meaning
  as well as English realization through the full vocabulary. Retain
  renamed-vocabulary controls for arithmetic meaning, and the matched-compute
  comparisons before claiming useful learned reasoning.

Exact arithmetic is the testbed because correctness, progress and the value
of each intermediate result are decidable, so whether thinking makes progress
can be measured rather than asserted. The
[successor-VP probes](../test/test_verb_successor.py) establish local operator
behavior under their own setup; they do not establish this curriculum.

## 7. Episodic memory: a few active indices beside each row

A row of `LTM0` keeps an idea, which is semantic memory, and a few *slots*,
which are episodic memory (Alec, 2026-11-19: "Entry should be slot in
episodic memory ( the idea is semantic memory)"): a flat list of up to
`episodicConcepts`, each one concept of the row's moment, whatever its order,
with one signed value (`episodic_concepts`, `episodic_values`), stored
detached. A question is matched against the slots of the latest `ltmWindow`
rows by content, order by order (`EpisodicMemory.matches`, `relevance`), and
a review publishes a recalled row's slots as the querying stream's field
([Architecture](Architecture.md#episodic-and-semantic-memory-in-the-two-systems);
[STM §10](STM.md#10-ltm-as-the-chain-of-stm-end-states)). Alec, 2026-11-11:
"it will clarify the architecture to store concepts instead of percepts. That
will allow us to do animal cognition (system 1 reconstruction) without
calling compose and generate."

The reason for the slots is the one given when it was first proposed (Alec,
2026-09-20 and 2026-09-28). LTM holds serial form only: a row is one idea, and
several things at once can be stored only by chaining, which serializes what
was simultaneous, strains generativity as the chain grows and keeps nothing
that was active but not composed. Composition commits to one reading, so a
word's other senses and the candidates that nearly won are lost unless they
are kept beside the row. A stored idea is a story, semantic memory; storing
the activations of all symbols would need a massive bandwidth, so a few
stand for them.

What is open:

- **Which concepts fill the slots.** Not the most active (Alec, 2026-11-19:
  "Most active is clearly not useful; perhaps least expected, or sentence
  dominant such as np, vp, ?"). Two candidates are to be measured on whether
  a question on top of the STM stack finds the row that answers it: the
  least expected concepts of the moment, those whose value is furthest from
  what the expectation gave, and the heads of the sentence's dominant
  constituents.
- **Narrowing by place.** Whether a recall also takes a `.where`
  bracket. A slot keeps no place (an earlier proposal, 2026-10-09, kept a
  bank of located fields, each candidate carrying its `.where` and `.when`
  extent), and memory is addressed by content, a row's time being content
  inside its idea.
- **Review.** A recalled row is pushed onto the STM stack as the store holds
  it, with the time its percepts were given, and nothing is published as the stream's field. Open:
  whether a recalled episode should also be laid out as an attended field
  (Alec, 2026-11-10: "review of episodic memory should be represented as the
  attended field, otherwise we could not reason about as a previously lived
  experience"), which the source did until item 1.8 and does not now; and, if
  it is, a bound or a decay on it so that remembering differs from knowing.
- **Transfer.** The operation that takes two slots and returns a
  duration, and who reads it.
  [Kaufmann and Viera (2026), "Temporal cognition in apes"](https://doi.org/10.1080/00048402.2026.2649411)
  count informational transfer among the marks of a temporal representation,
  with systematic and flexible use: a duration with a count gives a rate, a
  duration with a velocity gives a distance. They propose no memory
  architecture, so this is a consistency check and not a derivation. `.when`
  is read today as content inside an idea, which a question matches like
  any content through the whole intension. No
  computation takes the duration between two
  remembered events as a quantity for another computation, and no reader
  takes the time out of a concept to make an age of it (Alec, 2026-12-11);
  the slots supply the operands, the same concept at two times
  ([`.when` as a duration](#when-as-a-duration-store-only-the-deltas-alec-2026-11-10)).
- **The signed value.** A slot holds a concept of the field of
  understanding, of any order, with its signed evidence $d = c^+ - c^-$. The dissonance $m = \min(c^+, c^-)$, which a stored
  resultant cannot carry (both and neither land on the same point), is not
  kept: a reading whose two poles are equal leaves no reference. Whether it
  should be is open.
- **Forgetting.** The slots follow their row through compaction and
  forgetting. Open: whether the slots are detail that goes before their row
  (§3).
- **Senses.** The slots' use as evidence for discriminating a word's senses
  at interpretation time (§5) is not built.
- **System 1 alone.** Slots are written only with an `LTM0` row, so a
  configuration that composes no sentences keeps none. Whether a mind with
  System 1 alone should keep and re-enter episodes is open.

## 8. Recall as estimate plus residual

**Direction (Alec, 2026-09-20).** What is conceived of a sentence is read
against what was predicted of it. The store keeps no estimate beside a row,
and the row keeps the full idea; a row's activity is set at write from the
sentence's surprise, so a fully predicted sentence starts least active and is
forgotten first ([ExpectationRetention](ExpectationRetention.md)). That is
the `optimal` layout.

The `human` profile goes one step further, as a stage of forgetting's detail
before rows (§3):
the expected part of a row is detail, and detail goes first. A row coarsened
to its **tag** keeps only the residual and the pointer to its context, and is
recalled by adding the *current* world-model's estimate back. Recall then
drifts toward the schema as the world-model changes, which is the human
pattern: typical actions falsely recognised, atypical ones kept (Graesser,
Gordon & Sawyer 1979; Bartlett 1932; Brewer & Treyens 1981).

To specify: when a row is coarsened to its tag; what the pointer must retain
so the estimate can be formed again (the context rows, which may themselves
have been forgotten); how a tag row is ranked and unfolded, since a residual
is not an idea on the manifold and generativity is measured on ideas; and how
a tag row says that part of what it recalls is reconstruction.

## 9. Exclusion at the readout

**Direction (Alec, 2026-09-20).** "The object appears to the mind as the
negation of the non-object", and that negation is non-affirming: it removes
the non-object and puts nothing in its place.
So attention needs no prediction in order to focus, and the architecture
already has it in that form: the reading scope, and the intent channel of the
priority surface at the concept pyramid's per-order top-K (floor of zero,
never a veto), read as the pyramid's ranking score (`_assemble_relevance_priority`)
on the parallel path.

What is not built is the interaction at the level of rows. Expectation's row
gain applies when thought reads the closing and spares the open grammatical
objects, where it cannot touch composition
([ExpectationRetention](ExpectationRetention.md)). At the level of rows an
exclusion would make an expected object quicker to recognise *within* a
sentence: expected non-object rows of order $\ge 1$ lose priority, so the
object competes against less. The exclusion acts in selection, not in content.
A readout that depends only on relative scores (top-K, arg-max, softmax) is
unchanged by a shift common to all candidates, so lowering every non-object by
$\delta$ selects what raising the object by $\delta$ selects,
$\mathrm{softmax}(z - \delta\,\mathbf{1}_{\neg X}) = \mathrm{softmax}(z + \delta\,\mathbf{1}_{X})$:
facilitation is reduced competition, not a boosted signal. Written into
activations as a signed value, the exclusion would be an affirming negation
and would fill the mind with conceived absences of everything unattended.

To specify: how the expected field, which `expect` gives over the rows of
order zero, becomes a priority over rows of order $\ge 1$; what sets the object of observation at this level (conceptual activation as
the origin of reading attention,
[Architecture](Architecture.md#symbolic-weights-reconstruction-parse-time-attention));
and the price, which is the reason this waits: selection at the readout can
change what is composed, so an exclusion there is not neutral to content by
construction. The residual must still be learned from what was there, not
from what was selected (statistical learning needs attention: Turk-Browne,
Junge & Scholl 2005), which may mean composing twice. Decide after
measurements with the expectation gains on show whether sparing at the
closing is enough.

## 10. Fold-ladder tuning questions

The form of the meronomy fold ladder's settings is settled
([Spaces](Spaces.md#fold-ladder); [Params](Params.md)): the admission radius
(`admissionRadius`) and the division threshold (`lbgThreshold`) are one
geometry setting, the coverage schedule shares the thought loop's closing
pressure, and `boundaryTypes` chooses the start of the learned boundaries.
Their values remain tuning, to be read from the full training session.

## 11. Teacher-to-LTM persistence

Deferred until the NP-VP transition cache exists.

- When the deferred NP-VP transition cache is implemented, retain only
  detached, row-local student-produced records. Do not describe that cache as
  already implemented in Teacher v1 or commit reconstructions/predictions
  directly to the persistent/global truth store.
- Define an admission policy for student-generated memories: the trust each
  is written at, its time, represented/target-event support, and
  contradiction handling.
- Prevent Teacher-only clean targets and future information from entering
  student-visible LTM before evaluation.
- Add leakage, replay, correction, and document-boundary tests before enabling
  persistent writes.

## 12. Objective-address conditioning

A roadmap that follows the clean Teacher throughput gate (the clean B24 median
throughput within 15% of the matched baseline). Every item keeps the
coordinate contract of the
[What and spacetime design](WhatSpacetimeDesign.md#2-questions-data-coordinates-and-time),
which also describes the interface ownership and the chooser and stack
context: the coordinates of a requested answer are part of the question and
condition the answer, never a privileged address passed beside it, and `Data`
never writes the model's `.where` or `.when`.

- Keep corpus/snapshot/document/sentence/span coordinates on the Teacher query
  seam; never reuse or overwrite the model's subjective `.where`/`.when`.
- Split target observation/event time from source snapshot validity; retain the
  latter as provenance rather than overloading objective `when`.
- After the clean Teacher throughput gate, add a student-side encoder that
  embeds corpus/snapshot/split IDs categorically and document/sentence/span
  positions as ordered coordinates. Raw hash magnitude must have no meaning.
- Prove that an addressed clean input round-trips through the privileged
  `Teacher.Data(address)`, keeping `Teacher.What(where, when)` only as a
  controller-side compatibility adapter. Measure whether the separate
  `model.what(address)` uses addresses on partial and blank lessons without
  accessing private clean content.
- Treat DOI and source date as optional aliases/provenance. FineWeb has neither;
  retain shard SHA-256 and corpus release metadata instead of fabricating them.
- Further rungs of a question's coordinates: a span within the sentence as a
  finer rung of the same `.where`, a corpus byte address as a coarser one, and
  a document-boundary bit for `past` questions asked at a document's start.

## 13. LTM enhancement: episodic content and summary statistics beside the semantic row (Alec, 2026-10-19)

**Direction (Alec, from the conference).** A stored row should hold some
episodic content, not only the semantic vector, and some summary statistics
such as surprise and use count. The question behind it: to which of our own
actions do we have conscious access afterward, since a metacognitive memory
is what lets later control improve on earlier performance.

**What a row carries and what it does not.** It carries its idea with its
`time`, its signed `trust`, its `referent`, the slots of §7 and its
`activity`, set at write from the sentence's surprise and raised by every
access. It does not carry a separate count of *reads* (retrievals by the
thought loop or priming, as opposed to re-witnessing), an effort trace of the reading (compose steps, departures
taken, keep-cost margin), or an outcome mark set later (an answer that
failed, a later contradiction).

**Human evidence (a summary; the citations were not re-verified).** People
retain the contents that passed through working memory, in order, and
evaluative summaries of their own processing: confidence, feeling of knowing,
error awareness, effort and fluency, and a trace that an item was
self-generated. They do not retain the process: memory for one's own
fixations is near chance, verbatim form is lost beyond the clause and
regenerated from meaning at recall, syntactic choices are not reportable, and
explanations of choices are reconstructed. So the human-like record is the
stream history plus a few summaries per row, not the attention path and not
the kept program; the surface is regenerated from the idea by the generate
grammar.

**Proposed shape.** Beside each row: (a) the episodic part, §7's entry;
(b) summaries: activity (which exists), a read count, effort (steps or
departures, keep-cost margin) and an outcome mark; all a few numbers, detail
first in forgetting. Consumers: forgetting (activity already feeds it), the
chooser's control (where to re-read, when to explore), and interpretation-time discrimination (§5). Not recorded:
the `.where` trajectory of a reading and the kept program. The summaries are
unscheduled.

## Four corners as prompts

The four corners are the values of a predicate over a thing, derived when
read from the concept's evidence pair and never stored
(`ConceptEvidence.corners`): true, false, both (its parts differ under the
predicate, a fact about composition and not a contradiction) and neither
(unknown). Neither prompts attention; both prompts division of the subject
into parts on which the predicate has a pure reading. Division is pi in the
order-0 field. A higher-order symbol cannot split; descend to its cases and
their field first. The refinement and raise route is built: contiguous support
stays in field refinement, while discontiguous support may be symbolized above
order 1 only after local refinement stalls
([Architecture](Architecture.md)). Two policies remain.

- *Attention targets from a neither reading.* Choosing new attention targets
  from a neither reading is future policy work.
- *When to refine the concept.* Alec: "heterogeneity is a cue to narrow
  attention, or to learn more", at two timescales. Within a reading, *both*
  over a bracket cues division until the parts are pure; that is the walk's
  law today (`narrowing_mask`: both permits a `focus` that divides the
  bracket, pure permits grammar to `interpret`, neither permits a `focus` that enters the
  word's parts). Across occurrences, a *both* that **persists at
  the narrowest extent** cues refinement of the concept into parts where the
  predicate is uniform (at order 0 a distinguishing mint or a property split,
  above it a sub-concept), and *neither* cues witnessing. The policy owed is
  this second cue: when to stop dividing the reading and refine the concept
  instead, and what counts as persistence (a candidate counter, undecided:
  the magnitude of definedness, $m = n/(n+k)$). The bracket walk already reads the two lanes at each extent.
  The decision to refine a concept across occurrences remains open.

### Shared-mode erosion measurement

The hypothesis comes from the qualified human evidence summarized in
[Philosophy](Philosophy.md#attention-as-one-bracket-both-as-the-fields-report-and-the-sharing-of-the-two-modes-2026-09-25):
the serial and the parallel mode share one conceptual structure, and each
erodes the other somewhat.

The first measurement compared serial, parallel and interleave:2 from the same
initialization for each of three seeds, with symbols offline and with their
owned reverse-pi read-back, on four XOR probes and 68 word probes from 20
FineWeb launch documents, after one pass over four XOR inputs and one complete
sentence per document. FineWeb categories are native orthographic properties,
not semantic categories.

On all three seeds the FineWeb native readings have lower categorical
separation and higher within-category discrimination after parallel training
than after serial training. The wider prediction does not hold: parallel
training admits no more structural alternatives; label read-back lowers rather
than raises categorical separation in every FineWeb condition; interleaving
does not keep separation near the serial value while retaining its predicted
within-category gain. Native XOR separation is zero in all conditions. This
short measurement does not establish the proposed erosion-and-restoration
mechanism, and the code-level results do not validate the psychological
account. No seed, threshold or training duration was adjusted to make an
ordering pass. It ran N serial sentences, then parallel processing, then a
label read-back; the schedule has since reversed the first two steps and
removed the third, so its interleave rows do not describe the current
schedule, and the three-seed job is retired from the test suite.

What remains: more training and semantic probes are future experiments, and
the training harness's per-interval logger is to log the
categorical-perception index from
[CategoricalDiscrimination](../bin/CategoricalDiscrimination.py) on the
[fixed four XOR and 68 FineWeb probes](../data/categorical_discrimination_probes.json).
It accepts captured readings and returns
$CP = \bar D_{between} - \bar D_{within}$, the mean L2 distance between the
readings of probe pairs that straddle a category boundary minus the mean over
pairs inside one category, each unordered pair counted once, with both means
and the pair counts. It does no training or extra label read-back, and
unknown/zero readings remain in the metric. The harness must budget the cost
of collecting probe readings when choosing its logging interval. This is a
descriptive measurement with no required ordering or threshold.

## Throughput levers for the serial loop

The compiled July baseline ran at 6.803 sentences/s at B24;
the September eager, batch-1, expectation-on measurement ran at 0.26. The
per-word arithmetic is of the same order as a depth-4 NanoChat's per-token
arithmetic (about 40M parameters touched either way); the gap is scheduling.
Compare by bytes seen and wall time only
([pilot](DevelopmentHistory.md#question-and-falsifiable-first-milestone)).

1. **Batch across sentences.** The word loop is a recurrence, so positions
   cannot be parallelized, but sentences can; recurrent training scales
   nearly linearly with batch until compute-bound. The pilot config still
   defaults to batch 4.
2. **Known-word lookup (Alec).** Known words are looked up in PartSpace, not
   translated: the word is the recurring unit the fold ladder admitted, and
   `interpret` begins from that word row, so any shortcut belongs to the
   lookup. If the lookup needs a cache, or a hint about when to stop
   synthesizing over bytes and return the word's code, add it as an
   optimization concession. The byte ladder then runs in full only for
   unknown words, which is where `interpret` mints new objects.
3. **Subsample reconstruction.** The tied reverse walk with its candidate
   search costs about as much as the forward; run it on every k-th batch or
   a subset of rows through the existing placement knob, with the
   reconstruction measurements re-baselined for the chosen k.
4. **Close the host islands.** Vectorize and compile the eager per-row and
   per-edge loops (`cs_read_memberships`,
   `_compose_order0`, `_reverse_field`, `refine_over_collected`,
   `_prepare_part_learning`), and move the host-side
   COO dictionaries of the sparse stores to device CSR tensors so the whole
   word step compiles as one graph. The last such pass, the 2026-07-06
   vectorization of `stage_analysis_spans` / `property_spans`, bought a
   third of an epoch byte-identically. Further candidates: the host
   dictionary walk that gathers a ragged field, event attribution, testimony
   admission and retirement, and context scheduling.
5. **Vectorize the effective-evidence refresh.** `LTM1.refresh_effective`
   recomputes the effective pair of every live row, in `relation_order`, in
   Python whenever a radius or a stored pair changes. That is adequate at present capacities; it can be vectorized
   by order level, all rows of one dependency level at once.

Compounded, these put the serial loop in the tens of sentences per second,
NanoChat's order on the same machine; parity is not claimed.

**Lookups, folds and the percept pass (decided 2026-10-30, not built).**
Scheduled before the compiler work, so that the word step compiles under
`fullgraph`. It takes up levers 2 and 4 above where its steps name them; the
other levers remain candidates for the optimization pass.

1. The sparse stores (`layer.features`, the membership matrices) get
   preallocated device CSR views of fixed edge capacity that raise when
   exhausted and never resize. `MereologicalCodes.derive` becomes one
   segmented `scatter_reduce` per order (`amax`/`amin` over the subspace
   bounds, the same $q^{w}$ and $1-(1-q)^{w}$ folds as `fold_presence`) over
   the rows whose validity bit is clear; an optimizer step clears only the
   bits of rows whose edge values changed.
2. A content lookup is one product of a cue against a content matrix, as the
   `LTM0` cued read (`EntryRead.cued_rows`) already is.
   `MediumTermMemory.match_candidate` and `FamiliarTier.witnessed_match`
   become one parthood read of the support centroid against the masked
   codebook rows of the same order, top-1 at `conceptMatchPart`, with support-set
   equality as a mask and only the literal key matched exactly. `LTM1`'s
   index is maintained on `add`, not rebuilt.
3. The percept pass runs once per sentence over $[B, W, P]$ with gradients,
   with ragged parts (a CSR of part ids per word) in place of the 64-wide
   padding. A known word reads its identity row's `amax` instead of
   recomposing its atoms, and the arrival state (a causal prefix mean and a
   shift) and the forecast are computed for all words at once, with the
   forecast's inputs and targets detached.
4. Every rewritten brick traces under `fullgraph=True` with no host read.

Results must equal the current path: the lookups return the same ranked
candidates and scores at the same work meter. Grammar operations stay
serial; tokenization and new-type admission stay on the host once per batch,
cached per word type.

Step 4 is the snapshot Alec asked for on 2026-09-30, when the paths of a
sentence came to be costed under the same parameters before one update:
"let's opt for making this efficient; maybe even a snapshot at where they
branch, if that helps significantly (the snapshot overhead may be high, in
which case don't)." Each explore path repeats the exploit path up to its one
departure, so its prefix is computed again. Measure the time and memory of the
prefix recomputed against a snapshot of the reading's state at the branching
round, and keep the snapshot only if it saves significantly.

## Relative time in the sensory cortex

The [indexed text bank and bounded sensory cortex](Testing.md#indexed-text-bank-and-bounded-sensory-cortex)
retain the source tick across reads. Only the relative time experiment
remains open.

**Open question.** Can cognition distinguish temporal differences while
keeping the present stationary? Keep the existing clock and the original
event time embedded in the concept for LTM. First test whether the graph
can learn the difference between that time and the present already on
proprioception. Compare with a transient sensory view of the same two
ticks, computing `event_tick - now_tick` before encoding. The present
would be 0 and a one-tick delay −1. Reserve silence for absence. A
delayed observation retains its source time even when attended again.

Check that shifting both ticks equally preserves relative judgments,
that two events seen as “now” at different times remain ordered on
recall, and that lane turnover and checkpoint reload preserve that order.
This experiment leaves the [durable delta proposal](#when-as-a-duration-store-only-the-deltas-alec-2026-11-10)
separate. No clock or storage change is approved here.

## Global coordinate transport through learned operators

The `.where`/`.when` band is transported through the grammar's operators and
their inverses, which is what makes it a positional encoding in the
transformer sense. The two-rung ladder exactly decodes clean registry
addresses. Its tolerance to noise after learned composition and inversion
remains a separate question. Reduced periods were refuted as a remedy for the
loss jump of 2026-09-26: the extra cost came from scoring a shared timestamp
on every word, which the occurrence and time correction removed
([Spaces](Spaces.md)). More rungs or rotary transport therefore need their own
measured positional-error problem and evaluation.

If transport noise proves to matter, the ladder generalizes to $k$ rungs with
a fixed ratio of 32 between neighbours and byte resolution at the finest;
decoding resolves branches from the coarsest rung down, so every cell keeps
the same angular margin over the transport noise. The band grows to $2k$
dimensions an axis: three rungs cover 262,144 addresses and four cover 8,388,608, and
the same construction applies to `.when`. If more rungs degrade transported
accuracy, the remedy is rotary transport: each operator applies position as
an exact rotation of content, learned maps act only on content, relative
offsets come from products, and exact decoding reads only untransported
bands.

## The dynamic stop: glossing above words, descending at novelty

Attention is one mechanism, a bracket over the input, narrowed until each
bracket's encoding is pure, with the stop pinned at words. The dynamic stop
removes the pin: a known multi-word unit that reads purely at its wider
bracket is read as one symbol by `interpret`, and `focus` narrows below a word
only where the reading is *neither* (unknown content) or *both*
(heterogeneous). This is speed reading that slows at novelty. It is decided against the
optimization pass's per-word throughput baseline: it pays for itself only if
interpreting known units saves more than the open read costs, which on FineWeb
should hold once the recurring units are admitted. It depends on the field's
*both* being reliable; the categorical-discrimination index and the both-rate
per bracket level that would show it are for the training harness's
per-interval logger and are not logged yet.

Alec, 2026-11-18, of `interpret`: "take the largest word that fits in the
.where (even if it is composed of smaller words)." This is the same stop
seen from `interpret`: a look that holds one large word is one word, whatever
smaller words it is made of. It is placed with the looks of item 1.7, where a
look is no longer forced to the stem's word intervals.

## Modality as the third index (noted 2026-09-28)

Words narrow the domain of discourse along three indices (which thing, which
stretch of time, which alternative) and individuate along each by determiner,
tense and modal ([Language](Language.md), "Parts of speech are roles"). The
third index has a first mechanism: the modal is the second difference, a
diagonal per modal in one shared basis, learned from equal-time events on an
identity's alternative timelines, and a modal clause withholds the lowering
(`ModalLearning`). Alec, 2026-09-29: "To square, now: modality is not order,
it is dimension; I think these are different." Concepts stay opaque: the
dimension is a learned subspace, not a band of a concept's code. Open with it:

- which modal sentences are a modal phrase within the point and which an
  idea over another row, the way "it is certain that P" is carried: a
  sentence whose verb takes a completed relation closes as an idea row, so
  that modality never sets trust;
- how a modal row differs from an asserted one without borrowing trust, which
  is univalent and is not evidence;
- whether "every", "always" and "must" share one mechanism, since each takes
  all along its index and writes a relation instead of lowering;
- the modal phrase as a dimension of its own beside the noun phrase and the
  verb phrase
  ([below](#lift-and-lower-as-dimensions-future-work-alec-2026-09-29)).

Smaller items from the same discussion, none of them scheduled:

* **The verb's band is hard-coded.** $\tau = 0.1$ and the clamp $\pm 8$ fix
  what a verb can mean: an effect below the threshold is exactly the
  identity, and one above the clamp is unreachable. By the live-wiring rule
  they are `model.xml` parameters.
* **Verb sparsity as a measurement.** On the complement of $w$'s support the
  noun passes through exactly, so $\lVert w_v \rVert_0$ bounds what can be
  recovered without the derivation. Log its distribution over the learned
  verbs, and whether the touched dimensions cluster, as a single-domain
  constraint on verbs would predict.
* **Modifier plus noun.** A compound selects among its head's cases
  ([Language](Language.md)); `modifier` applies its gain in one shared basis,
  and its extension narrows the noun's set of concepts to the intersection
  of the two operands' sets. The `lexical_gate` of `change`'s layer, which
  would give a word's code a slice of the operator, has no callers.
* **What order measures.** Order is "determined by sigma or pi fold over a
  class" (Alec, 2026-09-28) and is not part of speech: a set of discrete
  concepts is one order above its members, and a part of one concept's
  extension keeps its order ([Orders](Orders.md)). Open: whether parts made by combining what is not symbolic are
  always contiguous, which Alec put as "perhaps"; and what happens to a part,
  "blue cats", when it is named and becomes a discrete concept that can be a
  member of a set.
* **Generic against universal.** "Cats sleep" tolerates exceptions and
  "every cat sleeps" does not. In a generic both write the same part row,
  the subject's region as part of the predicate's, and their difference in
  number is the surface's; where their force differs is still open. A cat that does not sleep adds
  evidence against beside the evidence for, the corner *both*, which prompts
  refinement: one exception does not make the relation false.
* **Privatives.** "Destroy", "kill" and "cancel" remove a property, which a
  positive gain cannot do. Like "fake" and "former", they belong to `non`
  or to a shift of the domain, not to displacement.

## Operator names (future work, Alec, 2026-09-29)

"The operator rename can also be future work." Most of the renames have since
been made (`synthesize`/`analyze`, `ask`, `recall`, `isTrue`/`exist` as pairs,
the one `attentionBudget`, and `focus`, `interpret`, `change`, `modifier`, `swap`,
with `interpret(symbolize(X))` for both a word's object and an object's word), and the code reads a rule's
declared properties, never its name ([Language](Language.md#grammar)). What remains:

| today | the new name | decided about it |
|---|---|---|
| none | `symbolize`, with `conceptualize` its reverse | lower-level operators, perhaps of thought only; no present operator is renamed to them, they are future operators |
| `verb`, `preposition` | names by what is computed | not chosen |

A rename is made in one pass, in grammar files, code, tests and documents,
with the old name kept nowhere. The retired names still raise with their new
names; removing those one-release aliases is housekeeping.

## Lift and lower as dimensions (future work, Alec, 2026-09-29)

`lift` and `lower` were intended to raise and lower the order; Alec: "perhaps
they are better suited to dimensional lifting/lowering". On that reading
`lift` puts a phrase beside the description in dimensions of its own, noun
phrase, then noun phrase and verb phrase, then those with a modal phrase, and
`lower` is its reverse face, the projection that takes the phrase back out,
while the order is raised by the fold and lowered by its inverse, the
determiner. The count of dimensions is a count of phrases, each in a learned
subspace of its own, so a concept's code stays opaque.

As built, `lift` and `lower` take one operand each: `lift` raises its operand
one order, and `lower` takes an operand of order one or more down one; the
two-operand rule whose result is a sentence, inheriting its subject's order,
is `change`
([Language](Language.md#grammarlayer-forward--reverse-inventory)). The
dimensional lift is unbuilt, and would be an operator of its own. What it
needs is one thing used twice: learned subspaces that keep each phrase to its
own dimensions going in and take the phrases apart coming out, so that the row's one point gives each phrase back
by projection and needs no witness; the reverse is exact when the subspaces
are orthogonal and together span the space. Side by side has a price: the
phrases share one width, each has only its share of the dimensions, and the
reverse is exact only so far as each keeps to its share. The modal phrase is
the same operator applied a second time, so no operator is added for it.

## Objectives that share parameters: drift and interference

Each sentence makes one
projected update, in which the answer reaches shared parameters less its
component that opposes reconstruction
([Gradient flow](GradientFlow.md#default-projected-gradients)).
Three things remain.

- *Forward dependence.* Reconstruction can still
  change the evidence the answer or expectation has learned to read. The
  projection removes the answer's first-order opposition on a shared unit; it
  does not prove that every block's objective decreases together. Measure that drift
  and compare it with learning speed and read-back. No new norm-matching rule
  is implied.
- *Where interference occurs.* A completed-step diagnostic, not built: at
  each actual sentence update, record each objective's gradient dot product
  with the actual parameter displacement, plus each objective's cost before
  and after on the same targets and recorded derivation, with shared
  parameter groups and private reading-map parameters reported separately and
  selection's effect kept apart from the optimizer's. A favorable
  raw-gradient cosine is insufficient evidence of a favorable completed
  update, because the optimizer's per-coordinate scaling, the proximal
  operation and the parameter projections all contribute to the displacement.
  With $g_R = (1, 1)$ and $g_O = (-2, 2)$ the dot product is zero and the
  combined gradient is $(-1, 3)$, whose negative lowers reconstruction
  locally; under the positive scaling $\mathrm{diag}(10, 1)$ the displacement
  is $(10, -3)$ and $g_R \cdot d = 7 > 0$, so reconstruction rises locally
  despite the orthogonality. A low reconstruction pass count alone cannot
  diagnose interference, and the diagnostic can separate it from discrete
  derivation changes, inadequate inverse learning, or read-back that stays
  poor while cost falls.
- *A joint update, not adopted (2026-11-03).* The alternative to the
  unit-by-unit projection chooses the shared update jointly from all
  objectives: the displacement closest to the optimizer's proposal subject to
  $g_i \cdot d \le 0$ for each active objective, with each private module
  keeping its own update
  ([Sener and Koltun 2018](https://papers.nips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html);
  [CAGrad 2021](https://proceedings.neurips.cc/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html),
  which discusses the risk of stopping at an arbitrary compromise). Its
  conditions, if the diagnostic reopens the question: the calculation is
  joint, since correcting pairs independently can undo an earlier correction;
  local linear constraints do not guarantee a finite-step improvement, so the
  completed displacement, with the optimizer's stateful scaling and the
  model's projections, is evaluated against the same costs, and a rejected
  trial update restores optimizer state and side effects as well as parameter
  values; where no common improvement exists the conflict is reported and
  reconstruction keeps its declared precedence, never a priority chosen by
  gradient magnitude; and gradients are not normalized to unit length, so a
  nearly solved objective does not acquire a large update because its
  residual is small. Neither citation supplies a guarantee for this model's
  optimizer, proximal and projection sequence. The narrower conditions on the
  built projection are
  [below](#conditions-on-the-projection-and-the-pair-policy-2026-11-09).

## Expectation by inversion and the reconstruction audit (decided 2026-10-06, unscheduled)

The invertible-path program, decided on 2026-10-06 and unbuilt. It
is separate from expectation as built, which is local: each level keeps its
own map over detached sources (at the concepts, `expect`) and an error
bounded at that level
([ExpectationRetention](ExpectationRetention.md)), because unfolding one
expectation down the derivation would couple the levels, one wrong estimate
at the top becoming a wrong expected operand at every round below it. Alec:
expectation "propagates across the model ... only once the path is
invertible; before that its sources stay detached".

Part 1 below rested on an estimate of a sentence: a row-level prediction of
the next sentence's meaning, made at its open from earlier closings. That
estimate has been removed, and nothing estimates a sentence (Alec,
2026-11-17: no predictive processing). What stands is expect's map from a
field to a field, which `intuit` shares, and a taught read from that field
to one point (`IdeaRead.expected_point`), which nothing reads yet
([ExpectationRetention](ExpectationRetention.md)). Part 1 therefore has
nothing to invert until a starting point is chosen. Three parts:

1. **Expectation by inversion.** The row-level prediction, inverted through
   the committed operations, gives an expected operand at every round; the
   actual against it is the layer's surprise; the maps (`verb`, `modifier`,
   `change`)
   take exact targets by inversion: target propagation, no gradient through
   the choice, no straight-through, no mixed forward. The target is the
   better of a sentence's complete derivations, its row inverted through the
   committed operations, so learning runs on surprise along the whole chain
   and not only at the output. A difference between two derivations is
   a layer's signal only where that layer's parameters could have produced
   the better state: the chooser at the departure round, by its
   score-function credit, the readers, and the maps downstream of the
   departure for their share; a difference caused by a different operator
   is not a map's error. The word-level expectation follows from the
   row-level predictor by inversion rather than by a predictor of its own.
   Expectation's sources then go live: the rule detaching them exists
   against collapse, which an invertible path cannot do.
2. **Reconstruction as an audit.** With injective forms and exact unbinding
   through the bank, reconstruction is a structural audit that must read
   zero, not an objective; the decomposition chooser becomes a lookup; the
   trainable surfaces are the chooser, the maps, the predictors and the
   readers, trained by expectation and output along one path. Where "mostly
   invertible" means approximately, the reconstruction term stays as a loss
   for that part. Today identified-word reconstruction is already the
   $R \equiv 0$ audit at gate width; the rest of the path keeps the loss.
   Already invertible: the invertible projections
   (`InvertibleLinearLayer`), the butterfly cascades, `LDUReadout` and the
   operators' tied inverses (the `change` and `modifier` maps given their
   gain),
   with the content-addressed bank as clean-up memory. Not invertible:
   binding, which commutes and zeroes the coordinates an operand is silent
   on, so operands return only through the bank search, exact when forms are
   injective and the width suffices, their order from the roles; and the
   hard choice of the chooser. With the forms and binding exact the collapse
   channel closes structurally, since an invertible path cannot discard
   information, and the balance question reduces to expectation against
   output on the shared maps.
3. **The width.** Exact clean-up of $k$ bound items against $N$ bank
   entries needs a width that grows as $D \approx c\,k \log N$, with clean-up
   through the index, never brute force. For an independent Rademacher bank,
   with a bundle the sum of $k$ selected $\pm 1$ codes and a normalized dot
   read, a half-unit margin error at one entry has probability at most
   $e^{-D/(8k)}$, so $P(\text{any error}) \le N e^{-D/(8k)}$ and
   $D \ge 8k\ln(N/\delta)$ suffices. The built identity is not that ensemble:
   forms use boundary-pair and length codes, max/min membership and an exact
   index with collision refinement. The bound therefore neither justifies
   changing the configured width nor certifies $R \equiv 0$. The
   finite-vocabulary identity audit is exact at the configured widths; the
   composed-path $R \equiv 0$ audit remains open, and reconstruction keeps
   training every part that lacks an exact inverse.

The milestone: the audit at zero at production width $\Rightarrow$ the main
training run trains by expectation and output through one path; where it does
not read zero, the run keeps reconstruction as a loss for that part. A
candidate gate, when it is specified: the expectation discrepancy and the
class bars at the standing XOR fixtures with the inverted targets on, against
the detached-source baseline, with the collapse diagnostic (the *both* mass on
the leaf) reported. The split of expectation and top-down reconstruction by
residual, which does not wait for an invertible path, is
[the residual split](#the-residual-split-a-stopped-subtraction-or-the-correction-alec-2026-10-29).

## Compose follow-ups (2026-09-27)

Of what was left over when compose came to take one operation per round, the
training temperature of the compose draws is built
(`architecture.composeTemperature`, with evaluation deterministic), and no
test asserts the shared-operator report any more. One thing remains: a
**sentence parsimony / work term**, accepted in direction for a later
specification.

## One bank: the collision rule for property rows, and a merge rule (decided 2026-10-06, unscheduled)

Alec's one bank over "is X" and "contains X"
([Architecture](Architecture.md#expectation-and-surprise-through-the-architecture),
"One bank, two relations") grows only when
necessary to separate two objects: *contains X* comes from the segmentation
(a word's parts, a sentence's words) and *is X* from the predicates (a
thing's own row, its classes), and the bank adds a new row for a new
identity, the cheapest distinguishing feature (an unshared pair, a count,
the length) when a new thing collides with an old one, and otherwise
nothing. The collision rule is built for word identities (each word's own
positional triple, bits drawn until separated). Not built:

* **Property rows still split on dispersion.** `maybe_split_property_row`
  (`Spaces.py`) splits a WholeSpace property row when assignment variance
  over at least `lbgMinCount` pulls exceeds `lbgThreshold`. The decided rule
  replaces it: a thing's code must differ from every other thing's; when a
  new thing coincides with an old one, mint the cheapest distinguishing
  feature, and otherwise nothing.
* **A merge rule.**
  Collision-minting only separates, and its inventory depends on the order
  in which words are read (inventories differ run to run). Abstraction
  comes from the sigma fold one order up, from co-activation, and from
  pruning by value the distinctions that are never used. The last is not
  built for the concept inventory (order-0 definitions, alternatives,
  feature groups, mints): concept reclamation takes only exact redundancies
  (§2).
* **Revision conditions formation (Alec, 2026-10-08).** A mint made on
  an exhausted search is provisional: identities may be broken or
  associated after the fact, and "that alteration should condition the
  probability with which we formed the identity in the first place", a
  delayed credit to the recorded bind, mint or open choice through its
  provenance. There is no local metric for how many things there are; the
  identity components over enough occurrences are what can decide it.
  Breaking and associating are LTM operations over rows and references, the
  merge rule above and its converse, and both leave the formation record in
  place as provenance. That record keeps the choice and the probability the
  chooser gave it, as an inference row keeps its premises, so the later
  split or merge reaches it as a delayed cost or reward, the way a
  conditional's trust is learned from the fate of its conclusions.

## Stages of learning as gates (proposed, 2026-09-28)

Proposed by Alec, not decided as a whole: a model has to be trained before
truth can be expressed in it and before LTM is meaningful in a consistent
way, which suggests stages of learning that act like gates. The order he
settled on 2026-09-29, as "a practical necessity": "Words must be stable.
Then they can represent something. Then they can represent the same thing
(this is object permanence)."

| step | what | what it needs |
|---|---|---|
| 1 | words are stable | a form that recurs is kept |
| 2 | they represent something | a stable word, which `interpret` replaces by its object |
| 3 | they represent the same thing: object permanence | an object to be the same as |

The stages are an order on what the model learns, not a pairing of words
with objects supplied by a corpus, so one text can serve every stage. No gate
acts inside the model: the whole grammar of a file is open from the first
sentence, and the stages are the tests'. Alec, 2026-11-13: "Operators are "a
priori" concepts that we are using for the control of the architecture
itself. Lets not do that; the gating of those operators might be able to be
done *in the tests*, which would act like piagetian stages signalling that
the test suite can move on to the next stage." The lessons of the test
development pass are one stage to an operator family
(`data/lessons/recipes`), each with a criterion and a held-out set, and a
later stage waits for an earlier one's artifact (`test/phase_artifacts.py`).
The need shows in a truth given to an untrained model: it is written at the
trust it is given, over an idea that an untrained grammar composed.

- *To specify:* what each stage's test measures before the suite moves on,
  and whether a stage once passed can fail again. Claude's proposal: on a
  stage's held-out sentences, the kept tree applies the stage's operator to
  the words that fill its template's slots, and the field of understanding
  the sentence leaves is the selection that operator should make. Further
  curriculum criteria, category transfer and chooser policy experiments are
  lesson work.

The order in which the text would be read, and the correspondence of the
gates with Piaget's stages, are in
[gradual training](#gradual-training-an-age-ordered-corpus-read-in-stages-proposed-2026-09-29).

## Gradual training: an age-ordered corpus, read in stages (proposed, 2026-09-29)

Proposed by Claude on 2026-09-29 in answer to Alec's "we need progressive
learning: learn words, learn the objects they represent, then learn small
sentences. Then learn more complex sentences, just like children learn". It
has two halves, which are separate: the order in which the text is read, and
the stages that say what the model may do with it
([stages of learning as gates](#stages-of-learning-as-gates-proposed-2026-09-28)).

**The order of the text** is assembled: the developmental corpus reads
Wordbank's early vocabulary in the order in which children acquire it, then
AO-CHILDES in bands of the child's age, youngest first, then written text
([Training](Training.md)). AO-CHILDES is the speech addressed to children in
the American English transcripts of CHILDES, for children from birth to six
years, with the children's own utterances removed: 2,000,352 sentences,
27,723 different words and 4,960,141 words in all (Huebner & Willits 2021;
Huebner et al. 2021). Corpora not used, which could serve later stages
(checked 2026-09-29; licences not checked): TinyStories (2.7M synthetic
stories on about 1,500 words, at the level of a child of three or four),
BabyLM (10M and 100M words: speech to children, dialogue, children's books,
subtitles, Simple English Wikipedia) and Leaner-Pretrain (71M words with
vocabulary and structure simplified); none of the three is ordered (Eldan &
Li 2023; Warstadt et al. 2023; Frank et al. 2017; Yang et al. 2025).

**The stages.** Alec's name for them is Piagetian. Piaget's four stages, and
what in this model answers to each:

| Piaget's stage | age | what the child comes to have | what answers to it here |
|---|---|---|---|
| sensorimotor | birth to 2 | object permanence | percepts, their parts and wholes; a unit that recurs is kept; an individual is a minted concept row, and `bind` joins each later mention to it |
| preoperational | 2 to 7 (the symbolic function from 2 to 4) | symbols and language | a word is a concept, and `interpret` replaces it by its object |
| concrete operational | 7 to 11 | conservation, reversibility, class inclusion | operators that have inverses; a set one order above its members, and the part rows between them |
| formal operational | 12 and after | reasoning from hypotheses | relations between truths (implies), modality as [the third index](#modality-as-the-third-index-noted-2026-09-28), the thought grammar |

Three cautions belong with the table.

* *It is an order for gates, not a claim about development.* What is
  borrowed is that each stage needs the one before it. The ages are
  Piaget's and are disputed: infants of three and a half to four and a half
  months already look longer at an event in which a hidden object has
  ceased to exist (Baillargeon 1987), far earlier than the eight to twelve
  months he gave. A gate opens on a measurement and never on a band of age.
* *The two halves can come apart.* Ordering the data by difficulty was tried
  widely for ordinary language models in the BabyLM challenge and was largely
  unsuccessful; that tested the order of examples, not gates on what the
  model may mint, and it does say that order alone should not be expected to
  help. So the order of the text is the weaker
  half, and the comparison to run is the same text with and without the
  gates, and with its bands in order and shuffled.
* *The order of the gates is Alec's, and it is not Piaget's.* Piaget has
  object permanence before the symbolic function, because the child's first
  objects are things seen and handled. A reader of text has no objects but
  those its words stand for, so for it the permanence of an object can only
  follow the word that represents it. The table above is a correspondence of
  kinds of achievement, and the order in which the model reaches them is the
  three steps of
  [the section above](#stages-of-learning-as-gates-proposed-2026-09-28).

To specify when it is taken up: the measurement that opens each gate;
whether a gate, once open, is open for good; and the two comparisons above,
with no seed chosen for either.

References: Piaget (1954), *The Construction of Reality in the Child*;
Inhelder & Piaget (1958), *The Growth of Logical Thinking from Childhood to
Adolescence*; Inhelder & Piaget (1964), *The Early Growth of Logic in the
Child: Classification and Seriation*; Baillargeon (1987), "Object
permanence in 3 1/2- and 4 1/2-month-old infants", *Developmental Psychology*
23(5), 655-664; Huebner & Willits (2021) and Huebner, Sulem, Fisher & Roth
(2021) for AO-CHILDES. The stages' ages and contents were checked against
secondary sources on 2026-09-29; page numbers were not.

## Ergodic exploration everywhere (future work, Alec, 2026-10-02)

Alec: "Keep Ergodic, it's better in principle than random weight init; if it
works, we'd prefer everything is Ergodic (but that can be future work)."

An ergodic layer's effective weight is its learned weight plus sampled noise,
the noise's share set after each backward from the observed gradient energy,
so exploration is high where the gradient is still large and falls as
learning settles; and it starts from structure (the identity, or identity LDU
factors, whose inverse stays exact under the noise), not from chance
([Ergodic](Ergodic.md)). Today the `<ergodic>` flag turns it on for the
layers built on `ErgodicLayer`; two MNIST configurations use it and no
language configuration does.

**What "everything is Ergodic" would mean.** Every learned map starts from
the identity, or from the structured start its kind admits, and explores by
gradient-energy noise rather than starting from random weights. These start
from randomness today:

- the concept dictionary's rows (random signed rows on the hypersphere);
- the chooser and scorer networks;
- the stacks of `expect`, `intuit` and `marker`, below their last stage,
  which starts at zero;
- the answer's readers;
- the operators' projections from code to operation;
- the entries of the sparse order-zero Sigma, each of which begins at zero and
  is moved by the loss's gradient (Alec, 2026-11-29: "random initialization is
  incorrect"). A concept row with no entry has no error and admits nothing, so
  something must break that tie; under ergodic weights it is the exploration
  noise on an entry held at zero.

**To settle when taken up.**

- **Dictionaries.** A codebook with more rows than dimensions cannot start
  at the identity, so exploration there means noise on rows from a structured
  (for example orthogonal) start. Random signed codes were found to make XOR
  readable almost for free.
  A structured start must not lose that. The reason: the answer is an
  affine read of the understanding, which gives XOR exactly only if the
  composition is not additive. With random signed object codes a nonlinear
  composition (minimum, maximum, `intersection` or `union`) puts the XOR
  pattern in the span of the four understandings and a constant for nearly
  every draw, while a sum never does, so a structured start must keep the
  codes signed and in general position.
- **Ownership.** The energy sensor should read the gradient of the weight's
  own objective. Under the projected update a shared weight receives
  reconstruction's gradient and the answer's non-opposing part, and which
  of them the sensor reads is to settle.
- **Run to run.** The noise is sampled on every forward. Runs are compared
  as unseeded measurements, with no seed pinning.

**Evidence first.**

1. The kept MNIST test, run with `ergodic` on and off.
2. Then the XOR proofs with ergodic layers.
3. Then a BasicModel stage-1 comparison.

"If it works" means equal or better learning at equal updates, unseeded and
repeated.

## Multi-resolution `.where` tiling (future work, Alec, 2026-10-02)

Alec, of the overlapping tiling retired in the configuration cleanup:
"in principle, this is the kind of multi-resolution .where tiling that makes
JPEG efficient. Let's at least add it as future work, with enough detail
that it could be [revived] without difficulty."

**The idea.** JPEG spends its bits where an image has detail: coarse
structure is coded once, and refinement is added only where it is needed.
The `.where` analogue holds the input at several granularities at once
(sentence, word, separator run, typed run). Each region settles at the
coarsest whole that accounts for it, and is refined only where parts and
wholes disagree. A fixed budget of wholes then covers the whole input
coarsely and spends the rest where detail is needed.

**What was built.** It was added in `c113ff9d` (2026-07-15, "an automatic
granularity algorithm") and is intact at `d679df2b`, the last commit before
that cleanup. Restore it from there.

- **The setting.** `<overlapWhereTiling>`, default false, requires
  `<mereologyRaise>`. The configuration `data/MM_overlap_tiling.xml` is
  MM_mereology with this one flag.
- **`WholeSpace.stage_overlapping_spans`** (`Spaces.py`) builds the
  lattice: four kinds of whole per row, deduplicated.
  1. a typed run, the maximal run of one character type (wholes are types);
  2. a word bounded by separators;
  3. a separator run;
  4. the enclosing sentence.

  Words and separators are placed first, so the fixed WholeSpace event
  budget always holds a complete tiling of the surface. Typed refinements and
  the sentence parent follow. The metadata lattice is never truncated.
- **`WhereTilingLayer`** (`Layers.py`) finds where PartSpace's parts and
  WholeSpace's wholes agree, over overlapping candidates, with fixed shapes,
  in parallel. For every local family it computes:
  - equality;
  - immediate containment;
  - coverage (one gap-free cover for each container);
  - a route: null, settled, sigma (fold the parts up), pi, or raise.

  A part may equal a whole and also be an immediate part of a larger whole,
  so a settled word stays available as a constituent of its phrase or
  sentence.
- **`build_schedule(part_spans, whole_spans, passes)`** runs a fixed number
  of refinement passes, refining the frontier of unsettled parts at each
  pass. It returns the observations of each pass, the accepted wholes and the
  overflow counts.
- **`WholeSpace.stage_where_tiling` and `where_tiling_for_pass`** hand the
  schedule to each subsymbolic pass. The hooks are in
  `Models._lex_embed_stem`.
- **`bin/eval_where_tiling.py`** is a corpus evaluator that does not depend
  on the lexer. It reads JSONL `text` with gold UTF-8 byte `spans`. PartSpace
  starts from byte atoms, WholeSpace proposes the overlapping wholes, and the
  layer must settle the gold surface objects within its passes.
- **`test/test_where_tiling.py`** holds its tests.

**How it fits the one attention.** Attention narrows one bracket over time:
the open read, then `focus` or `unfocus` with a grammar decision at the look. Multi-resolution tiling
holds the same hierarchy at once. Revived inside it, the lattice would become
the open read's multi-scale field:

- each bracket's children are already tiled, so `focus` chooses among
  existing tiles instead of computing cuts;
- `interpret` reads a region at its coarsest pure whole;
- the word whole, a maximal run of letters, is the second
  kind refined by the first.

**What would show that it works.** At a fixed budget of wholes, compared
with the flat tiling:

- reconstruction fidelity;
- the number of bracket operations per sentence;
- the evaluator's accuracy on settled objects, on a corpus with gold spans.

## Set aside, to return once reconstruction and XOR hold (Alec, 2026-10-02)

Alec: "let's create a catalog of what we want to reintroduce after getting
things working." Of the catalog, distributional pressure on the meaning codes
has returned as placement, the primed bank as the inverse's candidates, and
the answer's reach into the understanding as the default projected update;
the unit-sphere constraint on the codes, the VQ EMA refresh and the antipode
term are not returning. Still catalogued:

- *A spatial representation of the priming field*: location trained
  long-term from activation. The activation a concept induces over the
  store's edges is its row of the successor representation
  $(I - \gamma D)^{-1}$, and codes whose similarities reproduce those
  signatures embed the diffusion, so the shortlist by activation and the
  nearest codes by location agree: co-activated concepts are drawn together
  and never co-activated ones pushed apart, since collapse is attraction
  without repulsion. Placement takes up the first-order part; the diffused,
  second-order context remains
  ([above](#placement-from-the-registered-priming-surface-one-metric-for-sbow-diffusion-and-bind-alec-2026-10-20-proposed-with-the-objective-to-decide)).
- *Activation geometry*, catalogued by name only.
- *The field proposal*: store a set of activations over known concepts, with
  the field's AND and OR over them, in place of a vector. A row already holds
  references to its words' concept rows, so decoding a sentence from its row
  is exact without inversion; the proposal's home is the open read's
  presences over concepts. Two related steps are built: the field of known
  concepts that a point stimulates (`FieldProjection.stimulate`), and the
  slots of a sentence's moment kept on its row (§7).
- *An order marker*: the symmetric connectives leave no word order in the
  understanding, so the reconstruction gate admits a transposition; order
  would come from a non-commutative binding.

## Thought residue (2026-10-09; unscheduled)

Three findings of the thought-loop audit remain outside the completed
thinking mechanism and need a later specification: the set an open-role
`part` question finds is not written into order-zero or higher-order knowing,
where a later operation could read it; the thought faces have no specified
inverse, so a thought cannot be read back through generate as a sentence can;
and `recall`, which returns the best match, writes nothing to knowing, a write
the accessible mind leaves open ([AccessibleMind](AccessibleMind.md)).

## Left unbuilt by the one attention (2026-10-04)

What the building of the one attention left unbuilt when it closed
(2026-10-07). Three larger items have sections of their own:
[expectation by inversion with the reconstruction audit](#expectation-by-inversion-and-the-reconstruction-audit-decided-2026-10-06-unscheduled),
[the collision rule for property rows and the merge rule](#one-bank-the-collision-rule-for-property-rows-and-a-merge-rule-decided-2026-10-06-unscheduled)
and
[the dynamic stop](#the-dynamic-stop-glossing-above-words-descending-at-novelty).
The rest:

- **Word pairs at the sentence rung.** A word's form is identified by its
  boundary-marked letter pairs and its length. The same construction one rung
  up, adjacent **word** pairs plus the sentence's word count as the
  sentence's parts, would make "dog bites man" differ from "man bites dog" by
  form alone, as "bana" and "banana" differ by letter pairs and length.
  Overlapping parts identify a sequence without storing position: anagrams
  share their letters but not their pairs, length is implicit in the count of
  boundary-marked pairs, the fold stays one parallel join, and the rare
  collisions are the cases identity already handles (the open-bigram account
  of visual word recognition, Grainger and Whitney 2004). Today operand order
  at the sentence rung is recovered by the roles and surface markers, not by
  the form. Whether the rung needs it is a measurement.
- **The concept-face image's learning utility.** The mechanism by which
  expectation gates the concept complement is built; whether joint and
  useful-query learning improve with it on is measured at the checkpoint of
  the main training run.
- **Sparse percept presences** (perception, when it is trained): dense
  prototypes' joins saturate toward everything (mean cosine between word
  forms about .98 at any scale, XOR term of a unit root .03 to .05);
  presences on about 30% of coordinates give about .83 and .25 to .35. The
  gates report mean cos(L) so the state is known; nothing is set.
- **The attention walk on the parallel path.** The input-attention walk
  shares the sentence's departure and comparison with compose; its unchanged
  parallel MM caller still bypasses the sentence owner step, and that
  coverage requirement is unresolved.
- **A dense chooser signal** is not wanted while the forward stays a tree.
  If it ever is, the straight-through mixture's first-order comparison at every
  round enters as a control variate for the score-function estimator (REBAR,
  Tucker et al. 2017; RELAX, Grathwohl et al. 2018), which keeps the
  estimator unbiased; a plain sum of the two is biased again.

## `intuit`: the completeness fallback and the measurement that sizes it (Alec, 2026-10-21)

The direction (Alec, 2026-10-21): the top-down path from the conceptual
space to the answer is a reasoner that uses tools, or not, to produce the
next conceptual state. The thought grammar is that reasoner's structured
output: each step selects one operator of the catalogue plus pointers into
STM, MTM and LTM, credited by the keep. To preserve completeness, one of the
choices can be a learned map from meaning to meaning: given LTM and STM as
context it should be as capable as a modern transformer, and giving it the
catalogue's tools is what lets it stay small.

It is cheaper than a dense model in three ways. Knowledge leaves the weights:
facts are rows and edges, retrieved at no parameter cost. The grammar is
given, not learned: a selector over a fixed minimal catalogue has parameters
proportional to the state width times the number of operators plus the
pointer attention, with nothing per word pair; the vocabulary lives in the
bank. Depth is bought with work, not layers: a loop with a small policy
replaces stacked layers, and each step is charged by the work meter. The cost
is that discrete choices are credited through the keep rather than by
backpropagation through a dense map.

`intuit` is built as that choice: it deposits the field of its own map, a
stack of Pi and Sigma stages from concepts to concepts (`intuit_map`;
`intuitHidden`, `intuitLayers`), and closes it along the definitions
(`IntuitionField.read`, Alec, 2026-11-17); what it gives may
answer and reconstruct (`ThoughtAnswer.accepted` takes kind `intuition`). The
firing of stored rules is reached through `infer`
([Reasoning](Reasoning.md), "Intuition, understanding and thought"). One
thing remains.

- *The measurement that decides how much of it is needed (the main training
  run).* On the graded math-English corpus, parameter count at matched
  accuracy: the structured chooser with the catalogue, against the same
  chooser with an `intuit` operator of a given size, against a transformer
  alone with and without STM and LTM as context. How often `intuit` is chosen
  at matched accuracy is the diagnostic: a large or frequently used soft
  operator means an operator or a piece of state is missing from the
  catalogue, which is the finding to act on. Transparency follows the same
  line: what `intuit` knows lives in weights; what it writes is a row that the
  hard tools can verify.

## Re-identification in MTM (future work, Alec, 2026-10-21)

When a later mention's evidence is incompatible with an earlier binding ("x
is the box", then "x is the ball"), x becomes a new MTM identity, which,
Alec said, "doesn't disturb earlier binding, but also misses an
identification. Re-identifying can be mentioned as future work." A joined
occurrence is therefore never moved. Re-identification would
recognize later that two identities are one, or that a joined site was
misidentified, and revise. A revision is also credit: the choice that
formed the identity (bind, mint or open, with the probability the chooser
gave it, kept in its formation record) receives a delayed cost or reward
through that provenance, as a conditional's trust follows the fate of its
conclusions
([one bank](#one-bank-the-collision-rule-for-property-rows-and-a-merge-rule-decided-2026-10-06-unscheduled),
"Revision conditions formation"). Starting point: each occurrence's chosen
antecedent is kept, tokens are derived by following the links, a revision
moves only the site and what chose it, and direct dependents are reconsidered
once; the cosine of `MediumTermMemory.match_candidate` and MTM's access
history are the common read to build from. Precedents: Haug's revisable
anaphora, Recanati's mental-file linking and splitting, Lee et al.'s
higher-order coreference, Doyle's truth maintenance, Tauer et al.'s
incremental entity resolution.

Its certificate exists and is skipped until the mechanism does:
[`test_reidentification_revises_the_earlier_ambiguous_binding`](../test/test_reference_close.py),
registered under the phase `mtm_reidentification`, with four partition
assertions in which an earlier ambiguous mention moves to a new group.

**By name beyond the horizon (Alec, 2026-10-28).** "We need a persistent
identity store by name, but we also need to reject that identity sometimes":
the variable of a math problem keeps its identity across the problem and must
be rejected when a new problem reuses the name. Today
`MediumTermMemory.names` holds the name within `mtmHorizon`, and `bind`'s
incompatibility rule rejects an antecedent for a new mention. Whether a
name's identity should persist beyond the horizon, and what rejects it, is
unspecified.

## Root participant positions (review follow-up, 2026-10-21)

One case is open from the review of native binding. At a root,
`verb(noun, punctuation)` starts outside a noun position, so its non-head
punctuation can become a participant; the declared head alone does not
distinguish a root attachment from a predicate-and-object verb. (The
companion case, a standalone composite object without a determiner, is
built: it is read through its declared head.) No grammar rule, word class or
marker mask was adopted for the root case. It waits for Alec's design
decision, with explicit root-position semantics and coverage of the shape.
Claude's recommendation: decide the root case by the non-head's recorded
occupations, as the ordinary menus already do (a non-head whose occupations
are marker positions is an attachment, never a participant).

## Intersection or union as the basis of identity (Alec, 2026-10-21)

Alec asked whether successive binds intersect an identity, so that it is
defined progressively, and asked that its intersection or union basis be
flagged as future work. He keeps the question open on purpose (2026-10-22),
for what it says about kinds and for the Buddhist reading
([Orders §10](Orders.md#10-orders-are-learned-definitions-raise-three-compositions-lower);
[Philosophy](Philosophy.md#identity-by-intersection-and-by-union-the-materialist-and-the-uncollapsed-models-alec-2026-10-20)).

As built, an identity's value is computed from its member references each
time it is read and is never stored; the promotion fold uses the union of its
mentions; and a new mention is scored by the meet, the share of its
description that the identity covers. A union admits partial descriptions:
"the black cat" is covered when any earlier occurrence said black. An
intersection would keep only what every occurrence shares, the invariant
that [Orders](Orders.md) §2 and §10 make the noun's characterization.
Philosophy and Orders §9 hold both models: the intersection as a cache kept
while each member's meet with it stays high, the set otherwise. Open: which
basis the read uses for binding and which for characterizing the individual,
or whether both are kept, as for explicit and implicit definitions.

Two neighbouring points are settled. A higher-order concept's content is not
this question: a row above the basic percept carries no perceptual form, and
a concept's meaning, a class's among them, is placed by its context (Alec,
2026-11-12: "symbols should not take the centroid of the percepts that they
collect; they are epistemic points."). And the identity that a pointing
word carries across time empties as the things it was diversify (Alec, 2026-10-31; [Orders §11](Orders.md#11-pointers-identity-and-relations-across-known-concepts)). Claude's
reading of the second, which Alec has not confirmed: an identity across time
is read by what persists across its occurrences, its invariant.

## Perceptual cover: episodic LTM (Alec, 2026-10-24)

Alec, of a row marking a document's start: the cover "can be conceptual or
perceptual, but perceptual LTM requires episodic memory that we don't have
yet, so let's make that future work." A perceptual cover is the title page as
a percept, saved in LTM so that a re-read of the document is recognized by
its cover across batches and sessions. No cover is kept: no read is scoped to
a document, and a sentence read again is a new row. Episodic entries hold
concepts, not percepts (§7): matching a re-read against a kept entry is a
recall by content, and no memory keeps percepts.

## A cheaper forgetting pass: running luminosity on LTM (Alec, 2026-10-24)

Alec: make the forgetting algorithm much cheaper, "probably by building a
running luminosity measure on LTM." The pass is built with a running activity
in that place: one number from zero to one for a row of either store, set at
write from the sentence's surprise, raised by each access, multiplied by
`activityDecay` at each pass, and never lowered at one; under pressure the
rows of least activity are dropped, so the pass reads one column and sorts,
linear in the store ([STM §10](STM.md#10-ltm-as-the-chain-of-stm-end-states),
"Forgetting"). Luminosity is not a term of forgetting. What remains is the
sizing of §2.

## Concepts as regions, certainty from evidence, no sphere (Alec, 2026-10-24)

Alec: "The field of concepts would be richer if it represented regions
rather than projections, so I worry about using concept length as a
certainty measure and projecting on the sphere rather than the unit ball."

**The framing he confirmed the same day.** An order-0 concept is a point on
the hypersurface with a scalar certainty per lane: the radius is not lost, it
is the certainty, so the projection loses nothing, and distance stays a
matmul instead of a pairwise Euclidean. A higher-order representation is a
region containing those points. Certainty and the positive and negative
evidence are orthogonal. A concept's meaning is placed by context. The certainty half is
built: a concept's trust is the length of its for lane
([Architecture](Architecture.md), "Concept and relation trust"), and the
readers of length as certainty (`Queries.extent`,
`Interpret.activate_code`) stand under this framing.

**What remains.**

- *The region of a higher-order concept.* A spherical cap (a center and an
  angular radius) keeps every test a matmul: point-in-cap is a dot product
  against a threshold, cap-in-cap an angle sum, and dissonance among points
  `points @ points.T`. Boxes give coordinatewise containment but
  need min-plus products that no BLAS kernel computes; they stay the percept
  cube's mereology. The change to the layout would be one extent scalar per
  lane on rows of order one and above, not a doubled width; evidence stays in
  the columns. No extent is stored today.
- *Readers that still match on the sphere.* The identity candidate search of
  `IndependentComponents` normalizes its directions and basis. It can move
  to the meet (`IdentityRows.meet_ratios`, a region overlap, the sum of minima
  over mass) without a layout change.

## Runnable source-only archive (Alec, 2026-10-24)

**Requested.** Produce an executable-style bundle of BasicModel's sources
in the release archive, so running the model does not require the full
development checkout. This is future packaging work, not a bundle already
built or a change to the model.

Build from an explicit list of required implementation sources, with a
launcher, dependency versions, essential configuration/grammar/schema
files and minimal run instructions. Record the source commit and included
file hashes. Keep tests, test fixtures and experiment drivers, evidence,
logs, checkpoints, training corpora, virtual environments and Git
history out of the bundle. Any required external model or dataset is a
declared input, not silently copied from the developer's machine.

Choose the executable packaging and supported runtime when this item is
specified; state which Python and native dependencies must be installed.
Store the resulting bundle as an archive/release artifact outside the Git
source tree. Gate it by unpacking into an empty directory outside the
checkout, installing only the declared dependencies, and running the public
entry point on a minimal input without access to the test tree, local
evidence or cached development state.

## Image modality: amplitude, measure and Kosko's cube (Alec, 2026-10-25)

Alec: "That's a flaw in my model; it's missing a magnitude in subsymbolic
computation, since we have only parts and wholes. But letters are a
discrete training set." Kosko's work is part of the image modality. The
scalar case is built: one continuous value beside the words, a percept whose
code is the value, on which part and whole are a less-than discrimination on
the number line. So is a first path for images, each pixel's number a level
percept at its place on two axes, read with field operators only
([Numeric input as a modality](#numeric-input-as-a-modality-xor-as-a-system-1-model-and-one-model-class-alec-2026-11-11-to-specify)).
The rest is future work: for images, wholes and parts would become
hyperrectangles in the unit hypercube (Alec, 2026-11-11), and the points
below.

**Where magnitude is lost today.** (1) The join is idempotent: a word's
form is the coordinatewise max of its parts ([Spaces, fold ladder](Spaces.md#fold-ladder)),
so repeated constituents vanish and count lives only in occurrence rows.
(2) A likeness is blind to magnitude: MTM's matchers of a candidate
(`MediumTermMemory.match_candidate`, `FamiliarTier.witnessed_match`,
`FamiliarTier.observe_field`) compare by cosine, and move to parthood with
item 1.7. The grammar's scalar `part`
([Mereology](Mereology.md#parthood-as-shared-size)), the exact dominance
`Ops.partOf` and `ConceptualMatch.match` (the sum of minima over size)
respect it. (3) A concept's length is its certainty
([above](#concepts-as-regions-certainty-from-evidence-no-sphere-alec-2026-10-24)),
so quantity cannot live there. For bytes none of this costs anything; a
letter is present or absent.

**How intensity is carried.** The first proposal (2026-10-25)
was amplitude as the degree of presence of a part or whole, such as r, g and
b values, with letters at 0 or 1: the cube is already presence in $[0, 1]$ on
a UNORM store ([Spaces](Spaces.md#percept-presence)), an occurrence would
carry the amplitude while its row holds the support, and percept parthood
would become Kosko's subsethood. It was set aside for images the same day in
favour of intensity as a code
([next entry](#intensity-as-codes-not-amplitude-alec-2026-10-25-decided)).
The scalar's is a third reading: the value itself is the percept's code, and
part-of is dominance. The image path joins the second and the third: a
pixel's number is a level percept at its place, one basic percept for each
place and level met, its level coded as the scalar's value is (Alec,
2026-11-13: "percept activations have a kind there but no magnitude"). Where
the levels of a grey image come from is not settled.

**Kosko's cube.** The percept cube is Kosko's: fuzzy sets as points of the
unit hypercube, with the sigma-count $M(A) = \sum_i a_i$ as measure,
$M(A \triangle B) = \sum_i |a_i - b_i|$ as the fuzzy Hamming ($\ell_1$)
distance, subsethood $S(A, B) = M(A \wedge B) / M(A)$, and fuzzy entropy
$E(A) = M(A \wedge A^{c}) / M(A \vee A^{c})$ as the distance from the nearest
corner (Kosko 1986, 1990, 1992). The complement $1 - x$ is the cube's own
([Spaces](Spaces.md#percept-complement)). One quantity gives the metric, an
asymmetric part relation and a crispness measure.

**Images (future).**

- *The basis comes before the mereology.* Meet and join mean overlap only
  on coordinates of disjoint support (location by spectral band, a localized
  wavelet or quadtree basis); dense mixed codes saturate.
- *Space needs connection.* `.where` becomes a region with area, the fold
  ladder a quadtree
  ([multi-resolution tiling](#multi-resolution-where-tiling-future-work-alec-2026-10-02)),
  and the five relations extend to RCC-8 (external connection, tangential
  part), so a connected object is told from a scattered sum.
- *Concepts.* Hue concepts are scale-invariant cones, so the order-0 point
  with its certainty stands; quantity concepts (bright, many) read a
  log-amplitude property in WholeSpace, never a concept's length.
- *Number follows.* Count is the measure on discrete parts, an approximate
  number sense is a noisy $\log M$ (Weber), and successor is one more unit
  part, which grounds the opaque numerals' successor chain
  ([Training, math suite](Training.md#the-generated-math-suite-what-it-exercises-and-what-it-cannot)).
- *Continuity survives the snap.* The codebook snap keeps its residual, so
  quantization gives categorical perception without erasing continuity
  ([§8](#8-recall-as-estimate-plus-residual)); exact-key matching gives way
  to a log-scale tolerance for graded percepts.
- *Measures on extents are set aside for now* by the decision that intensity
  is a code: lights mix additively and filters multiplicatively, so extents
  would carry measures (radiance, area, count) under a sum with the overlap
  correction $M(A \vee B) = M(A) + M(B) - M(A \wedge B)$ while intents keep
  $[0, 1]$ and the product, in a vector lattice (Riesz space) that holds both
  the order and addition; and a whole's value would be its total, whose
  direction is its quality and whose norm its quantity, not its centroid.
- *Data.* Alec, 2026-09-29: "at some point, LLMs learn objects through
  multi-modal training, so Fei-Fei Li's dataset would be relevant". Two come
  from her group, and both are keyed to WordNet, so their labels arrive
  already arranged as a taxonomy of nouns. ImageNet fills WordNet's noun sets
  with images. Visual Genome annotates about 108,000 images with their
  objects, attributes and the relations between pairs of objects, and with
  descriptions of regions, which is nearer to a sentence about a scene (Deng
  et al. 2009; Krishna et al. 2017).

**References.** Kosko (1986), *Fuzzy entropy and conditioning*, Information
Sciences 40. Kosko (1990), *Fuzziness vs. probability*, International
Journal of General Systems 17. Kosko (1992), *Neural Networks and Fuzzy
Systems*, Prentice Hall. Luxemburg & Zaanen (1971), *Riesz Spaces I*,
North-Holland. Randell, Cui & Cohn (1992), *A spatial logic based on
regions and connection*, KR '92. Gardenfors (2000), *Conceptual Spaces*,
MIT Press. Wyszecki & Stiles (1982), *Color Science*, Wiley. Dehaene
(2003), *The neural basis of the Weber-Fechner law: a logarithmic mental
number line*, Trends in Cognitive Sciences 7.

## Intensity as codes, not amplitude (Alec, 2026-10-25; decided)

**Decided for images, for now.** Intensity is a code: 255 RGB levels are 255
atoms (one percept row per level), or a more intelligent discrete coding such
as octave filterbanks (one atom per band). A pixel's intensity is then
*which* atoms fire, a crisp percept like a letter; no amplitude coordinate,
no graded occurrence, no rate code.

**Why.** The value of order in the codes is transitivity: "we know for any
two percepts if one is a part of the other" (Alec), and it is what gives
relative meaning to zeroth-order percepts. That requirement stands, and it is
built as one partial order over two form subspaces, identity and property,
read by the one call `Ops.partOf`
([Spaces](Spaces.md), "The Cube as a Lattice; Two Form Subspaces"). Three
ways of carrying amplitude were considered and set aside:

1. Amplitude as a per-coordinate degree on the occurrence while the type's
   row holds the crisp support. Parthood then has to be read from supports,
   a heavy computation on a part composed of many sub-parts, and a dense
   code's join saturates for wholes of many parts, so support inclusion goes
   vacuous.
2. Amplitude as firing rate on the priming surface (seen bumps weighted by
   intensity, the surface's leaky integration as the rate code), codes
   staying binary.
3. Kosko's subsethood $M(A \wedge B)/M(A)$ as parthood between graded
   occurrences, which answers "how much of A's mass lies in B", not "which is
   a part of which": a dim letter is "part" of a bright word and a bright
   letter is "not quite" part of a dim one.

## Synchronize explicit and implicit meanings (Alec, 2026-10-27)

Alec: "Classes which get raised will need initial learning
to cover their members. Explicit and implicit classes should be treated
the same; please add a future work to synchronize explicit and implicit
meanings."

Every raised class needs the same initial learning to cover its members,
whether raised explicitly or implicitly. Naming a class and recording its
members stay distinct: treating the two raises alike does not make every
object named by the same word a member of one class.
The future work is to synchronize the meanings learned through those two
routes. Explicit and implicit definitions stay available for judgement,
as decided on 2026-10-21: agreement and disagreement retain independent
for and against evidence. This entry does not choose an automatic class
merge or identity rule. The synchronization mechanism and its checks
remain to be specified.

## The residual split: a stopped subtraction or the correction (Alec, 2026-10-29)

Expectation and top-down reconstruction split by residual, each learner with
one teacher: the local predictor learns only from its own local error and no
top-down gradient reaches it, and the inverse of the completed understanding
is scored against the observation less the detached local expectation, the
forecast frozen when the item arrived (one recomputed at the close would
offset a target it never predicted). Residuals are signed, per lane at the
conceptual layer and never netted, and maps with an exact inverse stay
audits.

Two forms of the rule differ in what the inverse learns. In the correction
form, `correction = inverse(u)` is compared with
`stop_gradient(observed - expected)`, so the inverse's optimum is $x - e$, a
different function from $x$: the inverse also reads the detached expectation,
outputs only the correction, and so learns only what the expectation missed.
In the form built at the percept layer, the detached expectation is
subtracted from both sides, $(\hat{x} - e) - (x - e) = \hat{x} - x$, so the
error and its gradient are as before, whatever is stopped
([ExpectationRetention](ExpectationRetention.md), "Percept arrivals"). Asked
to confirm the correction form, Alec answered that subtracting the
expectation is meaningful because the expectation term's gradient is stopped.
The stop keeps expectation's parameters out of the top-down gradient, the
ownership half of the split, and that is kept.

To settle: which form each layer builds, and whether the correction form
reduces the capacity the inverse needs, measured before that advantage is
claimed (an explicit learned residual inverse against the native inverse's
translated leaf chart). Until then the percept layer keeps the built form,
and the conceptual split is not built: its local predictor would be
`expect`, and its inverse the completed understanding's readback
into the order-zero concept field the sentence produced, per lane.

## Time words for the model's own past (Alec, 2026-11-12)

A question such as "what did I eat yesterday" is a region of event space
applied to memory as a mask; the time a memory entry was written is a
coordinate of its event, and a question's content and time results are
intersected. What stays open is the teaching: a time word would categorize
that time as a number word categorizes a felt quantity, but no lesson yet
teaches one, and model time counts sentences and thoughts, so a
word for a day needs day boundaries to arrive as events.

## Signs and indexicals once there is a field (Alec, 2026-10-31 and 2026-11-01)

A word that points ("this", "that") gets no class and no word list. An
interpretation may be a symbol, the word's conventional object, or a `sign`,
Peirce's index: `sign` opens a pending MTM token for the thing pointed at and
gives it the null-concept, one reserved, frozen concept with no content,
exempt from the operations that rely on a definition; a kept definition names
the token and never defines the pointing word. A pointing word interpreted as
a symbol is raised at `raiseCount` distinct relata, and its identity across
time empties as the things it was diversify
([Orders §11](Orders.md#11-pointers-identity-and-relations-across-known-concepts); [Architecture](Architecture.md), "Sign and the
null-concept"). An explicit `point()` operation, a symmetric raise, a counter
of broken transitivity and a built deictic class were considered and
withdrawn. What remains:

- *The forcing.* Alec, 2026-11-01: "the better way to implement this is for
  interpret() to be optional, and if it happens, then the interpretation may
  be a sign or a symbol. Again, interpretation can be initially forced since
  words are so often meaningful beyond themselves." In reading mode
  `interpret` stays mandatory (`InterpretLayer.mandatory`), so the third
  reading, the icon, in which a percept stands for itself and the leaf is not
  interpreted at all, is built but reached only inside a certificate. Lifting
  the forcing for text, by a parameter or by the field's arrival, is a
  decision for then; outside reading mode the chooser may interpret, sign or
  do neither.
- *Indexicals under multimodal input.* With perceptual input beyond text (the
  [image modality](#image-modality-amplitude-measure-and-koskos-cube-alec-2026-10-25)),
  an indexical mention's candidates are the field's current percepts, the
  order-zero occurrences at the mention's `.where` and `.when`, weighted by
  location as MTM's candidates are today; a `sign` token's content is the
  pointed-at percept, and an uninterpreted token's content is the percept
  itself. A sound field would make the icon literal: today the model's only
  sounds are onomatopoeia, sounds rendered in letters, and a bark heard would
  be a percept read as itself, with no word between. Until then an indexical
  is an MTM reference and does what a pronoun does.
- *Names and pronouns by binding history.* No retained fact separates a name
  from a pronoun at initialization: both are objectless words in a
  participant position. A learnable cue is a word's binding history across
  documents: a name stays with one referent, a pronoun moves among many.
  Learning the distinction from that history is not built.
- *Inspection.* The mark of a pointing word is a transitivity that breaks:
  "this is Felix" and "this is Ciao" give Felix = Ciao, which their witnessed
  distinctness contradicts. Such concepts, joined to several distinct
  concepts at their order, are found by inspecting the `LTM1` rows
  periodically; by decision no counter is built.
- *Relations across known concepts.* Alec: equals() "will eventually store
  known concepts across a relation rather than as a single idea", and how
  those ideas are combined and associated can be revisited from LTM. An
  identity sentence composes as `part`, and `define` in thought writes two
  relations, `part` each way; how they are combined and associated is not
  revisited, and of Orders §11 only the order reading is applied.

## Terms evaluated on the model's own internals (Alec, 2026-11-03)

Alec ruled that "the teacher should not be reaching into the internals of the
model". Under that rule the walk, decomposition, verb and modal teachers are
retired, with the field, iteration, forward-discard, content and reference
reconstruction terms; a learned top-down policy, if one is wanted, is
credited only by output. The terms still evaluated on the model's own states
supply no target to a choice and are kept for now by his decision: the two
walks' residuals, the definition
fold, and memory's link coverage and verb and modal state errors. Their
definitions, owners and sides are in
[Gradient flow](GradientFlow.md#terms-on-internals).

What remains is to revisit each kept term under the same principle. Replace
it by a target outside the model (the input, a supplied answer) or by the
term's functional participation, as the verbs and modals now learn;
otherwise, record why it stays. Participation means that an action is
credited by what reads its result: a verb phrase's `change` output becomes
its subject's new state in the identity seat, so whatever reads that state with
gradient tells the verb what the state should have become, and a modal clause
writes only the subject's alternative-timeline seat, so the modifier learns
what readers of that seat need beyond what readers of the actual seat need.
Not scheduled.

## Behavioral chains: MTM at order zero (Alec, 2026-11-03; amended 2026-11-12)

Alec: "We might also have MTM operate on order zero concepts as a way of
creating behavioral chains? Animals have that, and we might want to store
those in MTM before promotion to chained event concepts." They are to be in
place before the main training run: as MTM identifies across nouns, it can
identify "the same" event by its gestalt properties, which may even help in
the creation of nouns, since a thing that persists through a chain of events
is a candidate noun.

The linking is built. MTM has one job, linking occurrences across time
(identity for the mentions of one thing, process for an identity's events,
causality for a course of events' states), by one function at the kept close,
and one promotion rule: `conceptMintCount` recurrences promote a collection to
a concept one order above its members, with successor rows along its path
([Architecture](Architecture.md), `MemoryLink`). Two structures follow from
the amendment of 2026-11-12, which replaces the earlier constraint that MTM
opens no order-zero identity: the same order-zero reading met again is an
order-zero identity in MTM, the candidate that
`FamiliarTier.observe_candidate` opens for promotion (MTM is ramsified, so an
order-zero identity is a necessary consequence); and states joined in time
order form a sequence, kept until recurrence promotes the chain to a chained
event concept. What remains is recognizing the present event by its
order-zero identity in MTM.

## Belief across the epoch boundary: perseverance and testimony (Alec, 2026-11-04; revisit if necessary)

Forgetting removes whole memories by their activity and never zeroes a
belief, and the epoch boundary rolls nothing back: the clock continues along
the retained history. A sentence read in training is written at the model's
trust times the certainty of its words, a truth given to the store at the
trust it is given, and a sentence of a conversation at zero; nothing changes
a stored trust after. Two behaviours follow, each close to how people
behave, and each with its cost:

- **Perseverance at the boundary.** A belief read in one epoch stays in the
  next until it is forgotten, in `LTM0` and `LTM1` alike. People keep beliefs
  after their grounds are discredited (Ross, Lepper and Hubbard 1975), and
  after forgetting where they learned them (source amnesia). The cost: the
  previous epoch's belief is a floor for the next. `LTM1` merges evidence by
  the per-lane maximum, so re-reading the history cannot lower it, and an
  epoch does not re-present one history to the weights.
- **Accepting testimony.** What is read in training enters with the trust the
  trainer gives. People tend to accept what they comprehend before evaluating
  it (Gilbert 1991). The cost: where content embedded in a sentence takes the
  sentence's trust, "Bob said X" raises belief in X by mention alone.

Revisit if a trained model's answers show given knowledge cut off from the
beliefs it depends on, or if a psychological measurement calls for it.

## Events as mereological neighbours (Alec, 2026-11-05)

Asked how a state is computed from a run of event members, Alec: "Just as
some nouns share an identity, some events are mereological neighbors (in
world-space, not .where, although we can infer one from the other for words,
if not what they represent). We can defer this to future work." Nouns that
share an identity are one identity in MTM; events that are neighbours share a
boundary in world-space. For words the two addresses can be inferred from
each other, but not for what the words represent. As built, an event run's
state is computed from its members as an identity's value is computed from
its references, one order lower, and the run stays a sequence. The
world-space neighbour account is not built.

## Left open by trust in operations and the one gradient (2026-11-08 to 2026-11-11)

### Separate word form order from leaf referent order

Word concepts should generalize token instances at form order 1, with argument
classes at order 2. The reading leaf separately carries its referent's order.
This changes grammar order rules, including bind eligibility and the order
a `change` result takes, and is deferred; today native words stay at 0 and arguments at 1.

### Grammar XOR optimization that does not settle

A panel of 2026-11-08 observed grammar-XOR non-convergence in about a third of
initializations. Failing trajectories oscillated between roughly 0.05 and 0.25
loss through all 400 epochs, with transient lower minima rather than sustained
convergence. The mechanism remains open for the lessons work. The panel does
not identify the argument-fit carrier as the producer; silencing it lost all
three runs.

### Trained-tier artifacts from tiny models, and two class measurements (2026-11-08)

Alec's observation: highly trained models at very small sizes, with very few
words, may be producible quickly and would serve as the registered artifacts
that make trained-tier tests runnable; the eight-word `XOR_grammar.xml` model
is one, and the `xor_grammar` and `mm_xor_grammar` phases already name their
producers in `test/fixtures/phase-artifacts.json`. They belong with the lesson
artifacts of the test development pass. The lessons work also reads two
measurements before a lesson is said to have taught a part of speech: that a
word's class follows its participations rather than its meaning resemblance,
and the collapse table, the pairwise cosines between the operator arguments'
concepts (`PartsOfSpeech.collapse`), read beside the argument radii under the
class-contiguity rule.

### Unused property attribution

`PrimitiveProperties.reverse` and `reverse_poles` (`bin/PerceptProperties.py`)
keep their `1e-12` normalization floors but have no callers since basic
percepts replaced that read; they go with the next change to that file.

### Conditions on the projection and the pair policy (2026-11-09)

Projecting the momentum-carried step, rather than the instantaneous gradient,
is built only if measurements show reconstruction rising where output was
projected. A learned pair policy is built only if answers show errors of pair
orientation or near-ties among approximate inverses. It would join the
comparison of its walk under the ordinary proposal and score-function credit,
keep the joint residual in its score, read no feature from the derivation's
operand order, and use a fixed score scale, never a division by the parent's
energy. The pair shortlist ranks candidates by form similarity times priming
before either meaning lane is read, so meaning arbitrates only among the K
form-nearest words on each side. Alec: meaning matters, particularly with
large lexicons; the shortlist's dependence on form is revisited with that
policy. The lesson owners `compose_lesson` and `generate_lesson` are to be
named for the three grammars, compose, think and generate, when that code next
changes.

### Open questions of the whole-path design (2026-11-11)

1. The question conditioner and the generation read change the state between
   the thought and the output walk, and no departure explores them; whether
   they belong to the thought, or go, is open.
2. A path explores one departure, so an improvement that needs two departures
   together is never found; paths with more than one departure are not built.
3. On a statement an accepted conclusion becomes the answer and pays for being
   said; whether a thought may keep a conclusion without saying it is open.
4. Omission hides a word's whole form or a percept slot; withholding a concept
   from a seen form (the unfamiliar word), omitting a constituent, and
   corruption in place of omission are not built, the last deliberately.

The lookups-and-folds port still has to adopt the basic-percept feature
layout.

## `.when` is model time in every store (Alec, 2026-11-10)

Alec: ".when should not be per-document, it should be model time, even for
semantic memory." Every time is of the model's one integer clock, one tick
per sentence and one per thought idea, and the clock's sinusoidal code is
made in one place and held on the model beside it (Alec, 2026-11-19). A
percept is given its time at its creation and the time is composed into the
concept; the store writes none over a row, no reader takes an age out of a
concept, and the present is on proprioception's record (Alec, 2026-12-11;
[Time, proprioception and implicit raising](plans/2026-12-11-time-proprioception-and-implicit-raising.md#the-when)).
Document ordinals remain addresses only, and the one clock continues
along the retained history, so times rise strictly and a row is named by its
time (`row_name`) ([Architecture](Architecture.md), "One where, one when,
many whats"). Memory is addressed by content, a row's time being content inside
its idea (§7). Whether `.when` should become a duration is the next entry.

## `.when` as a duration: store only the deltas? (Alec, 2026-11-10)

**To consider.** Alec: "should .when become a duration (and serve as a
means of compression) by only storing memory deltas?"

Two readings, Claude's, neither decided:

1. *Time as a difference.* An entry's `.when` stores the time since the
   previous entry, and absolute time is the running sum. A difference does
   not depend on when the model reads, and it is the quantity that transfer
   takes
   ([§7](#7-episodic-memory-a-few-active-indices-beside-each-row),
   "Transfer").
2. *Write on change.* Memory writes an entry only when its content
   changes, and the entry's `.when` is the interval over which that
   content held, a run-length code in time. A temporal whole is then a
   maximal run of constant content, as a word whole is a maximal run of
   letters.

*In the code.* `RowTime` stores a point. An earlier endpoint bracket carried
a duration, which was retired from the event tail because nothing decoded it;
`DocumentWhenEncoding.encode(start, end=None)` still takes an end and its
`decode_span` returns `start, start + 1`, so a width other than one can be
written and is never read back.

*To settle if taken up:* what a recall reads, and what names a row, when only
deltas are stored (a running sum per read, or an absolute stamp kept at
intervals); whether
write-on-change applies to slots alone or to idea rows too; and
whether a re-witness extends an interval instead of keeping the first
stamp. [Kaufmann and Viera (2026)](https://doi.org/10.1080/00048402.2026.2649411)
count a duration used as a quantity, informational transfer, among the
marks of a temporal representation (§7, "Transfer").

*Decided earlier (Alec, 2026-09-30) and not built: a row keeps only its
start.* A state holds from its row's start until a later row of the same
content with evidence against begins; with none it holds
on. Memory stays append-only: an ending is a new row, never a value written
back into an old one, so a feeling that lasts for days is two rows, its onset
and its end. This is the event calculus's law of inertia (Kowalski and Sergot
1986), the usual answer to the frame problem, and it replaced an eternal
flag, a refresh rule and a stored duration. A query "does P hold at t" finds
P's latest onset at or before t and checks that no complement begins in
between; no such reader exists yet. Any delta or run-length scheme for
`.when` should be weighed against this rule.

## A fragment or a sentence understood in one attentional window, without grammar (Alec, 2026-11-11; to investigate)

Alec: "Would the architecture eventually be capable of processing sentence
fragments or short sentences grammatically? "The cat" might be one
attentional window, producing the same conceptual activation as the words
combined grammatically?" He asked for an investigation of the possibility,
and in particular of whether System 1 might learn to understand whole
sentences without grammatical operations.

**What exists.**

- *A fragment is grammatical.* The close needs no clause: where no relation
  was composed it writes an idea of one slot, so "The cat" composes to an
  idea and is stored as one.
- *The window.* Every sentence opens with an attention pass over the whole
  input as one bracket, with no grammar and no narrowing
  (`FamiliarTier.open_sentence`). It feeds the spread and opens or updates
  the familiar tier's candidates; it mints nothing. The dynamic stop
  [above](#the-dynamic-stop-glossing-above-words-descending-at-novelty)
  would take a known unit whole at its wider bracket by `interpret`.
- *A phrase becomes one concept.* A phrase that recurs without
  contradiction is minted as a concept defined by its parts
  (`conceptMintCount`), and the open pass can then match it whole.
- *System 1 learns from System 2.* `intuit` maps concepts to concepts, is
  read once when the sentence is observed, and is taught by the field thought
  leaves, detached, so it learns in System 1's space from System 2's
  activation of it. `expect` is taught by omission, by the field with the
  hidden units present.
- *One structure for both readings.* Serial concepts exist in the parallel
  reading through the same structure.

**What is not known.** Nothing requires the two routes to agree. There is a
parity test of the shared inventory across the two readings, on words. No
certificate is known that compares, for a phrase or a sentence, the
order-zero contents read in one window with the contents the grammar gives.

**The investigation.**

1. *The same activation for a phrase.* For a minted phrase, compare the
   order-zero field read in one window (the open pass with expectation and
   no compose) with the field the grammar inverse writes from the composed
   idea (`OutputOccurrences.generated`). A parity certificate at the level
   of the phrase, with the distance between the two fields reported as the
   phrase recurs.
2. *Whole sentences without grammatical operations.* Whether System 1
   alone (perception, the order-zero concepts, expectation and `intuit`)
   comes to produce for a short sentence the order-zero contents that
   compose and generate produce. Measured with the reading's compose walk
   withheld at test, on a model trained with it: the distance between the
   two fields; the reconstruction under omission, as the share of its
   input the model can do without (the two omission rates); and the answer
   cost of questions, whose answer still comes from the thought.
3. *When attention descends.* Under whole paths the narrowing walk is in
   the departure draw, so reading a bracket whole or descending into it is
   credited on $R + A$. Whether the model stops above the word as units
   become familiar is the dynamic stop's measurement.

**An existence argument, and what it does not give (Alec, 2026-11-11).**
"I guess if system2 teaches system1 (intuit), and "understanding" means the
total symbolic activation as a result of processing a sentence, then there
is a map through s1 intuit() which is equivalent to the s2 grammatical
processing; the related proof for single-layer MLPs can be used as a
proof."

The map exists, by two results:

- *The one he names.* A network with one hidden layer approximates any
  continuous function on a compact set to any accuracy (Cybenko, 1989;
  Hornik, Stinchcombe and White, 1989; Leshno, Lin, Pinkus and Schocken,
  1993, for any activation that is not a polynomial). System 2's map has
  hard choices, so it is continuous only in pieces; the same density holds
  in $L^p$ (Hornik, 1991), which leaves a small set of inputs near the
  choice boundaries.
- *The one that fits `intuit`.* `intuit` is a stack of pi stages, each unit
  a product of its inputs raised to nonnegative exponents, and sigma stages,
  each unit one minus the product of one minus its inputs so raised, with a
  symbol's two lanes as two inputs. On crisp evidence, each symbol stated for
  or against, a pi unit is a conjunction of literals and a sigma unit a
  disjunction, so one pi stage under one sigma stage is a disjunctive normal
  form, and every Boolean function of the symbols has one exactly. It gives
  which symbols are active. On graded evidence the stack's products need not
  be System 2's operations, so the numbers need not be the same.

What neither result gives:

- *Size.* The number of terms can grow as $2^{n-1}$ in the number $n$ of
  symbols a sentence combines; parity, of which XOR is the case $n = 2$,
  needs every one of them. The hidden width of `intuit`'s map,
  `intuitHidden`, is 64 by default. A deep
  composition can need an exponentially wide shallow map (Telgarsky, 2016;
  Eldan and Shamir, 2016).
- *Learning.* That the map exists does not say System 2's activations teach
  it.
- *New combinations.* The grammar extends to a combination it has not seen
  by construction; a flat map is equivalent only where it was taught.
- *Inputs.* The map exists only for what is a function of what System 1
  reads. Where the understanding rests on memory that System 1 does not
  read, there is none.

So the investigation is of size, learning and coverage, not of existence.
It predicts where the two readings part first: with the number of symbols
combined (parity-like combinations before others), with the novelty of a
combination, and with dependence on memory.

**What it waits for.** A corpus on which phrases recur (the corpora of the
test development pass and the main training run) and the shared-mode erosion
question ([above](#shared-mode-erosion-measurement)), since a reading
without grammar is the reading Alec expected to erode serial boundaries.
The stages it measures exist: each path reads, reconstructs through
generate, thinks and answers, and the paths are compared once on $R + A$
([Gradient flow](GradientFlow.md#whole-path-credit-and-concept-episodes)),
with the omission rates adapted so that the reconstruction of everything
holds at `omissionTarget` ([Training](Training.md), "Adaptive omission").

No mechanism is proposed. This entry asks for the measurement first.

## Numeric input as a modality, XOR as a System 1 model, and one model class (Alec, 2026-11-11; to specify)

Alec asked for a numeric input as future work, with XOR converted to use it:
"Probably xor should be converted to a system 1 model. That means just one
concepts-to-concepts step at order 0 (Which is roughly equivalent to its
previous sigma pi, I think?) And in fact, we probably want to have only a
BasicModel class".

The first two are built: a number is a level percept at its place, the field
is read out through one linear layer (`OutputSpace.read_field`), and the XOR
proofs read two numeric inputs on a file with field operators only, where
XOR is $x_1 + x_2 - 2\,(x_1 \wedge x_2)$ and the one concept needed beyond
the two inputs is their intersection. Two findings behind that form:

- *"Order 0" means no grammar, not order-zero concepts alone.* In the grammar
  XOR gate the linear head reads each path's composed sentence state, the
  root and end slots, which are of higher order. The order-zero field there
  holds only the two words' concepts, $x_1 = h + w$, $x_2 = h + t$,
  $x_3 = l + w$ and $x_4 = l + t$ for the four sentences, and every affine
  read $f$ gives $f(x_1) - f(x_2) - f(x_3) + f(x_4) = 0$ where the classes
  $0, 1, 1, 0$ need $-2$.
- *One step holds conjunctions and a disjunction.* XOR is
  $a \bar{b} \lor \bar{a} b$; neither one sigma nor one pi alone gives it.
  `XOR_exact.xml` and the grounded XOR test already learn it with no grammar,
  by conjunctions over order-zero memberships and one learned sigma row
  whose positive pole is the answer.

What remains:

- *One model class.* `bin/Models.py` has `BaseModel` and
  `BasicModel(BaseModel)`; `ModelFactory` builds `BasicModel` only, and nine
  test files construct a bare `BaseModel()` as a helper. Folding `BaseModel`
  into `BasicModel`, with the nine helper constructions ported, is
  housekeeping. (`MentalModel`, the `MM_*` family, the XOR files and `mnist`
  are configurations of `BasicModel`, not classes.)
- *The whole-slab body* of numeric configurations that are neither XOR
  proofs nor the image file (`mnist.xml`, `model.xml`'s default) is
  unchanged.

**Images by the same path (Alec, 2026-11-13).** "Please ensure a path for
the number modality to process images as well as XOR (the only different
being the percept dims; MNIST-size images would be a good test, but no
need for multimodal at this point, that work is left to someone else)."

The path is built. XOR's two numbers are two places on one axis, and an
image's 784 are 28 by 28 places on two axes. Alec, 2026-11-13: "the .where
for imagery has to be 2D"; each modality keeps its own range of `.where`,
a box of the one space of places, and modalities meet at order-zero concepts
([Spaces](Spaces.md#percept-modalities)). A place on two axes has its column
on the first axis and its row on the second, and keeps a row-by-row address
in the modality's range (`WhereRegistry.place`, `WhereRegistry.address`). `NumericPercepts` is the one reader for any
number of dimensions: each number is a level percept at its place, and one
order-zero concept per place collects the level percepts met there
([Spaces](Spaces.md#percept-level-sets); `BasicPercepts.read_collection`).
`data/MM_image.xml` reads the two-level images frozen under `data/images/`
(`bin/image_corpus.py`: ten shapes and a two-level subset of MNIST) with
field operators only; a whole image's set of lit pixels does not recur, so
its System 1 step is `intuit`'s learned stack in place of promotion. What
remains:

- *A second axis of place for attention.* Attention's brackets, the fold
  ladder and word tiling read one axis. `data/MM_image.xml` has no
  attention, so it needs none; a configuration that attends over an image
  does. For it a bracket is a box, its parts and wholes are boxes, and the
  fold ladder is a quadtree (above, "Images (future)").
- *Learning on images.* It is first a measurement, beside the same file
  with `intuitHidden` at zero, and a bar is set after it.
- *Grey levels.* Where the levels of a grey image come from.
- Two modalities at once are not part of it.

## The certainty of a word's mapping to its object, from a second modality (Alec, 2026-11-11; future work)

Alec, asked what trust `interpret` should give a new definition:
"Conceptual trust is just the certainty of the concept (its length), so
interpret should somehow reflect the certainty of the mapping from the
signifier to its signified. We might not be able to do that without direct
evidence of the signified coming from a different modality". He named the
math training corpus as the place it might be done, "one" being a symbol for
the continuous value 1.0, and several modalities as definite future work.

**What exists.** A concept's trust is its length. `InterpretLayer.define`,
the one writer of a word's definition row, writes the pair $(1, 0)$ where it
is given no trust, and the object a read word reaches is at one; the row's
effective evidence is that pair under the least of its two ends' lengths
(`LTM1.refresh_effective`). A stated definition keeps its speaker's trust,
and a conversation's is zero. So nothing measures the mapping itself, nor the
object reached through it.

**A better algorithm, for both.** Alec, 2026-11-13: "the trust of a words
mapping is really something the architecture should be setting based on
success. lets just use one, and flag it." And, 2026-11-14, on reading a word,
of the trust of the meta-concept: "set at 1 for now, along with the
object-concept's trust, and note in future work that we need a better
algorithm".

**To specify.** What success sets the mapping's trust, and what sets the
trust of an object reached through a word. One source is a moment that holds
two modalities at once, a word and the value it names; the evidence that the
object named by the word is the concept the other modality gave, counted as
views of the definition row as a concept's views are counted now; and the
definition's trust as that agreement. The math corpus is the first case:
"one" beside 1.0.

**What it waits for.** A decision on how two modalities share a moment; the
image path reads one modality at a time.

## Operations on continuous values: sum and product on the feeling (Alec, 2026-11-11; to settle)

Alec, having placed a scalar beside the words in the last architecture round,
where feelings are continuous and concepts discrete: "We might also want some
actual mathematical operations in this space: less than, multiplication,
addition, min, max that can operate on the values directly rather than
operating on the codes as proxies offerred by the codebook."

Settled for now, the same day: part, max and min, so that no overflow rule
has to be invented; they give a fuzzy ordering with a t-norm and its conorm.
Those three are built, and no sum or product on values: on a percept whose
code is the value, less-than is the part-of test (`Ops.partOf`), and the
least and the greatest of two readings are the field's `intersection` and
`union`.

**What would be new.** A product and a sum of values. `sum`, `product` and
`conjunction` are commented out of `data/complete.grammar`, and `add`,
`subtract`, `multiply` and `divide` act on concept points, never on values
or codes (below).

**To settle.** A sum of two values leaves the unit interval: bounded at 1,
the mean, or $a + b - ab$. And the rule of 2026-10-07 that the math cannot be
direct: once a numeral is grounded in the scalar, an addition on values
answers "one plus one" with no chain of successors. Claude's reading of
how both hold: that rule is about words; these are operations on the
feeling, as animals and infants compare and roughly add magnitudes without
symbols (cited from memory, not checked: Dehaene 1997; Cantlon and Brannon
2007); and they stay out of what a word's arithmetic can call. In floating
point the feeling's sum is exact unless something makes it approximate.

**Settled (Alec, 2026-11-13).** "arithmetic do not operate on the codes:
that would break codebook lookup. So even with number, we categorize it
perceptually: that puts us in a codebook, and percept activations have a
kind there but no magnitude. So for now, the arithmetic operations are
conceptual-space only." The rule of 2026-10-07 stands. The four of
arithmetic, add, subtract, multiply and divide, act on concepts, and "can
work in tanh-bounded space or something (0..inf)": in the chart, mapped
back to the unit range ([Language](Language.md), "The operators").

In the chart a difference floors at zero on each lane, and a quotient by zero
is silent.

## Learning the structure of interpretation (Alec, 2026-11-13; future work)

When a word is created, the structure it is interpreted through is created
with it: "meta-concept(symbol(word-concept), symbol(object-concept))".
"Meta-concepts, which we have introduced previously, are concepts that combine
the symbol for the word-concept and the symbol for the object-concept." The
meta-concepts are collected under one symbol, "which will basically act like a
dictionary, and act as a cue to the architecture that an object should be
interpreted", and `interpret` "will replace word-concept with (one of) the
object-concepts found under that meta-symbol (this will also handle
polysemy)". Meta-concepts are introduced on page 112 of *The Whole Part*,
one of the books attached to the author's ORCID record
([0000-0002-6570-7571](https://orcid.org/0000-0002-6570-7571)). The language
update of 2026-07-02 has the same pair, as an ordered pair of word-symbol and
object-symbol ([DevelopmentHistory](DevelopmentHistory.md)).

- **To learn it.** "All of that could be learned, but lets mark that as future
  work." The structure is built when the word is created; learning it in
  place of building it is not attempted yet.
- **To make it fast.** `interpret` is made accurate first, "even though it is
  not efficient, and then we can create a cache or bootstrap if necessary".

## Left open by the split of sigma and pi (Alec, 2026-11-13)

- **Splitting the definition store.** Its rows could be of two kinds, a symbol
  as a pi over concepts and a concept as a sigma over symbols, where one table
  holds both folds over the same rows today. "The definition store can still
  be split, just flag it in future work"
  ([Reasoning](Reasoning.md#the-split-of-sigma-and-pi)).
  The split is what lets `interpret` make all symbols (Alec, 2026-11-13:
  "lets let interpret() make all symbols."), a promoted conjunction then
  being a concept and not a symbol. Nothing is built for it: the mapping row
  `define` writes stands for the meta-concept, `DefinitionIndex` is the
  dictionary, and `InterpretLayer.denotations` is the search among siblings.

## A chain of trust (Alec, 2026-11-14)

A row's trust is written once, from its source: a truth given to the store at
its face value, a sentence read in training at the model's trust times the
certainty of its words, a conversation's at zero, and a kept thought at what
its premises give. Nothing changes a stored trust after, though a valid
source, such as authority or a speaker's trusted definition, may add trust by
what it writes; a change by proof applies only where two claims contradict,
each produced by valid cognition. A contradiction is reported
(`TruthLayer.consistency`, `suggest_clarifications`, `assess`, naming each
row by its time and its generated words) and nothing repairs it. Alec,
2026-11-13: "logical contradiction is merely an signal that something needs
to be fixed, there is no automatic fixing routine for inconsistency (but
there is a measure of that inconsistency for users of WikiOracle)." And,
2026-11-14: "we will have a chain of trust where some trust needs to be
adjusted."

To specify: which of the trusts that produced two contradicting claims is
adjusted, along the premises and sources of each, by how much, and how the
adjustment reaches what was concluded from it.

## Learned attention acts (Alec, 2026-11-14)

The chooser learns which attention act to take, and where; what each act
does is fixed code: `focus` divides a bracket or enters its parts
(`Attention.narrowing_mask` says which is legal), grammar can `interpret` a pure word bracket
as one symbol, and `unfocus` restores the bracket in force before the last
`focus`. Alec, of `unfocus`: "We should learn what it does, just like we
learn what focus does. If that is difficult, just undo the last focus."
`unfocus` is built as the fallback, and no act's effect is learned, `focus`'s
included. To specify: what an act's effect is learned from, and what it may
become.

## A verb phrase's phases in `compound` (Alec, 2026-11-14)

`compound`, the two-operand selection among a head's cases, keeps the cases
staged for it, a verb phrase's phases (before, change, after) among them.
`marker`, the one-operand family of learned kernels chosen from the
sentence's context, reads no case bank and stages no phases. Alec, of that
logic: "the state before/state after logic is not great". Whether the
selection among a verb phrase's phases stays in `compound`, or leaves it for
something learned, is not decided.

## One LDU matrix for a Pi under a Sigma (Alec, 2026-11-15)

Where the basic percepts are built by `PiLayer` and the order-zero concepts
by `SigmaLayer`, each layer has its own sparse LDU matrix. One matrix could
serve both: Pi takes the lower triangle and Sigma the upper,
`p = tanh(atanh(x) @ L)` and `y = (p * d) @ U`, with the basic percepts as
the value between them and half the weights. Alec: "we might want to use
the single SigmaPi since the LDU there are only half full". It is not built
because of the order of rows: in one matrix a concept may draw only on its
own percept and on earlier ones, and a percept collection gains percepts
newer than its row. To specify: an order of rows in which every percept
comes before every concept that may collect it, or a rule that a wider
collection is a new concept.

## Sparse outputs of pi and sigma (Alec, 2026-11-14)

"what I want to zero are the use of symbols and concepts; that's where we
want sparsity, not in the weights; so the more zero outputs the better."
And, for the present: "Let's skip regularization for now, entirely." Nothing
is built. Two things were found on small examples and are to be kept in mind
when it is taken up. A cost on the size of the outputs must not teach the
diagonal of an `L D U` matrix, or it shrinks the diagonal and every output
with it. And it must charge pi's outputs with sigma's, or sigma's are made
small by driving pi's to the rails and cancelling them in the sum, and the
inverse is lost there ("zero outputs for pi are significant").

## Reading the words of a sentence in order, tested (Alec, 2026-11-15)

"attention is too flexible for sequential word reading (I think that was not
done correctly before). We would need to teach that or temporarily wire it,
Id prefer a small cheat to "seek for the next word" in the current attention
mechanism until we have a better test for it". And earlier: "We should teach
reading words in order as a preliminary to reading". Nothing tests it today.
To specify: a test that the walk of attention (`Attention.narrow_words`)
takes a sentence's words left to right, under a chooser that has been taught
on the lesson and on sentences longer than a question; and, where it does
not, the wire Alec names, in which a step may act only on the bracket that
holds the first word not yet interpreted, kept until the order is learned.

## A taught reading, shown on a class never asked about (Alec, 2026-11-15)

"It seems like we need to start developing the curriculum and tests that will
enable some of these tests to pass?" A question's reading is taught on the
same classes it is then tested on. A reading that has been learned, and not
an answer that has been remembered, would serve a class that was never
presented with the question. To specify: a curriculum in which the question
is taught with some classes and tested on another whose word was learned
only by witness; and, more widely, a staged curriculum of readings, each
ended on its own criterion, that the certificates of recognition and of
answering can stand on.

## Identity taught by a second modality (Alec, 2026-11-15)

"we have no real basis for assigning an identity yet. To do that, we would
want a co-occurring number in a separate modality to bind to. So we should
be able to talk about numbers as people, and have that work "one summed with
two the other day, and then he summed with three". meaning he became six? it
doesnt make lots of english sense, but it does show how multi-modal would
give the context necessary for learning identity, becuase we would see 1,
then 3, then 6 in the perceptual field." Today a word's identity is bound
by an open reference whose choice has nothing to learn from, so the walk
repeats it. To specify: a lesson of numbers spoken of as individuals, with
the scalar beside the words (1.8, decision 13), `add` among the operators,
and a pronoun bound across sentences, in which the value seen at each
sentence is what tells which individual a word or pronoun denotes.

## Named variants of the model, trained on one corpus (Alec, 2026-11-18)

Moved onto the path as part of item 1.3 of [todo](../todo.md) (Alec, 2026-11-30). The design is
in [Personalities](Personalities.md).

## Boole, Kleene and Nagarjuna: which reductions a mind may call (Alec, 2026-12-31)

Create three [personas](Personalities.md#personas-boole-kleene-and-nagarjuna) that test
whether a limited logic behaves like a limiting belief
([Emotions](Emotions.md)). Alec's ruling is that each reduction is optional: a
persona is given an operation and is not made to use it.

| Persona | `measure` | `collapse` | `not` | Grammar | State |
| --- | --- | --- | --- | --- | --- |
| Basis | optional | optional | yes | `complete.grammar` | has both; `collapseEveryOrder` still reduces unasked |
| Kleene | optional | no | yes | to create | not built |
| Boole | no | optional | yes | to create | not built |
| Nagarjuna | no | no | yes | to create | not built |
| Erasmus | optional | optional | no | `erasmus.grammar` | as ruled; no change |

**To build** (the steps are the editor's).

- `data/Boole.xml`, `data/Kleene.xml` and `data/Nagarjuna.xml`, each with a
  grammar that is the complete grammar without the reductions it lacks. This is
  how Erasmus is already made to lack `not`. All three set `collapseEveryOrder`
  to `no`, since a forced reduction would undo the difference.
- `collapseEveryOrder` is `yes` for Basis, so its lanes are netted at every
  order whether or not it chooses to. An optional reduction needs that forced
  one gone. The present value `optional` lets the caller choose, and not the
  mind. Turning it off changes what Basis has learned to rely on, so it should
  be measured and not only switched.
- **Credulity as a model parameter.** `collapse` takes a tie for *true* when
  `beta` is zero or above, which is the default and is the character wanted:
  "psychologically, we are prone to believe, so credulous. Future work would
  make this a model parameter." `beta` is now only an argument of the layer.
  As a parameter it would run from credulous to dismissive, and a denial must
  reverse it.

**Test.** Put four kinds of question whose evidence is known: for alone, against
alone, both and neither. When a reduction is called, the logic already says what
follows: Kleene answers *both* and *neither* alike, and Boole answers each with
an unwarranted *yes*. That much only checks the construction. Because the
reductions are optional, the finding is **how often each mind calls one, and
when**: whether the calls grow more frequent under conflict, whether looks
narrow after them, and whether an answer once reduced is reopened when contrary
evidence comes. A reduction that is called and later reopened is a decision. One
that is never reopened is the model's nearest thing to a limiting belief.

**To settle.**

- *`measure_lp`* keeps *both* and gives up *neither*. Whether Kleene has it, or
  only the reading that keeps *neither*, is not decided.
- *Holding the rest equal.* Basis, Kleene, Boole and Nagarjuna share `not`, the
  corpus and the conceptual orders, and so differ in reduction alone, once Basis's
  forced one is gone. Erasmus is then compared with Basis, for negation alone.
- *How Nagarjuna answers.* Asked for a yes or no, he has no operation that gives
  one where the evidence is both or neither. Alec's ruling that his 4-logic is "a
  relative truth system that he adopts in order to be understood" suggests that
  he say which of the two it is. Silence would then be kept for a question about
  what is only pointed at, a token with no concept applied. Both are the
  editor's proposals.
- *Gradient.* `collapse` is a step and passes none, so the choice to call it has
  to be credited by its outcome and not through its value.

## Longchenpa: a mind that may not dim (Alec, 2027-01-01)

Create the [persona](Personalities.md#personas-longchenpa) that is "fully luminous
as a constraint, and attends only in order to get more crispness". It is the test
of the [valid cognizer](ValidCognizer.md). Alec rules that Basho stays as it is.
The steps are the editor's.

**To build.**

- **The constraint.** The meeting error, which exists as `luminosity_error`, is
  held at zero and not weighed against other terms.
- **Attention that resolves.** A look may raise the fineness with which a place
  is read and may not lower any other place. Competition is between the two poles
  at one place, never between places.
- **Order.** `negate` and `measure` at order zero only. `collapseEveryOrder` is
  `no`. Higher orders may ask for a look and may not remove evidence.
- **Speech.** Collapse is not forbidden there, since it comes with speaking: "collapse
  is implied at that point, since the truth is mostly binarized by putting it
  into language" (Alec, 2027-01-01). It is of the sentence and not of the field,
  which is left as it was. What is binarized is the assertion and not always its
  content: "it is both" is said as plainly true. So an even or absent reading
  should be put into words as such, and not passed through `collapse`, which
  would take it for *yes* (editor's note).

**Test**, against the same model with its present attention, on scenes whose
contents are known:

1. Dimming: evidence met at places that were *not* looked at. Longchenpa should
   lose none.
2. Crispness: how many places end with one pole, for the same number of looks.
3. Hallucination: evidence held for what is absent.

The cost is expected in the second. If a mind that may not dim becomes crisp
much more slowly, narrowing was buying something, and the amount is the finding.

**To settle.**

- *Capacity.* Meeting every place at full strength needs room for every place.
  Thought holds eight chunks, so the constraint can apply to the perceptual field
  and not to what is taken into thought. Where the line falls has to be fixed.
- *When to stop looking.* Vagueness does not resolve however closely it is seen.
  He needs to know when another look would add nothing.

## A type check before truth: predicates that do not apply (Alec, 2026-12-31)

"The idea is green" is "grammatical but not a WFF because of the relation of the
verb/adjective to the noun", and so has none of the four values
([Logic](Logic.md#an-example-of-each-corner)). The model's WFF is syntactic, and
no check of this kind was found in it. Alec's proposal: "the mistyped logic will
end up applying a verb to a noun that is not below it", and there "the transform
of the verb on the noun leaves an unchanged noun." The refinements are the
editor's.

**The range rule.** Being below the predicate is already what *true* means
([pervasion](Logic.md#existence-and-pervasion)), so the test of type is wider
than the test of truth. A predicate *applies* to a noun that lies below its
range, and is *true* of a noun that lies below the predicate itself.

| Sentence | Below *green* | Below *colored things* | Result |
| --- | --- | --- | --- |
| The grass is green. | yes | yes | true |
| The snow is green. | no | yes | false |
| The soccer ball is black. | in part | yes | both |
| The idea is green. | no | no | not a WFF |

Conceptual order is a second requirement and not enough alone: *sound* and
*snow* are both perceived, and only one can be green.

**What an unchanged noun means** depends on the predicate
([selections and verbs](Logic.md#evidence-lanes)).

- For a *selection*, such as an adjective, an unchanged noun means that the
  predicate is true of all of it: cats are animals if *animal(cat) = cat*. A
  mistyped selection must therefore not return its noun as an answer. It leaves
  the evidence unchanged and not the noun, and needs a mark that says it did not
  apply, beside the mark that `non` leaves.
- For a *transform*, such as a verb, an unchanged noun is a sign that the verb
  did not apply, as Alec says. It is not proof, since closing a closed door also
  changes nothing. The two could be told apart by the event: the door has one,
  with the same state before and after, and the idea has none.

The intension of a mistyped phrase is still composed. Only its extension is
undefined, which is not the same as empty.

**Two cautions.**

- A noun not *known* to lie below a range is not known to lie outside it. A new
  noun gives *neither*, not a mistype.
- A mistype may be a metaphor: a green idea may be an ecological one. A failed
  check should first look for another sense of the word.

**Test.** Teach *green* on colored things and *close* on things that open. Ask
of a colored thing that is not green, a thing of unknown color, an idea, a door
already closed, and a new noun. The five should give *false*, *neither*, *does
not apply*, an event without change, and *neither*.

## A record of the places attention has examined, and both or neither as its cue to zoom (Alec, 2026-11-18; future work)

Whether `interpret` is called at a look is decided with a probability,
`interpretBias`, which is set to 1: every word that may be interpreted is.
When it is lowered, a word can be looked at and left as a word. Nothing then
records that its place was examined, so the same look is legal again, and a
fresh model repeats it until the sentence's acts are spent. Alec: "yes, we
need some record of having examined a particular place, and feedback about
the both/neither over symbols so we know if we should attend() by zooming in
or out (just as the thought operators for that). That can be future work."

What exists. A look is one `look`: a request over concepts carried down
onto the sentence's field of percepts and read up again
(`SentenceAttends.look`). A word that was interpreted is lowered in the bank's
own activity over its extent (`SentenceAttends.lower`); nothing else records
that a place was examined. The two lanes over word concepts and their objects
are read (`ModelAttention.native_word_poles`), not over symbols, and they are
not fed to the chooser as a reason to narrow or to widen.

*Decided* (Alec, 2026-11-20; sigma-pi plan, rule 69). The record forbids
nothing and lowers no score by hand: no rule forbids a walk an act, since
such a rule "seems very unbiological". The record is a log of what the walk
has done and what came of it, kept as conceptual activation in the slots of
episodic memory, "so that you are not just bolting on memory and structures
to the algorithm": the concept of the act, the concepts of its place and the
concepts of what it returned. The chooser reads it, and what it does with it
is learned. A walk has one act of attention, `look`, with no focus and no
unfocus; a focused state is context from which focus moves on to the right.
Attention is taught by successive approximation, with lessons that each need
a narrower focus than the one before.

To specify: how both and neither over symbols reach `look`, and which way
each points (in or out); behaviours that last, as chains of acts replayed
from STM or LTM and in the end held as concepts (Alec, 2026-11-20: "I would
expect long-term behaviors to be learned as behavior chains that can be
replayed in STM or LTM , and eventually in concepts"); which costs'
gradients reach the chooser's parameters, and how large each is; and the
thought operators this follows.

## The field use of every operator (Alec, 2026-11-17; future work)

An operator has four uses: compose, think, generate and extend. In the first
three it takes and gives ideas, the vectors of sentences and their parts. In
the fourth it takes the sets of active concepts its operands left, each
concept with its trust on the two lanes, and gives a set: "the result of the
operation is the selected field, not the sentence idea or its constituent
word ideas" (Alec, 2026-11-12). A sentence's field is what is left when every
operator of its tree has been extended in the order compose applied them.
On the extension's side an operator has two methods, `compose_extend` (from
the active concepts to the field of what is read) and `generate_extend`
(from an idea's field to each operand's part of it, along the generate
walk); both are methods of `GrammarLayer`, the base of every operator, and
call `Extension.compose` and `Extension.generate`. "I don't believe that all
of the operators have a _extension() implemented yet, so lets add that to
future work unless it is immediately necessary."

What exists. `Extension.compose` gives a contract by the operator's name and
raises an error for a name it does not know. Of the 48 names it knows, the
narrowing operators (`intersection`, `compound`, `marker`, `modifier`,
`verb` and `conjunction` among them) take the `intersection` of their
operands' sets, and the joining ones (`union`, `disjunction`) their `union`.
`not` swaps the two lanes and `non` withholds both. The determiners select
from the set: "a" one generic member, the centroid of the kind's members;
"the" a known identity; "every" all of it; "some" the stronger half of a kind
with three members or more. The 27 names of `CONTENT` take one operand's
set. `interpret` gives the object's set in place of the word's, `ask` selects
nothing when its operand is open, and every other name of the list passes
the set through unchanged.

What is open.

- **A relation sentence.** `part`, `whole`, `equal` and `implies` leave their
  content operand's set unchanged; what a sentence that states a relation
  should leave as its field is not decided.
- **`conjunction`** narrows, which suits two evidence pairs that meet; where
  it joins two kinds ("cats and dogs") it should perhaps join.
- **`preposition`** passes its object's set through, unsettled.
- **Attention's act**, `look`, has no field use decided.
- Several of the pass-throughs (`surface`, `sign`, `bind`, `lift`, `swap`,
  `generic`) are proposals that have not been confirmed.

The question behind it is one side of a triangle: a sentence's well-formed
formula (its tree, the WFF), its idea and its field. The WFF gives the idea
by compose, and the field gives a point by the taught read
(`IdeaRead`). Between the WFF and the field nothing is settled. Of "Felix
runs", Alec asked what in the field combines a noun's field with a verb's.
His position: the two join by `union` when they lie in separate subspaces,
"which might be justified in light of a spatial and temporal decomposition
of 4D event space", so the union of a thing's field and a change's field
loses nothing within one event. Another reading, for a sentence that states:
the statement is a comparison of the two fields, graded on each lane as the
share of Felix's field inside running's, the measure of
[Mereology](Mereology.md#parthood-as-shared-size); when the statement is news, keeping it writes the
edge that makes the comparison true. Until the side is settled, a WFF's field
may be computed by way of its idea (Alec, 2026-11-17).

What it would give back. The field the operators leave is what thought
leaves, and it teaches intuition's map, with the output's cost (Alec,
2026-11-20); and `compose_extend` over
what perception alone activated would let the model describe what it sees
with no words present, so that recognition ("what is this?") needs no rule
of its own.

To specify: the field use of each open operator above, and which of the two
readings of a stated relation the field takes.

## A where that gives more of its range to what matters (Alec, 2026-11-19; future work)

The code of a place is a fixed sinusoid, held in one tensor for every
space, and it is not trained: "The parameter itself must stay fixed if
the sinusoid coding is to remain meaningful across all .where". Alec,
of letting it vary: "then we can have a nonlinear representation over
the somatosensory cortex, which is what gives the somatosensory
homunculus big hands and face."

What it would be. On the body's map in the cortex the hands and the face
take far more surface than their share of skin, in proportion to how
finely they tell touches apart, and in vision the centre of the eye
takes most of the first visual area. The same can be had here with the
code left fixed: a place of subjective space is passed through a learned
map before the sinusoid codes it, so that a region that matters is
spread over more of the code's range.

The map is laterally connected, as a self-organizing map is, so that it
remains continuous (Alec, 2026-11-19). In such a map each unit is tied
to its neighbours, and a unit that learns pulls its neighbours with it.
Places that lie next to one another in subjective space therefore stay
next to one another in the code however much one region grows, and the
order of places is kept. Until then the grid (the spatial parameter) stays fixed; "there is no need at this point for a cortical remapping" (Alec, 2026-11-22).

To specify: what tells the map which regions matter (how often a region
is attended, or how much error it carries); the neighbourhood and how it
narrows with learning; and how readings stored under an earlier state of
the map are read after it has moved.

## A wholes half learned downward from concepts (Alec, 2026-11-19; future work)

Alec: "We might also want to let the wholes be learned properties of
the top-down conceptual projection, so a pi on half and a sigma on the
other half?" The parts half of a percept's code is built upward, a Pi
over its parts. The wholes half would be learned downward: the
projection of the concepts that hold of the percept, through weights
of zero or above.

What is known. A map with weights of zero or above keeps the order of
its inputs. A Pi output lies at or below every input it reads, and a
union output, `1 - Π(1 - x)`, lies at or above every input it reads, so
the two layers make the two directions of the order over one vector. A
toy in item 1.7 (2,000 words, seven classes, 64 coordinates) put each
class in coordinates of its own without being told to, and the union
form placed a member at or above its class. A class inside another came
out unordered, and the toy was too small to say whether it scales.

Alec, later the same day: "Wholes should be able to discriminate. I'm
wondering, since we have pi selecting parts, if we want a sigma being
driven by the downward conceptual projection (instead of character
classes, and being driven by conceptual properties); this has a good
dual feel, since it is doing synthesis on the way up and analysis on
the way down. (Although both can be reached by inverses)." Item 1.7
builds the wholes half as a code of rows of a table of wholes, with
the character classes as its rows.

*Superseded the same day.* Alec: "The sigma driving wholes (properties)
was an early version of that, but we need something driving that
analysis top-down just like synthesis drives bottom-up part
construction." What drives the analysis from above is conceptual
attention, carried down over both towers by the transposes of the
matrices of the way up (sigma-pi plan, §19.93, rule 36). No Sigma is
put on the wholes half, and the trial of one is withdrawn.

What stays future work: a property that is learned and not declared,
one more row of the table of wholes that the concepts come to need. To
specify: what teaches it, how a class inside another comes to lie
inside it, and what a word's wholes are before its concepts are
learned.

## Searching episodic memory, and a semantic prime for attention (Alec, 2026-11-19; future work)

Alec: "Right now attention selects the concepts that it wants to attend
to, and uses that to select where/what on percepts. Query on LTM is
using the idea, a point in conceptual space, to search semantic memory.
We could search episodic memory or use a semantic prime for attention,
but I'm not clear that is necessary or even beneficial."

Two crossings of what the model has. The first: the idea of a question
is matched against semantic memory today; it could also be matched
against episodic memory. The second: attention's request is a set of
concepts chosen by `look`; it could also be primed by what semantic
memory returns for the sentence so far. Neither is designed. Before
either is, show a reading that fails without it.

## The time as a feeling (Alec, 2026-11-19; future work)

Alec, on why a reading carries its `.when`: "We might want to add a time
as a sinusoid encoded feeling in order to know what "yesterday" was
numerically in LTM, that's why we added it. Maybe it can just be a part
of STM that the chooser or operators have access to."

*Decided since, and built in item 1.7* (sigma-pi plan, rule 64): the
model has one integer clock, and its sinusoidal code is held on the
model beside it, where every reader reads it. Item 1.7 also gave the
chooser and the operators a comparator that told how far back a recalled
concept's `.when` was. It is removed (Alec, 2026-12-11): a concept is
opaque, its time is composed into it from its percepts' own and may be no
single age, and the present is on proprioception's record, which Attention
reads through the field
([Time, proprioception and implicit raising](plans/2026-12-11-time-proprioception-and-implicit-raising.md#the-when)).

What stays future work is the time as a *feeling*: one more felt value,
whose code is its place in a sorted table of values (rule 55), beside
the sinusoid. To specify: whether it is wanted beside the now of
proprioception's record.

## Several readings of one sentence, kept (Alec, 2026-11-19; future work)

On the explore paths run as rows of the batch (item 1.5): "this would
also be a path toward metaphorical understanding of a single sentence,
or at least multiple meanings."

Rows of one sentence that depart differently are several readings of
it, held side by side. As built, a sentence keeps its strictly cheapest
path and the others are dropped after the comparison. Two things would
be new:

- *More than one row kept,* where two readings are near in cost: the
  sentence's ideas, each with its tree. The classical name for a
  sentence with two parses is amphiboly; ambiguity is the general word.
- *Metaphor:* the literal idea and the figurative idea both kept, with
  a relation between them.

It changes what is kept and not how the paths run. Not designed.

## Implicit growth of the Pi and of the Sigma (Alec, 2026-11-20; future work)

Alec: "Help me design implicit sigma and pi growth. MTM for explicit works
well, our implicit methods are not working." MTM makes things and kinds
explicitly, by nomination; this entry is about how the Pi and the Sigma make
them implicitly.

The principle is read from his two sentences on what makes what: a thing is
constituents that always occur together, and a kind is objects that form a
kind, which is to say that one can stand where another stood. So the two
epistemic levels grow from two different observations:

| | What is observed | Grows | At |
| --- | --- | --- | --- |
| Co-occurrence | these are found together, at one place and time | a thing: a row, or a row's cone | the Pi |
| Substitution | this was found where one of those was expected | a kind: an entry of a list | the Sigma |

Co-occurrence is never fed to the Sigma: a concept that came to read the row
of the word beside it would be present for a word that is not there. What
one thing leads the model to expect of another is the spread, never
evidence.

What is to be tried, in tests before anything is built (sigma-pi plan,
§19.107):

- *The Pi, by match.* What is met at a place and matches a row within that
  row's width is that thing, and the row generalizes a little over what its
  members share; what matches no row starts a candidate row that becomes a
  row if it is matched again; what matches a row that proves wrong for it
  gives the row an against entry. A row's width is learned from its hits and
  misses.
- *The Sigma, by what was expected and what came.* A thing present where a
  kind was expected and not read gathers toward an entry of that kind,
  written when what has gathered exceeds the penalty; an entry that read a
  kind where none was expected loses weight and is removed when the penalty
  brings it to zero. One penalty governs growing and pruning.
- *The trials.* `caat` after `cat`, and `cats` against `cat`, at order zero;
  a name and a description of one thing coming to lie in one symbol's cone;
  a new word met in the place of a noun gaining an entry of the kind noun
  with no statement; and the rows and entries the implicit way makes laid
  beside those MTM makes.

## A self-organizing map under the percept graph, so that attention is drawn to the centre of salience (Alec, 2026-11-21; future work)

Today the word taken from a look is exactly the most active, and
equals are told apart by a draw. Alec: "for attention to be drawn
spatially toward the center of salience, we want the percept graph to
be superimposed on a SOM so that sensitivity can shape the perceptual
map. That can be marked as future work, but it is a feature of human
perception (we talked about sersorimotor sensitivity previously)."

What it would be. The percepts of a sentence lie on a map with
neighbours, as the units of a self-organizing map do. Salience then
has a centre on that map, and a look is drawn toward the centre and
not only to the single most salient percept. The same map is what lets
sensitivity shape perception: a region that is attended often, or
carries much error, comes to take more of the map, as the entry "A
where that gives more of its range to what matters" describes for the
code of a place.

To specify: the neighbourhood over the percept graph (by `.where`, by
the part map, or both); how a centre of salience is read from it and
how it moves a look; and how this lies with the draw among equals
(sigma-pi plan, §19.121).

## The wires of an axis of the grid: four or three

The grid ([Glossary](Glossary.md)) has three axes, each with the four wires
of the two-rung ladder. Whether an axis needs four wires or three is not
chosen ("I am not convinced that we need 4 elements per dim as opposed to
3"). Measured at 4,179 addresses, the least distance between the codes of two
neighbouring places is 1.2e-2 with four wires on two rungs; with three wires
as three phases of the long rung it is 4.7e-4; with three phases of the short
rung it is 1.5e-2, but two places far apart can then share a code. An axis
keeps four until he chooses.

A felt modality has no range of places yet: a sentence's image would be a box
of its own, set off from the line of the sentence's text.

## Time and reconstruction at each look (Alec, 2026-11-23)

**Give a witnessed look its own time.** On `hello world hello`, the restored
1.7 reader visited byte spans `[0,5)`, `[6,11)` and `[12,17)`. STM's model
clock read 25 before and after each visit. One option is to advance model
time when a look returns an observation and write that time into the
occurrence's existing `.when` band in STM. A later recall could then
distinguish when the model encountered each word from where the word
appeared on the page. Test a repeated word, a revisit to the same place
and a walk made in reverse. Replay two candidate walks from the same
opening and check that only the retained walk contributes elapsed time
and timestamps to the committed episode. Batched streams that stop at
different looks should retain the times of their own last observations.

**Let a look visualize what it attended.** A second option is to run the
existing inverse from the narrowed conceptual field on each successful
`look()`. Compare the percepts it puts back with the observed input at
their native places, using the reconstruction pyramid. This would teach
the way back from the concept formed by the look. The existing expectation
cost grades what the request anticipated before the observation arrived.
Whole-field reconstruction runs once, immediately after the wide-open
attention pass. The optional thinking loop follows it (§§19.148–149 of the
sigma-pi plan). Keep that opening reconstruction in both experimental
conditions. Train with and without the additional per-look cost on the
same presentations and compare held-out reading order, displacement of a
repeated word, whole-field reconstruction error and time per sentence.
Normalize the per-look contribution across the sentence so extra looks
alone cannot increase its training weight. Either direction can reconstruct
three isolated words exactly. Measure order from the actual walk.

## Locating overlapping spelling parts at every byte position

Item 1.5 uses located matches to read a unit's parts directly from observed
bytes. The whole unit can be new. The remaining experiment compares dense
stride-one byte windows with a sparse list of (part, start) hits as the
learned inventory grows. For one-hot atom
columns X[:, t], the outer product of columns t and t+1 identifies the
ordered pair at t. Summing those products gives pair counts for the
sentence and loses the starts. The two adjacent byte IDs already encode
the one occupied pair at each start. Extend a hit only with the byte
immediately after it, within the same sentence. All overlapping starts
remain eligible, independently of the tiling selected for a reading.

Use the same learned inventory for both matchers. Check that prefixing
a space shifts every hit for `hell`, `ell` and `ll` in `hello` by one,
and that `aaa` has two hits for `aa`. Compare matched starts, span
evidence and its gradients, peak memory and training sentences per second
across sentence lengths and vocabulary sizes. The four-page comparison
already favors exact windows over dense signed-bit matching. [Item 1.5
measurements](plans/2026-11-24-item1-5-handoff.md)

## Resegmenting a word using morpheme and lexeme frequency

Test whether learned morpheme and lexeme frequencies can move a boundary
inside a word. A reader that first parses `shopping` as `sho | pping`
could later prefer `shop | ping` after encountering `shop` in other
contexts. Each reading covers every observed byte exactly once. Concatenating
its parts reconstructs `shopping`, including both occurrences of `p`.
The reader can score alternative cuts from the learned parts at each byte
position without looking up the spelling of the whole word.

Vary how often the reader encounters the candidate parts while keeping its
exposure to `shopping` fixed. Measure how often its own fixations and part
choices move the cut. Also start with `shop` absent from the inventory and
test whether attention discovers it across the original cut before it has a
frequency count. In both cases check exact reconstruction, training sentences
per second, and wall time to the same held-out reading accuracy.
[Item 1.5 reanalysis experiment](plans/2026-11-24-item1-5-device-sentence.md#proposed-experiment-in-frequency-and-non-overlapping-parts)

## How the first Pi reads the table's graded parts codes

The table of forms (`FormLinks`) writes a graded parts-half vector a row
(`code[:, :64]`), laid out by its pull; nothing in the model reads it yet,
and the parts half the model reads is still the 0/1 code of
`WordIdentity.atom_code`. The first Pi's read, `min_i max(p_i, 1 - r_i)`,
gives no contrast on graded codes whose coordinates lie close together:
switching the read to the table's codes was tried, for the parts half and
for the whole space's properties, and each time lost all contrast. The open
point is the reader, not the layout: a read by nearness, or by a form's
place relative to its own level. Until it is decided, the older 0/1 codes
stay.


## The codebook of value ranges

For characters the wholes are built over a fixed set, the characters. For
values the set of characters is replaced by a codebook of ranges, and
the tower of wholes is the OR of those ranges upward to the whole that
applies to all percepts ([Mereology](Mereology.md#percept-code)). The
codebook is to be learned by vector quantization, its divisions decided
by parthood, as the automatic analysis of wholes already divides them
([Mereology](Mereology.md#lbg-division)). Today the leaves are the levels
of the alphabet of intensity, learned by vector quantization, and the
classes over them given before any is learned are the runs of the
alphabet in its order, one coordinate a run
(`BasicPercepts.level_coordinate`); a range is the OR of the levels inside
it. Not built: classes over levels learned and divided by parthood, a
range as a row of the property table beside the classes of characters,
and the linear self-organizing map that draws a level's neighbours with
it when it learns.

## A learned unit may be more than a word (Alec, 2026-11-28; future work)

With no lexer and no fixed properties, what the text is cut into is learned by recurrence
(item 1.4 plan, §9.17.5.12), and nothing but attention keeps a unit from growing across a
space into two words or more. Alec: "That is not necessarily a bad thing, as the basic level
may have a learned understanding of sentence fragments, but it will have to be treated
syntacticly as an internal node rather than a leaf node, and that may mandate that we allow
'words' to correspond to those internal nodes."

The grammar has the place for it: a multi-word read ([Language](Language.md), `FragmentRead`,
`fragmentBias`) takes what was read at one time as the meaning of one constituent, with its
part of speech read from the field. It is off by default and is stated over a count of words.
Not built: a unit taken as a leaf or as an internal node by what it holds, with no count of
words; and attention narrowing to a unit's parts when the grammar needs them apart.

## A permanent pool for the Sigma's entries (Alec, 2026-11-28; future work)

A sparse Sigma admits an entry in proportion to its concept's error times its percept's
activity, or by MTM's teaching, and drops an entry that stays small. An entry whose percept is
silent or whose concept is not active takes no gradient, so what is not used is not trained.
Alec: "we can skip the permanent pool idea on the basis that unused concepts will not be
trained. We can add that as future work if concepts start shifting around too much".

Not built: a second pool of entries that are neither decayed nor dropped, entered by
usefulness over a trial or by MTM marking a teaching unforgettable. A toy (item 1.4 plan,
§9.17.5.11) kept 88% of a first lesson's entries through a second with such a pool, and found
the level for entering it delicate: too low and it keeps junk that crowds out what is taught
later, too high and true entries are let go.

## A binary diagonal in the LDU: crisp membership and constant volume (future work, Alec, 2026-11-29)

Alec: "I would like to investigate keeping D approximately binary: we would
never let it get to zero (it would be dropped if it went there). The sparse form
allows only 0 and 1 on the diagonal, which is a crisp membership function
similar to the one we were looking for. constant energy is a nice network
property also, because its norm continues to reveal the unpredicted residual."

Today each Sigma is `SparseSigmaLDU`, `W = L D U` with L and U unit triangular,
and a slot's diagonal `d` is a learned number begun at one. With `d` held at
one for every slot that is kept, and a slot dropped where its `d` would fall:

- **D is the membership.** D is one on the rows the layer holds and zero on
  the rows it has dropped, so it is the indicator of that set, and `D D = D`
  (a projection). A row either has a concept of its own at that order or it
  does not; nothing is in between.
- **What is graded moves out of D.** How much a row gives to other concepts is
  the entries of U (and L), which add and are undone by subtracting. How far
  an input falls inside a symbol's cone is the symbol's value. So the crisp
  part and the graded part are held by different numbers.
- **The way back divides by nothing.** With `d` at one the way back is the
  subtractions alone, and the pseudoinverse on the dropped slots is the same D.
  A concept of little weight can no longer return a large value.
- **The volume is constant.** On the kept slots the determinant is one whatever
  U and L hold, so the layer neither gathers nor spreads the field. What is
  kept constant is the volume, not the length of each vector (that would need
  the factors to be rotations); whether length is what he means by "energy"
  is to be settled when this is taken up.
- **The residual stays readable.** Up and then back returns the kept rows
  exactly, so what is left of the input is what lay on the dropped rows, with
  no gain of the layer's own mixed into its size.

"Approximately" is the open part: whether `d` is fixed at one, or learned and
drawn back toward one, and at what size it is dropped. A row would also lose
the multiplier on all it passes on, which `d` is today.

## Fixed blocks for a Sigma's links (future work, Alec, 2026-11-29)

Alec: "Maybe this is a way toward full matrices, and all we manage is a
permutation matrix that selects the active rows"; "we could use wholes x
maxPartsPerWhole, and a permutation matrix and view to select the
maxPartsPerWhole from the parts."

Today `SparseLDULayer` keeps its entries as one flat list, with each entry's
slots placed on the host. In fixed blocks each whole has `held` places: one
table `[wholes, held]` of the row each place reads (the selection), one of the
same shape of the weights. Admission writes a row's number into a free place
and removal clears it; nothing changes shape.

Measured 2026-11-29, one read with its gradient, flat list against fixed
blocks, every block full: on the CPU the blocks are 1.4 to 2.5 times faster
(8,192 to 65,536 wholes, 16 to 32 parts); on Metal they are the same (0.79 to
1.04). Not measured: admission and removal, which today run on the host and
would become writes into a tensor, and the way back. He left it for future
work on this evidence; the measurement that would reopen it is the share of a
training step spent placing entries on the host with admission on.

## The luminosity check of memory consolidation (Alec, 2026-12-07)

The consolidation pass that admits members
([Architecture](Architecture.md#decided-in-direction-members-are-admitted-by-consolidation-alec-2026-12-07))
is to replay only verified associations: "We should run a luminousity check
and reject contradictory evidence." The measure and the wording of a
contradiction exist for supplied truths (`TruthLayer.luminosity`,
`TruthLayer.consistency`, `TruthLayer.suggest_clarifications`); as a step of
the pass it is not built, and the pass may land with the step stubbed.

Relaying a contradiction to the user for their clarification is not built
end to end. BasicModel's server returns the worded contradictions in its
response (`clarifications`, `bin/serve.py`). WikiOracle reads that field
nowhere, and its own detector is a placeholder that returns nothing
(`detect_dissonance`, WikiOracle's `bin/truth.py`), with a
`dissonance_enabled` setting beside it. What is owed: WikiOracle reads
`clarifications` from the response and shows them to the user, and the
user's answer returns as a truth at their trust.


## Cognition-driven perceptual analysis and synthesis (Alec, 2026-12-15)

- **Reserve `boundary` for the mereological relation.** In [the operator catalogue](OperatorCatalogue.md#review-active-code-vs-grammar-gaps), `boundary` currently names both the mereological least-whole relation and the `PartSpace` perceptual cover rule alongside `synthesize`. Rename the perceptual pair to **`analyze`** and **`synthesize`**: perceptual analysis creates a boundary (dividing a whole into parts), and perceptual synthesis combines parts into a whole, leaving `boundary` strictly for the mereological operation.
- **Make perceptual division and combination cognition-driven rather than unconditional ingest work.** Today `WholeSpace` (`<analysis>`) and `PartSpace` (`<synthesis>`) divide and combine raw inputs implicitly once at ingest (`prepInput`, `stage_analysis_spans`, and `synthesize_word_parts`), inflating the `PerceptBank` occurrence width `O` scanned on every `look()` round (where Sensation takes `55.6%–80.2%` of forward round time in Stage 1 CPU round profiles). Post-Item 1.0 (building on a persistent paintable sensory surface and clean separation of `observed` vs. `imagined` evidence), expose `analyze` and `synthesize` so **cognition drives when to split or combine** — guided by its active conceptual field, implications, goals, and two-lane `(For, Against)` readings (`both` / `neither` as signals rather than the sole 4-valued truth trigger). Starting at coarse/basic-level chunks keeps `O` small when cognition resolves cleanly, while cognition schedules `analyze` to split an ambiguous span or `synthesize` to group unfamiliar parts on the per-lane surface without mutating shared `PartSpace` tables mid-brick.

## Bayesian Sigma/Pi (moved from Item 0.5, 2026-12-18)

The full four-valued Bayesian circuit proposal ([Bayesian Sigma/Pi](plans/2026-12-18-bayesian-sigma-pi.md)) — storing normalized joint tables $J[i,j] = P(A=i, B=j)$, four-valued $(F, G, d)$ evidence masses, shared-variable exact marginalization, and marginal-MAP vs Viterbi separation — is deferred to future work (Alec, 2026-12-18). A lightweight edge-mass / candidate-residual normalization for the $\Sigma$/$\Pi$ stack (without full Bayesian circuit machinery) is evaluated separately in Item 1.0.

## Expectation as present reconstruction (Alec, 2026-12-21; for Gemini's feedback)

**Alec's direction.** Percept, concept and symbol expectation should be more alike than they are. Each is meant to be a lightweight learner in the graph that takes care of shallow predictions. It may make sense to tie them to [edge mass](Architecture.md) and make all three probabilistic. What must be avoided is a mind that creates the future it predicts: AIs are increasingly powerful minds, and joining them to robots, where they are no longer only talking heads, strengthens their will. Reconstructing the present is the less self-perpetuating task. A one-step prediction (AR(1)) may still be used if it is balanced by an anticausal predictor, which at least makes it stable; even then it must be flagged as a source of prediction.

**What the code does now** (read 2026-12-21, nothing run; detail in [todo](../todo.md#for-gemini-to-review-and-report-to-alec-2026-12-21)). The three share one core, `ActivationPredictor` (`bin/Expectation.py`), and differ only in what is given and what is scored. `ConceptExpectation` completes the present: given this sentence's observations outside a look's extent, it is scored on the reading inside. `SymbolExpectation` and `PerceptExpectation` forecast: given only an earlier opening, or earlier arrivals, they are scored on what comes next.

**Claude's thoughts.**

1. *One contract for all three.* Since the core is shared, the three can be made alike by giving them one task at three orders: part of the present is given, the rest of the same present is scored, and delayed state may be read as context but is never the only input. Concept expectation already has this shape. Symbol expectation would be given part of this sentence's opening and scored on the rest. Percept expectation is the hard one, because its use today is to supply a prior before the percept exists; under the contract it would complete a word from the part of it already read.
2. *Edge mass already gives the forward probability.* With edge mass, the absolute weights leaving one input column, plus the unused mass, sum to one: that is a distribution over what the column supports, with "unknown" as its own outcome. If the input column is a delayed node and the outputs are present nodes, the column is a one-step prediction and nothing else needs to be learned for it.
3. *Balance by storing the joint, not two predictors.* A forward predictor and a separately trained backward predictor can disagree, and nothing forces them to balance. If what is stored for a delayed node and a present node is their joint co-activation mass, the forward reading is that mass divided by the delayed node's total and the anticausal reading is the same mass divided by the present node's total. The two are then consistent by construction, the chain is reversible, and its resting state is the observed frequencies: it cannot amplify itself. This is the joint table of the deferred [Bayesian Sigma/Pi](plans/2026-12-18-bayesian-sigma-pi.md) proposal, applied across the delay. It would replace the three predictor networks with one mechanism in the graph.
4. *Stable is not the same as harmless.* The anticausal balance stops a prediction from growing when it is fed back. It does not stop a prediction from being acted on. The risk Alec names arises where a forecast is read by something that changes the world or the next input. Three such places exist today: the percept forecast is mixed into the percept itself (`recombine_percept`) and into attention's residual; `SymbolExpectation.predict_sequence` feeds its own output back as its next input (in replay and tests only); and `LookNetwork` chooses where to look and is then trained on what that look returns, so it selects its own targets even though each target is present.
5. *A rule that could be tested.* A forecast may be scored against what arrives, as surprise, but may not be read by a chooser or the motor reader and may not stand in for an observation. Each source of prediction would be declared in one list, and a test would assert that the list is complete and that no declared forecast reaches an action or a percept.
6. *Where will actually sits.* The choosers (Attention, the operation layer) and the motor reader are trained by cost and by a supplied answer, not by expectation. They are what selects a future, so the concern applies to them at least as much as to the two forecasts. Making expectation reconstructive leaves that untouched.

**Alec's replies (2026-12-21), numbered as above.**

1. That percept expectation must supply a prior before the percept exists is why long-term statistics may help. At the least they bring in no bias from the last sentence to judge the next one.
2. The prediction can be the edge mass; that may be as much expectation as is needed. The exponential decay of edge mass deserves tuning against human experiments on perceptual and conceptual habituation. Habituation is a different process from learning, and it is the biological fact being modeled here.
3. Edge mass should already exist in both directions, since forwards and inverses are both used for Mind Error and World Error.
4. Agreed. Alec keeps a list, "the Spiritual Problems of modern AI", that includes this issue and that he wants documented.
5. Surprise registers as a discrepancy with edge mass, which should probably amplify the signal a little. Probabilistic differencing is a reasonable short-term expectation that helps the mind focus on differences. To overcome it the mind must make saccades, as humans do.
6. This can probably be built into Sigma/Pi itself as an option. Consider turning it on everywhere, to match biology: whatever is responsible for the effect (the synaptic cleft or otherwise) is present in all neurons.

**What this leaves, in Claude's reading (not Alec's words).** The three predictor networks would give way to one habituating term inside every Sigma/Pi: edge mass is the expectation, the response is the input differenced against it, and a separate, faster decay models habituation apart from learning. Not yet said: whether the percept prior of today (`recombine_percept`) is dropped or becomes that differencing; what the habituation decay is fitted to; and whether amplified surprise may reach the choosers, which is the question of the rule in (5).

**Asked of Gemini.** Feedback on the single contract (1), on edge mass in both directions as the balanced one-step expectation (2 and 3), on habituation as a decay separate from learning and built into Sigma/Pi everywhere (Alec's 2, 5 and 6), on the rule and its test (5), and on whether (6) changes what should be restricted. **Also ask Alec about "the Spiritual Problems of modern AI"**: he has a list, which includes a mind creating the future it predicts, that he would like documented.

**Resolved rulings (Alec, 2026-12-21):**
- *Spec & Spiritual Problems:* Added [Expectation, Edge Mass, Bias and Habituation](FormalSpec.md#expectation-edge-mass-bias-and-habituation) to `doc/FormalSpec.md` and documented Alec's six-point list in [SpiritualProblems.md](SpiritualProblems.md).
- *Habituation scope & coupling:* Keep habituation **off on sensory and motor interfaces**. The fast temporally-averaged expectation driving habituation derives from and feeds back into the slow long-term edge-mass expectation (coupled two-timescale mechanism, built as an option inside $\Sigma/\Pi$ and allowed on `OperatorCritic` to support exploration).
- *Product-to-unity saturation:* Geometric-mean / multiplicative-reference normalization for $\Pi$ with a reversible log-chart saturation around `0.1×–10×` ($M\tanh(u/M)$, $M = \ln 10$) paired with $\Sigma$'s sum-to-unity ([FormalSpec](FormalSpec.md#multiplicative-product-to-unity-and-saturation-bounds)).
- *MTM identity superposition & triangulation:* Spec recorded in [2026-12-21-mtm-identity-superposition-and-triangulation.md](plans/2026-12-21-mtm-identity-superposition-and-triangulation.md) (STM 8-root tree outside graph, MTM $S_0$/$S_1$ cache running at summit with Markov + $\Pi$ soft superposition, immediate online type-raising, and multi-call `query()` with next-brick LTM delivery + use-count triangulation).
- *`MeaningAction` retirement:* Approved for **Item 0.9** (replace the Householder PCG solver with a delayed-to-present $\Sigma/\Pi$ verb relation over $T-1 \to T_0$).
- *Two held-back test decisions:* Retire `AttentionNetwork._pending` / `TreeRead.node_rows` test (`test_the_loops_round_gives_the_chooser_the_tree`); keep the directional/contract assertions of `test_graph_idea_homomorphism.py` (do not depend on raw unnormalized `conjunction_l1`).
- *STM / MTM / LTM layout:* Keep STM as a small per-lane managed tree of 8 roots **outside the graph** and MTM as the cache on LTM. Verify `query()` over the MTM cache and train networks to recall LTM rather than relying only on weights.

## Sentence-end global input reconstruction from `look` (Alec, 2026-12-22; future work)

Consider adopting the same sentence-end evaluation policy for `look` as for motor output (where motor output error is evaluated once at the end of the sentence over all combined actions): letting successive rounds of attention enrich the **Reconstruction Cortex (`RC`)** into a global input reconstruction evaluated once at sentence end, instead of storing only the initial open-awareness pass with no attention.

**Distinction from Sensory Cortex:** **Sensory Cortex (`PS`)** holds the conjunction of top-down attention and bottom-up sensation (`combine_top_down`, $z(I, O)$). **Reconstruction Cortex (`RC`)** holds the pure top-down inversion of cognition used for reconstruction error (currently storing the initial open-awareness round). Keeping `RC` separate preserves the `WorldReceipts` / `combine_top_down` separation in [FormalSpec](FormalSpec.md#dyadic-mutual-attention) and [stateEquation](stateEquation.md).

**Proposed multi-round enrichment (Sensory Canvas + orthogonal coverage decomposition):** On each round $t$, accumulate the pure top-down reconstruction $\hat{I}_t(\text{where})$ (unblended with $I_{\text{world}}$) weighted by the attention head's spatial coverage $m_t(\text{where}) \in [0, 1]$:
- Cumulative coverage: $C(\text{where}) = 1 - \prod_t \big(1 - m_t(\text{where})\big) \in [0, 1]$.
- Combined reconstruction: $\hat{I}_{\text{global}}(\text{where})$, the coverage-weighted (or recency/zoom-weighted) combination of $\hat{I}_t(\text{where})$ across rounds that visited `.where`.

At sentence end, the global error splits orthogonally into two non-interfering credit signals:

$$I_{\text{world}} - C \odot \hat{I}_{\text{global}} = \underbrace{C \odot \big(I_{\text{world}} - \hat{I}_{\text{global}}\big)}_{\text{Content Error} \;\to\; \text{trains } \Sigma,\ \Pi} + \underbrace{(1 - C) \odot I_{\text{world}}}_{\text{Unattended-Coverage Error} \;\to\; \text{trains Attention}}$$

Term 1 trains $\Sigma, \Pi$ only where Attention actually looked (so unattended words never corrupt the world model, and zoomed-in revisions can fix earlier coarse reads). Term 2 sends coverage cost strictly to Attention where real input was never visited (the perceptual twin of `unpaintedCharge`), with zero penalty on blank margins ($I_{\text{world}} = 0$).

## Deferred Bugs and Test Hygiene from Items 1.0 and 0.5 (assigned to Claude, 2026-12-20)

Moved out of [todo](../todo.md) so Item 1.0 can close on engineering/performance deliverables and Item 0.5 can focus on curriculum & assessment. **Owner: Claude.**

### 0b. State after the structural-wholes sweep (`claude/clean-make-test`, 2026-12-24)

`make test` on `ade1a47449` (`propertySpace` `false` by default) ended at 269 failures; after this branch's repairs it ends at 157. [The receipt](Testing.md#full-make-test-sweep-on-structural-wholes-claudeclean-make-test-2026-12-24) lists every remaining failure, the producer defects under structural wholes that were left for their owner, and three rulings: `SigmaPiVerb` in the Sigma/Pi coverage census, the absent sentence expectation, and the whole-stream width on aligned models with no grammar.

### 0a. State after the four-cortex default sweep (`claude/item09-bugfixes-and-full-test-sweep`, 2026-12-23)

`make test` on `ab371d3110` (four cortices by default) ended at 193 failures; after this branch's repairs it ends at 112, one of which is repaired since. [The receipt](Testing.md#full-make-test-sweep-and-repairs-on-the-four-cortex-default-claudeitem09-bugfixes-and-full-test-sweep-2026-12-23) names every remaining failure and its error.

- **Repaired:** stand-in owners that held `languageSpace` (44 tests), look geometry before the memory looks (21), tests pinned to the legacy reader's widths and budgets (8), stale doubles and counts (5), the `propertySpace` default (2).
- **Not failing:** `test_corpus_checkpoint.py` and `test_assessment.py::test_probe_restores_...` pass on `ab371d3110`.
- **Open, with Codex's Ascent/Descent files:** about twenty tests that pass with `fourCortices=false` and fail with the default (the Summit reader does not say a taught name, `act` is offered on an empty tree, `units` is not called for the shared encoding); the indexical to MTM binding (`test_this_is_bound_to_the_perceived_object_in_mtm`); the name lost after sleep and reload under Summit.
- **Open, intermittent:** `a multi-role thought requires a semantic chain or a checked binding` (`ThoughtStream.py:518`) and `an unconsumed operator must be a declared transposition` (`ParseForest.py:147`) are raised from an untrained reader's journal in a different handful of tests each run.
- **Open:** the identity trial's student has no word definitions, so its leaves report `word_id == -1`; it needs a prerequisite lesson step in `test/identity_measurement.py`.

### 0. State after the clean `make test` round (`claude/clean-make-test`, 2026-12-21)

The bounded CPU sweep went from 204 real failures at `bd09012195` to 75 at `bba6feacea`, two of which are repaired since; the suite is not green. [The receipt](Testing.md#clean-make-test-round-from-bd09012195-claudeclean-make-test-2026-12-21) lists the 73 that remain by cause, and it replaces the lists in sections 1 to 3 below wherever they differ: an entry below that the receipt does not name did not fail in that sweep.

- **No longer failing from this queue:** the `MeaningAction` Householder PCG bar, `test_step5_compact_back_rows_and_salience_above_parity`, `test_attention_look_act.py`, `test_motor_cortex.py`, `test_item11_ergodic.py`, the three tree-operator regressions, the Viterbi XML round trip, the conceptual union and weak-member tests, `test_item17_code.py::test_48`, `test_corpus_checkpoint.py`, `test_item10_sensory_surface.py`, `test_item55_mechanisms.py`, the sweep-order `test_brick_host_boundary.py` cases, the stale Inductor headers, the stale subjects `_reasoning_spaces` and the pinned grammar catalogs, and the dead `single_pump` and `synchronous_rounds` branches.
- **Alec's rulings of 2026-12-21, not yet implemented unless said:**
  - *Letter-by-letter reading.* Loss and the per-operation cost decide whether a word is read whole or by its letters; neither is wrong. The 18 tests that demand one push for a word are to be restated to accept either reading. A trained model that still pays for letters is a cost defect to report, not to restate away.
  - *`sparseGraph` and `inverseSigmaPi`.* Delete both options and keep the (true, true) path only ([todo](../todo.md)). The six tests that set `inverseSigmaPi` false go with them.
  - *Explicit predictors.* Alec expects no predictor network: the graph on its present state, trained against its delayed state. The code has separate predictor modules ([todo](../todo.md)); what becomes of them and of the 16 tests that train them is open.
  - *Homomorphism test.* "Bicycle and airplane" is a temporary conjunction, not two conjoined nodes in the object graph; co-activation pulls the two word-concepts together slightly. Whether the test's absolute-difference assertion still states that is open.
  - *The pump as one `while_loop`.* It should be capturable. `GraphPump.manifest` writing `reader.prediction` inside the loop body is a defect.
  - *Obsolete tests.* Delete tests of removed features. `test_2_first_document_matches_recorded_object_readings`, its recording and `test/comprehension_replay.py` are deleted (`CaseBank` is gone). `test_the_loops_round_gives_the_chooser_the_tree` is kept for now: the tree read it tests is still in `AttentionNetwork._pending`, so the pump not reaching it may be a defect and not a removal.
  - *Motor training.* Not a sleep matter: online training of motor output is necessary, so kept verbal output not training the sparse motor reader under the pump is a defect.
  - *`MeaningAction`.* There should be no solver; verbs are relations over delayed and present nodes. `MeaningAction` is wired into every `change` and `modifier` operator, so its removal is a planned change ([todo](../todo.md)). The PCG test stays as it is until then.
  - *`ExtendPrototype` and `Layers.MeronymicFoldAdapter`.* Obsolete; removed with the old layers they held ([receipt](Testing.md#removed-after-the-sweep-on-alecs-rulings)). Left uncalled in `bin/` and not removed: `Spaces.registration_loss` (no caller and now no test) and `Layers.ContractiveInvertibleLinearLayer` (tests only).
- *Additional cleanup rulings (Alec, 2026-12-21):* Keep the 18 word-reading tests strict (do not weaken to accept letter-by-letter draws) and add separate letter-reading tests requiring letter reading to precede word reading; delete the dead `projectOnDemand` XML flag (keeping Item `0.9`'s chooser-selected `project()` operator); move uncalled legacy items (`motorLayers`, `Attends._act`, `MotorNetwork.propose`/`stroke`/`project_concepts`, `Spaces.registration_loss`, `ContractiveInvertibleLinearLayer`) into `bin/Legacy.py`.
- *Direction update (Alec, 2026-12-22):* Drop the fixed `200 w/s` steady throughput gate (`192.16 w/s` steady accepted while tracking throughput and keeping zero warm rebuilds). Put capability regression tests (word-reading, echo, reference, etc.) into context by asking `Teacher` for a student educated to an age/stage appropriate for the task ([age-chart.json](../data/lessons/age-chart.json)), exposing any inability to educate a capable student up to that prerequisite level before checking the downstream regression.
- **Waiting on Codex's Item 1.0 files:** the grammar leaf mask that includes the delimiter (`WordSurfaces`), the missing `space-read` charge (`QueryWork`), and negative entries after a local step in `test_persistent_predictor_frames_train_reload_and_replay_without_decomposition`.
- **Removable once ruled, not removed:** the `motorLayers` setting, `MotorCortex` parameters without gradient (`tail_scale`, `proprio_scale`, `stm_scale`), `Attends._act`, `MotorNetwork.propose`, `stroke` and `project_concepts`, and the `Attends` round methods nothing calls.
- **Not investigated:** the 16 tests under the receipt's last two headings; the torch 2.15 Inductor buffer-reuse miscompile; the bf16 and float32 mix in `test_item135_look_history.py`; the taught cut that differs between runs of one source.

### 1. Reading, Echo & Curriculum Bugs (from Item 0.5)

- **Free-reading certification regression (without `fixation_gain`).** Two December 12 ArborStudio runs (`20261212-135834-d845de`, `20261212-140928-59d1f8`) reached `122/122` in both modes, while the later CPU cleanup run scored `22/122` sampled / `0/122` deterministic (enqueuing only one position `[2]`, `[0]`, `[0]`, `[0]` on the four required phrases). Reproduce with [test_reading_pretraining.py](../test/test_reading_pretraining.py) (`test_checkpoint_certifies_sampled_and_evaluation_reading`) on `data/XOR_grammar.xml`; restore `≥99%` sampled and deterministic validation/reload without supplying source order. Also repeat the four-pair CPU check ([Testing](Testing.md#cpu-reading-order-and-coverage)) after reload and on all 122 cases.
- **Read-whole echo bug.** Without the delimiter mark, one model misses the same few look-alike words across rounds (`7–19` of `19`); with it, a second word is read back in place of the mark (`What.` → `WhatThat.`, usually `0/19`). Both also occurred on `8b18c7f803`.
- **Opening/multiword collapse diagnostic.** Follow up the `[act, done]` / single-push response on multiword cues (`515`-case curriculum recheck, delayed recall & form recognition `0/8`, `rounds/sent=12.0 → 1.0`) documented in [Testing](Testing.md#developmental-chooser-and-metal-recheck-2026-12-14).
- **Order transfer held-out critic.** The offline critic scored `0/81` held out because the held-out branch lights unseen columns (exploration fault); unary lift invented reverse inclusion and structural decoding lost four overlap inclusions under raw coordinatewise `part()`. See [Testing](Testing.md#placement-replay-and-order-transfer) and [Testing](Testing.md#downward-pi-bound-sleep-replay-and-the-age-150-audit-claudepost-downward-sweep-2026-12-19).
- **Text cut shifting during lessons.** `.` becomes a delimiter at reading 61 (boundary weight starts at `-4.0` and gains `0.259` every 4 readings); ensure lessons stay resilient to emergent percept/concept innovations without hard-coding delimiter categories ([Testing](Testing.md#lesson-rounds-echo-and-the-flag-sweep-claudedefect-closure-round-2026-12-19)).

### 2. Local Learning, Σ/Π & Exact Inverse Bugs (from Item 1.0)

- **Stand-alone no-autograd XOR failure.** [test_inverse_sigma_pi.py](../test/test_inverse_sigma_pi.py) fails with loss `1.00001168` (same on `76e48e9480`). **Cause found 2026-12-21; Alec's ruling: XOR comes from the Pi layer.** The paired maps treat both poles alike, so a signed output of two inputs alone cannot be XOR; with a constant "true" input one Pi and one Sigma hold it exactly (hand-set weights give −0.669, 0.669, 0.669, −0.669). Open: the test supplies no constant, and with one the trainer still stays near loss 0.96 in 300 steps ([Testing](Testing.md#rulings-of-2026-12-21-xor-from-the-pi-layer-older-sigma-and-pi-versions-the-pipelined-schedule)).
- **XOR readout under local learning.** `test_explicit_dimensions.py::TestXorExactCliReconstruction::test_output_mse_is_crisp` collapses to `0.5` since `e0e498163e` (`0.38/0.62` with all new defaults off). **Narrowed 2026-12-21:** not the normalization; the readout moves the right way about twenty times too slowly (`0.44/0.56` after 6000 epochs). The cause of the small step is open ([Testing](Testing.md#deferred-test-hygiene-from-8921dd2b42-claudedeferred-test-hygiene-2026-12-21)).
- **Exact Σ way back.** `SparseSigma4._complete_inverse` (`nonneg_both_lanes`) uses damping `1e-7`, scoring `1.4e-14` instead of `0` on `test_output_synthesis.py::test_numeric_field_inverse_scores_identity_and_a_changed_target`. Four exact patches broke 4–12 XOR certificates (`exact_sigma_refine.patch`, `exact_sigma_equilibrated.patch`, uncommitted).
- **Unified Σ/Π default XML loss gap.** Investigate the `0.8271` vs `0.7472` gap ([Testing](Testing.md#sparse-training)) and the `0.33544 → 0.74418` MPS `bf16` `input_reconstruction` shift under local learning ([Testing](Testing.md#identity-credit-and-located-reading)).
- **Σ/Π parameter coverage.** `test_sigmapi_tail.py` on `BasicModel_dev4096.xml` measures `90.78%` vs the `93%` bar ([Testing](Testing.md#lesson-rounds-echo-and-the-flag-sweep-claudedefect-closure-round-2026-12-19)); re-audit after sidecar/motor cleanup.
- **Constituent lessons under the single pump.** Migrate `GraphTree.observe` legacy softmax/`only_rule` lesson tests to Bellman Q-cost; note `parallelWff` does not yet record lesson rounds.
- **Native scan reconstruction divergence (`23087a81f7`).** Audit the `0.6275/0.7218 → 0.7572/0.9263` reconstruction jump (92.5–99.5% from `_opening_prediction` / removing `_refresh_window`, not order-0 normalization) on matched inputs ([Testing](Testing.md#native-mlx-and-single-pump-reconstruction)).

- **Σ/Π predictors that still miss their bar** ([receipt and the list of 46 older failures](Testing.md#graph-state-sigmapi-offsets-and-inverse-credit-claudegraph-state-and-biases-2026-12-20)): one recalled sequence in eight at any width (`test_item13_sequence_learning.py`, four cases at the library seed), `test_learned_legality.py` (0.191 against 0.125, at a plateau), `test_grammar_word_learning.py::test_same_candidate_values_do_not_erase_operand_order`, `test_item18_expect.py` test_81 (a tie at 0.25), `test_item13_opening_transitions.py` (2).
- **Fixed seed in library code.** `SigmaPi4Stack(seed=0)` (`bfdcc708fa`) gives every stack of one shape the same start. Removing it changes the start of every model.
- **Stale subjects to retire or rewrite:** `CaseSelection` (`test_item18_tree_first.py`), `_reasoning_spaces` (`test_taxonomy_boundary.py`), the pinned catalogs of `test_grammar_schema.py` (5), the reader inventory of `test_operators_round4a0.py`.
- **Reading one word names four concepts with no row or parts** (`test_item17_places.py`). Their creator is not found.

### 3. Named Regressions, Untriaged & Intermittent Test Failures

- **3 regressions from `9bb5e13eae` (flags on or off):**
  - `test_item14_tree_read.py::test_the_loops_round_gives_the_chooser_the_tree`
  - `test_item14_unit_delay.py::test_a_discarded_path_leaves_nothing_in_what_the_kept_path_has_one_step_back`
  - `test_item17_word_said_back.py::test_the_answer_depends_on_the_spoken_request`
- **5 untriaged failures (also on `c234758a3f`):**
  - `test_forgetting.py::test_unforced_grammar_turnover_reports_its_retained_occurrences`
  - `test_item10_sentence_bricks.py::test_eager_compose_skips_inactive_field_operators_with_fixed_parity` (Inductor zero-size axis)
  - `test_item10_stage3.py::test_registered_network_read_orders[False-True-linear, sigma_pi]`
  - `test_joint_objectives.py::test_real_sentence_roots_and_final_ends_have_same_canonical_roles`
- **Single-test defects & contract updates:**
  - `test_item17_code.py::test_48_the_lessons_concepts_told_apart`
  - `test_reading_curriculum.py::test_supplied_text_reader_preserves_shared_work_spent_during_sentence_scoring`
  - `test_corpus_checkpoint.py::test_checkpoint_uses_consumed_positions_and_resumes_without_epoch_clear` (`'FakeTensor' object has no attribute 'get_dtype'`)
  - `test_doc_links.py` (4) in clones outside `~/github/claude` where `../../doc/Ethics.md` and `Freedom.md` are absent
- **Tests of the on-demand look route under the single pump** (`test_item10_sensory_surface.py`, 3; they fail on `e63d0bcda6` too). `test_look_imagine_blink_and_real_enqueue[0.1]` and `[1.0]` script `imagine, look, imagine, blink, enqueue, done` and expect an empty `experience` after the blink; the readout is not empty. `test_model_retains_both_sources_after_on_demand_look_and_imagination` expects `Salience.rows_asked_lanes` to be called with `gate=True` and `gate=False`; the single pump's descent (`GraphPump.manifest`) passes no `gate`. Decide what the single pump owes these two contracts, then rewrite or retire the tests.
- **Attention, look and act unit tests** (`test_attention_look_act.py`, 9 to 10, and `test_cognitive_state_and_attention_network.py::test_sentence_loop_runs_only_single_attention_mlp_and_populates_cognitive_state`; they fail on `e63d0bcda6`): `act`'s stroke does not change with the tree (tests 9, 10 and the three-networks and shared-gradient cases), `net.act.stages[0]` is out of range in the checkpoint-fold test, the adaptive network's tree weight has no gradient, and the sentence loop counts no `rr_units`.
- **`serial_loop` named retired switches (fixed 2026-12-21).** The fixture now selects the loop of separate rounds with `architecture.pipelinedRounds`: in its 45 files 110 failures become 62, the stage-3 schedule test among the 51 repaired. Two cases pass only under the pump and now fail: `test_item135_sentence_loop.py::test_native_sentence_carries_grammar_through_done[linear]` and `test_item17_echo.py::test_echo_a_word_read_whole_by_a_model_that_reads`. Alec's ruling 2026-12-21: that loop cannot join the current architecture and is to be deprecated; [what it holds that could carry over](Testing.md#rulings-of-2026-12-21-xor-from-the-pi-layer-older-sigma-and-pi-versions-the-pipelined-schedule) is recorded first.
- **Removals of 2026-12-21, what they left ([Testing](Testing.md#debug-hooks-removals-and-blockers-from-ed485ef0a2-claudehooks-removals-blockers-2026-12-21)).** (1) The 74 tests that used the removed `serial_loop` fixture are deleted (41 passed under the removed loop, 33 under neither); what they claimed, such as each word being read once, is untested under the pump. (2) About 60 dead branches test the now-constant `single_pump` and `synchronous_rounds`. (3) `Legacy.PiLayer2`, `SigmaLayer2`, `PiLayer3`, `SigmaLayer3` are held for `ExtendPrototype` and `Layers.MeronymicFoldAdapter`, pending a ruling. (4) `test_item11_ergodic.py` (5) and `test_motor_cortex.py` (5) fail on `ed485ef0a2` with an empty `MotorNetwork.stages`; 23 functions of `test_item14_tree_operators.py`, `test_attention_look_act.py` and `test_motor_cortex.py` fail the same there. (5) The stand-alone XOR test has its constant input and still fails at 0.967; the Sigma step is too small under normalized products and a capped readout gain. (6) The `wordSurfaceCapacity` refusal is verified on CPU only.
- **An untrained field prefers a word's letters once a pump has run** (`Pump.sensed`, `0a0ed5424f`). Ruling needed ([Testing](Testing.md#deferred-test-hygiene-from-8921dd2b42-claudedeferred-test-hygiene-2026-12-21)). `test_parallel_wff.py::test_live_lexical_close_runs_inside_one_pump` no longer depends on it (40 of 40).
- **`test_item55_mechanisms.py`, one cause for all three:** no native reading is kept (`certificate needs a kept native reading`); `test_surface_inverses` reaches it at `_native_step_comparison` now that its hand-made routes carry `logits`. **Cause found 2026-12-21, ruling needed:** `_serial_read` declares no words, and `take_offered_rules` takes no rule while `enqueue` stays offered, so the close holds two or more roots ([Testing](Testing.md#deferred-test-hygiene-from-8921dd2b42-claudedeferred-test-hygiene-2026-12-21)).
- **3 tree-operator regressions from the merged persistence work (`0a0ed5424f`, pass on `e63d0bcda6`)** in `test_item14_tree_operators.py`: `test_dequeue_drops_the_oldest_entry_and_uses_it_for_nothing` (8 rounds recorded where 5 are expected), `test_dequeue_is_not_offered_on_an_empty_tree` (the supplied dequeue is not refused), `test_visualize_lights_the_attended_buffer_and_leaves_the_tree`. **Cause found 2026-12-21:** the letters-over-word preference above; the three pass with `Pump.sensed` withheld ([Testing](Testing.md#deferred-test-hygiene-from-8921dd2b42-claudedeferred-test-hygiene-2026-12-21)). Ten other cases of the file fail on `e63d0bcda6` as well.
- **Stale Inductor header.** `test_sensory_field.py` (2 `[inductor]` cases) fails to compile: the precompiled header under the temporary `torchinductor` folder is older than the header it was made from. This is the machine's cache, not the code.
- **Weak-signal unseeded convergence.** `test_item13_sequence_exchange.py` (order-1 → order-0 mixed prior differs by `0.009–0.022`) and `test_item13_opening_transitions.py[linear]` (forecasts coincide to `1e-7` after `8192` steps).
- **Intermittent & sweep-order failures:**
  - Non-finite gradient on `look_network.ask_against_bias` in `test_item14_single_output.py::test_c_the_answer_cost_gives_the_request_a_gradient[sigma_pi]` (`1/4`) and `place_entries.where_entries` first step `~1e18`.
  - Intermittent word read-back (`5` → `a`, unresolved first words of 4-word derivations in combined runs).
  - Sweep-order `test_brick_host_boundary.py::test_packed_training_one_packet[1-8]`, `[2-4]`, `[2-8]` (the file alone passes, 38 of 38, on `claude/attention-stage-a`).
  - `test_output_path_supervised.py::test_native_answer_uses_owned_ideas_without_dense_symbol_state[True-development]`.
  - Unseeded repeat of `test_parts_of_speech.py::test_kept_readings_alone_supply_argument_views` and ergodic zero-init check `test_parameter_draw_escapes_zero_symmetry_and_learns_clean_target[False]`.
  - `test_order0_unions_alternative_percept_conjunctions` signed-lane regression and `test_item10_order_contract.py` vs [Testing](Testing.md) wording conflict.

### 4. Legacy Cleanup, Device Quirks & Repo Hygiene

- **Cold callers after retiring grammar `ask`:** migrate `test_item18_trust.py`, `test_item18_extend.py`, `test_item17_query.py`, `test_retire_mode.py`, and recheck `test_sentence_compose.py`. Retire legacy `SymbolField` (unused under default `singlePump`).
- **Item 0.5 baseline & test-hygiene findings (2026-12-21, `7520288f2a`):**
  - `Assessment.py --model data/MM_early.xml --stages --mnist --mirror --examples 2 --sentences 0 --split test` on `ArborStudio.local` MPS `bf16` raises `torch.AcceleratorError: word surface exceeds wordSurfaceCapacity 64` at `bin/Interpret.py:499` (`spelling_seats`) via `Models._lex_embed_stem` (`_stage_snapshot_bytes`) during the 31-stage sweep (a real model/capacity limit on multi-sentence stage prompts).
  - `test/test_teacher_gate.py::test_gate_requires_clean_reload_and_keeps_training_disjoint` (`[0.0-1]` and `[0.7-0]`) still asserts `recipe.findtext('architecture/singlePump') == 'true'` after `singlePump` was retired.
- **Fixed seeds:** remove remaining `313` `manual_seed(` calls across `133` files under `test/`.
- **Device quirks:** `_tiny_canonical_model` calls `init_device("cpu")` unconditionally (~230 callers); `Salience.descend`'s static chart caps accelerators at 4,096 lower-order rows while CPU is uncapped; `WhereRegistry.place`/`address` copy CPU inputs via `as_tensor`; `MLPTransformChooser`'s `fork_rng(devices=[])` advances the MPS RNG stream.
- **Dangling `origin/codex/*` branches (19 audited against `e943ce1368`):**
  - Retire 5 reviewed candidates: `codex/host-boundary-steps-bcd`, `codex/item11-independent-readers`, `codex/item11-age150-and-indexed-placement`, `codex/item10-salience-look`, `codex/item11-age2-curriculum`.
  - Confirm and prune 9 appearing landed: `item10-stage1-conceptual-selection`, `item10-stage2-sensory-field`, `item10-stage3-pipelined-execution`, `item10-concurrent-roots-and-mereology`, `item11-ergodic-and-enqueue`, `item125-personality-eval`, `reverse-wording-probe`, `attention-sync-beta-act`, `item1-3-review-fixes`.
  - Audit/retire 5 older/superseded: `sentence-stall-optimization`, `suite-cleanup-and-sweep`, `operator-inverses`, `bf16-requestread-oom`, `sequence-and-imagine-tests`.


## Unified Graph-Integrated MTM (Mirroring STM's Tree & 2-Tier Operator Split, Alec 2026-12-23)

Just as `STMChunks` unified intra-sentence parsing into a single preallocated tensor tree whose `WFF` edges (`OperationSeats.OperatorTier.WFF`) ride Ascent/Descent automatically while `THINKING` operators only mutate structure at Summit, apply the same strategy to **MTM** across sentences in a discourse (building on the opt-in `BASICMODEL_MTM_TREE=1` attachment landed at `4793000f88` / `bf9aa37d2e`):

1. **One canonical preallocated MTM discourse graph:** complete collapsing `bind_links` and `MTMIdentitySuperposition` into a single preallocated MTM tensor store holding closed sentence WFF roots and inter-sentence entity/identity hubs.
2. **Automatic Ascent/Descent traversal of attached MTM edges:** attach the MTM snapshot once per tick so **Ascent** automatically co-activates stitched referents before Attention Cortex builds and **Descent** automatically expands named queries across temporary MTM edges in one `scatter_reduce` (requiring no Summit operator to traverse an already-bound identity).
3. **Summit `THINKING` operators for structural mutation only:** reserve Summit actions (`bind`, `remember`, `recall`) for mutating MTM/LTM topology (creating/merging identity edges, promoting closed WFFs to LTM, pulling LTM subgraphs into MTM).
4. **Uniform lifetime hierarchy & graduation:** unify STM (sentence lifetime), MTM (discourse/brick lifetime), and LTM (permanent lifetime) as one graph-integrated attachment mechanism; verify `BASICMODEL_MTM_TREE=1` Metal throughput and Stage 5 retention on `ArborStudio.local` before enabling by default.

### Optional MTM Superposition Follow-Ups (Deferred from Item 0.9)

- **Coupled two-timescale habituation on `OperatorCritic`:** track fast/slow habituation rates on repeated operator bids so chronic non-productive actions decay without hard masking.
- **`0.1×–10×` reversible product-to-unity saturation:** evaluate bounded reversible scaling on MTM superposition product updates during multi-sentence chains.
