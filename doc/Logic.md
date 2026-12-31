# Logic

## Overview

This document defines the logic system at three levels:

1. **Subsymbolic (vector / field level)** --- geometry in ConceptualSpace
2. **Symbolic (scalar level in [-1,1])** --- order + polarity in WholeSpace
3. **Rationality** --- propositional truth store built on both

Executable implementations of the subsymbolic and symbolic operators are the
`GrammarLayer` subclasses in `bin/Language.py` and the `Ops.*` kernels in
`bin/Layers.py` they dispatch to (see [Language.md](Language.md)).

## Relation to LLMs, Formal Concept Analysis, and DisCoCat

The logic layer states what a BasicModel sentence meaning can be trusted to do
after it has been composed. In an LLM this kind of inferential behavior is often
implicit in next-token priors. Here it is explicit: Formal Concept Analysis gives
the order-theoretic reading of concept support and intent, DisCoCat gives the
typed composition route that builds sentence meanings, and the truth operators
test or accumulate the resulting propositions.

> **Terminology.**
> One noun per-space: **percept** = a PartSpace/WholeSpace thing (dimensionally
> embedded, EXTENSIONAL, unsigned on two lanes; *parts* build bottom-up from
> all zeros, *wholes* top-down from all ones); **basic percept** = a row of
> the first Pi over its parts and wholes, nominated by MTM; **concept** = a
> ConceptualSpace thing, one signed value whose size is its certainty: an
> order-zero concept is a Sigma, with weights at zero or above, over the
> presences of the basic percepts it reads and their not-values, and a concept of a higher order a Sigma over symbols;
> **symbol** = a row of a Pi over the conceptual space of one order (no
> dimensions, INTENSIONAL), a thing, a region of sameness that may hold one
> concept or several; there is no symbol of a concept. A Pi makes things and
> a Sigma makes kinds. WholeSpace itself holds whole-percepts.

---

## 1. Subsymbolic Layer

Objects: vector sets $(B, N, D)$ interpreted as RBF / luminosity fields.

### Operators

- **Union**: `Ops.union` --- an elementwise `max` (the RadMax lattice fold
  applies only under `kind='radial'`, Section 7), not concatenation. The
  additive combine is the structural `synthesize` (`SynthesizeLayer`:
  `left + right`, residual-bearing; its reverse is `analyze`).
- **Intersection**: `Ops.intersection` --- co-supported regions: an
  elementwise `min` in which a zero coordinate is unspecified and yields the
  other operand.
- **Negation (affirming)**: `Ops.negation` (the `_negation_kernel`):
  `neg(x) = -x` on signed values, antipodal opposition on the hypersphere;
  on paired poles (monotonic) it exchanges the two poles.
- **Non (non-affirming)**: `Ops.non` (the `_non_kernel`) ---
  bitonic returns the triangular residual $1 - |\mathrm{clamp}(x, -1, 1)|$
  (completing the partition of unity
  $\mathrm{true} + \mathrm{false} + \mathrm{non} = 1$); monotonic is
  $\mathrm{relu}(x - \mathrm{threshold})$ when a threshold is supplied,
  else zero.

These two are signed subsymbolic kernels, not the grammar operators, which
act on evidence lanes.

### Evidence lanes

**Where each kind of evidence lives (item 1.4, 2026-11-26).** Evidence
against exists, and it is a concept's. A percept has positive evidence
alone: it is found, to a degree, or it is not found, and not found is no
evidence. Nothing is perceived to be absent. A concept is one signed value
on two lanes, and it is told against by what is present: another percept at
the same place, whose not-value the concept's Sigma reads with a weight above zero. So
the two lanes below are the lanes of concepts, fields and ideas; the rows of
the first Pi have one, and the complement of a property (`1 - x`) is not
read anywhere as evidence.

Evidence in the grammar's fields and ideas is kept in two lanes,
$(c^+, c^-)$, for and against. Their four corners are the tetralemma's (for, against, both,
neither), and the lanes are never netted into one signed scalar: *both*
(the region asserted and denied) and *neither* (no evidence) are different
states that a signed value would confuse.

- **`not`** (`NotLayer`) swaps the two kinds of evidence,
  $(c^+, c^-) \to (c^-, c^+)$, and is its own inverse.
- **`non`** (`NonLayer`) removes both the positive and the negative
  evidence, $(c^+, c^-) \to (0, 0)$, asserting nothing in their place.
  "non- removes both positive and negative evidence,
  while not swaps the two types of evidence." The operand survives as an
  explicit witness in the clause journal, so reconstruction and expectation
  can read what was removed; a removed dimension receives no expected prime
  and is spared attenuation. `non` is lossy and has no inverse.
- **Meet and join** act lane by lane: `intersection` takes the for lanes by
  min and the against lanes by max, `union` the reverse
  ([Language](Language.md#grammarlayer-forward--reverse-inventory)).
- **Heterogeneity tolerance.** Where candidate support is read into
  attention, `hetTolerance` $\tau \in [0, 1]$ acts on the lanes as
  $(c^+, c^-) \leftarrow (c^+, c^-) - (1 - \tau)\min(c^+, c^-)$. At
  $\tau = 1$, the default, nothing changes; at $\tau = 0$ *both* collapses
  to its net lane while *neither* survives, leaving three corners. No signed
  scalar appears at any setting.

A stored idea keeps one signed trust, written once: a sentence read again is
a new row, and an idea with evidence on both lanes is written as two rows, one
on each lane. A stored relation keeps the pair, and its evidence only
accumulates: a later close merges into the pair by the per-lane maximum, so
contrary evidence fills the other lane and never lowers the first, and what is
read from the pair is scaled by the least radius of its two ends. No operator
scales or gates it. A stored value otherwise changes only when its row is
forgotten.

Operators over the lanes fall into two algebras. A selection,
which tense, aspect and the preposition are, is an idempotent meet with no
inverse: on the mat twice is on the mat. A verb is a group element acting on
its identity, invertible and not idempotent: ran twice is more than ran
once. A state ("the box contains apples") is a relation. The modal is the
second difference, over an identity's alternative timelines: possible holds
on some timeline, necessary on every one, the actual included, and the two
are duals in the lanes, necessity being possibility with the complement
withheld ([Language](Language.md#words-narrow-the-domain-of-discourse)).

### And, or and not in the layers

The layers have one structure at every order, a Pi, the Not and a Sigma
([Architecture](Architecture.md#sigma-and-pi-layers)), and it says the
three connectives without a grammar operator ("Please also
verify that the SigmaPi stack can do And, Or, and Not ... I want to make
sure that what we are doing is interpretable in those terms").

- **And** is a row of a Pi: the product of the lanes it has weight on, so it
  requires every member. On percepts it is Boole's $xy$.
- **Or** is a Sigma: a weighted sum of values and not-values squashed by
  tanh, its weights at zero or above, any one term being enough.
- **Not** is the layer between a Pi and the Sigma above it (`NotLayer`): it
  gives each row's value, its presence at order zero or its for less against
  above it, and its not-value, the value with its sign changed, times
  `architecture.notScale`. A Sigma's weight above zero on a not-value is a
  denial: what it reads tells against the concept. On percepts the opposite of one is zero, not minus one
  ("Omission teaches not: yes, for percepts, the opposite
  of 1 is 0, not -1, as in Boole"): a denial at the basic level records
  that one percept, where it is found, tells against the concept. It is made by the gradient,
  where teaching raises the weight of a not-value the wiring proposed, which
  is how an omission teaches it, or by a member declared against the
  concept.
  `ConceptStore.denials` lists the denials of a model.

These are conjunction and disjunction, the symbolic level's two; the least
and the greatest of graded values, intersection and union, are the basic
level's, and there is no third pair ("I like the
intersection/union operations as subsymbolic (basic level) and
conjunction/disjunction at the symbolic level"). And and or are monotone:
their weights are zero or above, so raising an input never lowers the
answer, and the denials carry all negation ("the removal of the
NOT is exactly what is necessary to speak only of the good in Augustine's
sense"; the NOT he names is, in current terms, the denials). With no denial
read, a mind speaks only of what is ([Philosophy](Philosophy.md)).
A denial needs something present and a place (Alec, 2026-11-26: "we cannot
negate that which does not exist unless we know exactly where it does not
exist"). An absent input's value is zero and so is its not-value, so it contributes nothing, and absence alone is never
made into "not this" at any order: what tells against a concept is
something present, another percept found at the same place, read on its
not-value by a weight above zero in the concept's Sigma
([Philosophy](Philosophy.md#negation-needs-a-place-alec-2026-11-26)).
The operator `not` of a sentence or a thought is separate: it swaps the lanes
of what it is put on (`FieldLogic.reduce`), can be put on any symbol, and
needs no omission to teach it.

A concept accumulates evidence for it in $F$ and against it in $A$.
With the Not disabled, its lanes carry $\tanh(F)$ and $\tanh(A)$.
For example, a concept that counts white pixels for and observed black
pixels against can read both at the bracket of one mixed image.
With the Not enabled, the model computes the signed difference from the
sums and stores its positive and negative parts on the two lanes. Equal
amounts of evidence then give zero on both. The nonlinear chart gives
$\tanh(F-A)$, and the configured linear order-zero chart clips $F-A$ to
$[-1,1]$. A basic percept supplies evidence for its own presence.

On true, neither and false the layers and the grammar's field operators
agree. On graded readings they are two things at two levels and are not
made to agree: the layers' conjunction is a product, an and of two halves
being a quarter, and their disjunction a squashed sum, where `intersection`
and `union` give the least and the greatest, a half each. Both are
monotone.
Learned from random starts, a stack of these layers solves and, or and not
over true, neither and false in 10 of 10 starts, and with the penalty on
the entries of both the Pi and the Sigma what it learns can be read back as
the literals of each connective.

### Sign and parthood

> **Where the sign flip is licensed.** The
> sign flip `−x` is licensed only at the REFERENCE space-role — downstairs
> the sign is occupied (form content) or nonexistent (one-sided
> percepts); only at the reference space-role is it vacant of denotational
> duty and free to carry polarity (`a = −1` on A's row = present,
> certain denial; never negative mass in ground space). `non()`'s
> withdrawal reading is the prasajya move — lowering `|a|` toward 0
> without crossing — applied only where `non` is chosen, never
> spontaneous. RadMin/RadMax below
> remain signed-scalar kernels at their own space-role; the odds embedding
> is not on the meronymic path (legacy `PiLayer` keeps it for
> non-meronymic consumers).
- **Parthood** (fundamental): `Basis.part()` / `Ops.part`. The default
  (vector) form is the elementwise projection of $x$ into $y$'s unit
  direction:

$$
\operatorname{part}(x, y) = x \cdot \frac{y}{\lVert y \rVert}
$$

The `scalar=True` form is parthood as shared size
([Mereology](Mereology.md#parthood-as-shared-size)): what the two share,
over the size of $x$. Two values of one sign share the smaller of their
sizes, and two values of opposite signs share nothing:

$$
\operatorname{part}(x, y) = \frac{\sum_i [x_i y_i > 0]\,\min(|x_i|, |y_i|)}{\sum_i |x_i|}
$$

(The `monotonic` flag is accepted for signature parity but unused by the
part kernel.) The scalar form is not symmetric. Negating both operands
leaves it unchanged, and a thing is no part of its negation,
$\operatorname{part}(x, -x) = 0$. The full suite
(`whole`, `equal`, `overlap`, `underlap`, `boundary`) composes through
`part`.

---

*A symbol is emitted by the codebook lookup that names a prototype row.*

## 3. Symbolic Layer (Scalars in [-1,1])

`Basis` supports **monotonic** (plain min/max over positive-cone values,
including user-supplied truth-set bivectors) and **bitonic** (sign-aware).
Monotonic forms here; bitonic forms (RadMin, RadMax) in Section 7.
See [Spaces.md "Monotonicity of the lift / lower
chain"](Spaces.md#monotonicity-of-the-lift--lower-chain).

Let $a, b \in [-1,1]$.

| Operator | Bitonic | Monotonic |
|----------|---------|-----------|
| Negation (affirming) | $\operatorname{neg}(a) = -a$ | --- |
| Non (non-affirming) | $\operatorname{non}(a) = 1 - |a|$ (triangular residual) | $\operatorname{non}(a) = \operatorname{relu}(a - \tau)$ when $\tau$ is supplied, else $0$ ($\tau$ is a plain argument, not learned) |
| Union | elementwise max (RadMax under the radial and soft kinds, Section 7) | $a \cup b = \max(a, b)$ |
| Intersection | elementwise min, a zero coordinate unspecified (RadMin under the radial and soft kinds, Section 7) | $a \cap b = \min(a, b)$ |

### Parthood as Shared Size

Parthood is the **fundamental mereological operation**. The scalar
(`scalar=True`) form, for $A, B \in \mathbb{R}^D$, is what the two share
over the size of the first
([Mereology](Mereology.md#parthood-as-shared-size)):

$$
\operatorname{part}(A, B) = \frac{\sum_i [A_i B_i > 0]\,\min(|A_i|, |B_i|)}{\sum_i |A_i|}
\quad \in [0, 1]
$$

(The default vector form is the elementwise projection
$A \cdot (B / \lVert B \rVert)$; see Section 1.) It is not symmetric:
$\operatorname{part}(A, B)$ is how much of $A$ lies in $B$. Values of
opposite signs share nothing, so $\operatorname{part}(A, -A) = 0$, and
negating both operands changes nothing:
$\operatorname{part}(-A, -B) = \operatorname{part}(A, B)$.

The full suite composes through `part`:

| Method | Formula |
|--------|---------|
| `whole(A, B)` | `part(B, A)` |
| `equal(A, B)` | $\operatorname{part}(A, B) \cdot \operatorname{part}(B, A)$ |
| `overlap(A, B)` | $0 < \operatorname{equal}(A, B) < 1$ |
| `underlap(A, B)` | $\operatorname{equal}(A, B) = 0$ |
| `boundary(A, B)` | $|\operatorname{part}(A, B) - \operatorname{part}(B, A)|$ |

Subsumption is read from the two directions:
$\operatorname{part}(A, B) = 1$ with $\operatorname{part}(B, A) < 1$ is
$A$ inside $B$, and `equal` is 1 only for identity. `boundary` is the
difference of the two directions: 0.7 for a whole and a part that is
three tenths of it, and 0 where the two directions agree. See
[Mereology.md](Mereology.md).

For ternary scalar values:

| part(a,b) | **+1** | **0** | **-1** |
|-----------|--------|-------|--------|
| **+1**    | 1      | 0     | 0      |
| **0**     | 1      | 1     | 1      |
| **-1**    | 0      | 0     | 1      |

Empty-set conventions (asymmetric): zero is vacuously part of everything
($\operatorname{part}(\emptyset, y) = 1$), but nothing non-empty is part of
the empty set ($\operatorname{part}(x, \emptyset) = 0$;
$\operatorname{part}(\emptyset, \emptyset) = 1$).

---

## 4. Key Insight

- Subsymbolic = geometry
- Symbolic = order + polarity

This separates representation (vectors) from logic (order and polarity).

---

## 5. Rationality

Rationality is the propositional logic layer, built on the grammar rules
`part(S, S)` (CS space-role, `PartLayer`) and `isEqual(S, S)` (SS
space-role, `IsEqualLayer`).

### Truth Statements

A **truth statement** is any assertion processed through the full pipeline.
The `TruthLayer` --- owned by the symbol tower, reached as
`self.symbolSpace.truth_layer` --- stores activations **scaled by**
DegreeOfTruth:

$$
\text{stored} = \text{activation} \times \text{degree}
$$

| Degree | Stored Vector | Effect |
|--------|--------------|--------|
| +1 | full activation | attractor |
| 0 < d < +1 | scaled activation | weak attractor |
| 0 | zero vector (inert) | prunable |
| -1 < d < 0 | scaled, negated | weak disperser |
| -1 | negated activation | disperser |

### TruthLayer (symbolSpace.truth_layer)

`TruthLayer` is instantiated in `SymbolSubSpace.__init__` (`SymbolSpace` is
a transparent forwarding container over the held `SymbolSubSpace`
coordinator, so `symbolSpace.truth_layer` reaches it). The canonical store
of asserted truths is the unified `LTM0` (`symbolSpace.ltm_store`), and the
`TruthLayer` is a read model over it: `attach_ltm` binds the store and
`sync_from_ltm` takes the latest `truthMaxEntries` rows whose trust is not
zero, each contributing its flat idea vector scaled by its signed trust. A
row of zero trust, such as a sentence only said in a conversation, is
remembered and is not a truth. Each row's trust and its occurrence are kept
beside the vectors. Its methods:

- **`record(activation, degree)`** --- store `activation * degree`.
- **`query(activation)`** --- find the closest stored truth; returns
  `(index, cosine similarity)` of the best match (or `None` below the
  threshold). The similarity is signed --- consonance (+) vs. dissonance
  (-) --- not the stored degree.
- **`field(concepts)`** --- project all stored truths into ConceptualSpace as a
  scalar field over concept vectors.

**Batch recording (`record_batch` / `compact`).** `record_batch(activations,
trust, degree)` stages a batch into a bounded pending buffer with per-entry
trust, making no per-cell storage decision inside the compute brick;
`compact(min_trust)` --- called outside the brick, after
forward/backward/step --- drops entries below the trust threshold and
promotes the survivors to the persistent `truths` buffer (its one host sync
per tick stays out of CUDA-graph capture).

**Admission governance.** `conflict_profile(extra=None)` measures the
per-dimension contested mass $\min(T_k, F_k)$ over the absolute store,
optionally with candidate row(s) added (measured, never stored);
`conflict_mass` is its per-dimension max. `admissible(candidate, threshold)`
is the commit-point gate: a candidate belief is admissible iff admitting it
would keep the corpus's conflict mass at or below the threshold.
`preemption_signal(threshold, hysteresis)` is the preattention trigger ---
it fires when the conflict mass exceeds the threshold and stays fired until
the mass falls below $\mathrm{threshold} - \mathrm{hysteresis}$ (chatter
guard); it returns `(mass, fired)`.

**Paraconsistent assessment (`assess`).** `assess()` is the terminal
paraconsistent read of the accumulator: `support` / `conflict` /
`ignorance` in $[0, 1]$, recovered from the affirming/denying poles of the
stored Degrees of Truth ($\mathrm{support} = a_P (1 - a_N)$;
$\mathrm{conflict} = a_P R_N + a_N R_P$;
$\mathrm{ignorance} = (1 - \max(a_P, a_N)) (1 - \max(R_P, R_N))$, where
$a$ are mean and $R$ max pole masses). Keeping *conflict* (the set splits
on a proposition) distinct from *ignorance* (the set is silent on it) is
exactly the degeneracy a scalar $a_P - a_N$ collapse loses.

### Truth Field

$$
f(c) = \frac{1}{n} \sum_{i=1}^{n} c \cdot t_i
$$

where $t_i = \text{activation}_i \times \text{degree}_i$. Two kinds of regions:

- **Attractors** ($f \to +1$): concept vectors near +DoT truths.
- **Dispersers** ($f \to -1$): concept vectors near -DoT truths.

### Consonance and Dissonance

1. **Internal consonance** --- stored truths should be mutually consistent.
2. **External consonance** --- incoming statements are evaluated against the
   truth field.

### Propositional Structure

Parthood and equality are grammar operations over activations:

- **`part(S, S)`** (CS space-role) --- `PartLayer.forward` passes the
  encompassing parent `right` through unchanged; the parthood relationship
  between the operands is carried by the codebook geometry (the codebook IS
  the meronymic tree), not by any output scaling.
- **`isEqual(S, S)`** (SS space-role) --- `IsEqualLayer.forward` is
  `torch.maximum(left, right)`, the lattice join on the bivector cone;
  asserted equality shows up as codebook co-location (mutual parthood)
  learned through training.

Together they define a partial order over symbolic activations.

A stated parthood, subsumption or kind relation ("cats are animals") is one
relation, $\mathrm{Part}(x, y)$: two references with the truth pair, read by
the types of its arguments, with no relation code stored in a row; equality
is membership in a singleton. An identity sentence
composes as `part`, and `define` in thought writes two relations, `part` each
way. No relation carries an operator. `part` and `isPart` read
the conceptual taxonomy these relations build, never vector containment
([TaxonomyQueries](TaxonomyQueries.md), [Mereology](Mereology.md)).

### Truth Accumulation Pipeline

Truth entries arrive as `(text, trust)` pairs. `store_truths()` reads each
text through the ordinary sentence forward, so its row lands at the sentence
boundary as any read sentence's does. The entry's trust, at face value,
asserts the outer clause the text closes, and only that clause. The
`TruthLayer` view is then rematerialized, and the consistency report,
clarifications and assessment are read again. A row has no origin and no
source text: a resubmitted set writes its ideas as new rows beside the old
and merges its relations into the pairs already stored, and an old row
leaves only by forgetting. The stored truth is

$$
t_i = \text{activation}_i \times \text{DoT}_i
$$

---

## 6. Consistency and Verification

### Internal Consistency (within a TruthSet)

The design reading is a leave-one-out check: for each $t_j$, evaluate the
field produced by the rest of the set at $c_j$:

$$
d_j = f_{\setminus j}(c_j) = \frac{1}{n-1} \sum_{i \neq j} c_j \cdot t_i
$$

- $d_j > 0$: consonant; $d_j \approx 0$: independent; $d_j < 0$: dissonant.

A disperser ($\text{DoT} < 0$) near an attractor ($\text{DoT} > 0$) naturally
produces negative field values, flagging the contradiction.

The $d_j$ field check is the design reading. The code's check
is `TruthLayer.consistency()` --- cross-truth contradiction detection
returning a scalar score (and, with `return_report=True`, the list of
contradicting index pairs) --- and `TruthLayer._luminosity_without(j)`, the
leave-one-out luminosity used as the orthogonalization criterion.

### Verification (incoming statement against stored truth)

The design reading: process the statement, then query the field:

$$
v = f(c_a) = \frac{1}{n} \sum_{i=1}^{n} c_a \cdot t_i
$$

| $v$ | Interpretation |
|-----|---------------|
| $v \to +1$ | strong support |
| $v \approx 0$ | no opinion |
| $v \to -1$ | strong contradiction |

The code's surfaces for it are
`TruthLayer.query` (nearest stored truth), `TruthLayer.assess` (the
paraconsistent support / conflict / ignorance read, Section 5), and
`TruthGroundedReasoner.evaluate` (posture over a `QuerySpec`;
[Reasoning.md](Reasoning.md)). For point lookups,
`symbolSpace.truth_layer.query()` returns `(index, cosine similarity)` of
the single closest truth --- the signed similarity, not the stored degree.

### Logical Entailment (symbolic closure)

Subsymbolic field checks detect *geometric* consistency but not *logical*
entailments. Example: `part(A, B) = +1` and `part(B, C) = +1` entail
`part(A, C)`, but $A$ and $C$ could be geometrically distant. The symbolic
closure layer:

1. **Extract propositions** by decomposing stored SS activations into
   relation + two operands.
2. **Compute closure** via transitivity:
   - $\text{part}(A, B) \wedge \text{part}(B, C) \Rightarrow \text{part}(A, C)$
   - $\text{equals}(A, B) \wedge \text{equals}(B, C) \Rightarrow \text{equals}(A, C)$
   - $\text{equals}(A, B) \wedge \text{part}(A, C) \Rightarrow \text{part}(B, C)$

   Each entailed proposition inherits DoT = min of the premise DoTs.
3. **Inject entailments** as new symbolic activations recorded in the
   TruthLayer.

This closure exists as a read: `TruthGroundedReasoner.is_part`
(`bin/reasoning.py`) searches the conceptual taxonomy within a step and beam
bound, a chain only as true as its weakest hop, and a missing path is unknown.
It writes nothing back: `materialize` raises, since query evidence cannot edit
conceptual definitions or assert world facts.
`TruthLayer.derive` performs the pairwise transitivity step and
`extrapolate` generalizes it to all two-argument methods, each derived
truth recorded with attenuated DoT inherited from its premises. The
geometric field alone remains sufficient for soft consistency checks and
nearest-truth lookups.

## 7. Radial Operators for Hypersphere Ternary Logic

![Ternary Logic Operators](diagrams/ternary_logic.svg)

*The figure is computed from the kernels in `bin/Layers.py`. Union is the elementwise max and intersection the minimum with a zero coordinate silent (Sections 1 and 3). RadMin and RadMax apply under `kind='radial'`, and their LogSumExp forms under `kind='soft'`.*

RadMin, RadMax, NOT, and NON operate over signed magnitude space `[-1, +1]`.
Sign = direction of assertion; magnitude = strength; zero = **unknown**.
$+1$ = True; $0$ = Unknown (no assertion); $-1$ = False. Magnitude ordering:
$x \subset y$ iff $|x| < |y|$.

> **Kernel kinds.**
> `Ops.union` is the elementwise max and `Ops.intersection` the minimum in
> which a zero coordinate is silent (Sections 1 and 3);
> neither is RadMin or RadMax. The `kind` argument of the lift and lower
> kernels selects the radial forms, and its default is `kind='strict'`.
> `kind='radial'` gives the hard forms in the table below. `kind='soft'`
> gives their LogSumExp forms (`Ops._soft_radmax` / `Ops._soft_radmin`),
> in which both operands receive softmax-weighted gradient per cell (hard
> RadMax routes gradient only to the winning operand) and which approach
> the hard forms as $\tau \to 0$.

| Op | Behavior | Ternary truth table |
|----|----------|---------------------|
| **RadMin** (`kind='radial'`) | Sign disagree $\to$ 0; else $\mathrm{sign}(x) \cdot \min(|x|, |y|)$. Zero absorbing. | `[+1,0,0; 0,0,0; 0,0,-1]` |
| **RadMax** (`kind='radial'`) | Sign disagree $\to$ 0; else $\mathrm{sign}(x) \cdot \max(|x|, |y|)$. Zero transparent ($\mathrm{RadMax}(x,0) = x$). | `[+1,+1,0; +1,0,-1; 0,-1,-1]` |
| **NOT** | $-x$. Involutive; preserves magnitude; $\mathrm{NOT}(0) = 0$. | input $\to$ -input |
| **NON** | $1 - |x|$ (triangular residual). Full indeterminacy at $x = 0$, zero at $x = \pm 1$; completes the partition of unity $\mathrm{true} + \mathrm{false} + \mathrm{non} = 1$. Withdraws assertion (vs. NOT which inverts). | input $\to 1 - |\mathrm{input}|$ |

Both RadMin and RadMax are commutative and collapse to zero on sign
disagreement. NOT and NON in this table are the signed kernels; the
grammar's `not` and `non` act on evidence lanes (Section 1).

---

## Luminosity

![Luminosity: Truth Coherence Measure](diagrams/luminosity.svg)

> **Two measures.** The **truth-set
> luminosity**, what `Mereology.Luminosity(truth_layer=...)` /
> `TruthLayer.luminosity` computes, is the catuskoti coverage
> measure over the stored codes: per conceptual dimension the signed
> references split into true/false pole coverage `(T_k, F_k)`
> (elementwise max of `relu(±row)`), and
>
> ```
> luminosity = mean_k[(T_k − F_k) − min(T_k, F_k)]   in [−1, 1]
> ```
>
> — total area weighted by sign, minus the regions where the sign
> differs (contradictory evidence). It is computed **on the codes**
> (no decode pullback) and is order-independent. The meet/GLB form
> below is only the **orthogonalization criterion**
> (`TruthLayer._luminosity_without`) and `darkness()`'s mirror, not the
> truth-set measure. (The diagram shows the coverage measure; the meet form is noted beneath it.)

The meet-form coherence scalar (orthogonalization criterion):

```
||relu(min(truths))||
```

Element-wise min computes the conjunction (point where all truths agree); relu
removes negative dimensions; L2 norm gives brightness.

- **High luminosity**: truths are coherent and mutually reinforcing.
- **Low luminosity**: truths are sparse, contradictory, or incoherent.

Two roles in the model:

1. **Top-down bias** (design only): concept input scaled
   by luminosity each conceptual iteration
   (`concept_input * (1 + truthBiasScale * luminosity)`). The
   `<truthBiasScale>` knob is parsed (`architecture.truthBiasScale` $\to$
   `truth_bias_scale`) and never read.
2. **Loss modification**: low luminosity increases training loss via
   `SymbolSubSpace.truth_modulated_loss`, the multiplicative factor
   $\mathrm{totalLoss} \cdot (1 + w_{lum}(1 - \mathrm{lum}) + w_{univ}(1 - u))$
   (see [Reasoning.md](Reasoning.md) "TruthLoss").

The interval log reports the luminosity of the whole truth view
(`IntervalLog.truth_luminosity`).

### Fusion

Fusion is the **mereological least upper bound** of the stored truth set:

```
fusion = max_i truths[i]
```

In bivector space (paired-index `[p0, n0, p1, n1, ...]`), fusion names the
top-right corner of the smallest hyperrectangle dominating every stored truth
componentwise. Geometric dual of luminosity:

- **Luminosity** = `||relu(min(truths))||` --- GLB / meet, scalar coherence.
- **Fusion** = `max(truths)` --- LUB / join, vector coverage.

Trust (DoT) is already baked into stored truths, so fusion is trust-weighted
automatically.

**Layout caveat.** TruthLayer's paired-index slicing (`[..., 0::2]` for
positive poles, `[..., 1::2]` for negative) assumes a *repeated* bivector
layout. The WholeSpace codebook uses a *leading* bivector plus positional
trailers: `[pos, neg, where..., when...]`. Callers feeding WholeSpace
activations into `luminosity()` must slice the leading 2 dims first
(`acts[..., :2]`); see the `SymbolSubSpace.truth_modulated_loss` call-site
in `bin/Language.py`.

### Supporting measures

- **Consistency** (`isConsistent()`): folds the stored truths by their mean,
  so conflicting +/- assertions cancel.
- **Grounding** (`ground()`): finds the minimal subset entailing a query.
- **TruthLoss**: additive penalty for contradictions, measured by overlap with the
  TruthSet’s opposite evidence. The lattice union preserves both evidence
  poles, so a union-norm reduction is not a contradiction measure. See [Reasoning.md](Reasoning.md).
- **Derive**: pairwise mereological inference via `part()`; generalized by
  `extrapolate()` to all two-argument methods.

### Existence and pervasion

A question with no open operand asks about a region of order-zero
conceptual space, and its truth is read from how that region is lit. "A
yes/no question is a query into conceptual space. We can ask the positive
or negative form as an existence check within the region of order-0
conceptual space that is specified by that; the question is true if a
trusted object exists in that space." Each remembered statement has one
signed trust $t$ from $-1$ to $1$. It lights the lane for where $t$ is
above zero and the lane against where it is below, to $\lvert t \rvert$
times its relevance to the region (how far its entry lies within it), and
lights nothing at zero. The brightest statement is taken and none is
added to another.

A lit region is read in two ways, which are kept apart:

- **Existence.** A trusted object lies in the region. A statement that is
  only like the claim is what analogy has: "we can do reasoning from
  analogy wi "the brightest statement in a region", but that is not
  sufficient for logical pervasion in the geluk sense."
- **Pervasion.** "For pervasion we need the entire space of the truth
  claim in conceptual space to be luminous, or have a positive value
  (non-negative is not contradicted, but unknown, so analogy is not
  deductively true)." It "is just coverage from a higher order": the
  region of the claim's subject lies wholly within the region that is its
  property's extension, by one relation between the two kinds
  ([Extend](Extend.md#regions-alec-2026-11-13)). Its measure is that
  relation's trust, and the least along a path of such relations, read from
  the relations of long-term memory and never gathered from members
  (`ExtendedRecall.pervasion`, through `Taxonomy.capture_taxonomy`).

The positive and the negative form are each read both ways. A form is
contradicted to the degree that the other form exists in its region, a
region lit in part and held false nowhere is unknown, and the two lanes
are never netted. Where the trust comes from is in
[Philosophy](Philosophy.md#the-three-sources-of-trust-in-the-model-alec-2026-11-13).

A contradiction changes nothing by itself: "logical contradiction is merely an
signal that something needs to be fixed, there is no automatic fixing routine
for inconsistency (but there is a measure of that inconsistency for users of
WikiOracle)." `TruthLayer.consistency`, `suggest_clarifications` and `assess`
report it, naming each row by its time and its generated words.

---

## Restriction and Collapse: Two, Three and Four Values

*(Alec, 2026-12-31. The thesis is his; the proofs are cited or are checked by
enumeration, and the reading of the tables is the editor's where marked.)*

The evidence for and against a statement has four corners
([Evidence lanes](#evidence-lanes)). This section states what is lost when
they are reduced to three or to two, and why no larger number is needed. "A
4-logic in Nagarjuna's or Belnaps's terms, that is reduced to a Kleene or
Boolean logic, becomes less intelligent."

### Whose four values

The four corners, *is*, *is not*, *both* and *neither*, are the *catuṣkoṭi*
of the early Buddhist discourses. **Nāgārjuna** (*Mūlamadhyamakakārikā*, c.
2nd century) made them an instrument against every final position. He uses
them affirmatively, as graded teaching (MMK 18.8), and he denies all four, of
the Tathāgata (22.11) and of nirvāṇa (chapter 25), putting nothing in their
place. Two ideas here are his before they are anyone's in modern logic: that
a statement and its denial do not exhaust what may be said, and that no
corner, *neither* included, is to be held as the last word.

**The four corners are a relative truth.** Alec's reading of how he can both
use the four and deny them: "Nagarjuna denied any of those because he was at
the level of worldlines or suchness, which goes beyond categorical reasoning
entirely. But insofar as he adopts logic to speak to his students, he does
4-logic: it is a relative truth system that he adopts in order to be
understood." The verses agree on both sides: suchness is free of conceptual
elaboration (18.9), and without relying on the conventional the ultimate
cannot be taught (24.10). So the denial of the four is not a fifth value, and
not a richer logic. It is a refusal to take any logic for what the logic is
used to point at. In the model that thing is the token of a pointed-at
occurrence, which no corner describes
([Witnessing Suchness](Philosophy.md#witnessing-suchness-the-stand-in-for-a-pointed-at-worldline-alecs-question-2026-10-31)).
Everything in this section, the claim that four is the last rung included, is
therefore a claim about relative truth.

Belnap (1977) and Dunn (1976) supplied the algebra by which compounds take
their corner. The identification of the two is a modern reconstruction
(Priest 2010, 2018) and is disputed among Nāgārjuna's interpreters. The model
takes the corners from the tetralemma, the connectives from Belnap, and `non`
from Nāgārjuna
([Philosophy](Philosophy.md#quaternary-truth-and-the-catuskoti)).

### An example of each corner

| Corner | Statement | Why |
| --- | --- | --- |
| True | "The grass is green." | evidence for alone |
| False | "The snow is green." | evidence against alone |
| Both | "The soccer ball is black and not-black." | some of its parts are black and others are not |
| Neither | "The coin in the closed box is heads." | the coin has landed, and we have not looked |

The soccer ball is Alec's (2026-12-31). A logic of two values has to answer the
last two with a yes or a no. Of the ball either answer leaves something out; of
the coin either is a guess.

**Both** is no contradiction here. Two true reports about a thing with parts
are kept, and neither cancels the other
([the soccer ball](Philosophy.md#the-soccer-ball-a-predicate-may-partly-pervade-its-subject-alec-2026-12-01)).

**Neither** is "a collapsed wavefunction that we have not measured ourselves"
(Alec, 2026-12-31). The matter is settled, and not for us. The corner belongs to
the evidence we hold and not to the coin, so someone who has looked may rightly
say *true* where we say *neither*. A superposition is another case: there the
matter is not settled for anyone. One pair of lanes may read the same for both,
and a further question tells them apart
([below](#the-physical-world-and-the-kochen--specker-theorem)).

**Outside the four.** "The idea is green" is not an example of *neither*. It is
Chomsky's "colorless green ideas sleep furiously" (1957): "a sentence that is
grammatical but not a WFF because of the relation of the verb/adjective to the
noun" (Alec). Color is not said of ideas, so there is no proposition for
evidence to be for or against, and no corner to assign. This takes *well-formed*
in the sense of a typed logic, in which a predicate has a range of things it
applies to; an untyped logic would admit the formula and call it false.
Well-formedness is thus asked before truth, and a lane pair of $(0, 0)$ should
not be made to say that nothing could be known. **Not built:** the model's WFF
is syntactic, and no check of a predicate's range was found in it
([FutureWork](FutureWork.md#a-type-check-before-truth-predicates-that-do-not-apply-alec-2026-12-31)).

### The name of the algebra

The four values with *and*, *or* and *not* form a **De Morgan algebra**, also
called a quasi-Boolean algebra; its logic is First Degree Entailment. It
keeps the Boolean laws except two: that $A \lor \lnot A$ is always true and
that $A \land \lnot A$ is always false. Boolean algebra is the special case in
which nothing is both and nothing is neither.

Four elements do not by themselves make an algebra non-Boolean. The
four-element Boolean algebra has the same *and* and *or*; its *not* sends
*both* to *neither*. Here `not` exchanges the lanes, so *both* and *neither*
are each their own denial: conflict denied is still conflict, and ignorance
denied is still ignorance.

### Four is the last rung

Where *and* and *or* distribute over each other, and *not* is its own inverse
and exchanges them, the irreducible algebras are exactly three, of two, three
and four elements (Kalman 1958). Every larger algebra under those laws is
assembled from these. The ladder of Boole, Kleene and Belnap therefore has no
fourth rung.

Taking sets of values as values gives sixteen, then 65,536. For the truth
order, and equally for the falsity order, the logic at every step is First
Degree Entailment again (Shramko and Wansing 2005, 2006). More values can
carry more information, such as who reported what, without changing the logic.
The graded lanes in $[0, 1]^2$ are of this kind: finer values under the same
laws.

This is a limit on the record of evidence for and against, and not on the
world. A richer logic is reached by giving up a law, not by adding a value:
quantum logic gives up distributivity (Birkhoff and von Neumann 1936), and
Priest's fifth value, the ineffable, gives up absorption, since it spreads to
every compound that contains it.

### Restriction is faithful, collapse is not

Two relations between the logics are easily confused.

- **Restriction.** $\{T, F\}$, $\{T, N, F\}$ and $\{T, B, F\}$ are each closed
  under *and*, *or* and *not*. Reasoning inside one of them is sound. It
  fails only when something arrives that it has no value for.
- **Collapse.** All four values are sent onto fewer. The map is a retraction:
  it fixes the values it keeps and preserves the order from false to true.
  It does not preserve the operations.

| Step | Example | Preserves | Breaks |
| --- | --- | --- | --- |
| $4 \to 3$ | *both* and *neither* are merged | *not* | *and*, *or* |
| $3 \to 2$ | the unknown is taken for the false | *and*, *or* | *not* |

The first step fails exactly where conflict meets ignorance: $B \land N = F$
and $B \lor N = T$, but a merged value combined with itself returns itself.
The second fails because the denial of the unknown is unknown, while the
denial of the false is true: a mind that files the unknown under *false*
becomes certain of its opposite with no evidence at all.

No other choice does better. Of all the ways to merge the four values, only
the one that merges everything into a single value respects *and*, *or* and
*not*; the same is true of the three. Every partial collapse is a categorical
error, and not a faithful simplification.

### Where the model collapses

The four values are what is stored. The reductions are operations upon them
(`bin/FieldLogic.py`), and those that are readouts leave the evidence as it
was, so the collapse is of the reading and not of the record.

| In the model | *both* becomes | *neither* becomes | Logic |
| --- | --- | --- | --- |
| `measure` | *neither* | *neither* | Kleene's, with *neither* kept |
| `measure_lp` | *both* | *both* | Priest's Logic of Paradox, with *both* kept |
| `collapse`, `beta` at zero or above | *true* | *true* | Boole's |
| `collapse`, `beta` below zero | *false* | *false* | Boole's |

`collapse` at its default takes a tie, and so the unknown, for *true* where
the example above takes it for *false*. The error is the same with the pole
exchanged, and it is why a denial must reverse `beta` as well as exchange the
lanes: Boole's step does not otherwise respect *not*.

Two settings reduce standing evidence and not only a reading of it.
`hetTolerance` at zero removes shared evidence as it arrives in attention; its
default, one, changes nothing. `collapseEveryOrder` nets the lanes at every
conceptual order; it is set for Basis and not for Erasmus
([Personalities](Personalities.md#personalities-and-their-construction)).
Two minds are proposed that have only one of the two reductions, to call or
not: [Kleene](Personalities.md#personas-boole-kleene-and-nagarjuna), who may measure, and
Boole, who may collapse. Basis may do either, and a third proposed mind,
Nagarjuna, neither.

### Error and coarseness

"Any incorrect logic will collapse the world, but a correct 2-logic will also
do so." A logic can fail the known world in two ways: by **error**, saying
what is not so, or by **coarseness**, having no room for what is. A
two-valued logic may be free of the first and not of the second. Where the
evidence is both or neither, a single yes or no loses something however
carefully it is given. Four values leave room for what is known. They do not
ensure that it is known truly.

The comparison with the two truths is the editor's: a conventional truth
(*saṃvṛti-satya*) may be correct, and Candrakīrti still glosses *saṃvṛti* as
what conceals.

What collapses is one verdict for each question, not the use of yes and no.
Two yes-or-no questions, *is there evidence for?* and *is there evidence
against?*, recover all four values. So does indexing: "pretty from here" and
"ugly from there" may both be plainly true, which is what `.state` provides
([FormalSpec](FormalSpec.md#the-removal-of-obscurations)).

**Local and global collapse.** "Multiple WFF formed by different attention
and causing different collapse can be held side by side, as long as the
system does not collapse from 4-logic to 3 or 2 logic." Each formula is one
look and may give one answer. What holds the formulas keeps four values.
Collapse is harmless in the formula and obscuring in the system.

### Openness is not luminosity

Collapse can raise [luminosity](#luminosity), which measures coherence. What
falls is the total evidence held, $c^+ + c^-$, Belnap's knowledge order:

| Corner | Coverage $(T - F) - \min(T, F)$ | Total evidence |
| --- | --- | --- |
| True | $1$ | $1$ |
| False | $-1$ | $1$ |
| Both | $-1$ | $2$ |
| Neither | $0$ | $0$ |

Sending *both* to *true* takes coverage from $-1$ to $1$ and evidence from 2
to 1. The mind becomes brighter by its own measure while it knows less.
Luminosity should therefore not be read alone as a measure of openness.
`field_luminosity` scores *false* as it does *true*, by the size of the
difference and not its sign, and rises in the same way when *both* is
collapsed to either. It already reports *contradiction* and *neither* beside
the luminosity, and the two masses whose sum is the total evidence. **Not
built:** any use of these to detect a collapse.

The knowledge order has two operations of its own (Belnap 1977; Fitting
1991), by which reports are combined. To **gather** is to accept every
report, the maximum on each lane; to **agree** is to keep what reports share,
the minimum on each lane. Of *true* and *false*, gathering gives *both* and
agreement gives *neither*. So *neither* may be the silence of nothing having
come, or of two things having cancelled, and the value alone does not say
which. A stored relation already gathers, since later evidence merges into its
pair by the maximum on each lane. **Not built:** the two as operators, and a
mark on a cancelled lane that tells it from ignorance (`non` keeps its operand
as a witness, `measure` does not mark what it cancelled).

### The physical world, and the Kochen--Specker theorem

**Position.** The four values serve both a propositional calculus and the
physical world, and the difference is one of constraint: the logics are the
same, "one applied to a propositional calculus and one applied to a
constrained physical system" (Alec, 2026-12-31). In propositions the values
are free, and any may be held of any question. In a quantum system the
answers are coupled: the more settled one question is, the less settled
certain others can be. The coupling, and not the values, is what physics
adds. This is a position taken here and not an established equivalence.

**What supports it.** The Kochen--Specker theorem (1967) shows that for a
quantum system of three or more dimensions, *true* and *false* cannot be
assigned to every yes-or-no question at once, so that exactly one question of
each complete set of exclusive alternatives is true, and each question has
the same value whichever set it is asked in. Two values, held of everything
independently of how it is asked, will not do. The theorem does not forbid an
assignment with gaps: *true* where the answer is certain, *false* where its
denial is, and *neither* elsewhere. Read instead by what is possible, with
*for* meaning that yes could be found and *against* that no could be, the
unsettled questions are *both*. The two corners are one unsettled state, seen
through certainty and through possibility.

**What it does not show.** Four limits:

- The theorem tells against two values. It does not single out four, since
  the reading by certainty uses three.
- It can also be escaped by letting a value depend on the context in which it
  is asked. Bohm's theory keeps definite positions in that way.
- Belnap's connectives do not carry over. Of a spin prepared pointing right,
  *up* is neither and *down* is neither, so Belnap gives *up or down* the
  value neither, while quantum mechanics makes it true. A compound must be
  taken as a further question, coupled to its parts by the physics and not
  computed from them. Anyone who counts the connectives as the logic will
  say that the logics differ.
- One pair of lanes does not hold phase. Spins pointing right and left give
  the same evidence on *up*. They are told apart by a further question, *is
  it right?*, so phase is nothing over and above the answers to enough
  questions, but it is over and above any one of them.

What the state is before it is asked, no asking can show. Of the state itself
all four corners are withheld: not because it is known to be none of them, but
because nothing said of it could be checked. This is not the operation `non`,
which returns *neither* and so still answers with a corner. It is to give no
corner at all. Nāgārjuna makes a like defence of his own method, that he advances no
thesis (*Vigrahavyāvartanī* 29).

The bearing of all this on mood and belief is in [Emotions](Emotions.md).

References: Belnap, N. D. (1977), "A useful four-valued logic", in Dunn and
Epstein (eds.), *Modern Uses of Multiple-Valued Logic*. Birkhoff, G. and von
Neumann, J. (1936), "The logic of quantum mechanics", *Annals of Mathematics*
37. Chomsky, N. (1957), *Syntactic Structures*, The Hague: Mouton. Dunn, J. M.
(1976), "Intuitive semantics for first-degree entailments and 'coupled trees'", *Philosophical Studies* 29. Fitting, M. (1991), "Bilattices
and the semantics of logic programming", *Journal of Logic Programming* 11.
Kalman, J. A. (1958), "Lattices with involution", *Transactions of the AMS*
87. Kochen, S. and Specker, E. (1967), "The problem of hidden variables in
quantum mechanics", *Journal of Mathematics and Mechanics* 17. Nāgārjuna,
*Mūlamadhyamakakārikā*, tr. Garfield, J. L. (1995), *The Fundamental Wisdom
of the Middle Way*, Oxford. Priest, G. (2010), "The logic of the
catuskoti", *Comparative Philosophy* 1(2); (2018), *The Fifth Corner of Four*,
Oxford. Shramko, Y. and Wansing, H. (2005), "Some useful 16-valued logics",
*Journal of Philosophical Logic* 34; (2006), "Hyper-contradictions,
generalized truth values and logics of truth and falsehood", *Journal of
Logic, Language and Information* 15.

## Semantic Summary

| Operator | Type | Role | Behavior on Contradiction |
|----------|------|------|---------------------------|
| Intersection | Binary | Meet, the default | Keeps the lower value; a zero coordinate is silent |
| Union | Binary | Join, the default | Keeps the higher value |
| RadMin | Binary | Radial meet (`kind='radial'`) | Collapses to zero |
| RadMax | Binary | Radial join (`kind='radial'`) | Collapses to zero |
| NOT | Unary | Sign-flipping negation | N/A |
| NON | Unary | Non-affirming negation | N/A |

---

## 8. Cross-references

The level-crossing operations (`lift`, `lower`, `intersection`, `union`),
`Pi`/`Sigma` layer ownership, witness-set / slab-lattice geometry, and the
`Ops.*` namespace inventory are documented elsewhere.

- **`Ops.*` reference**: [Language.md](Language.md).
- **PiLayer / SigmaLayer ownership** (`forwardPi`/`reversePi`/`forwardSigma`/
  `reverseSigma` aliases): [Spaces.md](Spaces.md).
- **Mereological suite** (`part`, `whole`, `equal`, `overlap`, `underlap`,
  `boundary`, `copart`): [Mereology.md](Mereology.md).
- **Tetralemma bivector layout** (TRUE/FALSE/BOTH/NEITHER corners):
  [Spaces.md](Spaces.md) and [Philosophy.md](Philosophy.md).
