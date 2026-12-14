# Mereological operators on codes

Item 1.0 proposal and [executable reference](../bin/CodeMereology.py).
The [examples](../test/test_code_mereology.py) use supplied codes. Production
still has to learn or construct faithful codes and replace the reads in
`StructureRead`, `FieldProjection` and `Extension`. No query here needs a
tree. Construction, retraction and verification can use one.

## What must survive an order change

Within a legal comparison domain let each represented thing have a nonempty
nonnegative structural code. Write x ≤ y for coordinatewise comparison.
Require **both** implications of A part of B ⇔ c(A) ≤ c(B). The forward
implication preserves inclusion. The reverse one reflects it and rules out
invented inclusions. Use the structural coordinates before any normalization
for similarity. Distinct nonnegative vectors of equal Euclidean norm cannot
strictly contain one another. Keep magnitude or another order-bearing code.

Strictly increasing cognition alone cannot guarantee this. The sum of the
coordinates strictly increases when any coordinate grows, but maps (1,0)
and (0,2) to 1 and 2. It creates a part relation between two incomparable
things. Even an injective map on those two inputs can make this mistake.

For a fixed grammar binding and tick, let L map the lower structural basis
into a legal comparison space. Check x ≤ y ⇔ L(x) ≤ L(y). A sufficient
construction is a monotone L with a monotone decoder D satisfying D(L(x)) = x.
Applying D proves reflection. Compositions of these embeddings work across
arbitrarily many orders. If there are multiple paths, require consistent
images on their shared domain. Preserve the grammar's operand roles and
result order. A typed comparison need not raise the represented idea.

There is a second obligation for a genuinely new higher whole W. Its
lower members must be exactly the x satisfying L(x) ≤ c(W). Testing L on
lower pairs alone cannot establish this. For example, use coordinates for
wheel, axle and stone and extend by a fourth coordinate for the car.
Lift by appending zero. The car (1,1,0,1) contains the wheel and axle,
excludes the stone, and differs from the mere union (1,1,0,0).
This extra coordinate identifies structure, never a stored order number.
Resolve order from the seat or typed construction. Keep Sigma similarity
spaces independent and symbols locationless. Withhold an unlicensed
comparison. Recurrence across ticks needs the same checks on each
published revision in either ramification mode.

Rather than assigning one orthogonal bit per constituent, an exact
interval-bound baseline represents each item by dual `[lower_bound,
upper_bound]` bounds on a shared basic feature basis (the same dual-bound
mechanism used by percepts). Coordinatewise interval containment avoids false
inclusions from arbitrary coordinatewise maxima without paying quadratic
orthogonal-bit storage cost. Compression must preserve every required
distinction; test accidental cover cases before replacing the baseline.

Across orders, per-order Sigma spaces remain decoupled (**Option A**): within
each order, structural codes live in `[0, 1]^d` and are updated by an
order-preserving EM placement step (`ConceptPlacement.em_placement_step`) that
moves each vector toward the centroid of its neighborhood (parts, wholes, and
same-order neighbors) while projecting back into the monotone parthood cone
`c(part) <= c(self) <= c(whole)`. For cross-order comparisons,
`CodeMereology.cross_order_codes` decodes any order's concepts downward via
monotone two-channel reverse flow (`Salience.reverse_lanes`) onto the shared
Order-0 / basic-percept basis.

## Operator definitions

Fix one live, type-compatible inventory C at a single revision. Use x and y
for aligned codes. The following masks retain witness identities. Preserve
their occurrence, stream, place and time when returning a field. Missing
operands withhold judgment. An assertion and its counterevidence remain
independent of structural truth.

| Operator | Kind | Code or graph calculation |
| --- | --- | --- |
| part(A,B), whole(A,B) | Code | x ≤ y, respectively y ≤ x (cross-order via `cross_order_codes`) |
| proper part, proper whole | Code | Inclusion in one direction only, reversing operands for whole |
| Structural equivalence / `equal` | Graph operation | Ties nodes in the cognitive graph symmetrically; distinct from coordinatewise code inclusion so references and occurrences stay separate |
| parts(A), wholes(A) | Code | Lower mask P(x) = [z ≤ x for z in C], upper mask H(x) = [x ≤ z for z in C]. Include self for reflexive queries. |
| Immediate parts, immediate wholes | Graph operation | Row and column of direct membership bits indexed by whole then constituent. Keep explicit redundant links. |
| overlap(A,B) | Code | P(x) AND P(y), including self-overlap |
| underlap(A,B) | Code | H(x) AND H(y). Only a represented common whole counts. |
| boundary(A,B) | Graph operation | Select wholes whose direct constituent mask in the graph is exactly the two distinct seats A and B. |
| Structural connectedness | Graph operation | Existence of overlap or a structural boundary, as in [ModelLoop](ModelLoop.md). |
| Grounded connectedness | Graph operation | Overlap or a pair of constituent unit cells at Manhattan distance one in the same spatial domain of dimension at least two. Return the incident seats. |
| Intersection, union of structural supports | Code | Coordinatewise minimum, maximum. These operate in the ambient code lattice. |
| Fusion | Code | Maximum over the family in that lattice. For a represented least upper bound, intersect upper masks and select a witness below every other common upper bound. Withhold if none exists. |
| Relative complement(A,B) | Graph operation | Remove A from B on aligned graph/basic evidence `(for, against)` rather than raw placement codes alone. For Boolean support require A contained in B, then B AND NOT A. |
| Internal, external identity | Graph / Profile | Compare the complete aligned lower, respectively upper, evidence profiles. Preserve the profile's self convention. |
| Isomorphism | Graph / Profile | Intersect the internal and external judgments. |
| Referential identity | Graph operation | Same known reference or agreement of resolved referent profiles. Resolve links on update. Withhold unresolved cycles and missing targets. |

Inclusion alone cannot distinguish a direct bolt–car assertion from the
same transitive relation through an axle. Preserve direct bits, ordered
roles, grounded cells and resolved reference evidence where needed. A
pair of structural vectors alone cannot answer those questions. Pair
comparison costs O(d) at width d. Enumerating N witnesses costs O(Nd)
by direct comparison. Precompute sparse face neighbors for large scenes.

## Degrees and evidence

On a common measured basis use p(x,y) = sum(min(x,y)) / sum(x), with
positive denominator. Treat an empty input as missing. Full degree is
equivalent to inclusion. The degree depends on the chosen measure. An
order embedding can change it, so check degree preservation separately
or measure on the original basis. The older [scalar scores](Mereology.md#the-full-suite)
use p(x,y)p(y,x) for equality, the absolute difference for asymmetry,
and 1 − p(y,x) for copart. Their overlap and underlap indicators have
different semantics from grammar witnesses.

For aligned evidence (for, against), field intersection takes (min,max)
and union takes (max,min). Preserve both poles through the existing
FieldLogic reductions. Identity on known nonempty profiles returns
(1−δ,δ), with δ the largest absolute lane difference bounded by one.
For relative complement write A=(a,r), B=(b,s) per basic constituent.
Withhold the entire result if any a exceeds b. Otherwise return
(max(b−a,min(b,r)), max(s,min(b,a))) as in Extension.

## Limits of monotonicity

Separate growth of a code from the truth of a question about that code.
With fixed factors, nonnegative sums and products are monotone, though
a zero factor can mask all other growth. Adding another factor below one
can reduce a product. A product alone supplies no containment guarantee.

Boolean part is antitone in its first argument and monotone in its second.
Its graded fraction can rise or fall as the first grows. Equalities, exact
two-member boundaries and relative complements can cease to hold as
evidence grows. Keep these as explicit reads of a versioned state.
Strict growth of every answer would contradict the operator definitions.
For cross-order union and intersection also check preservation of joins
and meets. Monotone embeddings alone need not preserve either.
