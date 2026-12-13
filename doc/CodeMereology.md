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

A finite exact baseline assigns one bit to each represented constituent,
including self, and records the lower set. Inclusion follows by transitivity
and reflects because A witnesses its own membership. Use typed blocks for
independent domains. This gives a test oracle and a potentially quadratic
storage cost. Compression must preserve every required distinction. A
coordinatewise maximum of arbitrary learned member codes can accidentally
cover a third thing. Test that case before replacing the baseline.

## Operator definitions

Fix one live, type-compatible inventory C at a single revision. Use x and y
for aligned codes. The following masks retain witness identities. Preserve
their occurrence, stream, place and time when returning a field. Missing
operands withhold judgment. An assertion and its counterevidence remain
independent of structural truth.

| Operator | Code calculation |
| --- | --- |
| part(A,B), whole(A,B) | x ≤ y, respectively y ≤ x |
| proper part, proper whole | Inclusion in one direction only, reversing operands for whole |
| Structural equivalence | Both inclusions. Does not merge references or occurrences. |
| parts(A), wholes(A) | Lower mask P(x) = [z ≤ x for z in C], upper mask H(x) = [x ≤ z for z in C]. Include self for reflexive queries. |
| Immediate parts, immediate wholes | Row and column of direct membership bits indexed by whole then constituent. Keep explicit redundant links. |
| overlap(A,B) | P(x) AND P(y), including self-overlap |
| underlap(A,B) | H(x) AND H(y). Only a represented common whole counts. |
| boundary(A,B) | Select wholes whose direct constituent mask is exactly the two distinct seats A and B. |
| Structural connectedness | Existence of overlap or a structural boundary, as in [ModelLoop](ModelLoop.md). |
| Grounded connectedness | Overlap or a pair of constituent unit cells at Manhattan distance one in the same spatial domain of dimension at least two. Return the incident seats. |
| Intersection, union of structural supports | Coordinatewise minimum, maximum. These operate in the ambient code lattice. |
| Fusion | Maximum over the family in that lattice. For a represented least upper bound, intersect upper masks and select a witness below every other common upper bound. Withhold if none exists. |
| Relative complement(A,B) | Remove A from B on basic constituents only. For Boolean support require A contained in B, then B AND NOT A. |
| Internal, external identity | Compare the complete aligned lower, respectively upper, evidence profiles. Preserve the profile's self convention. |
| Isomorphism | Intersect the internal and external judgments. |
| Referential identity | Same known reference or agreement of resolved referent profiles. Resolve links on update. Withhold unresolved cycles and missing targets. |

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
