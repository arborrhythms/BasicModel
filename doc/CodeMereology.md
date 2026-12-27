# Mereological operators on codes

Item 1.0 algebra on aligned `[0, 1]^d` codes ([CodeMereology.py](../bin/CodeMereology.py), [tests](../test/test_code_mereology.py)). Queries operate on aligned vectors at a single revision without tree walks; construction, retraction, and verification still use the cognitive graph (`StructureRead`, `FieldProjection`, `Extension`).

The [reference algebra](../bin/CodeMereology.py) defines comparison on a
common structural basis. [Production projection](../bin/CodeProjection.py)
uses the model's sparse, typed Sigma and Pi coordinates. A dense vector
used for similarity may still name several different structures. No result
here establishes that the learned similarity vectors alone embed parthood.

## Production reads

* A Sigma row supplies signed direct memberships. The corresponding Pi
  entries specify the contributing seats, exponents and lane selections.
  [StructureRead](../bin/StructureRead.py) indexes these coordinates in
  both directions. It returns the original weight, sign, and word evidence
  without constructing a spread graph.
* [FieldProjection](../bin/FieldProjection.py) and [Extension](../bin/Extension.py)
  read one packed block per occupied Sigma order. Upward projection forms
  Pi products and combines them with live Sigma weights. It can therefore
  distinguish a jointly presented pair from two independent requests.
  A grammar restriction excludes bias and previous-tick evidence. Ordinary
  cognition may use both. Downward projection routes the two poles through
  the signed coefficients and Pi lane selections. Reconstruction can limit
  a request by observed evidence or choose the strongest case. Compound
  staging uses the same direct and inherited membership reads.
* Grammar composition and generation retain ordered operands. Overlap,
  underlap, complement and profile identity use the aligned fields.
  [ReferentCodes](../bin/ReferentCodes.py) resolves changed aliases on
  mutation and rebuilds them from the original checkpoint ties. A cycle
  without a terminal withholds evidence. An alias of a higher-order target
  includes the target in both profiles.
* Named boundary queries inspect immediate positive memberships when a
  common definition exists. A third distinct member rules that whole out.
  Unstructured points retain geometric boundary scoring. Grounded
  connectedness continues to use registered cells.
* The coordinate cache tracks seating, order-layer topology, symbol
  revisions, the requested inventory and device. It contains no learned
  weights or activation history. Repacking after changes costs time.
  Whole profiles depend on the number of populated orders and entries.
  The implementation makes no constant-time claim.
* Nonzero fractional exponents below one have a singular derivative at an
  absent factor. The live projection uses zero credit at this endpoint.
  A unit exponent retains its ordinary derivative. Tied maxima distribute
  gradients among the competing offers in one order. The former repeated
  closure could revisit the same tie and redistribute credit again.

### Scope

The tree still determines **which** operation applies to which operands.
Syntax validation on recall, admitting an assertion in Sleep, staging
bounded candidate sets and explaining an explicit LTM1 proof still use
structural records. In particular, `isPart` asks what was asserted, and
may return a bounded path including the source assertions. The geometric
`part` calculation cannot supply that provenance. Typed definition
selection separately projects the symbolic incidence table over a bounded
horizon. It does not use a learned similarity threshold as a proof.
Under Alec's 2026-12-15 ruling on *knowing vs. hearing*, Sleep and explicit
teaching train concept codes from the graph so codes determine parthood:
`ThoughtFaces.part` bounds `support_true` by geometric containment even when a
direct LTM relation exists, whereas `query()`, `recall()`, and `isPart` report
whether LTM has *heard* an assertion and return raw stored testimony.

[Projection tests](../test/test_code_projection_parity.py) compare live
witnesses and their generation with the previous definition reader on
signed, mixed-order examples. [Direct membership](../test/test_direct_membership_codes.py)
and [reference tests](../test/test_referent_codes.py) exercise write, removal
and reload. [Finite examples](../test/test_code_mereology.py) check the
mathematical requirements below independently of the learned model.

## Order preservation and cross-order decoding

Within one comparison domain, each live item carries a nonempty nonnegative code in `[0, 1]^d` (unnormalized — distinct equal-norm vectors cannot strictly contain one another). Require both directions of:

    A part of B  ⇔  c(A) ≤ c(B)   (coordinatewise)

- **Why strict scalar growth fails:** Coordinate sums map `(1, 0)` and `(0, 2)` to `1 < 2`, inventing false containment.
- **No one-orthogonal-bit-per-constituent baseline:** Like percepts, an exact domain represents items using dual `[lower_bound, upper_bound]` interval bounds on a shared basic feature basis, preventing false coordinatewise inclusions without quadratic bit storage.
- **Option A (decoupled per-order Σ + downward decoding):** Per-order Σ similarity spaces stay independent and symbols stay locationless. Within each order, `ConceptPlacement.em_placement_step` pulls codes toward part/whole neighborhood centroids while projecting onto the feasibility box `c(part) ≤ c(self) ≤ c(whole)`. Across orders, `CodeMereology.cross_order_codes` decodes any order's concepts downward via monotone two-channel reverse flow (`Salience.reverse_lanes`) onto the common Order-0 / basic-percept basis before comparison.
- **Genuine higher wholes:** A composite `W` extends the basis or activates only its represented members (`L(x) ≤ c(W)`), distinguishing `car` from an unseated union. Extra coordinates identify structure, never a stored order number. Withhold unlicensed cross-domain comparisons.

## Operator definitions

Fix one aligned inventory C at a single revision (`x`, `y` are aligned codes). Witness masks retain occurrence, stream, place, and time. Missing operands withhold judgment; for/against evidence stays independent of structural inclusion.

Code-only containment cannot distinguish a direct link from a transitive path, ordered operand roles, grounded spatial cells, `equal`, `boundary`, or `complement`; keep those as graph operations on versioned state.

| Operator | Kind | Code or graph calculation |
| --- | --- | --- |
| `part(A,B)`, `whole(A,B)` | Code | `x ≤ y`, respectively `y ≤ x` (cross-order via `cross_order_codes`) |
| `proper_part`, `proper_whole` | Code | Asymmetric containment in one direction |
| `equal` / structural equivalence | Graph operation | Ties nodes symmetrically in the cognitive graph without merging distinct references or raw placement codes |
| `parts(A)`, `wholes(A)` | Code | `P(x) = [z ≤ x for z in C]`, `H(x) = [x ≤ z for z in C]` (reflexive) |
| Immediate parts / wholes | Graph operation | Direct membership row/column keeping explicit redundant links |
| `overlap(A,B)` | Code | `P(x) & P(y)` |
| `underlap(A,B)` | Code | `H(x) & H(y)` (represented common wholes only) |
| `boundary(A,B)` | Graph operation | Represented wholes whose direct constituent mask is `{A, B}` (`A ≠ B`) |
| Structural / grounded connectedness | Graph operation | `overlap` or `boundary`, or adjacent unit spatial cells (`dim ≥ 2`) in the same spatial domain |
| `intersection`, `union` | Code | Coordinatewise `min`, `max` in the ambient code lattice |
| `fusion` | Code | Family coordinatewise `max` (represented LUB via `underlap` minimal witness; withhold if absent) |
| `complement(A,B)` | Graph operation | On aligned basic `(for, against)` graph evidence: withhold if any `xp > yp`; otherwise retain `(max((yp - xp).relu(), min(yp, xn)), max(yn, min(yp, xp)))` |
| `internalIdentity`, `externalIdentity` | Graph / Profile | Compare complete aligned lower/upper evidence profiles |
| Isomorphism | Graph / Profile | Intersection of internal and external identity |
| `referentialIdentity` | Graph operation | Shared reference or agreement of resolved referent profiles (withhold unresolved cycles/missing targets) |

## Degrees, evidence, and monotonicity

On a common measured basis, `degree(x, y) = sum(min(x, y)) / sum(x)` (equivalent to full containment at `1.0`, `copart(x, y) = 1 - degree(y, x)`; see [scalar scores](Mereology.md#the-full-suite)). For two-lane evidence `(for, against)`, lattice `intersection` takes `(min, max)`, `union` takes `(max, min)`, and `identity` returns `(1 - δ, δ)` (`δ = max_abs_diff.clamp_max(1)`).

Growth of a code (`x ≤ x'`) is monotone for non-negative sums/products without new sub-unit factors, whereas **truth answers are non-monotone**: `part(A, B)` is antitone in `A` and monotone in `B`, and `equal`, `boundary`, and `complement` can cease to hold as new evidence arrives. Check join/meet preservation separately across orders.

### Structural query API

For a verified comparison domain, publish `CodeDomain.snapshot(owner, rows)`
once per revision. Pass the resulting domain to `Extension.restrict` for
`part`, `whole`, `overlap` or `underlap`. `StructureRead.structural_witnesses`
returns Boolean masks. `FieldProjection.structural_projection` carries each
occurrence's two evidence lanes to its witnesses by maximum. Publication
takes native coordinates and decodes mixed orders on a common basis.
Replace the snapshot after updates, compaction or reload.

The caller must verify order reflection before publishing. Shape and range
checks alone cannot detect a false inclusion or two distinct nodes with
identical support. The weighted graph API still handles direct entries,
signed coefficients, delayed terms, and products of operands. A Boolean
mask cannot reconstruct the magnitude of a learned edge. The ordinary
weighted projection remains in use until those semantics can be preserved.

## Balanced $O(1/n)$ Mereological Placement Force ($\Sigma$ Pull vs. $\Pi$ Push)

### Previous force law (`bin/ConceptPlacement.py::_motion`)

For any pair of symbols $(i, j)$ at the same order with unit directions
$\mathbf{d}_i, \mathbf{d}_j \in [0, 1]^d$, co-activation
$C_{ij} = (\mathbf{W}^\top \mathbf{W})_{ij} \ge 0$, and $n$ active symbols at
that order:

$$\mathbf{F}_{ij} = C_{ij} \left(\underbrace{S_{ij}}_{\Sigma\text{ pull } \ge 0} - \underbrace{\frac{1 - P_{ij}}{n}}_{\Pi\text{ push } \ge 0}\right) (\mathbf{d}_j - \mathbf{d}_i)$$

where $S_{ij} = (\text{parents}^\top \text{parents})_{ij}$ is positive parent
$\Sigma$ co-membership and $P_{ij} = (\text{products}\,\text{products}^\top)_{ij}$
is the cosine similarity of their $\Pi$ receptive fields.

The previous implementation had two structural asymmetries:
1. **Scale mismatch ($O(1)$ vs. $O(1/n)$):** $S_{ij}$ is independent of
   inventory size $n$, while $\Pi$ repulsion $(1 - P_{ij})/n$ shrinks as
   $1/n$ (at $n = 64$, max repulsion is $0.0156$; at $n = 512$, $0.002$). As
   $n$ grows, even a weak shared $\Sigma$ parent overwhelms $\Pi$ repulsion.
2. **Normalization mismatch (`L1` vs. `L2`):** `products` ($\Pi$) is row-L2
   normalized ($P_{ij} \in [0, 1]$ cosine similarity), whereas `parents`
   ($\Sigma$) is row-L1 normalized ($S_{ij} = 1/k^2$ for $k$ equal siblings —
   at most $0.25$ for $k = 2$, $0.0625$ for $k = 4$).

### Implemented balanced $O(1/n)$ potential on $S^{d-1}_+$

The implementation puts both $\Sigma$ pull and $\Pi$ push on the same $1/n$ mean-field scale and
the same $[0, 1]$ cosine normalization — $S_{ij} = \cos(\text{wholes}_i,
\text{wholes}_j) \in [0, 1]$ via column-L2 on `parents`, matching
$P_{ij} = \cos(\text{parts}_i, \text{parts}_j) \in [0, 1]$ via row-L2 on
`products`:

$$\mathbf{F}_{ij} = \frac{C_{ij}}{n}\,(S_{ij} + P_{ij} - 1)\,(\mathbf{d}_j - \mathbf{d}_i), \qquad E = \frac{1}{2n}\sum_{i,j} C_{ij}\,(S_{ij} + P_{ij} - 1)\,\|\mathbf{d}_i - \mathbf{d}_j\|^2$$

### Why $O(1/n)$ on both (not $O(1)$)

- **Identical equilibrium geometry:** The phase boundary $S_{ij} + P_{ij} = 1$
  is independent of $n$ in both scalings, so the distribution of concepts over
  $S^{d-1}_+$ is governed purely by the graph's $\Sigma$ and $\Pi$ overlaps.
- **Scale-invariant step size:** Each concept sums forces over all $n$ symbols
  ($\Delta \mathbf{d}_i = \sum_{j=1}^n \mathbf{F}_{ij}$). Under $O(1/n)$,
  $\frac{1}{n}\sum_j \cdots$ stays $O(1)$ from an infant model ($n = 16$) to
  FineWeb ($n = 8{,}162$) with a single fixed `placementRate`. Under $O(1)$,
  $O(n)$ repulsive pairs cause step magnitudes to grow as $O(n)$ and overshoot
  at large vocabularies.

### Static regimes

| Overlap regime | $S_{ij}$ ($\Sigma$) | $P_{ij}$ ($\Pi$) | $S_{ij} + P_{ij} - 1$ | Equilibrium effect on $S^{d-1}_+$ |
| :--- | :---: | :---: | :---: | :--- |
| Zero overlap (unrelated) | $0$ | $0$ | $-1$ | Full repulsion → even global spread (well-distributed) |
| Single-axis overlap | $1$ (or $0$) | $0$ (or $1$) | $0$ | Neutral → stays distinct without collapsing or flying apart |
| Dual overlap above the balance boundary | $> 0$ | $> 0$ | $S_{ij} + P_{ij} - 1 > 0$ | Attraction proportional to total mereological overlap (well-ordered) |
| Clone symbols | $\ge 0$ | $1$ | $\ge 0$ | Zero $\Pi$ repulsion ($1 - P_{ij} = 0$); clone separation in weight space belongs to $\Sigma$ column symmetry breaking, not position-space $\Pi$ push |
