# One Sigma/Pi architecture for cognition and prediction

**Item 1.0 proposal, 2026-12-17.** Use one mathematical operator and one
learning and consolidation protocol for every Sigma and Pi. Each layer
owns its own weights. A receptive field changes which edges exist and how
we evaluate them. It must never select a different inverse algorithm.

This extends [single-pump cognition](2026-12-16-single-pump-cognition.md).
It describes work to do after `be83a35d0`. It changes no XML defaults.

## What remains today

On ArborStudio MPS bf16 eager, a warmup followed by one measured
`math_chain` training brick at S=1 B=8, seed 1, gave these call counts.
The scope was the whole training batch, including work after the break.

| Measured path | Direct linear solves | Iterative least-squares calls | Legacy SVD factorizations |
|---|---:|---:|---:|
| Default development XML | 0 | 106 | 1 |
| Single pump with sparse graph | 0 | 2 | 1 |

The sparse run used the new operator for 488 conceptual Sigma and 428
field Pi forward calls. It also made 265 separate predictor stack calls.
The two remaining iterative calls were alternatives computed for **one**
order-zero reconstruction. Both ran before the packet. The old sparse Pi
cache then factored a 416 × 416 matrix on CPU during admission after the
brick. A [clean transfer census](../Testing.md#device-factors-and-receptive-fields)
alone cannot detect either problem.

* [SparseGraph.prepared](../../bin/SparseGraph.py) installs the new banks
  on order zero, conceptual orders and field products only when enabled.
* [FieldReverse](../../bin/FieldReverse.py) reaches
  [Salience.rows_asked](../../bin/Salience.py), then
  `SparseSigma4.back_presence` and `_complete_inverse`. The latter
  evaluates two CGLS variants before selecting one by device mask.
* [ConceptStore.admit_pending](../../bin/Layers.py) still reaches
  `SparsePi4.consolidate_svd`. [SigmaPi4](../../bin/SigmaPi4.py) also
  uses independent Householder Sigma factors and free Pi weights in
  predictors. Calling `Pi4.reverse` on those weights can run CGLS.

## Shared operator contract

Give [SparseGraph.Operator](../../bin/SparseGraph.py) a common home that
both graph and predictor layers can import. A layer specifies its source
and destination axes, chart, admissible support, rank and optional held
columns. Batch, position and evidence axes are never matrix indices.
Sigma and Pi may share a bank when their axes coincide. Tag the rows by
chart and transform the appropriate inputs before the contraction.
Do not duplicate the layer hierarchy by consumer or storage layout.

| Operation | Responsibility |
|---|---|
| `forward(x, rows)` | Read the specified destination rows from the current immutable weight version. Save matched local observations only for live commands. |
| `reverse(y, held, columns)` | Use that version's inverse, subtract known contributions when present, and return the requested input columns. |
| `observe(x, y, target, live)` | Accumulate detached sufficient statistics for local learning. Checkpoint replay cannot contribute a second observation. |
| `consolidate()` | After a sound break, update factors, enforce support, adopt eligible rows and publish one coherent next version. |

Use a thin factorization per compatible order or bank. Start at full thin
rank for migration. A reduced rank is a separately measured compression
decision. Use fp32 for factors, reciprocals and statistics even when the
graph uses bf16.

```text
W = U diag(s) Vᵀ                 M = V diag(s⁺) Uᵀ
cut = max(max(s) × 2⁻¹², 2⁻²⁰)
s⁺ᵢ = 1 / sᵢ if sᵢ > cut, else 0
```

Forward and reverse use the same paired contraction. For A equal to W or
M, split the **coefficients** once per version or at use time.

```text
P = max(A, 0)                    N = max(−A, 0)
out.for     = P @ in.for + N @ in.against
out.against = N @ in.for + P @ in.against
```

Split the effective coefficients after composition of the factors.
Splitting U and V separately changes disputed evidence. A signed edge
swaps the two channels when negative. Never collapse them to a net
scalar for execution. Four independent learned polarity blocks disappear.

**Sigma** uses this linear map in its preactivation chart. Remove a
known bias and undo the declared output nonlinearity before reverse.
**Pi** uses the same map on log memberships and exponentiates on exit.
Keep the existing zero masks, mandatory factors, initial exponent mass
and empty-row semantics explicit. A negative route exchanges poles.
It does not introduce a negative membership exponent. Handle zero before
taking logs and test both the absorbing and absent-input cases.

**Meaning of inverse.** In the linear chart the net evidence maps by W
and returns by M. MW is a projection onto the retained right singular
subspace. Exact net recovery applies there, within numerical precision.
The two original evidence magnitudes need not return individually.
The split inverse is not the pseudoinverse of a separately expanded
two-pole matrix. Test disputed values on connected routes in both
directions and compare Pi in its log chart before clipping.

## Conditional reconstruction and the last two solves

Partition source columns into held H and free F. Remove the **paired**
forward contribution of the known delayed inputs from the target in
the same chart. Apply the split inverse of W restricted to F to the
residual. Restore known inputs unchanged when the caller requests the
whole state. Precompute the free factors at publication for structural
delay layouts. Never build them per occurrence.

Distinguish a requested output slice from a constraint on the inverse.
Selecting columns of M after a full reconstruction is valid for a
slice. It generally fails when other inputs are fixed. Likewise, a
filtered observation is different from a measured zero. Give structural
restrictions their own versioned view of the same operator. For genuinely
dynamic support, establish which columns are unknown and validate the
restricted map against a small reference before switching that caller.
Do not silently substitute a transpose, a masked full inverse or an
iterative fallback. Keep an unmigrated caller visible in the audit.

Move final reconstruction to the same order-zero reverse used in the
pump. Preserve the scalar presence consumer's shape and meaning with an
explicit readout **after** paired reconstruction. Test the readout with
opposing evidence, delayed columns, repeated addresses, unobserved rows
and empty support. Do not add a second descent or a separate solver for
the sentence loss. Preserve the PS → CS → SS ascent and SS → CS → PS
reverse through [GraphPump](../../bin/GraphPump.py).

## Receptive fields are a storage specialization

Use a dense implementation for ordinary predictors. A cognitive subclass
may override edge enumeration, gather-dot, support projection and seat
management. Both implementations inherit the chart, polarity, inverse,
credit and version rules. Prefer one cognitive bank with two row ranges.

* **Promoted rows** store up to K child indices and signed values per
  row, initially K = 16. Mask padding, keep stable concept identities
  and gather only those children. Preserve legal bias and delay columns.
* **Candidates** form a small dense pool over legal inputs. During a
  successful consolidation, shrink coefficients outside the strongest K
  by `candidateShrink` times that row's peak magnitude, initially 0.01.
  Zero disables shrinkage. Reject empty or inactive candidates. Require
  two consecutive active breaks with the same support of at most K.
* **Adoption** transfers addresses and coefficients into a free seat,
  jointly for linked Sigma and Pi rows. Refresh the affected factors,
  remap references atomically and reset the recycled candidate's statistics
  and optimizer state. If the reserve is full, leave the candidate live.
  Test beyond the current eight-seat reserve before scaling it up.

A joint map with overlapping children needs a joint inverse. Computing
two independent bank inverses and adding them is generally wrong.
Project support changes back into a consistent factorization before
publication. Verify that gathered rows reconstruct the same W the inverse
uses. A sparse W can have a dense M. Cache only affordable maps and
tile the effective inverse coefficients for requested rows otherwise.
Measure peak temporary storage as the promoted population grows.

## Learning, consolidation and compatibility

Keep one writer per parameter. Preserve [inverse learning](../../bin/InverseLearning.py)
for matched local targets and Bellman credit for discrete choices.
Do not introduce a second chooser tape or move the local boundary cut
into the Bellman recurrence. Ordinary optimizer ownership outside the
converted operators is unchanged.

Accumulate matched statistics on device during the brick. At a successful
break, update the two frames by Oja/Sanger steps and the singular gains
by diagonal regression. Retract near-orthogonal frames with two steps of
`Q ← 0.5 Q (3I − QᵀQ)`. Record orthogonality, retained rank and
reconstruction residuals. Use bounded device initialization or repair
when support changes invalidate a frame. Do not refactor a full matrix
on every pump or rebuild a legacy CPU SVD cache in `End`. A failed
packet discards all staged statistics, promotions and updates.

Persist factors, edge addresses, live seats, candidate history and
version metadata. Rebuild derived views after loading. During checkpoint
migration, compare the effective old and new operators. Arbitrary old
pole blocks, independent lane exponents and nonnegative LDU maps may
not admit one signed paired representation. Reject unsupported exact
conversions or explicitly label and evaluate an approximate migration.
Never report a lossy conversion as checkpoint parity.

## Delivery order and exit gates

1. **Instrument first.** Add an audit around the full training batch
   through optimizer, admission and `End`. Label pre-packet, packet,
   post-packet and outside-brick calls. Count native ATen events and
   Python iterative entry points, including imported aliases. Calibrate
   with a deliberate solve outside the measured scope.
2. **Close the percept reverse gap.** Replace both branches of
   `_complete_inverse` on the production path. Compare forward lanes,
   conditional reconstruction, gradients, loss and selected actions.
3. **Retire duplicate consolidation.** Migrate sparse Pi, Sigma,
   named-symbol and filtered percept reads. Remove unused LDU tables
   and cache builders once all their readers use the new contract.
4. **Migrate predictors.** Inventory every Sigma/Pi constructor and
   reverse consumer, including Attention, look, motor, grammar and
   expectation. Exercise multi-layer predictors and both boundary-cut
   settings. Verify parameter ownership, checkpoint reload and learning.
5. **Remove the parallel architecture.** Require both default XML and
   the current sparse configuration to reach the common implementation.
   Retire redundant selectors only after compatibility review. Keep
   reference solvers confined to offline tests.

**The exit gate is conjunctive.** Require zero production direct,
triangular and iterative solves, least squares, explicit inversions,
library pseudoinverses and runtime SVD decompositions throughout the
batch. Include CGLS, `unit_solve`, legacy cache rebuilds and CPU fallback.
A reciprocal multiplication using maintained factors is permitted.
Report unrelated solver sites separately and resolve any exercised by
the training batch before claiming it is solve-free.

Run [operator tests](../../test/test_sparse_graph.py), [pump tests](../../test/test_single_pump.py),
[credit tests](../../test/test_viterbi_sigmapi.py) and [boundary tests](../../test/test_brick_host_boundary.py).
Add dense versus indexed equivalence, rank loss, disputed evidence,
monotonicity, repeated adoption, rollback and checkpoint migration tests.
Use offline reference algebra for small cases. Preserve existing
tolerances and avoid fixed seeds in pytest.

On ArborStudio, run the [native census](../../test/probe_brick_host_boundary.py)
and [pump benchmark](../../test/bench_tree_pump.py) at S=1 B=8 and
S=4/10 B=8 with enough capacity to admit all sentences. Compare eager
and Inductor separately. Require 0 / 1 / 0 reads, zero steady recompiles
and driver peak below 10.66 GiB. Record solver counts, active versus
scheduled work, forward, backward and consolidation time, sentences/s,
words/s, reconstruction and held-out learning in [Testing](../Testing.md).
The Item 1.0 target remains at least 10 sentences/s. Passing the solver
audit alone does not establish speed or learning quality.
