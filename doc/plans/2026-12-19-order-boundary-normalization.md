# Normalization between conceptual orders

## Scope

Apply to the sparse single-pump path with local learning and
`columnNormalizedSigmaPi` enabled. Keep the XML defaults unchanged.
The [direct conjunction execution](../Testing.md#eight-input-sparse-graph-and-direct-conjunctions)
defines the inputs and the [column budget](2026-12-18-pre-gpu-lock-cleanup.md)
defines the published weights.

## Semantics

Mereological comparisons use the stored concept vectors on a common
basis. This operation changes neither those vectors nor the structural
edges or their witnesses. Pi reads order k and produces symbol
activations at order k. Sigma alone raises order. No symbol codebook
or additional membership tensor is needed. A comparison made on a
normalized activation field instead of the underlying concept vectors
has no such inclusion guarantee.

For each lane and reading, let P be the nonnegative pair of evidence
lanes for every current symbol, after candidate blending and clearing
replaced principals. Sum over symbols and both poles only. If the
sum m is at most one, the divisor d is one. Otherwise d is m times
the existing floating-point headroom factor (1 + 4 eps). This cap
leaves weak evidence unchanged. The extra aggregate reading gets its
own divisor. No division by the number of readings, lanes or active
connections enters this budget.

The signed Sigma projection S routes negative edges to the opposite
pole and adds nonnegative contributions. Both poles share d, so

    S(P / d) + D(previous, bias) = S(P) / d + D(previous, bias).

D is the projection of the delay and bias columns. Leave D outside
the division. The budget bounds the current contribution only. It
does not bound the sum with arbitrary external inputs. Do not push
the division across an activation function or across a lane-dependent
selection. The per-column unused edge mass is a different quantity,
computed when publishing the weights.

## Execution and learning

1. Leave P in its existing symbol page. Reduce it to one scale per
   lane and reading. Perform Sigma in FP32 outside autocast and scale
   the smaller result before adding D.
2. Preserve the local input sample mean(P / d), never mean(P) / mean(d).
   Use a weighted reduction over readings. Exclude the final aggregate
   from both input and output learning means when it exists.
3. Store only the normalized aggregate slice and its full projected
   sums for reverse. A later attention edit recomputes the normalized
   aggregate and applies the difference to those sums. No second
   training sample is taken. Pi's own log-chart learning is unchanged.
4. Leave the non-normalized path and the legacy custom backward alone.
   Moving a scale through that backward requires a separate derivation.

## Acceptance

Compare to explicit pre-division with mixed silent, weak, saturated and
disputed readings, signed weights, candidate replacement, masked seats,
delay and bias. Check inputs, held state, reverse updates and learning
means on CPU and through full-graph capture. Real arithmetic gives the
identity above. Different floating-point rounding may affect later
operator choices, so also check reconstruction and completed words.

On ArborStudio use B=48 S=4 BF16 Inductor, the same corpus and revision
of the benchmark, one warmup and three measured bricks. Reject new
steady graphs. Compare independent timing runs, report words/s and
sampled driver memory, and run the packet and solve audits separately.

## Placement and structural queries

With activation placement enabled, Pi distinguishes conjunctions in one
order using weighted log membership, including explicit absence masks.
For each reading the divisor is at least one and covers the combined
positive and negative symbol mass. Weak responses stay weak. Each
established signed Sigma edge has magnitude at most one. If an ant
supports both insect and animal, the two edges can each be one. A
candidate instead shares one unit of incoming absolute weight over its
current symbol inputs. Bias and delayed columns retain their own budgets.

Three quantities serve different purposes.

* The paired partition bounds current evidence at **each** parent.
  Adding an active alternative can reduce a symbol's share. There is no
  global monotonicity guarantee for observed activations.
* For attraction, divide each parent's positive edges by its total
  absolute incoming weight on the occupied source seats. Two co-active
  children attract in proportion to their observed strengths, the
  product of their membership shares and the parent's current positive
  response. Dissimilarity of normalized Pi profiles supplies the
  opposing force, scaled by the number of occupied seats.
* Bound each aggregate displacement to unit norm before multiplying by
  the placement rate. For an existing coordinate inclusion the two
  endpoints stay on their respective sides of their old midpoint.
  For an inversion, move toward the midpoint within the other feasible
  bounds. Conflicting constraints can still require multiple updates.

A taxonomy edge supplies membership evidence. It does not establish
that an insect physically constitutes an animal. Structural `part(a,b)`
checks coordinatewise inclusion in one chart at one revision. For a
cross-order query, expose the higher operand's extension on the lower
basis before comparing. For example, an ant can belong to two overlapping
extensions without either extension including the other. Projection can
also erase distinctions. A child and a unary parent that decode to the
same support pass both comparisons even when only one was intended.

The [order transfer exercise](../Testing.md#placement-replay-and-order-transfer)
scores both directions against independently specified sets. Use its
published-inventory audit before relying on learned visualization as a
structural projection.
