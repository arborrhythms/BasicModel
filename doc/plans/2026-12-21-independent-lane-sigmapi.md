# Independent per-lane nonnegative DNF Sigma/Pi weights

**Decision (Alec, 2026-12-21).** Turn on independent per-lane nonnegative weights
to retire pole equivariance (`SigmaPiOperator.paired` pole-mirroring) and
evaluate the effect on negation and the tetralemma.

## Motivation

Today `SigmaPiOperator.paired` encodes both `for` and `against` with one signed
`[M, K]` matrix `W`:

- `y_for = W⁺ x_for + W⁻ x_against`
- `y_against = W⁺ x_against + W⁻ x_for`

Reusing the same signed matrix on both lanes makes `Pi4` pole-equivariant, so
any signed readout is forced to be an odd function `f(-x) = -f(x)`. Even XOR
(`f(-1, -1) = f(+1, +1) = -1`) becomes identically zero without an external
symmetry-breaking cue or `tanh`. In addition, `Pi4` with weights `(+1, +1)`
computes `¬A ∧ ¬B` (NOR) on its `against` lane rather than De Morgan's
`¬A ∨ ¬B`, and `fish⁺ → bird⁻` forces `fish⁻ → bird⁺` (the Raven Paradox).

## Mathematical form (nonnegative DNF pair)

Inputs and outputs remain two-lane tetralemma evidence pairs `(for, against)`
in `[0, 1]²`: `neither (0, 0)`, `for (1, 0)`, `against (0, 1)`, `both (1, 1)`.

Inside a fused `SigmaPi4Layer`:

- **`Pi4` (`out_lanes=1`, shape `[P, 2K]`, nonnegative exponents):** reads all
  `2K` input literals `(x₁⁺, x₁⁻, …, x_K⁺, x_K⁻)` in the logarithmic chart and
  emits `P` unsigned conjunctions `p ∈ [0, 1]^P` (with divisive normalization
  `partition(p)` and optional reversible `DividingNeuron` gain).
- **`Sigma4` (`in_lanes=1`, shape `[2M, P]`, nonnegative weights):** maps those
  `P` conjunctions independently onto the `2M` output lanes
  `(y₁⁺, y₁⁻, …, y_M⁺, y_M⁻)`, normalized across all `2M` lanes together
  (`d = b + ∑(y⁺ + y⁻)`) so `both (1, 1)` remains bounded and reversible.

Outside a fused `SigmaPi4Layer`, standalone `Pi4` (`out_lanes=2`, `[2P, 2K]`)
and standalone `Sigma4` (`in_lanes=2`, `[2M, 2K]`) use independent nonnegative
`[2·out, 2·in]` matrices.

- **Parameter count:** `2PK + 2MP` per fused stage (`2×` signed `paired`, not
  `4×`), with one nonnegative GEMM per layer and no `.flip(-1)` or `w⁺/w⁻`
  sign splitting.
- **Reverse traversal:** `Sigma4.reverse` inverts the `[2M, P]` nonnegative
  operator (`Operator(..., nonneg=True)`) back to `[P]`, and `Pi4.reverse`
  inverts `[P, 2K]` in the log chart back to the `2K` literal lanes
  `[..., 2, K]`.
- **De Morgan and 1-stage XOR:** `C⁺ = A⁺ · B⁺` with `C⁻ = A⁻ + B⁻` (two
  1-literal products summed into `C⁻`), and `XOR⁺ = A⁺B⁻ + A⁻B⁺` with
  `XOR⁻ = A⁺B⁺ + A⁻B⁻` — with no `tanh` and no constant `(1, 0)` input wire.

## Local inverse learning step scaling (`InverseLearning.py`)

Under divisive normalization each `Pi4` product activation is `~1/P`, shrinking
raw Hebbian/inverse updates by `~d`. In `InverseSigmaPiStackTrainer`:

- Normalize the local `Sigma` weight update by input energy
  `((p ** 2).sum(-1).mean()).clamp_min(1e-4)` (NLMS / exact rank-1 inverse
  scaling).
- Remove redundant `1 / sqrt(readout_gain)` damping when normalized so
  `SigmaPi4Stack` learns XOR in well under 300 steps without autograd or
  `tanh`.
- Keep `Sigma` weights nonnegative (project/clamp after update or use a
  nonnegative parameterization matching `Operator(..., nonneg=True)`).

## Phased rollout

1. **Phase 1 (turn on now):** Dense `Pi4`, `Sigma4`, `SigmaPi4Layer`,
   `SigmaPi4Stack`, and `InverseSigmaPiStackTrainer` (`bin/SigmaPi4.py`,
   `bin/InverseLearning.py`, `bin/SigmaPiOperator.py`). Update legacy
   `state_dict` checks loudly where shapes change (`[nOutput, nInput]` →
   `[2*nOutput, nInput]` / `[1, 2*nInput, nOutput]`).
2. **Phase 2 (after Phase 1 negation evaluation passes):** Conceptual-order
   `SparseSigma4` / `SparseGraph` (`paired()` callers). Evaluate top-down
   `visualize(not C)` fallback when `C⁻` has no learned witnesses before
   flipping conceptual orders.

## Required negation and tetralemma evaluation (Phase 1 exit gate)

1. **XOR without constant input and without `tanh`:**
   `test_inverse_sigma_pi.py::test_sigmapi4_stack_inverse_trains_xor_without_autograd`
   passes (`< 0.25×` initial loss in 300 steps, 4/4 signs correct) with pure
   2-input `(a, b)` (no ad-hoc `(1, 0)` wire).
2. **CLI XOR (`data/XOR_exact.xml`):** verify whether energy-normalized local
   updates and independent lanes move predictions crisply past `0.5` toward
   `< 0.05` MSE.
3. **Explicit negation and tetralemma laws:** `NotLayer` / `not` swap
   (`(for, against) ↔ (against, for)`), double negation `not(not x) == x`,
   `neither (0, 0)` stays `(0, 0)`, `both (1, 1)` stays `(1, 1)` and bounded
   under divisive normalization, `not true → false` / `not false → true`, and
   `test/test_tetralemma_leaf.py`.
4. **De Morgan and Raven-paradox asymmetry:** verify `C⁺ = A⁺ · B⁺` with
   `C⁻ = A⁻ + B⁻` is representable and `fish⁺ → bird⁻` does not force
   `fish⁻ → bird⁺`.
5. **Negation transfer and `visualize(not C)` probe:** measure convergence on
   contrastive/negation lessons without free contrapositive mirroring, and
   record top-down reverse behavior when `C⁻` has zero learned weights vs.
   trained refuting witnesses.
6. **Regression check:** fresh CPU `age 1.00` (`Teacher.py --gate`) and full
   `SigmaPi4` / `InverseLearning` / `test/test_sigma_pi_everywhere.py` suites.
