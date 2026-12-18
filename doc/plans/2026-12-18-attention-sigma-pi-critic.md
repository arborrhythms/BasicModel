# Implementation Spec: Batched Per-Operator Invertible Sigma/Pi Cost Critic for Attention

**Status:** Design spec (opt-in behind `noBackprop=true` and `sigmaPiCostCritic=true` once implemented).
**Related specs:** [Zero-backprop local learning](2026-12-18-no-backprop-local-learning.md), [Local Sigma/Pi learning](2026-12-17-local-learning.md), [Unified Sigma/Pi](2026-12-17-unified-sigma-pi.md), [Single-pump cognition](2026-12-16-single-pump-cognition.md).

---

## 1. Goal & Motivation

In `singlePump=true` + `noBackprop=true` mode today, [AttentionNetwork](../../bin/AttentionNetwork.py) selects each round's operator by combining five overlapping mechanisms inside `decide()` and [SentenceAttends._choose_round](../../bin/SentenceAttends.py):

1. `op_head` (`SigmaPi4Stack`, `width -> R`) scaled by `SIGMA_PI_LOGIT_SCALE = 4.0`.
2. `idle_head` / `idle_bias` (plain linear `nn.Parameter(3, width)`, not Sigma/Pi).
3. `local_cost` (a linear `[R+1, width+1]` Cost Matrix subtracted from `scores` and `idle[:, 1]`).
4. `progress_menu` (`[3, R]`) and `progress_idle` (`[4, 3]`) — external phase-bias tables mapped through nonlinear `asinh`/`tanh` score charts requiring `advance_progress()` chart inversion to prevent Bellman steps from overwhelming simultaneous operators.
5. `pending_gain` (scalar `tanh` boost for `enqueue` when `unit_pending` is true).

Because `Bellman` averages one witness vector per action across all rounds to stay `O(R * D)`, `local_cost` had to stay linear (nonlinear heads suffer witness-averaging cancellation across contradictory phases).

**This spec replaces all five mechanisms** with a **single batched per-operator invertible Sigma/Pi Q-cost critic** predicting normalized cost-to-go `Q_tilde[b, a] ∈ (-1, 1)` across all `R + 1` menu operators (including explicit `idle`). It preserves the **single-pump architecture** with zero extra graph traversals, enables adding/dropping grammar operators (such as `NOT`) without relearning any other operator's weights, and propagates terminal sentence credit across the whole sentence in one encounter via a bounded sentence-length tape.

---

## 2. Exact State Definition `s_t` (What the Critic Reads vs What Is Optimized)

The critic does **not** consume the full conceptual graph (which has thousands of rows and variable active windows). It reads the **compact, fixed-width state projection** produced once per round by [SharedEncoding](../../bin/LookNetwork.py) plus the explicit control phase bits:

| Component | Width | Contents |
| --- | --- | --- |
| `encoded.fields` | `len(order_caps) * 4 * (concept_dim + 1)` | Activity-weighted codebook centroid + log mass per non-empty concept order and `(symbols, primed) × (for, against)` lane. Fixed width regardless of total graph size. |
| `encoded.tail` | `8` | Summary of temporary binding seats. |
| `encoded.proprio` | `SEATS` (`256`) | Populated by `GraphPump.register`: last operator, `words_left`, `unit_pending`, `motor_room`, `motor_fill`, cognitive time `now`, `where`, last accepted motor stroke, and Attention's own `64` recurrent percepts (`self.write`). |
| `encoded.stm` | Fixed from `(stack_cap, node_dim)` | Readout of the live STM tree: ordered roots and left/right operand means. |
| Control phase bits | `3` (orthogonal) | `(unseen, unit_pending, painted)`, where `unseen = words_left & ~(live & state.accepted).any(-1)` is newly seated (the other two already exist in `proprio`). Replaces the 7 redundant derived phase flags (`progress_menu` × 3 + `progress_idle` × 4). |

### Structural slot-match input (`TreeRead`)
`TreeRead.node_rows` + `chooser.score_prefix` currently produces a per-operator structural compatibility scalar `prefix_fit[b, r]` (`~4.2 ms/round` on Brick 1 due to `_prefix_cache` misses). Two options:
- **Default:** keep `prefix_fit[b, r]` as a separate additive structural/legality bias outside the Q-cost critic (and fix `_prefix_cache` keying across rounds) so the critic's state dimension `D` stays shared across all operators.
- **Alternative (follow-up):** pass `prefix_fit[b, r]` as one extra per-op input coordinate `[B, R+1, 1]` into `cost_pi` once the shared-state critic matches `age_gate`.

### Strict Separation of Optimized Parameters
The conceptual graph supplies the **environment dynamics** and **cost signal**, never backward/Bellman credit into graph weights:
- **Graph (`Order 0..K` Sigma/Pi, `FieldPi`, percept codebooks):** strictly owned by local reconstruction (`R`) and Oja receptive-field admission (`SparseGraph.adopt`).
- **Pump transition:** chosen operator `a_t` executes → `Salience.imagine` + `GraphPump.manifest` predicts the next sensory/cognitive state → the **next tick's ascent** produces `s_{t+1}` (grounded in actual motor feedback, post-rule STM, and gated sensory encounter).
- **Critic (`cost_pi`, `cost_sigma`, `write`):** **only** these parameters receive `Q` Bellman credit. No extra counterfactual graph pump is ever run.

---

## 3. Architecture: Batched Per-Operator Invertible Sigma/Pi (`[R+1, H, D]`)

To allow adding or dropping grammatical operators (e.g., `NOT`) without perturbing any other operator's weights, every operator `a ∈ {0, …, R}` (with index `R` = explicit `idle`) owns an independent slice along axis `0` of one batched two-stage Sigma/Pi module:

```text
x_t      = smooth_lanes(s_t)                      # [B, 2, D] membership chart of critic state
h_t      = pi_op(x_t)                             # batched [R+1, H, D] -> [B, R+1, 2, H]
q_tilde  = sigma_op(h_t)                          # batched [R+1, 1, H] + bias [R+1, 2], tanh -> [B, R+1]
logits   = -logit_scale * q_tilde                 # masked to -inf where ~legal[b, a]
```

### Parameter Layout & Memory
- `cost_pi`: `weight [R+1, H, D]` (plus optional `bias [R+1, H]` if contractive), default `H = 8` (configurable `8..16`).
- `cost_sigma`: `weight [R+1, 1, H]`, `bias [R+1, 2]`, `nonlinear=True` (`tanh` readout in `(-1, 1)`).
- Memory footprint at `R+1 = 96`, `H = 8`:
  - Over `width = 64` encoder output: `96 × 8 × 64 = 49,152` weights (~196 KB fp32).
  - Directly over `[encoded, phase]` (`D ≈ 1024`): `96 × 8 × 1024 = 786,432` weights (~3.1 MB fp32).

### Dynamic Menu Invariance (Add / Drop Operators Without Relearning)
- Each operator slice `a` is completely disjoint along axis `0`:
  - **Add `NOT`:** append neutral/zero-initialized slice `[1, H, D]` to `cost_pi` and `[1, 1, H]` to `cost_sigma`. Existing operators' weights and predicted `Q_tilde` values are **bitwise unchanged**.
  - **Drop `NOT`:** delete slice `r_NOT`. Existing operators' weights and predicted `Q_tilde` values are **bitwise unchanged**.
  - **Train `NOT`:** `stage_target` updates only slice `r_NOT`.
- **Shared-encoder isolation trade-off:** If `cost_pi` reads from `self.encoder(cat)` instead of directly from `[encoded, phase]`, adding/training `NOT` could still indirectly drift `self.encoder` if `self.encoder` receives `Q` updates.
  - **Option A (recommended for strict invariance):** feed `[encoded, phase]` directly into `cost_pi` (`D ≈ 1024`, ~3.1 MB) — 100% add/drop invariance, zero shared trunk drift.
  - **Option B (compact fallback):** keep `self.encoder` but freeze it to `Q` updates (reconstruction/fixed projection only), keeping critic size at ~196 KB while preserving strict add/drop invariance.

### Fast Invertibility & Zero Redundant Factorizations
- `cost_sigma[a]` is `1 × H`: its row Gram matrix is `1 × 1`, so `SigmaPiOperator._basis()` immediately returns `eye(1)` with **zero Jacobi sweeps**.
- `cost_pi[a]` is `H × D`: its row Gram matrix is only `H × H` (`8 × 8` or `16 × 16`), factored lazily **only for operators actually executed** during a flush, never for unchosen menu rows and never per round.

### Action Selection
- Mask illegal operators before computing `min` or sampling:
  `logits = torch.where(legal, -logit_scale * q_tilde, -torch.inf)`.
- Pass `logits` directly into `ComposeRounds.choose` so existing exploration, legality masking, and deterministic eval semantics stay unchanged.
- `logit_scale` (default `SIGMA_PI_LOGIT_SCALE = 4.0` or calibrated to `G_max`) ensures small differences in normalized cost still yield crisp action margins.

---

## 4. Bounded Horizon-Scaled Bellman Target & Sentence-Length Tape

### Why `nonlinear=True` Works Without Saturating `tanh`
A raw cumulative return `G_t = sum c_k` can exceed `1.0`. Keeping all stages pure invertible `Sigma4(nonlinear=True)` requires bounding the target strictly inside the well-conditioned interior of `tanh` (avoiding `bounded_atanh` poles):

- Require bounded per-round cost `c_t ∈ [0, c_max]` (`c_max ≤ 1.0`, clipping any penalty spike or scaling illegal cost consistently) and bounded terminal cost `C_term ∈ [0, C_max]`.
- **Option 1 — Horizon-scaled return (default):**
  With sentence round cap `T_max` and headroom factor `1.25`:
  ```text
  G_max = 1.25 * (T_max * c_max + C_max)
  r_t   = c_t / G_max
  G_T   = C_term / G_max
  G_t   = r_t + gamma * G_{t+1}                # ∈ [0, 0.8], well inside tanh
  ```
- **Option 2 — Convex discounted return (horizon-independent alternative):**
  ```text
  G_t = (1 - gamma) * c_t + gamma * G_{t+1}    # ∈ [0, 1] whenever c_t, C_term ∈ [0, 1]
  ```
  (Requires `c_t` and `C_term` to live in `[0, 1]` and scales `logit_scale` appropriately.)

### Bounded Sentence-Length Tape (`T_cap > max_rounds_per_sentence`)
To eliminate both **witness-averaging cancellation** and **1-step TD bootstrapping local minima / multi-brick lag**, buffer realized transitions in fixed-shape preallocated device tensors sized strictly above the per-sentence round limit:

| Buffer | Shape | Purpose |
| --- | --- | --- |
| `tape_state` | `[T_cap, B, D]` | Realized critic state `s_t` (or compressed `encoded` + `3` phase bits). |
| `tape_action` | `[T_cap, B]` (long) | Chosen operator index `a_t` (`-1` if inactive). |
| `tape_cost` | `[T_cap, B]` (fp32) | Scaled immediate cost `c_t / G_max`. |
| `tape_episode` | `[T_cap, B]` (long) | Segment/sentence ID per lane (prevents cross-sentence bleed when `S > 1`). |
| `tape_active` | `[T_cap, B]` (bool) | True for executed rounds. |

At `T_cap = 64`, `B = 16`, `D = 128`, `tape_state` is only **512 KB** in fp32 (and ~4 MB even at `D = 1024`).

### Flush Protocol (Zero Host Reads, ExecuTorch MLX Compatible)
Trigger flush on **sentence close** (or when `cursor == T_cap`, bootstrapping `G_{T_cap} = min_{a' ∈ legal} Q_tilde(s_{T_cap}, a')` across the cut boundary so truncated episodes stay sound):

1. **Exact reverse-time Bellman / TD(`λ`) sweep** (pure device tensor pass, same pattern as `bellman_trace_backup` in [ViterbiCredit.py](../../bin/ViterbiCredit.py)):
   - Seed `G_T = C_term / G_max` at the closing round of each lane's completed sentence.
   - Sweep backward along `tape_episode`-matched active rounds to compute exact per-round return `G_t` and TD target `y_t = clamp(G_t, -0.95, 0.95)`.
   - Zero cross-sentence bleed in `S > 1` packed bricks.
2. **Per-operator local invertible update (`stage_target`):**
   - For every realized transition `(t, b)` with active action `a = tape_action[t, b]`:
     - Compute `error = y_t - Q_tilde(s_t, a)` directly (no averaging across contradictory states!).
     - Run batched `stage_target` against only the active slices `[a]` of `cost_sigma` and `cost_pi`, using the cached lazy `H × H` Gram inverse of `cost_pi[a]` and zero-sweep `1 × H` inverse of `cost_sigma[a]`.
     - Accumulate updates into `LocalLearningSession.accumulator(p, 'Q')` with pure masked scatter / `index_add_` (no Python `.append()`, no host reads, no `torch.linalg`).
3. **Atomic publication:**
   - All `'Q'` proposals stay private in `LocalLearningSession` until brick commit, where `BreakPacket` checks finiteness and soundness before copying to parameters. A rejected brick discards all `'Q'` proposals with zero parameter mutation.

---

## 5. Migration, Compatibility & Verification Plan

### Opt-in Rollout & Checkpoint Migration
- Gate behind XML flag `<training><sigmaPiCostCritic>true</sigmaPiCostCritic></training>` (requires `noBackprop=true` and `singlePump=true`). Default stays `false` until all hardware gates pass.
- Key serialized operator slices by **canonical operator name** (in addition to tensor shape) in `_load_from_state_dict`:
  - Loaded checkpoint missing a new op (e.g., `NOT`): initialize that slice neutrally and restore every other slice verbatim.
  - Loaded checkpoint containing a removed op: drop that slice cleanly without breaking strict restore or altering any surviving operator.
- When `sigmaPiCostCritic=true`, do not allocate `local_cost`, `progress_menu`, `progress_idle`, `pending_gain`, `idle_head`, `idle_bias`, or `op_head`.

### Required Verification Gates
1. **Add/drop invariance test (`CPU`):** Add a synthetic `NOT` operator to a trained menu; assert every existing operator's slice and `Q_tilde(s)` output are **bitwise identical**. Train `NOT` alone; assert every other operator's weights are **bitwise identical**. Drop `NOT`; assert remaining slices and outputs are **bitwise identical**.
2. **Nonlinear phase-XOR test (`CPU`):** Construct identical `encoded.fields` / `encoded.stm` with opposite `(unseen, unit_pending, painted)` phase combinations requiring opposite cost rankings; assert the batched Sigma/Pi critic separates them cleanly (where witness-averaged linear `local_cost` cancels to zero).
3. **Single-encounter credit propagation (`CPU`):** Run the 4-step chain test from `test_no_backprop_everywhere.py`; assert terminal cost reaches round `0` on **encounter 1** (vs encounter 4 for 1-step TD).
4. **Inductor & MLX lowering:** Verify the batched forward + flush step compiles `fullgraph=True` with `0` steady recompiles, `0/1/0` host reads, and `0/0/0` solves.
5. **ArborStudio MPS `bf16` Stage 4 gates:**
   - `probe_brick_host_boundary.py` on `B=8 S=1` and `B=16 S=4` (eager + Inductor `max-autotune`): `0/1/0` reads, `0/0/0` solves, `0` steady graphs, driver `< 10.66 GiB`.
   - `bench_tree_pump.py`: steady wall time and `input_reconstruction` match or beat the `local_cost` baseline.
   - `Assessment.py --age --no-backprop` and **3× independent** `make age_gate AGE_GATE_ARGS=--no-backprop`: reload-certified age `1.00`, recall `8/8`, form `8/8`, echo `19/19`, Felix `>= 10/11`, wall time `<= 109 s`.
