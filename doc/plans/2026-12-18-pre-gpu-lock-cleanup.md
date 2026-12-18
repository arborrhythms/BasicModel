# Pre-GPU-Lock Cleanup: Single-Pump Reuse, Column-Normalized Σ/Π, Closed-Root Inverse Chain & Semantic Fixes

**Item 1.0 implementation spec, 2026-12-18.** Base commit: `57b27db68b`
(`main` after integrating `origin/codex/attention-sigma-pi-critic` `f0aecbc69b`,
fixing `bf16` autocast cancellation in local updates, verifying 3× MPS `bf16`
admissions at `age 1.00`, and moving Bayesian Σ/Π to [FutureWork](../FutureWork.md)).

Run this short cleanup round **before** freezing Continuous GPU Execution
(whole-brick `torch.while_loop`, async `BreakPacket`, and ExecuTorch MLX export)
so the graph shape, operator contract, and close path are settled first.

---

## 1. Single-Pump Audit & Eliminating the Duplicate Forward Pass in `Salience.descend`

### Measured call counts (44-round `math_chain` sparse single-pump brick, `B=2`, 4 orders)

| Site | Calls | Per round | Role in single pump |
|---|---:|---:|---|
| `GraphPump.intent` | 44 | 1.00 | One ascent per round |
| `GraphPump.manifest` | 44 | 1.00 | One descent per round |
| `GraphPump.register` / `act` / `enqueue` | 44 each | 1.00 | One round step each |
| `SentenceAttends.narrow` | 44 | 1.00 | Called from `_pump_up -> _ascend` (NOT a second pump) |
| `FieldReverse._reverse_core` | 2 | 0.05 | Open/close only (NOT per round) |
| `ChunkJournal.ChunkJournal._apply_core` | 0 | 0.00 | Inactive on single-pump path |
| `Salience.rows_asked_lanes` | 44 | 1.00 | Order-0 bottom read inside `GraphPump.manifest` |
| `Salience.above` | 45 | 1.02 | 1 per descent + 1 open/close |
| **`FieldPi.field` / `SparseGraph.Pi.evaluate`** | **364** | **8.27** | **2× duplicate: 176 ascent + 176 descent (+12 open/close)** |
| **`SparseGraph.Sigma.forward`** | **411** | **9.34** | **2× duplicate: 231 ascent + 180 descent (`sums_with_routes`)** |
| `SparseGraph.Sigma.reverse` | 224 | 5.09 | 176 descent (`back_lanes`) + 44 bottom + 4 close |

### Exact root cause of the 2× forward pass

- Ascent (`Spaces.bound_content -> _compose_at_rows -> _concept_rung_presence -> _field_pi_columns`)
  evaluates `FieldPi.field` + `SparseGraph.Pi.evaluate` **176×** (4 orders × 44 rounds)
  and `Sigma.forward` **220×** (5×/round).
- Immediately afterward, Descent (`Salience.imagine -> Salience.above -> Salience.descend`,
  [Salience.py](../../bin/Salience.py)) **re-runs** `FieldPi.field` + `SparseGraph.Pi.evaluate`
  **another 176×** and `Sigma.forward` (`sums_with_routes`) **another 176×** — even though
  top-down descent at order $k$ reads orders $< k$ (`values[:lo_k]`), which descent has
  not yet modified.

### Required fix

1. Capture per-order ascent intermediates `(lanes_sub, held_sums)` (and `pools` when
   learning is active) inside the single `GraphPump` ascent tick.
2. Thread that read-only cache into `Salience.above` / `Salience.descend` (including
   through [GraphPump.py](../../bin/GraphPump.py) `manifest` / `Descent` and
   [Spaces.py](../../bin/Spaces.py) `descend`).
3. Reuse the cached `(lanes_sub, held_sums)` at order $k$ whenever `values[:lo_k]` is
   unchanged by descent; fall back to recomputation only when an explicit caller mutates
   lower orders or no cache is passed.
4. Keep the cache purely tensor-valued and detached inside `noBackprop` mode (no Python
   dict allocations per round, compatible with Inductor and `torch.while_loop`).

**Target:** Cut per-round `FieldPi.field` and `SparseGraph.Pi.evaluate` from **8.27 → ~4.00/round**
and `SparseGraph.Sigma.forward` from **9.34 → ~5.00/round**, with zero semantic change.

---

## 2. Option 2: Column-Normalized Linear Σ + Partition-of-Unity Π

Decision (Alec, 2026-12-18): adopt **Option 2** (column-normalized linear Σ paired with
partition-of-unity Π and candidate residual edge-mass), keeping `log`/`exp` in the Π
domain and boundary `smooth_lanes` outside the stack, while removing internal squashing
transcendentals (`torch.tanh`, `bounded_atanh`, `F.softplus`).

### Mathematical contract

1. **Column-normalized linear Σ (per source column $j$):**
   For nonnegative paired weights $(w^+_{ij}, w^-_{ij}) \ge 0$ and residual/unknown
   edge-mass $u_j \ge 0$ assigned to candidate capacity:
   $$\sum_i (w^+_{ij} + w^-_{ij}) + u_j = 1$$
   With complementary two-pole inputs $(x^+_j, x^-_j) \ge 0$:
   $$y^+_i = \sum_j (w^+_{ij} x^+_j + w^-_{ij} x^-_j), \qquad
     y^-_i = \sum_j (w^+_{ij} x^-_j + w^-_{ij} x^+_j)$$
   (When candidate rows are attached, column $j$'s residual mass $u_j$ routes to its
   candidate slot; when unattached, $u_j$ is unallocated / vacuous `(0, 0)`.)
2. **Partition-of-unity Π (preserving $[0, 1]$ without `tanh`):**
   Over complementary two-pole inputs $(x^+_j, x^-_j)$ with $x^+_j + x^-_j \le 1$,
   competing conjunctions satisfy:
   $$\sum_k (h^+_k(x) + h^-_k(x)) \le 1$$
   (For independent product basis terms over binary/Boolean axes, each term is a
   generalized Bernstein monomial whose sum is bounded by 1; more generally, enforce
   the sum bound via partition projection rather than `tanh`.)
   Then by column normalization of Σ:
   $$\sum_i (y^+_i + y^-_i) \le \sum_j (h^+_j + h^-_j) \le 1$$
   so **every** output pole is guaranteed in $[0, 1]$ with **zero** `tanh`,
   **zero** `bounded_atanh`, and **zero** $1/m$ disjunction shrinkage (unlike row-simplex
   Σ, where XOR peaks at `0.5` instead of `1.0`).
3. **Log-domain residual in Π:**
   In log-surprisal coordinates,
   $$-\log h_k = \sum_j w_{kj}(-\log x_j) + u_k(-\log c_k)$$
   so the log-domain residual is $r^{\log}_k = \log(h^{\text{target}}_k / h^{\text{known}}_k)$.
   - When $h^{\text{known}}_k > h^{\text{target}}_k$ ($r^{\log}_k \le 0$, missing a conjunct),
     a candidate factor $c_k^{u_k} \in [0, 1]$ absorbs it cleanly without forcing $\sum_j w_{kj} \le 1$.
   - Keep `log`/`exp` in Π (`membership_log`, `exp`) and keep `smooth_lanes` only at
     external unbounded real boundaries ($\mathbb{R} \to [0, 1]^2$).
4. **Transcendentals removed inside the Σ/Π stack:**
   - Retire internal `torch.tanh` and `bounded_atanh` in [SigmaPi4.py](../../bin/SigmaPi4.py)
     (`Sigma4.forward`/`reverse`), [SparseGraph.py](../../bin/SparseGraph.py), and
     [AttentionNetwork.py](../../bin/AttentionNetwork.py) (`OperatorCritic.forward`) when
     `columnNormalizedSigmaPi=true`. This also eliminates the `bounded_atanh` float32
     rail saturation (`±7.25`) behind the exact-Σ precision issues in [todo.md](../../todo.md).
   - Retire `F.softplus` in `Pi4.coefficients()` in favor of non-negative projection
     (`clamp_min(0)`), matching `SparseGraph.Pi`.
5. **Compatibility & rollback:**
   - Gate behind opt-in `architecture.columnNormalizedSigmaPi` in `data/model.xsd`
     (default `false` until CPU + MPS gates pass).
   - Fully compatible with [SigmaPiOperator.py](../../bin/SigmaPiOperator.py) `paired()`
     and linear Moore–Penrose pseudoinverse $W^+$ (`Operator.inverse` / `reverse`),
     requiring zero changes to the single-pump routing model.
   - Maintain a registered edge-mass vector `u` (or derive $u_j = 1 - \sum_i |w_{ij}|$)
     and expose a column-simplex projection helper invoked only at brick commit in
     [LocalLearning.py](../../bin/LocalLearning.py).

---

## 3. Closed-Root Inverse Chain Loss (Restoring Initial Open Attention)

### Goal

Add dense, unsupervised per-step structural credit for the chooser's executed operator
chain — penalizing premature `[act, done]` collapse and lossy sequences even on
unlabeled corpora (`FineWeb`, Item 0) — **without** doubling the 171-round forward loop.

### Bottleneck contract (closes the trivial-identity loophole)

- **Forbidden:** Starting the inverse chain from the untouched raw state $s_T$.
  If `done` executes on round 0, $s_T = s_0$ and $\|s_0 - s_T\| = 0$, rewarding collapse.
- **Required:** Start strictly from the **compressed/closed sentence root** — the closed
  STM root (or `remember`ed clause / committed motor output). A round-0 `done` produces
  an empty root (`val = 0`), yielding maximum reconstruction residual.

### Computation (once per completed sentence, NOT 171 backward rounds)

1. Record the compact executed operator trace for each sentence segment inside the
   fixed-shape `CostTape` ([ViterbiCredit.py](../../bin/ViterbiCredit.py)):
   `(action_id, operand_slots, closed_root_ref, lossy_mask)`.
2. At sentence close (once per completed sentence, inside [LocalLearning.py](../../bin/LocalLearning.py)
   commit):
   - Unroll the inverse of the recorded non-lossy operators from the **closed root**
     $\to \hat{s}_0$ using the existing `Sigma.reverse` / `Pi.reverse` operators
     (and `paired()` inverse where applicable).
   - **Mask intentionally lossy ops** (`blink`, STM recency decay) out of the target
     residual so the model is never penalized for intentional forgetting.
   - Compute the bounded open-attention reconstruction loss:
     $$\ell_{\text{inv}} = \frac{\|s_0 - \hat{s}_0\|_1}{\|s_0\|_1 + \varepsilon} \in [0, 1]$$
3. Feed $\ell_{\text{inv}}$ into:
   - Local graph inverse targets (`stage_target` / `real_target`) along the recorded
     non-lossy operator slices, and
   - The sentence's `CostTape` terminal cost:
     $$c_{\text{term}} = \text{clip}\big(c_{\text{answer}} + \lambda_{\text{inv}} \ell_{\text{inv}},\ 0,\ 1\big)$$
     (behind an opt-in weight `architecture.inverseChainWeight`, default `0.0` until
     verified; test with `0.2`–`0.5` on unlabeled and mixed curricula).

---

## 4. Worked Example: Two-Operator (`plus`, `minus`) Chooser over Two Arguments `(a, b)`

This minimal example traces **forward construction**, **Bellman Σ/Π critic update**, and
**closed-root inverse-chain reconstruction** with exact numbers and **zero `tanh`**.

### Setup

- Two numeric arguments encoded on complementary poles $(x^+, x^-)$ with $x^+ + x^- = 1$:
  - $a = 0.6 \;\to\; (0.6,\ 0.4)$
  - $b = 0.2 \;\to\; (0.2,\ 0.8)$
- Task cue: `add` $\to c = (1.0, 0.0)$ (`sub` $\to (0.0, 1.0)$).
- Two candidate operators in the chooser: $o_0 = \text{plus}$, $o_1 = \text{minus}$
  (plus implicit `done`).
  - `plus(a, b) = a + b = 0.8` (ground-truth target `0.8`, bounded in $[0, 1]$).
  - `minus(a, b) = a - b = 0.4`.

### Step A — Partition-of-Unity Π (no `tanh`, no `softplus`)

Form 4 competing conjunctions over the cue and argument poles:

| Π row | Formula | Value (on `a=0.6, b=0.2, cue=add`) |
|---|---|---:|
| $h_0$ | $c^+ \cdot a^+$ (add, $a$ pole) | `1.0 × 0.6 = 0.6` |
| $h_1$ | $c^+ \cdot a^-$ (add, $\bar{a}$ pole) | `1.0 × 0.4 = 0.4` |
| $h_2$ | $c^- \cdot a^+$ (sub, $a$ pole) | `0.0 × 0.6 = 0.0` |
| $h_3$ | $c^- \cdot a^-$ (sub, $\bar{a}$ pole) | `0.0 × 0.4 = 0.0` |

**Check partition of unity:** $\sum_{k=0}^3 h_k = 0.6 + 0.4 + 0.0 + 0.0 = 1.0 \le 1$.

### Step B — Column-Normalized Linear Σ Critic (`plus` vs `minus`, with residual mass $u$)

Each operator $o \in \{\text{plus}, \text{minus}\}$ predicts its cost $Q(s, o) \in [0, 1]$
via a column-normalized linear Σ row over $h$ with unknown edge-mass $u_k$ assigned to
candidate capacity:

Initially (partially trained):
- For column $h_0$ (`add`): $w^+_{\text{plus}, 0} = 0.2$, $w^+_{\text{minus}, 0} = 0.2$, residual $u_0 = 0.6$ (`sum = 1.0`).
- For column $h_1$: $w^+_{\text{plus}, 1} = 0.3$, $w^+_{\text{minus}, 1} = 0.3$, residual $u_1 = 0.4$ (`sum = 1.0`).

Forward cost predictions (pure linear dot product, **zero `tanh`**):
- $Q(s, \text{plus}) = 0.2(0.6) + 0.3(0.4) = 0.24$ (guaranteed in $[0, 1]$).
- $Q(s, \text{minus}) = 0.2(0.6) + 0.3(0.4) = 0.24$ (guaranteed in $[0, 1]$).

Because $Q(\text{plus}) = Q(\text{minus})$, exploration tries `minus` on episode 1 and
`plus` on episode 2.

### Step C — Construction, Closed-Root Inverse Chain & Reconstruction

Compare all three possible executed chains on the same input `(a=0.6, b=0.2, cue=add)`:

| Executed chain | Closed root value | Answer error $\|0.8 - y\|$ | Min-norm inverse $(\hat{a}, \hat{b})$ from closed root | Open-attention residual $\ell_{\text{inv}} = \|s_0 - \hat{s}_0\|_1 / \|s_0\|_1$ | Total terminal cost |
|---|---:|---:|---|---:|---:|
| **`[plus(a, b), done]`** | `0.8` | **`0.0`** | `(0.4, 0.4)` (or exact `(0.6, 0.2)` with role diff `a - b = 0.4`) | `0.50` min-norm (`0.00` with role witness) | **Lowest** (`0.00` + step cost) |
| `[minus(a, b), done]` | `0.4` | `0.4` | `(0.2, 0.0)` (clamped nonneg from min-norm) | `0.75` (`(|0.6-0.2|+|0.2-0.0|)/0.8`) | High |
| **`[done]` (collapse)** | **`0.0`** (empty root!) | `0.8` | `(0.0, 0.0)` | **`1.00`** (`(|0.6|+|0.2|)/0.8`) | **Maximum — strictly penalized even without labels!** |

Notice how the closed-root bottleneck immediately kills the `[done]` collapse loophole:
without any external answer label, `[plus(a, b), done]` beats `[minus(a, b), done]`
(`0.50 < 0.75`) and crushes `[done]` (`0.50 < 1.00`).

### Step D — Bellman Σ/Π Critic Update (Shifting Edge Mass Out of $u$)

Suppose episode 1 chose `minus` and observed high terminal cost $G_1 = 0.8$, while
episode 2 chose `plus` and observed low terminal cost $G_2 = 0.1$:

1. **Analytic Σ inverse target** (`OperatorCritic.corrections`, `lr = 0.5`):
   - On `minus`: residual $e_{\text{minus}} = G_1 - Q(\text{minus}) = 0.8 - 0.24 = +0.56$.
     Weight update shifts edge mass from $u$ into $w^+_{\text{minus}, 0}$ and
     $w^+_{\text{minus}, 1}$ (projected onto the column simplex $\sum_i |w_{ik}| + u_k = 1$):
     $w^+_{\text{minus}, 0}$ rises (`0.20 → 0.37`), $u_0$ shrinks (`0.60 → 0.43`).
   - On `plus`: residual $e_{\text{plus}} = G_2 - Q(\text{plus}) = 0.1 - 0.24 = -0.14$.
     $w^+_{\text{plus}, 0}$ drops (`0.20 → 0.16`), returning edge mass to $u_0$.
2. **Next forward pass** (same state $s$):
   - $Q_{\text{new}}(s, \text{plus}) \approx 0.19 < Q_{\text{new}}(s, \text{minus}) \approx 0.41$.
   - The chooser deterministically selects **`plus`**, constructing `0.8`, reconstructing
     the initial open attention cleanly from the closed root, and requiring **zero `tanh`**.
3. **Π inverse credit (`cost_pi`):**
   - If the `add` cue had been weakly weighted in $h_0$, the analytic Σ inverse propagates
     the target back through `cost_pi.reverse` (batched Newton–Schulz) to sharpen the
     $c^+ \cdot a^+$ conjunction and absorb residual mass in log space.

---

## 5. Pre-GPU-Lock Semantic & Close Blockers

1. **Retire `ask` and per-sentence `think`** (decided 2026-12-17, unbuilt):
   - Remove `AskLayer` ([Language.py](../../bin/Language.py)), `ask` in
     [ThoughtFaces.py](../../bin/ThoughtFaces.py) and `Queries.py`,
     `BasicModel.ask` and `query_signature='ask'` evidence paths in
     [Models.py](../../bin/Models.py), and `SentencePath.think`
     ([SentencePath.py](../../bin/SentencePath.py)) plus `_append_observed_meaning`.
   - Ensure enabling `remember` stays on the tensor-only close (`_commit_sentence`)
     instead of dropping into the Python ordered close (which currently zeroes
     understanding ~1 in 5 runs).
2. **Fix `Salience.above` absent-input Π-descent blow-up** ([Salience.py](../../bin/Salience.py)):
   - Currently `log_change(held, delta)` computes
     `log((held + delta).clamp_min(1e-8)) - log(held.clamp_min(1e-8))`, which produces a
     `+18.42` spike when `held == 0` and saturates `exp(clamp(-88, 12)) = 162,754`
     (lighting all 25 percepts for one word; 5 failures in `test/test_item14_parthood_imagine.py`).
   - Fix: split present products (`held > tiny`, multiplicative log-ratio update) from
     absent products (`held <= tiny`, direct log-target `pi.reverse_product(log(given.clamp_min(tiny)))`
     clamped `<= 0` so `target_x = exp(...)` stays strictly in `[0, 1]`, merged with
     `torch.maximum(own, target_x)`). Under Option 2 (`columnNormalizedSigmaPi=true`),
     linear Σ outputs stay in `[0, 1]` natively too.
3. **Fix word read-back truncation & reading certification:**
   - Trace and fix the root cause of the 6 truncated/empty read-back failures
     (`test_item17_reading_memory.py`, `test_item17_rules_available.py`,
     `test_item17_word_from_concept.py`, `test_item16_scene_field.py::test_c4_put_back`,
     and 2 in `test_reading_curriculum.py`).
   - Resolve the `test_reading_pretraining.py` 1,800 s CPU timeout under default single-pump.
4. **Sparse RF capacity & loss gap diagnosis:**
   - Document or implement overflow/growth policy once `rf_capacity = 8` fills per order.
   - Diagnose the remaining default-XML sparse-training loss gap (`0.8271` vs `0.7472`)
     and verify it does not regress under the reused ascent cache (§1) or Option 2 (§2).

---

## 6. Staged Implementation Plan & Verification Gates

| Stage | Scope | Required Tests / Gates |
|---|---|---|
| 1 | Reuse ascent `(lanes_sub, held_sums)` inside `Salience.descend` (§1) | Call-count probe shows `FieldPi.field` ≈ `4.0/round`, `Sigma.forward` ≈ `5.0/round`; `test_sparse_graph.py`, `test_no_backprop_everywhere.py` green |
| 2 | Opt-in Option 2 column-normalized linear Σ + partition-of-unity Π + zero internal `tanh`/`atanh`/`softplus` (§2) | Unit test for the §4 `plus`/`minus` example (exact bounds `[0, 1]`, zero `tanh`, mass shifts out of $u$, learns `plus` over `minus`); XOR & 2D bump bounds check |
| 3 | Opt-in closed-root inverse chain loss (§3) | Unit tests proving round-0 `done` gets max residual `1.0`, wrong operator > right operator, lossy `blink`/decay masked out, and Bellman shifts toward `plus` on unlabeled input |
| 4 | Retire `ask` / per-sentence `think` + fix `Salience.above` absent-input Π descent + fix word read-back truncation + reading certification (§5) | `test_item14_parthood_imagine.py`, all 6 read-back tests, `test_reading_pretraining.py`, `remember`-enabled tensor-only close test, `test_no_backprop_everywhere.py` |
| 5 | ArborStudio `MPS bf16` acceptance (owned by Antigravity) | `0/1/0` reads, `0/0/0` solves, `0` steady graphs, driver `< 10.66 GiB`, `B=16 S=4` Inductor wall beats `11.824 s` (`4.482 sent/s`), 3× `age_gate` reload `1.00` in `<= 109 s` |

### Non-negotiable constraints
- Branch off latest `main` (`57b27db68b`). Do not push to `origin` until asked.
- Keep `columnNormalizedSigmaPi` (`false`) and `inverseChainWeight` (`0.0`) opt-in until Stage 5 passes.
- No fixed random seeds, no `@pytest.mark.skip`, no `@pytest.mark.xfail`, no loosened tolerances.
- Zero `nn.Linear` on active paths (`test_sigma_pi_everywhere.py` stays green).
- Zero new `_concept_row_of(` calls outside `CONCEPTUAL`.
- Never touch `.claude/` or untracked `* 2.*` iCloud duplicates.
- Disable autocast (`torch.autocast(..., enabled=False)`) inside all fp32/fp64 local learning matmuls.

---

## 7. Next-Round Follow-Up: Deferred Birth-Witness Credit for `remember()` and `bind()`

> **Full spec:** [2026-12-18-bind-and-remember-credit.md](2026-12-18-bind-and-remember-credit.md)
> (next Codex round after §§1–5 land and verify; covers both outer `OperatorCritic['bind']`
> and inner `ReferenceClose` Option 2 Σ/Π `BindTargetCritic`, per-link `[B, Kb, M]`
> witnesses on `BindSymbolLinks`, and coupled normalized `mass × outcome` credit for
> `bind()` and `remember()`).

### Why `remember()` and `bind()` share one credit problem

Every within-sentence operator (`look`, `enqueue`, `dequeue`, `apply`, `visualize`, `act`)
pays off inside the same sentence, so `CostTape` + answer error + closed-root inverse
error (§3) already credit the entire chain. By contrast, two operators create state whose
payoff happens **across sentences or bricks**:

- **`remember()`** writes an idea row $m$ into LTM; its paired query may arrive sentences
  or epochs later.
- **`bind()`** allocates or links a referent slot in MTM `BindSymbolLinks`
  ([TemporaryPools.py](../../bin/TemporaryPools.py)); its coreference payoff arrives when
  a later sentence/clause resolves against that referent (or its error arrives when a bad
  merge corrupts a later answer).

### Design rule (Alec, 2026-12-18): reward used writes (> $c_{\text{op}}$), no missing-write penalty

A missing-`remember()` or missing-`bind()` penalty is **not necessary**: if a state $X$ is
later used with probability $p_{\text{use}}(X)$, rewarding a used write by $R > c_{\text{op}}$
gives expected net cost $c_{\text{op}} - p_{\text{use}}(X) R$, which strictly beats skipping
(`0`) whenever $p_{\text{use}}(X) > c_{\text{op}} / R$, while unused writes naturally pay
$+c_{\text{op}} > 0$ and self-extinguish.

1. **Birth-witness slab (fixed shape, device-resident):**
   - Store one fixed-size witness tensor `z_write` (~80 floats, `bf16`) alongside each
     LTM idea row (for `remember()`) and each MTM `BindSymbolLinks` slot (for `bind()`),
     capturing the compact chooser state at the moment the write executed.
   - Include a 1-bit `settled` flag so a write's initial cost is paid at most once.
   - Persist `z_write` in checkpoints; clear pending writes atomically on rejected
     `BreakPacket`. Zero Python dicts or per-row host allocations.
2. **Defer write-time critic updates (no cold-start extinction):**
   - Do **not** immediately charge `+c_op` to `OperatorCritic['remember']` or
     `OperatorCritic['bind']` when the write fires — wait until the write is either
     used or evicted.
3. **Settlement rules:**
   - **On use — LTM recall hit (`remember`) or bound-referent read (`bind`):**
     - Successful downstream query (low answer / reconstruction error): settle
       `OperatorCritic[op]` at `z_write` with **net cost $c_{\text{op}} - R < 0$**
       (where $R > c_{\text{op}}$).
     - Misleading binding (`bind` read into a downstream query with high error): settle
       at `z_write` with **$+c_{\text{op}} + \text{error\_share}$**, teaching `bind()`
       when to link an existing referent vs allocate a fresh one.
   - **On unused eviction (LTM forgetting, MTM refcount → 0, or document rollover):**
     - If `settled == 0`, settle at `z_write` with ordinary step cost **$+c_{\text{op}} > 0$**.
4. **Signed cost range for rebates:**
   - Remove the hard `0.0` lower clamp on settled `remember()` / `bind()` rebate targets
     so net cost $c_{\text{op}} - R < 0$ fits naturally into two-pole linear Σ
     ($Q = w^+ - w^- \in [-1, +1]$) and strictly beats skipping (`0`).

### Minimal unit tests (for that next round)

- **`remember()` rebate vs eviction:** remembered state later recalled at low error moves
  `Q(z_write, remember) < 0` (strictly below `skip`); remembered filler evicted unused
  moves `Q(z_write, remember) -> +c_op > 0`; rejected `BreakPacket` drops pending witnesses.
- **`bind()` coreference vs bad merge vs unused rollover:** referent later reused cleanly
  lowers `Q(z_write, bind) < 0`; bad merge feeding a high-error query raises
  `Q(z_write, bind) > c_op`; unused binding dropped on rollover pays `+c_op`.
- **Checkpoint round-trip:** `birth_witness` slab and `settled` flags survive save/reload
  identically.
