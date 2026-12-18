# Coupled Credit Assignment for `bind()` and `remember()`

**Next-round implementation spec (Item 1.0 / post-cleanup), 2026-12-18.**
Builds directly on [2026-12-18-pre-gpu-lock-cleanup.md](2026-12-18-pre-gpu-lock-cleanup.md)
(Option 2 column-normalized linear Σ + partition-of-unity Π) and
[2026-12-18-attention-sigma-pi-critic.md](2026-12-18-attention-sigma-pi-critic.md)
(`OperatorCritic` + `CostTape`).

Execute **after** §§1–5 of the pre-GPU-lock cleanup round land and verify.

---

## 1. The Current Gap in `ReferenceClose.py`

`remember()` takes **no arguments**: once the outer chooser calls `remember()`, there is
no second choice to make, so outer chooser credit (`OperatorCritic['remember']`) is all it
needs.

`bind()` makes **two separate decisions**:
1. **Outer decision (when to call `bind()`):** handled by `OperatorCritic['bind']` in
   [AttentionNetwork.py](../../bin/AttentionNetwork.py).
2. **Inner decision (which referent $c \in \{\text{fresh}, I_1, \dots, I_K\}$ to bind to):**
   handled by `ReferenceClose` in [ReferenceClose.py](../../bin/ReferenceClose.py).

### What `ReferenceClose.py` actually does today

- Scores each candidate referent with a flat linear dot product
  `features.detach() @ self.policy` over **`FEATURES = 14`** features:
  `candidate_coverage`, `request_coverage`, `prediction`, `prime`, `form`,
  candidate/request `role`, `where` overlap, 4-wire `gap`, `difference` from last member,
  and `in_stm`.
- Under `noBackprop=true` ([ReferenceClose.py](../../bin/ReferenceClose.py), lines 791–794),
  `choose()` performs **only** this local update:
  ```python
  if session is not None and selected > 0:
      f = features[selected - 1]
      cost = (1 - f[1]).clamp_min(0) - f[2]
      session.q(self.policy, (-cost - menu[selected]) * f / (1.e-6 + f.square().sum()))
  ```
- **Four gaps in that rule:**
  1. It optimizes against a **hard-coded immediate proxy** (`request_coverage` and
     `prediction` — indices 1 and 2) rather than actual downstream query outcomes.
  2. It ignores the other 12 features (`where` overlap, 4-wire recency `gap`, `difference`,
     `role`, `form`, `prime`, `in_stm`) except as incidental gradient noise.
  3. It skips `selected == 0` (choosing a **fresh** temporal-identity hub), so it never
     learns when allocating a new referent beats merging.
  4. It receives **zero** feedback from the normalized graph or from later queries that
     route through the temporal-identity hub `I_k`.

---

## 2. Inner Target Critic: `BindTargetCritic` (Option 2 Invertible Σ/Π)

Gate behind opt-in `architecture.bindTargetCritic` in `data/model.xsd` (default `false`
until Stage 5 acceptance passes).

- Replaces `features @ self.policy` with a small **invertible Option 2 Σ/Π cost
  predictor** over the 14 candidate features $\phi(c)$ encoded on complementary two-pole
  lanes (`[14, 2]`, normalized to $[0, 1]$):
  - **Π layer:** `H = 8` partition-of-unity conjunctions ($\sum_h p_h \le 1$, keeping
    `log`/`exp` inside Π).
  - **Σ layer:** column-normalized linear Σ with residual edge-mass $u$ and two-pole
    output $Q_{\text{bind}}(c) = y^+ - y^- \in [-1, +1]$ — **zero** `tanh`, **zero**
    `bounded_atanh`, **zero** `F.softplus`.
- **Decision rule (cost-minimizing, matching `OperatorCritic`):**
  - The `fresh` / dummy referent baseline sits at fixed cost **`0.0`**.
  - A candidate $I_k$ is preferred for merging when $Q_{\text{bind}}(I_k) < 0.0$.
  - Otherwise (`min Q >= 0.0`), `bind()` allocates a fresh temporal-identity hub.
- Because the Π layer forms conjunctions across the 14 features, `BindTargetCritic` can
  learn rules a linear dot product cannot — e.g., *(recent + matching role + low property
  difference → merge)* vs *(matching word + incompatible property / disputed channel →
  fresh)*.
- Runs its inverse update (`Sigma` analytic inverse + `Pi` Newton–Schulz inverse) inside
  `torch.autocast(..., enabled=False)` (fp32).

---

## 3. Per-Link `[B, Kb, M]` Birth-Witness Buffers & LTM Row Slab

Zero Python dicts, fixed shape, checkpoint-serializable, atomically rolled back on a
rejected `BreakPacket`.

### On `BindSymbolLinks` ([TemporaryPools.py](../../bin/TemporaryPools.py)) — per link `(b, k, m)`

Extend along the existing `[B, Kb, M]` member axis (alongside `sigma_weight`,
`sigma_occ`, `sigma_intension`, `sigma_evidence`):

| Buffer | Shape / Dtype | Meaning |
|---|---|---|
| `link_choose_witness` | `[B, Kb, M, D_choose]`, `bf16` | Outer chooser state `z_choose` when link $(b, k, m)$ was written |
| `link_target_features` | `[B, Kb, M, 14]`, `bf16` | Candidate features $\phi(c^*)$ of the chosen referent (or highest-scored rejected candidate when `link_is_fresh=True`) |
| `link_is_fresh` | `[B, Kb, M]`, `bool` | `True` when this link opened a new hub instead of merging |
| `link_settled` | `[B, Kb, M]`, `bool` | `True` once settled at least once (prevents double-charging `+c_op`) |
| `link_mass_accum` | `[B, Kb, M]`, `fp32` | Cumulative normalized mass routed through link $(b, k, m)$ |

*(When `link_is_fresh=True`, updating `BindTargetCritic` at the best rejected candidate's
features teaches the merge/fresh boundary directly: a good fresh allocation lowers the
incentive to force-merge into that wrong candidate; a missed merge raises it.)*

### On LTM (for `remember()`) — per idea row

| Buffer | Shape / Dtype | Meaning |
|---|---|---|
| `ltm_choose_witness` | `[N_ltm, D_choose]`, `bf16` | Outer chooser state `z_write` when row was stored by `remember()` |
| `ltm_settled` | `[N_ltm]`, `bool` | `True` once settled on recall or unused eviction |

---

## 4. Coupled Normalized `mass × outcome` Credit Flow

**Prerequisite:** Option 2 column-normalized Σ ([2026-12-18-pre-gpu-lock-cleanup.md](2026-12-18-pre-gpu-lock-cleanup.md) §2),
so every edge weight in the graph is a real share of probability/evidence mass in $[0, 1]$.

### Per-link routed mass $\mu_{k, m}$

When a later query or descent step routes mass $M_k \in [0, 1]$ through temporal-identity
hub `I_k`'s pass-through symbol seat, each member link $m$ receives its normalized share:
$$\mu_{k, m} = M_k \cdot \tilde{w}_{k, m} \in [0, 1], \qquad
  \tilde{w}_{k, m} = \frac{\text{sigma\_weight}[b, k, m]}{\sum_{m'} \text{sigma\_weight}[b, k, m'] + \varepsilon}$$

### Signed outcome $v \in [-1, +1]$ (no missing-write penalty!)

Do **not** charge `+c_op` immediately at write time (avoids cold-start extinction before
the paired query arrives). Settle only on one of four events:

| Event | Trigger | Signed outcome $v$ |
|---|---|---|
| **Merge contradiction** | Attaching link $m$ to `I_k` spikes the two-pole disputed/`both` channel by $\Delta d_{k, m} > 0$ | $v = +\Delta d_{k, m} > 0$ (immediate blame on link $m$) |
| **Helpful use (rebate)** | Downstream query routes through `I_k` (or recalls LTM row) with low error | $v = c_{\text{op}} - R < 0$ ($R > c_{\text{op}}$; **no hard `0.0` floor!**) |
| **Harmful use (bad merge)** | Downstream query routes through `I_k` with high answer/reconstruction error | $v = +(c_{\text{op}} + \alpha \cdot \text{err}) > 0$ |
| **Unused eviction** | `sigma_scheduled_delete` / refcount → 0 / LTM forgetting / document rollover while `settled == False` | $v = +c_{\text{op}} > 0$ (ordinary step cost only) |

Because helpful uses produce negative net cost $c_{\text{op}} - R < 0$, any write whose
expected benefit exceeds $c_{\text{op}}$ strictly beats skipping (`0`), and unused writes
pay $+c_{\text{op}}$ and self-extinguish — **no missing-`bind()` or missing-`remember()`
penalty is required.**

### One shared scalar, three coupled updates

For each active `(b, k, m)` link on a query/settlement event, compute the single credit
signal $\delta_{k, m} = \mu_{k, m} \cdot v$ (submitted inside [LocalLearning.py](../../bin/LocalLearning.py)
and committed atomically on a sound `BreakPacket`):

1. **Graph link weight (`sigma_weight[b, k, m]`):**
   Subtract $\eta_g \cdot \delta_{k, m}$ (clamped $\ge 0$ and renormalized across hub `I_k`),
   strengthening links that carry correct answers and pruning contradicting/harmful links.
2. **Inner target critic (`BindTargetCritic`):**
   Update at `link_target_features[b, k, m]` toward target cost $v$ weighted by $\mu_{k, m}$
   (analytic Σ inverse + batched Newton–Schulz Π inverse, fp32 without autocast).
3. **Outer chooser (`OperatorCritic['bind']` / `OperatorCritic['remember']`):**
   Update at `link_choose_witness[b, k, m]` (for `bind()`) or `ltm_choose_witness[row]`
   (for `remember()`) toward target cost $v$ weighted by $\mu_{k, m}$ (or `1.0` for LTM
   recalls/evictions).

*(Note: remove the hard `0.0` lower clamp in `CostTape` / settlement paths for these
rebate targets so $c_{\text{op}} - R < 0$ is preserved cleanly inside two-pole linear Σ.)*

---

## 5. Plain-English Walkthrough

Input: *"A cat walked in. Felix barked. It jumped."* → Query: *"What jumped?"* (`cat`).

1. **Two hubs exist:** `I_cat` (`cat`, `walked in`) and `I_Felix` (`Felix`, `barked`).
2. **On `"It"`:** Outer chooser calls `bind()`. Inner `BindTargetCritic` scores both
   `I_cat` and `I_Felix` (plus `fresh` at cost `0.0`), records `z_choose` and the chosen
   candidate's 14 features $\phi(c^*)$ in the new link slot `(b, k, m)`.
3. **If `bind()` wrongly merges `"It" → I_Felix`:**
   - Normalized mass routes heavily through the `"It"` link ($\mu \approx 0.6$) when
     *"What jumped?"* reads `I_Felix` and answers `Felix` instead of `cat` (high error).
   - Also, if `I_Felix` carries incompatible properties (`barked` vs `cat`), the disputed
     channel $\Delta d$ fires immediately on that link.
   - All three learners receive $\mu \cdot (+v) > 0$:
     - Graph weakens the `"It" → I_Felix` link weight.
     - `BindTargetCritic` raises predicted cost of merging `phi(It, I_Felix)` above `0.0`.
     - `OperatorCritic['bind']` raises cost of calling `bind()` in that ambiguous state.
4. **If `bind()` merges `"It" → I_cat`:**
   - Mass routes through `"It" → I_cat` ($\mu \approx 0.6$) into the correct answer `cat`
     (low error → rebate $v = c_{\text{op}} - R < 0$).
   - All three learners receive $\mu \cdot (-|v|) < 0$:
     - Graph reinforces `"It" → I_cat`.
     - `BindTargetCritic` pushes `Q_bind(phi(It, I_cat))` further below `0.0`.
     - `OperatorCritic['bind']` reinforces calling `bind()` in that state (strictly
       cheaper than skipping `0.0`).
5. **If `"It"` is never queried and expires on rollover:**
   - `settled == False` triggers ordinary step cost $+c_{\text{op}} > 0$ — no extra
     missing-write or wasted-slot heuristic.

---

## 6. Staged Implementation Plan & Verification Gates

| Stage | Scope | Required Tests |
|---|---|---|
| 1 | `BindSymbolLinks` `[B, Kb, M]` witness slab + LTM `ltm_choose_witness` / `ltm_settled` slab (§3) | Allocation, `resize_streams`, checkpoint save/reload identity, atomic rollback on rejected `BreakPacket` |
| 2 | Opt-in `BindTargetCritic` (Option 2 Σ/Π, `H=8`, zero `tanh`/`atanh`/`softplus`) (§2) | Exact `[−1, +1]` bounds, analytic+NS inverse tests under `bf16` autocast disabled, `selected == 0` (`fresh`) boundary test |
| 3 | Coupled `mass × outcome` settlement for `bind()` and `remember()` (§4) | Unit tests: (a) `remember()` used rebate `< 0` vs unused eviction `+c_op`; (b) `bind()` good coref lowers `Q_bind < 0` and `Q_op < 0`; (c) bad merge raises `Q_bind > 0` and weakens only the bad link `m` (leaving earlier good links on `I_k` intact!); (d) contradiction spike blames only offending link `m`; (e) unused link pays `+c_op` on rollover |
| 4 | Integration & held-out anaphora check | Determiner cue (`a` → fresh vs `the`/pronoun → merge) vs shuffled-determiner control; `test_no_backprop_everywhere.py` green |
| 5 | ArborStudio `MPS bf16` acceptance (Antigravity) | `0/1/0` reads, `0/0/0` solves, `0` steady graphs, driver `< 10.66 GiB`, `3× age_gate` reload `1.00` in `<= 109 s` |

### Non-negotiable constraints
- Keep `architecture.bindTargetCritic` default `false` until Stage 5 passes.
- Wrap all fp32/fp64 local-learning matmuls in `torch.autocast(..., enabled=False)`.
- Zero Python witness dicts, zero fixed random seeds, zero skips/`xfail`, zero `nn.Linear`.
- Never touch `.claude/` or `* 2.*` iCloud duplicate files.
