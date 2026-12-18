# Coupled Credit Assignment for `bind()`, `remember()`, and Inner Reader Hooks

**Next-round implementation spec (Item 1.0 / post-cleanup), 2026-12-18.**
Builds directly on [2026-12-18-pre-gpu-lock-cleanup.md](2026-12-18-pre-gpu-lock-cleanup.md)
(Option 2 column-normalized linear Σ + partition-of-unity Π) and
[2026-12-18-attention-sigma-pi-critic.md](2026-12-18-attention-sigma-pi-critic.md)
(`OperatorCritic` + `CostTape`).

Execute **after** §§1–5 of the pre-GPU-lock cleanup round land and verify.

---

## 1. Core Insight: "Bind Everywhere" Into Soft Normalized Identity Subtrees

Decision (Alec, 2026-12-18): borrow credit assignment directly from the **normalized
graph's edge masses** over the temporal-identity subtrees `bind()` creates, instead of
treating `bind()` as a hard discrete outer + inner RL choice.

### The gap in `ReferenceClose.py` today

- `remember()` takes **no arguments**, so outer chooser credit (`OperatorCritic['remember']`)
  plus its LTM birth-witness rebate is all it needs.
- `bind()` decides *which* accessible referent $c \in \{\text{fresh}, I_1, \dots, I_K\}$
  in MTM/LTM explains a mention.
- Today [ReferenceClose.py](../../bin/ReferenceClose.py) scores candidates with a flat
  linear dot product `features.detach() @ self.policy` (`FEATURES = 14`), and under
  `noBackprop=true` (lines 791–794) updates `self.policy` **only** against the immediate
  hard-coded proxy `cost = (1 - f[1]) - f[2]` — ignoring the other 12 features, skipping
  `selected == 0` (`fresh`), and receiving **zero** downstream graph/query credit.

### Why "bind everywhere" beats hard discrete RL

| Approach | Outer `OperatorCritic['bind']` bottleneck | Split-identity / missing-bind blind spot | How `BindTargetCritic` learns |
|---|---|---|---|
| Hard discrete RL (pick 1 candidate or skip) | Must explore *whether* to call `bind()` | Skipping hides candidate merges; bad merge hides `fresh` | Delayed RL over one sampled guess per episode |
| **Bind everywhere (soft normalized subtrees)** | **Removed** — candidate links + `fresh` residual mass $u$ attach softly up front | **Eliminated** — `fresh` and all eligible hubs $I_k$ compete in parallel in one normalized graph pump | **Direct local distillation** of the graph's settled edge masses over the created identity subtrees |

Because the graph uses Option 2 column-normalized Σ, edge weights over a mention's
identity subtree are already real shares of probability/evidence mass in $[0, 1]$ — and
downstream `mass × outcome` credit runs inside the exact same pump infrastructure.

---

## 2. Per-Link `[B, Kb, M]` Buffers & LTM Row Slab

Zero Python dicts, fixed shape, checkpoint-serializable, atomically rolled back on a
rejected `BreakPacket`.

### On `BindSymbolLinks` ([TemporaryPools.py](../../bin/TemporaryPools.py)) — per link `(b, k, m)`

Extend along the existing `[B, Kb, M]` member axis (alongside normalized
`sigma_weight`, `sigma_occ`, `sigma_intension`, `sigma_evidence`):

| Buffer | Shape / Dtype | Meaning |
|---|---|---|
| `link_target_features` | `[B, Kb, M, 14]`, `bf16` | Candidate features $\phi(c)$ of the attached link (or best rejected candidate when `link_is_fresh=True`) |
| `link_is_fresh` | `[B, Kb, M]`, `bool` | `True` for the `fresh` residual-mass link on a mention's identity subtree |
| `link_settled` | `[B, Kb, M]`, `bool` | `True` once settled at least once (prevents double-charging `+c_op`) |
| `link_mass_accum` | `[B, Kb, M]`, `fp32` | Cumulative normalized mass routed through link $(b, k, m)$ |

*(Optional `link_choose_witness [B, Kb, M, D_choose]` is only needed when explicit
chooser-gated `bind()` is enabled; under soft bind-everywhere mode, no outer
`OperatorCritic['bind']` witness is required.)*

### On LTM (for `remember()`) — per idea row

| Buffer | Shape / Dtype | Meaning |
|---|---|---|
| `ltm_choose_witness` | `[N_ltm, D_choose]`, `bf16` | Outer chooser state `z_write` when the row was stored by `remember()` |
| `ltm_settled` | `[N_ltm]`, `bool` | `True` once settled on recall or unused eviction |

### Inner scorer: `BindTargetCritic` (Option 2 Invertible Σ/Π)

Opt-in behind `architecture.bindTargetCritic` in `data/model.xsd` (default `false`).
Replaces `features @ self.policy` with a small invertible Option 2 Σ/Π predictor over
the 14 candidate features $\phi(c)$ encoded on complementary two-pole lanes (`[14, 2]`):
- `H = 8` partition-of-unity Π conjunctions (keeping `log`/`exp` inside Π),
- Column-normalized linear Σ with residual edge-mass $u$ (**zero** `tanh`, `bounded_atanh`,
  or `F.softplus`), producing prior soft link masses $\tilde{w}_0(c) \in [0, 1]$ (with
  `fresh` absorbing the residual mass $u$).

---

## 3. Coupled Normalized `mass × outcome` Update Over Identity Subtrees

**Prerequisite:** Option 2 column-normalized Σ ([2026-12-18-pre-gpu-lock-cleanup.md](2026-12-18-pre-gpu-lock-cleanup.md) §2).

### Step 1 — Soft attach ("bind everywhere")
When a mention opens a binding site, attach soft normalized candidate links into the
eligible temporal-identity hubs $I_1, \dots, I_K$ **plus** a `fresh` residual-mass slot,
initialized from `BindTargetCritic`'s prior $\tilde{w}_0(c)$ (renormalized to sum $\le 1$
with residual $u$ on `fresh`).

### Step 2 — Per-link routed mass $\mu_{k, m}$
When a later query or descent step routes mass $M_k \in [0, 1]$ through hub `I_k`'s
pass-through symbol seat, member link $m$ receives its exact share:
$$\mu_{k, m} = M_k \cdot \tilde{w}_{k, m} \in [0, 1], \qquad
  \tilde{w}_{k, m} = \frac{\text{sigma\_weight}[b, k, m]}{\sum_{m'} \text{sigma\_weight}[b, k, m'] + \varepsilon}$$

### Step 3 — Signed outcome $v \in [-1, +1]$ (no missing-write penalty!)

| Event | Trigger | Signed outcome $v$ |
|---|---|---|
| **Merge contradiction** | Attaching link $m$ to `I_k` spikes the two-pole disputed/`both` channel by $\Delta d_{k, m} > 0$ | $v = +\Delta d_{k, m} > 0$ (immediate blame on link $m$) |
| **Helpful use (rebate)** | Downstream query routes through `I_k` (or recalls LTM row) with low error | $v = c_{\text{op}} - R < 0$ ($R > c_{\text{op}}$; **no hard `0.0` floor!**) |
| **Harmful use (bad merge)** | Downstream query routes through `I_k` with high answer/reconstruction error | $v = +(c_{\text{op}} + \alpha \cdot \text{err}) > 0$ |
| **Unused eviction** | `sigma_scheduled_delete` / refcount → 0 / LTM forgetting / document rollover while `settled == False` | $v = +c_{\text{op}} > 0$ (ordinary step cost only) |

### Step 4 — Graph update + local distillation (inside `LocalLearning.py`, fp32, no autocast)
1. **Graph link weight (`sigma_weight[b, k, m]`):**
   Update with $\delta_{k, m} = \mu_{k, m} \cdot v$ (subtract $\eta_g \delta_{k, m}$, clamp
   $\ge 0$, renormalize over the mention's subtree) — strengthening helpful links and
   draining contradicting/harmful links while leaving earlier good links on `I_k` intact.
2. **Distill `BindTargetCritic` from settled edge masses:**
   Once a subtree settles (or at brick commit for settled links), train `BindTargetCritic`
   via local analytic Σ inverse + batched Newton–Schulz Π inverse at
   `link_target_features[b, k, m]` to match the settled normalized edge-mass share
   $\tilde{w}^*_{k, m}$. Over time, the prior sharpens so hopeless candidates start near
   zero mass and can be pruned cleanly before writing links.
3. **`remember()` outer rebate:**
   On LTM recall or unused eviction, settle `OperatorCritic['remember']` at
   `ltm_choose_witness[row]` with signed target $v$ (allowing $c_{\text{op}} - R < 0$).

### Plain-English walkthrough
Input: *"A cat walked in. Felix barked. It jumped."* → Query: *"What jumped?"* (`cat`).

1. On *"It"*, **bind everywhere** writes soft normalized links in parallel to `I_cat`,
   `I_Felix`, and `fresh` (using `BindTargetCritic`'s prior $\tilde{w}_0$).
2. *"It"* → `I_Felix` immediately sees incompatible properties (`barked` vs `cat`) →
   disputed channel $\Delta d > 0$ drains mass from `I_Felix` toward `I_cat` / `fresh`.
3. *"What jumped?"* routes mass through the remaining identity subtree and gets the
   right answer `cat` (`v = c_op - R < 0`), concentrating edge mass further on `I_cat`
   without blaming `I_Felix`'s earlier `"Felix barked"` link.
4. At commit, `BindTargetCritic` distills directly from those settled masses — learning
   that *recent + compatible properties + matching role* gets high initial mass and
   *contradicting properties* goes near zero.

---

## 4. Audit of `compound`, `interpret`, `symbolize`, `reference_choice`, and `PrimedSymbolReader`

Direct code inspection (2026-12-18) separates the genuinely **starved** hooks from the
operators that need **no** inner critic:

| Component | Location | Finding | Action |
|---|---|---|---|
| **`CompoundLayer`** | [Language.py](../../bin/Language.py) (lines 3584–3665) | Deterministic `meet_ratios` / `fold_cases` forward + `CaseSelection.search_cases` / `decompose_pair` reverse. Ungrounded fallback uses `meaning_kernel` (already covered by `LocalLearning.lane_target`). | **No separate inner critic needed.** |
| **`SymbolizeLayer` / `InterpretLayer`** | [Language.py](../../bin/Language.py) (lines 4713–4765) | Delegates directly to conceptual space maps (already taught by graph local learning + outer chooser). | **No separate inner critic needed.** |
| **`MLPTransformChooser.reference_choice`** (plus `budget_projection`, `operand_order`) | [Language.py](../../bin/Language.py) (lines 6550, 6845) | **NOT a separate operator** — additive context projections inside `_score()`. Currently **starved under `noBackprop=true`** because `LocalLearning.choice_target` ([LocalLearning.py](../../bin/LocalLearning.py), lines 124–149) sends `dh` only into `sp_trunk`. | **3-line fix:** pass `reference_ctx` / `budget` / `order_ctx` into `choice_target` when present and call `real_target(...)` with `dh` on each projection. |
| **`PrimedSymbolReader`** | [Attention.py](../../bin/Attention.py) (lines 483–665) | Only **7 parameters total**: `space_bias [6]` + `consume_gate [1]` (legacy `answer_attention` path). Currently has **no** local rule under `noBackprop=true`. | **2-line fix:** reuse its already-normalized `alpha` distribution to apply `mass × outcome` (`space_mass[s] * v` on `space_bias[s]` and `consume_gate`). |

---

## 5. Staged Implementation Plan & Verification Gates

| Stage | Scope | Required Tests |
|---|---|---|
| 1 | `BindSymbolLinks` `[B, Kb, M]` witness slab + LTM `ltm_choose_witness` / `ltm_settled` slab (§2) | Allocation, `resize_streams`, checkpoint save/reload identity, atomic rollback on rejected `BreakPacket` |
| 2 | Opt-in `BindTargetCritic` (Option 2 Σ/Π, `H=8`, zero `tanh`/`atanh`/`softplus`) (§2) | Exact bounds, analytic+NS inverse under `autocast(enabled=False)`, `fresh` residual-mass test |
| 3 | Soft bind-everywhere attach + coupled `mass × outcome` subtree settlement + `BindTargetCritic` distillation + `remember()` rebate (§3) | Unit tests: (a) `remember()` used rebate `< 0` vs unused eviction `+c_op`; (b) parallel `I_cat` / `I_Felix` / `fresh` subtree shifts mass onto `I_cat` without blaming earlier `I_Felix` links; (c) contradiction spike drains offending link `m`; (d) `BindTargetCritic` distills settled edge masses; (e) unused link pays `+c_op` on rollover |
| 4 | Wire the 3-line `choice_target` → `reference_choice`/`budget_projection`/`operand_order` fix and 2-line `PrimedSymbolReader` `mass × outcome` rule (§4) | Unit tests verifying all 3 context projections and `PrimedSymbolReader.space_bias`/`consume_gate` change cleanly under `noBackprop=true` (zero autograd) |
| 5 | Integration, held-out anaphora / determiner-cue check & ArborStudio `MPS bf16` acceptance (Antigravity) | `0/1/0` reads, `0/0/0` solves, `0` steady graphs, driver `< 10.66 GiB`, `3× age_gate` reload `1.00` in `<= 109 s` |

### Non-negotiable constraints
- Keep `architecture.bindTargetCritic` default `false` until Stage 5 passes.
- Wrap all fp32/fp64 local-learning matmuls in `torch.autocast(..., enabled=False)`.
- Zero Python witness dicts, zero fixed random seeds, zero skips/`xfail`, zero `nn.Linear`.
- Never touch `.claude/` or `* 2.*` iCloud duplicate files.
