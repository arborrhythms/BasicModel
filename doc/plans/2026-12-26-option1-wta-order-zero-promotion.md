# Option 1: Competitive Hebbian (WTA) Sharpening & Organic Order-0 Promotion

**Date:** 2026-12-26
**Milestone:** Item 0.5 (Developmental Aging — `"This is Felix."`)
**Related:** [Implicit Grounding & Same-Order Sequence Unification](2026-12-26-implicit-grounding-and-same-order-unification.md)

## 1. Context & Empirical Finding

After merging `origin/codex/cpu-learning-closeout` (`d4afa67921`, `make speed_gate` **321.13 w/s**, `0` rebuilds) and updating `ScalarPercepts.join` (`bin/ScalarPercepts.py`) to extend `owner._percept_field` with joined scalar basic percepts, a receipt spy confirmed that scalar atom `5` (and place atom `6`) now enter the order-0 `LocalLearning` receipt (`ids = [0, 1, 2, 3, 4, 5, 6]`, `obs = (7, 1, 2, 2)`, `down = (4181, 1, 2, 2)`).

However, a 30-epoch organic probe on `data/MM_early.xml` with `[('Felix', 0.5), ('Ciao', 1.0), ('Aster', 2.0)]` and **zero** explicit bypass calls (`declare`, `declare_word`, `teach_definitions`, `bind_indexicals`, `show_objects`) showed that `order_zero.candidate_weight` still decays exponentially toward zero:

| Metric | Epoch 1 | Epoch 5 | Epoch 15 | Epoch 30 |
| :--- | :---: | :---: | :---: | :---: |
| `total norm` (`ep10`: `0.0091`) | `0.0431` (init) | — | — | — |
| `s=0.5 (atom 5)` `sum` (`top1/sum`) | `0.001159` (`0.124`) | `0.000746` (`0.130`) | `0.000240` (`0.148`) | `0.000039` (`0.188`) |
| `s=1.0 (atom 12)` `sum` (`top1/sum`) | `0.000782` (`0.107`) | `0.000496` (`0.112`) | `0.000153` (`0.128`) | `0.000024` (`0.154`) |
| `s=2.0 (atom 19)` `sum` (`top1/sum`) | `0.001354` (`0.079`) | `0.000859` (`0.084`) | `0.000268` (`0.096`) | `0.000042` (`0.120`) |
| `identity.word_rows` | `{}` | `{b'Felix': 26, b'Ciao': 28, b'Aster': 30}` | same | same |
| `basic_percepts` length | `21` | `24` | `24` | `24` |
| `brought` / `interpret` / `s1` | `{}` / `None` / `0` | `{}` / `None` / `0` | `{}` / `None` / `0` | `{}` / `None` / `0` |

Note that `top5_idx` never changed ranking across all 30 epochs, and used scalar column `col 5` shrank slightly *faster* (`0.0726×` after 10 epochs) than unused column `col 100` (`0.0962×`).

### Root causes
1. **Zero reconstruction error on step 1:** `Salience.rows_asked` (`bin/Salience.py`) normalizes by `||w[:, col]||^2`, so any diffuse random column of `~1e-5` weights reconstructs an isolated scalar percept to `0.99999988` (`obs[5] = 1.0`, `diff[5] = -1.19e-7`). There is no reconstruction error left to grow or sharpen a single symbol.
2. **Uniform decay dominates:** `SparseGraph.narrow_pool(..., shrink)` (`bin/SparseGraph.py`) and `CandidateBudget` L1 projection (`bin/CandidateBudget.py`) shrink all rows toward zero while `oja_frame` receives only tiny `~1e-5` candidate activations.
3. **No organic promotion:** `WordIdentity` / `BasicPercepts` *do* organically unify recurring words into durable basic-percept rows, but nothing promotes either durable word rows or scalar percepts into `rf_live`, `brought`, or `interpret`.

---

## 2. Option 1 Design — Gentle Column Power-Skew & Unity Row Normalization

### Scope
Applies uniformly to **all** observed order-0 basic percepts (`obs[..., 0] > 0`) — scalars, durable words from `WordIdentity`, and pixels — with zero modality-specific branching.

### Rule (single parameter `ε = 1.0`)
Rather than a separate hard-WTA update with two learning rates (`η_wta`, `η_inh`), skew the existing nonnegative `order_zero.candidate_weight` matrix directly using a single replicator/Sinkhorn power-skew inside `LocalLearningSession` (`ε = 1.0`, i.e., `share^2`, since `SigmaPiOperator.advance_frame` damps each tangent step by ~4× per commit):

1. **Track active observed columns on device (`LocalLearningSession.append`, `order == 0`):**
   Mark every column `j` in `ids` with `obs[j, ..., 0] > 0` in a 1D float mask `_o0_active_cols` (using branchless `index_put_(..., accumulate=True)`, zero host sync, CPU/MPS-safe).
2. **Column power-skew & mass growth (`LocalLearningSession.commit`, before `SparseGraph.adopt`):**
   For each active column `j` in `w = candidate_weight.clamp_min(0)`:
   ```
   col_sum     = sum_r w[r, j]
   share       = w[:, j] / max(col_sum, 1e-12)
   skewed      = share ** (1 + ε)
   skewed      = skewed / max(sum_r skewed, 1e-12)
   target_mass = col_sum + ε * max(0, 1 - col_sum)
   w[:, j]     = skewed * target_mass
   ```
3. **Linear unity row cap (no row-side 1-hot skew):**
   ```
   w[r, :] = w[r, :] / max(sum_j w[r, j], 1.0)
   ```

### Architectural Principle: Symmetry Breaking Belongs on `Sigma` (Columns Only), Not `Pi`
- **`Sigma` (disjunction / equivalence class):** Column-only symmetry breaking (`ε`) belongs on `Sigma` so one winning equivalence class claims each member instead of spawning duplicate clone classes. Row-side 1-hot skew (`row_eps`) does **not** belong on `Sigma`, because collapsing a `Sigma` row to a single input destroys multi-member equivalence classes.
- **`Pi` (conjunction / many-to-many part–whole):** Neither row-1-hot nor column-exclusivity belongs on `Pi`, since a `Pi` row conjoins multiple distinct parts (product of unity) and each part can belong to many wholes.
- **No wasteful 1-to-1 wrapper:** Mapping every individual basic percept 1-to-1 into its own order-0 concept symbol is wasteful. Order-0 `Sigma` rows should earn their seats by grouping equivalent basic percepts into equivalence classes rather than wrapping singletons just to satisfy `brought` checks.

### Why this helps (and its remaining boundary)
- **Prevents duplicate classes (column exclusivity):** Power-skewing `share^(1+ε)` amplifies the leading row on each observed column while suppressing runners-up; `target_mass` lifts the column sum toward `1.0` instead of letting it decay to zero under `CandidateBudget` / `narrow_pool`.
- **Remaining boundary (row cap vs. equivalence classes):** Under `row_sum <= 1.0`, `M` co-occurring members of a single equivalence class cannot all hold weight `~1.0` in one row and can spill into flat clone blocks (e.g., `3` rows sharing `4` members at `~0.25` each). Addressing that belongs to deciding whether `Sigma` uses per-edge `<= 1` (`L∞`) bounds and/or letting `BasicPercepts` participate directly without a 1-to-1 `brought` wrapper (Section 6).
- **Same-order co-activation (`"ba"` + `"by"` → `"baby"`):** Because updates occur inside `LocalLearningSession.commit()` right before `SparseGraph.adopt(...)`, `stage_pool` incorporates the skewed weights into the SVD frame `(u, s, v)`, keeping unified units at order 0 (no lowering across orders).

All updates stay inside `LocalLearningSession` before `commit()` / `CandidateBudget.project` / `SparseGraph.stage_pool`, preserving `noBackprop=True` and CPU/Metal parity.

---

## 3. Organic Promotion Gate (Review Checkpoint)

Reuse the existing `SparseGraph` promotion machinery (`rf_live`, `rf_indices`, `rf_weights`, `rf_stability`, `promote_frame` in `bin/SparseGraph.py`) rather than introducing a parallel table.

A candidate row `s` in `order_zero` becomes promotion-eligible for its peak percept `j* = argmax_j w[s, j]` when **all four** gates hold:

1. **Peak weight:** `w[s, j*] >= min_weight` (proposed default: `0.35`–`0.50`)
2. **Row concentration:** `top_k_sum / row_sum >= min_concentration` (existing `Layers.promotion_plan` gate, proposed default: `0.50`–`0.70`)
3. **Column dominance:** `w[s, j*] / col_sum(j*) >= min_col_dominance` (proposed default: `0.60` — enforces 1 symbol per object, not duplicate winners)
4. **Temporal stability:** `rf_stability[s] >= K` consecutive bricks/presentations (proposed default: `K = 2` or `3` — filters one-off noise)

### Actions on promotion into `rf_live` slot `dest` (seated row `row`)
- Record `brought[j*] = row` (replacing `ScalarPercepts.declare` and `TeachingMaterials.show_objects`).
- If `j*` is a durable word basic percept registered in `WordIdentity` (`raw` bytes), bind `owner.interpret` to `(raw, concept_id_at_row(row))` organically (replacing `Interpret.declare_word` on the training path).
- Make **no** explicit `new_concept()` or `teach_definitions()` calls in `Teacher.py` or `TeachingMaterials.py`.

---

## 4. Downstream Unblocking

Once scalars and words organically populate `brought` and `interpret`:

- `ScalarPercepts.commit` (`bin/ScalarPercepts.py`) finds `owner.interpret.word_for_form(form)` and records observations in `PerceptCollections`.
- `GroundedSequence.observed` / `keep` (`bin/GroundedSequence.py`) finds `brought.get(atom)` and records cross-modal transitions (`s1` relations in `ltm_store.parts`).
- `Sleep` / `Consolidation` (`bin/Sleep.py`, `bin/Consolidation.py`) replays and consolidates those `s1` relations automatically.
- Discourse-local indexical binding (`"this"` → perceived object) routes through MTM `bind_links` / temporary graph nodes on co-occurrence instead of `owner._indexical_bindings` / `indexicals_in(...)` Python string parsing.

---

## 5. Phased Rollout & Explicit Bypass Teardown Checklist

- **Stage A — Sharpening only (NO promotion yet):**
  - Implement column power-skew + unity row normalization (`ε = 1.0`) on `order_zero.candidate_weight` inside `LocalLearning`.
  - Re-run the 50-epoch organic `MM_early.xml` probe (no bypasses) and verify scalars (`0.5, 1.0, 2.0`) and durable words (`Felix, Ciao, Aster`) each sharpen to 1 distinct dominant candidate row (`top1/col_sum > 0.7`, `w[r*, j] > 0.5`, distinct argmax).
  - Verify `make speed_gate` (`>= 290.98 w/s`, `0` rebuilds) and `make age_gate` (`1.00`).
- **Stage B — Organic promotion (after review of Stage A results and this doc):**
  - Wire the 4-gate `rf_live` → `brought` / `interpret` promotion path.
  - Add `test/test_implicit_symbol_grounding.py` covering multiple distinct intensity objects and repeated word output (`"baby"`, `"Felix"`, `"this"`).
- **Stage C — Teardown explicit bypasses:**
  - Remove `ScalarPercepts.declare` (`bin/ScalarPercepts.py`).
  - Remove `TeachingMaterials.show_objects` (`bin/TeachingMaterials.py`).
  - Remove `GroundedSequence.teach_definitions`, `bind_indexicals`, `release_indexicals`, `indexical_form`, and `_indexical_bindings` / `_indexical_objects` (`bin/GroundedSequence.py`, `bin/Teacher.py`, `bin/Models.py`, `bin/Output.py`).
  - Audit and remove production `Interpret.declare_word` callers (`bin/Interpret.py`).
  - Migrate `test/test_indexical_prerequisites.py` to the implicit path.
  - Verify full targeted CPU suite, `test_doc_links.py`, `make speed_gate`, and `make age_gate`.

---

## 6. Open Questions for Review

1. **Column skew parameter `ε`:** Confirm whether `ε = 1.0` (column `share^2`, after `advance_frame`'s ~4× tangent damping, applied to `Sigma` columns only and never `Pi`) gives smooth, stable class assignment without collapsing prematurely onto noise.
2. **Per-edge `L∞ <= 1` vs. `row_sum <= 1` on `Sigma`:** Decide whether order-0 `Sigma` equivalence classes should use per-edge `<= 1` bounds (allowing `M` members at `~1.0` in one row without spilling into clone blocks) instead of `row_sum <= 1.0`.
3. **Direct `BasicPercepts` participation vs. `brought` wrapper:** Decide whether `GroundedSequence.observed`, `ScalarPercepts`, and `PerceptCollections` should accept atomic basic percepts directly instead of requiring a 1-to-1 singleton order-0 `brought` wrapper row for every scalar or word.
4. **Promotion pause point:** Confirm we stop and inspect Stage A metrics (weights, dominance, distinct argmax, `speed_gate`, `age_gate`) before enabling Stage B promotion into `brought` / `interpret`.

---

## 7. Stage A Sweep & Balanced Placement Cross-Link

### Column-only skew sweep (`MM_early.xml`, no bypasses)

| Object | `ε = 0.05` (Ep 200) `top1/col` (`col_sum`, row) | `ε = 0.10` (Ep 200) `top1/col` (`col_sum`, row) | `ε = 1.0` (Ep 100) `top1/col` (`col_sum`, row) |
| :--- | :---: | :---: | :---: |
| `SCALAR Felix (0.5)` | `0.097` (`0.896`, r48) | `1.000` (`0.096`, r2) | **`0.984`** (`0.333`, r44) |
| `SCALAR Ciao (1.0)` | `0.305` (`0.094`, r55) | `0.099` (`2.262`, r26) | **`0.738`** (`0.629`, r12) |
| `SCALAR Aster (2.0)` | `0.126` (`0.123`, r26) | `0.173` (`0.718`, r61) | **`0.951`** (`0.549`, r3) |
| `WORD Felix` (`bp 21`) | `0.243` (`0.102`, r17) | `0.523` (`0.291`, r41) | **`0.923`** (`0.356`, r8) |
| `WORD Ciao` (`bp 22`) | `0.608` (`0.003`, r46) | `1.000` (`0.099`, r2) | **`0.600`** (`0.691`, r42) |
| `WORD Aster` (`bp 23`) | `0.791` (`0.043`, r55) | `0.552` (`0.230`, r41) | **`0.675`** (`0.697`, r22) |
| **All 6 distinct?** | No (`[48, 55, 26, 17, 46, 55]`) | No (`[2, 26, 61, 41, 2, 41]`) | **Yes** (`[44, 12, 3, 8, 42, 22]`) |

*(Note: with `ε = 1.0`, `share^(1+ε) = share^2` and `col_sum + ε(1 - col_sum) = 1.0`, overcoming `advance_frame`'s ~4× tangent damping and `narrow_pool` shrinkage. `ε = 0.05` decays below the shrinkage floor and `ε = 0.10` sits on the collision boundary.)*

### Conceptual-space placement forces

Because $\Pi$ repulsion cannot separate clone symbols ($P_{ij} = 1 \implies 1 - P_{ij} = 0$), weight-space $\Sigma$ symmetry breaking is complementary to position-space placement forces. See [Balanced $O(1/n)$ Mereological Placement Force](../CodeMereology.md#balanced-o1n-mereological-placement-force-sigma-pull-vs-pi-push) for the static analysis showing how scaling both $\Sigma$ pull and $\Pi$ push by $1/n$ with matching $[0, 1]$ cosine normalization yields a well-ordered, well-distributed conceptual space with scale-invariant step size.
