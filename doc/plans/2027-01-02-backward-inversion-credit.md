# Backward-Inversion Credit Along the Executed STM/Graph Chain (Retiring Q-Learning)

**Status:** Proposed (nothing built yet; staged after Codex integrates Host LTM).  
**Date:** 2027-01-02  
**Base:** `2073f562d3`  
**Related:** [`ViterbiCredit.py`](../../bin/ViterbiCredit.py), [`LocalLearning.py`](../../bin/LocalLearning.py), [`CompactSTM.py`](../../bin/CompactSTM.py), [`Salience.py`](../../bin/Salience.py), [`MotorCortex.py`](../../bin/MotorCortex.py), [`2027-01-01-affective-transfer.md`](2027-01-01-affective-transfer.md), [`2027-01-02-host-ltm-and-compiled-brick-break.md`](2027-01-02-host-ltm-and-compiled-brick-break.md).

---

## 1. Motivation & Why Retire Q-Learning

Today, online control credit in [`ViterbiCredit.py`](../../bin/ViterbiCredit.py) uses 1-step off-policy Q-learning (`OnlineCredit.bootstrap` / `SparseCritic`):

$$y_t = c_t + \min_{a' \in \text{legal}(s_{t+1})} Q(s_{t+1}, a')$$

That scalar cost-to-go $Q(s, a)$ is projected back into `Cortex.read` and `downward` attention emphasis through ridged pseudoinverses (`td.cortex_control`, `td.transfer`, `td.control`). While that keeps the world model orthogonal to reward, it has three serious drawbacks:

1. **Low-bandwidth credit:** A single scalar TD error has to steer high-dimensional attention heads, graph extraction, and multi-step operator timing. On `s1_conceptualize`, `previous_word`, and `degraded_word`, students collapse to a single class or never select `recall`.
2. **Extra machinery & compute:** Maintaining `SparseCritic`, `OnlineCredit`, `min_a Q`, and three ridged pseudoinverses adds significant per-brick compute, memory, and compile complexity.
3. **Duplicate learning rule:** Every perceptual, conceptual, and motor layer already learns purely locally from forward/inverse residuals (`fwd + rev`). Control and attention can use the **same** principle by inverting the terminal residual backward along the executed STM/graph chain.

The repository already contains ~40% of the required machinery: `ClosedChain.recover()` in [`ViterbiCredit.py`](../../bin/ViterbiCredit.py), `LocalLearning.closed_targets()` in [`LocalLearning.py`](../../bin/LocalLearning.py), and the exact executed tree recorded in [`CompactSTM.py`](../../bin/CompactSTM.py) (`Forest`).

---

## 2. Architecture

### 2.1 Root Target Inversion

At sentence close (or when a terminal outcome arrives):

- **Supervised / output-residual tasks:** Invert the terminal output residual (desired vs. emitted motor/answer canvas) through [`MotorCortex.py`](../../bin/MotorCortex.py) and `Salience.descend_orders` ([`Salience.py`](../../bin/Salience.py)) to obtain a desired root concept field $f_{\text{root}}^*$ (with residual $\Delta f_{\text{root}} = f_{\text{root}}^* - f_{\text{root}}$).
- **UCS-only tasks (no target answer, e.g., Animus conditioning):** Seed `ClosedChain.recover()` from the **realized** root weighted by signed $-c_{\text{ucs}} = \text{pleasure} - \text{pain}$, combined with `DelayEligibilityTrace` across `perceptDelay` in [`LocalLearning.py`](../../bin/LocalLearning.py). This propagates signed bodily affect along the exact executed chain with zero `min_a Q` bootstrap.

### 2.2 Backward Walk Over Executed STM/Graph Edges

Extend `ClosedChain.recover()` over `CompactSTM.Forest` edges in reverse execution order (`edges.flip(0)`):

| Executed edge / operator | Backward inverse rule |
| :--- | :--- |
| Structural (`part`, `union`, `intersection`, `complement`, `overlap`) | Split incoming target support back onto active operands (`left`, `right`) weighted by their recorded support. |
| `not` | Flip poles (`(p+, p-) → (p-, p+)`). |
| `activate(slot)` | Route incoming target back to the referenced STM slot's earlier step. |
| `recall()` | Route incoming target back to the MTM/LTM cue that retrieved the row. |
| Arithmetic (`add`, `subtract`, etc.) | Exact `(0.5, -0.5)` pseudoinverse already implemented in `ClosedChain.recover()`. |
| `blink` / timeout / decay | No operand edge to invert; carries zero backward signal. |

### 2.3 Purely Local Updates (Zero Q-Learning)

Every layer consumes the dense signal recovered at its own step:

1. **Graph Σ/Π:** `LocalLearning.closed_targets` (existing path through `Salience.descend_orders`, using the same Sigma and log-Pi receipts as local reconstruction).
2. **Continuous Attention (`Cortex.read`, `heads`, `orders`, `downward`):** Direct dense vector target $h_t^* - h_t$ at each active step on the backward chain. No scalar TD projection through `td.cortex_control` or `td.transfer`.
3. **Discrete Operator Selection:**
   - **Active contributing edges** (executed edges on the backward chain carrying non-zero recovered signal that reduce the output residual) are reinforced locally at `(state_t, op_t)`.
   - **Dead / unused branches** (executed operators whose outputs never reach the completed root) or high-residual branches are suppressed locally.
   - **Exploration (unexecuted edges):** Backward inversion can only invert executed edges. Retain lightweight stochastic exploration (Boltzmann / ε-greedy over legal operators) during training plus automatic `store()` so candidate paths (`activate`, `recall`, etc.) are exercised and immediately credited.

---

## 3. Architectural Invariants

Backward-inversion credit **must** preserve every standing invariant:

- **Concepts remain 100% valence-free:** UCS signals stay strictly on `Proprioception.ucs_seats()` (`222:224`), episodic memory logs, and signed credit seeds.
- **Strict epistemic orthogonality:** Truth poles, luminosity, sensory reconstruction, and `LTM0.trust` are never warped by `-c_ucs`.
- **`Proprioception.SEATS == 256` unchanged**; `ucs_seats() == slice(222, 224)`.
- **`AttentionRF.Cortex` strictly graph-only**; no `Articulation.py` bypass.
- **`CompactSTM` (default) & `piProductNormalization=true` compatible**, with zero shape changes across bricks.
- **`Sleep.CONSOLIDATION_MIN_AGE = 1.0`**; `remember` / `forget` remain disabled.
- **Continuous partial-sentence brick carry compatible:** For a sentence spanning brick `N → N+1` (per [`2027-01-02-host-ltm-and-compiled-brick-break.md`](2027-01-02-host-ltm-and-compiled-brick-break.md) §11), backward inversion runs over the fixed-shape carried chain when that sentence completes, with zero cross-sentence bleed after masked reset.

---

## 4. Staged Rollout & Retirement Plan

1. **Stage A — Opt-in (`creditMode=inversion`):** Keep `OnlineCredit` / `SparseCritic` as the baseline while implementing backward-inversion credit behind `creditMode=inversion`, covering all edge types in §2.2 and the UCS-only fallback in §2.1.
2. **Stage B — Head-to-head comparison:** Benchmark `creditMode=inversion` vs. `OnlineCredit` on `s1_activate`, `s1_conceptualize`, `previous_word`, `degraded_word`, the Animus conditioning battery, and `make speed_gate` (`mps`, `bf16`, `mlx-native`).
3. **Stage C — Default flip & Q-learning retirement:** Once Stage B matches or beats baseline across learning and throughput, flip the default to `creditMode=inversion` and remove `OnlineCredit`, `SparseCritic`, `min_a Q`, and the ridged pseudoinverse plumbing (`td.control`, `td.cortex_control`, `td.transfer`).

---

## 5. Verification Criteria

- **Exact per-operator inverse unit tests:** Structural ops, `not`, `activate(slot)`, `recall()`, and arithmetic recover exact operand targets (including empty/dead-branch zeroing).
- **Dead-branch suppression test:** An executed operator that does not contribute to the closed root receives zero positive reinforcement and is suppressed relative to contributing edges.
- **UCS-only Animus test:** With zero text/target answer, signed `-c_ucs` propagates along the executed chain (and `DelayEligibilityTrace`) with zero `min_a Q` calls and zero concept-valence mutations.
- **2-brick `scan-cpu` exact sequential tick parity** with `--audit-learning` (fresh `--out`).
- **On `ArborStudio.local` (`mps`, `bf16`, `mlx-native`):**
  - `make speed_gate`: steady `>= 300 w/s`, `mlx_rebuilds = 0`, `program_rebuilds = 0`, `graphs = 0`, `[AMP] bf16 active on mps`.
  - `make age_gate` (fresh `--output` and `--corpus`): report `achieved_age`, per-stage accuracy / qualified / collapse, and exact **trials and sentences** (never epochs alone).
