# Online Critic, Zero `CostTape` & Full-Bandwidth Chooser

Status: **Design spec (2026-12-21) — scheduled with Item 0.9 (immediately after Item 1.0 closes).**

## 1. Goal & Motivation

Today `OperatorCritic` still buffers the full sentence in `CostTape` (`[cap, B*S, critic.inputs]`, [ViterbiCredit.py](../../bin/ViterbiCredit.py)), and `AttentionNetwork` keeps a frozen, randomly initialized `SigmaPi4Stack` (`self.encoder`, [AttentionNetwork.py](../../bin/AttentionNetwork.py)) solely to compress `SharedEncoding` (`D ≈ 23,500` in `BasicModel_dev4096.xml`) so `CostTape` does not grow by `~1,012 MiB`.

This spec removes both compromises **without narrowing the chooser’s input bandwidth**:

1. **Retire `CostTape`:** Replace the `[cap, B*S, D]` time-indexed backup tape with an online 1-step $\text{TD}(0)$ critic update (plus an optional parameter-shaped $\text{TD}(\lambda)$ eligibility trace if multi-tick terminal credit needs faster propagation).
2. **Preserve full bandwidth & remove the frozen trunk:** Delete the frozen `AttentionNetwork.encoder` projection and feed `[encoded, contact, phase]` directly at full width into each operator’s disjoint `OperatorCritic` slice (Option A of [2026-12-18-attention-sigma-pi-critic.md](2026-12-18-attention-sigma-pi-critic.md)) and into a trainable `network.downward` stack.

Removing the `cap × S` time axis drops state-carry memory by roughly `60–260×`, preserves strict bitwise add/drop operator invariance with nothing frozen, and eliminates a frozen `Pi4 + Sigma4` forward pass on every tick.

---

## 2. Online 1-Step TD(0) Critic Carry (Zero Time-Indexed Tape)

Instead of buffering an entire sentence of up to `cap` ticks before fitting `OperatorCritic`:

- **Pending carry per lane (`[B, D] ≈ 4.3 MiB` at `B=48, D≈23,500` fp32):** Hold only the previous single tick `(state_{t-1}, action_{t-1}, cost_{t-1}, episode_{t-1})`.
- **Per-tick update:** On tick $t$, form the masked 1-step bootstrap target
  $$\hat{G}_{t-1} = c_{t-1} + \min_{a' \text{ legal}} Q(s_t, a')$$
  (or end-of-episode boundary without bootstrapping across rollover), call `OperatorCritic.corrections` (`dw`, `ds`, `db`), and accumulate directly into the brick’s `LocalLearningSession` `'Q'` buffers.
- **Closing-sentence terminal slot (`[B*S, D] ≈ 17 MiB` at `B=48, S=4`):** Retain only the single final tick of each closed sentence so `score()` applies $c_{\text{terminal}}$ once at sentence close (no multi-tick tape).
- **Optional $\text{TD}(\lambda)$ eligibility trace:** Because pure 1-step $\text{TD}(0)$ propagates terminal error backward 1 tick per encounter, add a fixed, parameter-shaped eligibility trace (zero time axis) if Stage 5 or serial reading requires faster multi-tick credit on the first encounter.

### 2.1 Selected-Path Inverse Chaining & Multi-Branch Comparison

- **`argmin` selects an invertible network section:** At tick $t$, choosing operator $a_t$ routes execution through a concrete invertible section $f_{a_t}$. Chaining $f_{a_1}^{-1} \circ \dots \circ f_{a_T}^{-1}$ backward from the terminal target produces intermediate targets $s_{T-1}^*, \dots, s_0^*$ and per-branch inverse residuals $\|s_t^* - s_t\|$ using only the tiny STM tree / chosen action-ID trace (as in `ClosedChain`, [ViterbiCredit.py](../../bin/ViterbiCredit.py)), never a `[cap, B*S, 23,500]` `CostTape`.
- **Branch comparison across compound trees:** A single compound sentence containing multiple phrases (for example, clauses conjoined with an `AND` at the root, or parallel WFF branches) exercises multiple operator sections within one tree. Inverting back down through the root `AND` yields a separate inverse residual for each sub-branch.
- **Role of online $\text{TD}(0)$ / $\text{TD}(\lambda)$:** `OperatorCritic` aggregates these per-branch inverse residuals alongside step and terminal costs online (supplemented by normal exploration across sentences), allowing `argmin` to compare candidate branches at any state $s_t$ with zero time-indexed `CostTape` and full `SharedEncoding` bandwidth.

---

## 3. Online Continuous Control (`network.downward`)

Under the [dual chooser credit strategy](../FormalSpec.md#dual-chooser-credit-cost-to-go-and-cost-inversion), discrete menu selection uses the cost-to-go critic while continuous downward emphasis inverts that critic toward lower cost:

- Carry only `lag` ticks (`lag = 1` standard, `lag = 2` under `twoWayPump`) of downward input, strictly masked by matching `episode` (never across rollover).
- On tick $t$, call `OperatorCritic.corrections(..., input_role='control')` to invert `-z.clamp_min(0.)` through `cost_pi_inverse` (`8 × 8` per executed operator) and apply `real_target(network.downward, ...)` online.
- Sensory world-model learning stays strictly anchored to independent reconstruction evidence.

---

## 4. Full-Bandwidth Direct Readout (Retiring Frozen `AttentionNetwork.encoder`)

With `CostTape` gone, keeping the full `SharedEncoding` bandwidth (`D ≈ 23,500`) no longer multiplies across `cap × S`:

| Tensor | Shape (at `B=48, S=4, R+1≈96, H=8, D≈23,500`) | Size (fp32) |
| --- | --- | ---: |
| Old `CostTape.state` (full width) | `[65, 192, 23,500]` | `~1,119 MiB` |
| New pending carry (1 tick/lane) | `[48, 23,500]` | `~4.3 MiB` |
| New closed-sentence final slot | `[192, 23,500]` | `~17.2 MiB` |
| `OperatorCritic.cost_pi` + accumulator | `2 × [96, 8, 23,500]` | `~138 MiB` |
| `cost_pi_inverse` (executed rows only) | `≤ [R+1, 8, 8]` | `< 0.03 MiB` |

- Delete `self.encoder` (`requires_grad_(False)`) from `AttentionNetwork`.
- Feed `[encoded, contact, phase]` directly into each operator’s disjoint `OperatorCritic` slice (`cost_pi` / `cost_sigma`).
- Give `network.downward` its own trainable `sigma_pi_stack` reading `encoded` directly.
- See [Attention.md](../Attention.md#dual-chooser-credit-cost-to-go-and-cost-inversion) and [2026-12-18-attention-sigma-pi-critic.md](2026-12-18-attention-sigma-pi-critic.md) (Option A).

---

## 5. Acceptance Checks & Metal Gates

1. Zero `CostTape` allocations in [ViterbiCredit.py](../../bin/ViterbiCredit.py) / [SentenceAttends.py](../../bin/SentenceAttends.py); zero frozen `requires_grad=False` shared projection trunk in [AttentionNetwork.py](../../bin/AttentionNetwork.py).
2. Strict bitwise add/drop operator invariance (`test_cost_critic_add_train_drop_not`).
3. Rollover isolation: no bootstrap or `dx` link crosses an `episode` boundary on either `lag = 1` or `lag = 2` (`twoWayPump`).
4. Retained age `1.00` (`MM_early.xml`), Stage 5, and reading convergence (evaluating pure $\text{TD}(0)$ first, then parameter-shaped $\text{TD}(\lambda)$ if needed).
5. ArborStudio Metal sign-off: `2_mlx_brick_128` stays under the `9.83 GiB` (`0.35`) watermark with `0` warm rebuilds, and `4_speed_fuse8` maintains `>= 200 w/s` steady throughput.
