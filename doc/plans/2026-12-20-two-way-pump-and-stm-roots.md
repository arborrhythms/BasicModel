# Concurrent Two-Way Pump, Local Predictive/Active-Inference Credit & Isolated STM Roots (v1.0)

Status: **Approved v1.0 design spec (2026-12-20).** Complements [Attention on Cognitive State](2026-12-20-attention-on-cognitive-state.md) and [Reversible Bias Normalization](2026-12-20-reversible-bias-normalization.md). Introduces a 1-round staggered concurrent ascent/descent pump, stage-local predictive vs. active-inference error routing, explicit STM root isolation, and concrete v1.0 credit/scale fixes for `OperatorCritic`.

## 1. Concurrent Two-Way Pump (1-Round Pipeline)

Today each cognitive round runs serially (`Ascent(t) → Attention(t) → Descent(t)` in [GraphPump.py](../../bin/GraphPump.py)), making `Descent(t)` wait for all conceptual orders $0 \to L$ of `Ascent(t)` and for Attention to decide.

With `architecture.twoWayPump` (opt-in `false` until parity and speed gates pass), the main graph (`PS ↔ CS ↔ SS`) runs **both directions concurrently** with a 1-round stagger:

| Stream (round $t$) | Path | Inputs & Receipts | Outputs |
| --- | --- | --- | --- |
| **`Ascent(t)`** | $0 \to 1 \to \dots \to L$ | Raw sensory bank gated by $\hat{x}^{(0)}_{t-1}$ via `combine_top_down` | Forward activations $x^{(k)}_t$, `HeldOrder` gains $g^{(k)}_t$, apex features for Attention |
| **`Descent(t)`** | $L \to \dots \to 1 \to 0$ | Round $t-1$'s apex focus / will / motor intent; round $t-1$'s `HeldOrder` gains $g^{(k)}_{t-1}$ and upward algebraic inverses $f_k^{-1}$ | Next-round sensory gate $\hat{x}^{(0)}_t$, `act()` motor cortex writes, proprioception updates (focus `.where`/`.when` + $K$ internal RNN rows) |

- **Episode boundaries (`+1` round latency):** Round `0` ascends initial percepts while `Descent(0)` is opening/idle. Subsequent rounds overlap new perception with the previous round's downward execution. The final motor stroke lands 1 round after the final ascent (matching the spirit of `pipelinedRounds` / `laggedRounds` in [model.xml](../../data/model.xml)).
- **Reversible-bias consistency:** Using round $t-1$'s `HeldOrder` gains $g^{(k)}_{t-1}$ ([GraphPump.py](../../bin/GraphPump.py)) matches the exact denominators from the ascent that produced round $t-1$'s apex, keeping divisive-normalization inversion exact.
- **Hardware scaling:** Cuts the serial critical path from $2L$ stages to $L$ without halving total FLOPs. Low-batch / interactive runs (`B = 1..8`) approach $1.5\times\text{–}1.9\times$ on the pump from reduced dependency latency; saturated `B = 48, S = 4` runs gain primarily from L2/SLC weight reuse across forward/inverse passes and filling core bubbles across small high-order and wide low-order sparse kernels.
- **STM/WFF consistency rule:** Attention at the apex of round $t$ may mutate STM (`intake`, `merge`, `modify`, `not`, `done`). No grammar or STM read may assume `Descent(t)` already executed round $t$'s own operator; `act()` and sensory gating ride `Descent(t)` for round $t-1$'s committed intent.
- **Future follow-up (deferred):** Per-order laminar/Jacobi pipelining (reading each sparse $W^{(k)}$ once per round in a single fused bidirectional kernel) is deferred because it trades maximum memory-bandwidth sharing for $+L$ rounds of propagation latency.

## 2. Stage-Local Input/Output Errors & Anti-Hallucination Split

At every reversible stage $k$ (mapping order $k-1 \to k$ with forward $f_k$ and algebraic inverse $f_k^{-1}$), `Ascent(t)` supplies bottom-up $x^{(k)}$ and `Descent(t)` supplies top-down $\hat{x}^{(k)}$ (merged for inference via `combine_top_down` in [2026-12-20-attention-on-cognitive-state.md](2026-12-20-attention-on-cognitive-state.md)). Two local errors are directly available with zero extra passes:

$$e_{\text{out}}^{(k)} = \hat{x}^{(k)} - x^{(k)}, \qquad e_{\text{in}}^{(k)} = f_k^{-1}(\hat{x}^{(k)}) - x^{(k-1)} = \underbrace{\bigl(f_k^{-1}(\hat{x}^{(k)}) - f_k^{-1}(x^{(k)})\bigr)}_{\text{DTP transported error}} + \underbrace{\bigl(f_k^{-1}(x^{(k)}) - x^{(k-1)}\bigr)}_{\text{pure autoencoding residual}}.$$

Because $\hat{x}^{(k-1)} = f_k^{-1}(\hat{x}^{(k)})$, the input error of stage $k$ automatically equals the output error of stage $k-1$, yielding one consistent discrepancy field across the hierarchy (and recovering both the DTP step of [LocalLearning.py](../../bin/LocalLearning.py) and the local reconstruction residual in a single pass).

### Hard Learning Boundary: Prediction Error vs. Desire/Will Error

Inference unifies expectation and will via `combine_top_down`, but **learning must keep their directions of fit strictly separated**:

| Error signal | Source of $\hat{x}^{(k)}$ | What it trains | Never trains |
| --- | --- | --- | --- |
| **Autoencoding residual** | $f_k^{-1}(x^{(k)}) - x^{(k-1)}$ | World-model $\Sigma/\Pi$ weights | — |
| **Expectation / prediction error** | Context/WFF prediction $\hat{x}_{\text{pred}}^{(k)} - x^{(k)}$ | World-model $\Sigma/\Pi$ weights | — |
| **Desire / will discrepancy** | Goal/attention $\hat{x}_{\text{will}}^{(k)} - x_{\text{obs}}^{(k)}$ | Motor cortex (`act()`), attention shifts, Q-value control | **World-model $\Sigma/\Pi$ weights** (prevents wishful hallucination) |

- **Four-valued lane behavior:** Under `'multiplicative'` `combine_top_down`, absent perception $(0, 0)$ paired with desired will $(1, 0)$ produces $(0, 0)$ sensory activation (zero hallucination) while preserving a maximal $(+1, 0)$ discrepancy until action brings the desired percept into view.
- **Optional goal-shaping (deferred):** If goal-directed shaping of internal conceptual weights is later needed without overwriting perception, compare a goal-nudged pass against the free expectation pass via Equilibrium Propagation, $\frac{1}{\beta}(z_{\text{nudged}}^{(k)} - z_{\text{free}}^{(k)})$.

## 3. Isolated STM Roots (Zero Bottom-Up Inputs, Zero Automatic Descent)

Verbal/WFF working memory cannot rely on Attention learning to suppress raw bottom-up overwrite: silent attention $a = (0, 0)$ still passes $\alpha x$ at initialization, `Against` polarity means negation/clear rather than "freeze and ignore," and multiplicative gating wipes active nodes when gaze leaves ($x \to 0$).

Instead, **STM (the WFF tree) is isolated purely by topology** — no boolean overwrite flag and no per-round shield action:

1. **In-degree 0 from bottom-up ascent:** Ascent never writes to STM nodes. Incoming sensory ticks cannot corrupt partial WFFs, and active STM slots never crowd the `DividingNeuron` normalization denominator of conceptual orders.
2. **No automatic downward descent:** On ordinary mid-sentence rounds (`publish == False`, matching [GraphPump.py](../../bin/GraphPump.py)), STM does **not** project automatically into `PS ↔ CS ↔ SS`. Attention, [WffCompiler.py](../../bin/WffCompiler.py) (`evaluate`), and `act()` read the STM tree directly.
3. **Exactly two explicit, event-driven bridges to the main graph:**
   - **On `close` / `publish`:** Project the completed WFF idea onto Cognitive State / LTM (`GraphPump.apply`), where consolidated concepts acquire normal bidirectional edges for future bottom-up recognition.
   - **On explicit `visualize` / `imagine`:** Seed `Descent.seed` from the requested STM root only when perceptual grounding is explicitly invoked (`GraphPump.intent`).

## 4. Q-Learning Credit, Parameters & `OperatorCritic` Contract

### Exact Characterization

BasicModel's critic credit is **not** full BPTT; it combines two distinct mechanisms:
- **Temporal credit (`CostTape.returns` in [ViterbiCredit.py](../../bin/ViterbiCredit.py)):** Episodic **TD(1)** exact suffix return $G_t = \sum_{\tau=t}^{T} c_\tau + c_{\text{terminal}}$ (with `Bellman.observe` providing a separate 1-step TD(0) semi-gradient path). Cross-time `dx` transport in [LocalLearning.py](../../bin/LocalLearning.py) reaches only **1 round back** (`dx[1:]` → `tape.state[:-1]`).
- **Spatial credit (`stage_target` in [LocalLearning.py](../../bin/LocalLearning.py), `OperatorCritic.corrections` in [AttentionNetwork.py](../../bin/AttentionNetwork.py)):** Weight steps are normalized Kaczmarz/NLMS updates ($\Delta W \propto e\,x^\top / (\|x\|^2 + \varepsilon)$), and input transport is Difference Target Propagation / Gauss-Newton:
  $$\Delta x_{\text{inv}} = f^{-1}(y + e) - f^{-1}(y) \approx J^+ e.$$
  In the linear interior, $(J^\top e)^\top (J^+ e) = e^\top J(J^\top J)^{-1} J^\top e \ge 0$, so damped inverse steps are guaranteed descent directions when well-conditioned, diverging from Euclidean gradients near tiny singular values (`ridge_damp`, `svd_s_max = 1.0` in [InverseLearning.py](../../bin/InverseLearning.py)) or chart clamps.

### Parameter Selection Rules

| Parameter | Code anchor | Rule |
| --- | --- | --- |
| Discount $\gamma$ | `Bellman.observe`, `bellman_trace_backup` ([ViterbiCredit.py](../../bin/ViterbiCredit.py)) | Keep $\gamma = 1.0$ inside bounded single-sentence episodes (`attentionBudget = 64`) with $c_{\text{step}} > 0$. For open-ended multi-round tasks (dialogue, mirror test), set $\gamma \approx 1 - 1/H_{\text{eff}}$ (e.g. `0.95` for ~20 rounds, `0.985` for ~64). |
| Trace / bootstrap $\lambda$ | `CostTape.returns` ($\lambda=1$), `Bellman.observe` ($\lambda=0$) | Use $\lambda = 1$ for short low-exploration sentences; switch to $n$-step or Watkins' $Q(\lambda)$ when high exploration or long horizons contaminate early returns. |
| Step vs. terminal cost | `operatorCost`, `reductionCost` ([model.xml](../../data/model.xml)); `CostTape.returns` | Keep typical total step cost at `5–15%` of the terminal right-vs-wrong cost gap ($\Delta C_{\text{terminal}} \gg L_{\text{typical}} \cdot c_{\text{step}}$) so agents do not emit premature `done`. |
| Critic rate $\eta_Q$ | `delta`, `cost_proposals` ([LocalLearning.py](../../bin/LocalLearning.py)) | Since `delta` normalizes by $\|x\|^2 + \varepsilon$ and averages by `coverage`, use $\eta_Q \in [0.05, 0.2]$ for TD(1) and $\le 0.05$ for bootstrapped TD(0), with timescale separation $\eta_Q > \eta_{\text{graph}}$. |
| Exploration $\beta = s/T$ | `composeTemperature` ([model.xml](../../data/model.xml)), `SIGMA_PI_LOGIT_SCALE = 4.0` | Size early exploration so $\beta \cdot \Delta Q_{\text{good-bad}} \approx 1\text{–}2$, then anneal $T \to 0$ (or apply $-1/\sqrt{\text{coverage}_a + 1}$ optimism using `OperatorCritic.coverage`). |
| Critic width | `sigmaPiCostHidden` ([model.xml](../../data/model.xml)) | Keep in `8..16` $\Pi$ products per operator (8 covers the $2^3$ corners of the 3 control wires). |

### Required v1.0 Fixes Before Graduating `sigmaPiCostCritic`

1. **`CostTape.returns` normalization scale ([ViterbiCredit.py](../../bin/ViterbiCredit.py)):** Currently `scale = 1.25 * (horizon * max_step + max_terminal)`. With `horizon = 64` and `max_step ≈ 1`, `max_terminal = 1.0` is compressed by ~`65×` into ~`0.01` of the critic's output range. Rebalance step vs. terminal scaling so terminal accuracy retains strong dynamic range without distorting cumulative step costs.
2. **`OperatorCritic.corrections` `dx` role separation ([AttentionNetwork.py](../../bin/AttentionNetwork.py), [LocalLearning.py](../../bin/LocalLearning.py)):** Today `corrections` sets `desired = target` (realized cost $G_t$) and feeds `dx` back into `network.downward` and `network.write` — teaching state representations to **predict** $G_t$, not to **minimize** cost (which would invert toward desired cost `0` or $-\nabla_s \min_a Q(s, a)$). Explicitly audit, label, and test both roles (critic-fitting representation credit vs. cost-minimizing control credit) so neither silently impersonates the other.

## 5. Staged Implementation & v1.0 Exit Criteria

### Stage 1 — Credit Fixes & STM Isolation Checks (CPU-first)
1. Fix `CostTape.returns` terminal/step scale compression in [ViterbiCredit.py](../../bin/ViterbiCredit.py) with targeted unit regressions verifying terminal signal range across `horizon = 64`.
2. Audit and separate `OperatorCritic.corrections` `dx` in [AttentionNetwork.py](../../bin/AttentionNetwork.py) and [LocalLearning.py](../../bin/LocalLearning.py) with explicit sign/role tests (representation-prediction toward $G_t$ vs. policy-improvement toward lower cost).
3. Add a focused STM isolation invariant test asserting zero bottom-up ascent writes to STM slots, zero crowding of bottom-up `DividingNeuron` denominators, and zero automatic mid-sentence descent projection outside `close`/`publish` and explicit `visualize`/`imagine`.

### Stage 2 — Opt-In Concurrent Two-Way Pump (`architecture.twoWayPump=false`)
1. Add `architecture.twoWayPump` (default `false`) implementing 1-round staggered `Ascent(t) ‖ Descent(t)` with `HeldOrder_{t-1}` gains, uniform `combine_top_down` merges, and hard separation between autoencoding/prediction errors (train $\Sigma/\Pi$) and desire/will discrepancy (drives `act()`/attention only).
2. Verify exact episode-end equivalence (+1 round latency), zero wishful-hallucination weight drift under absent perception + active will `(0, 0)` vs. `(1, 0)`, fresh `age 1.00`, `0/0/0` host-boundary reads/solves/decomps, and zero steady-state recompiles.
3. Benchmark on `ArborStudio.local` (`bf16`) at both low batch (`B = 1, 4, 8`) and saturated (`B = 48, S = 4`) across `mlx-native` and Inductor before considering flipping `twoWayPump=true`.
