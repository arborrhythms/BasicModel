# Attention on Cognitive State: Focus Idea, Two-Lane Blend & Proprioceptive RNN

Status: **Approved design spec (2026-12-20).** Synthesizes Claude's discussion draft (`origin/claude/attention-cognitive-state`, `6fec487793`) with Alec's architectural rulings. Complements [Concurrent Two-Way Pump, Local Predictive/Active-Inference Credit & Isolated STM Roots (v1.0)](2026-12-20-two-way-pump-and-stm-roots.md). Implementation proceeds in two stages: **Stage A** (minimal integration inside the existing single pump) followed optionally by **Stage B** (Attention itself as a sparse $\Sigma/\Pi$ subgraph of the main graph).

## 1. Core Principles

1. **No hand-written scan priors or `.where` shortcuts.** Remove `fixation_gain`, `scan_counts`, `observe_adjacency`, `scan_drive`, `GraphPump.turn` (`3e102107ed`), and sidecar look histories. Reading state lives on the graph nodes (activation + `.where`/`.when`) and in proprioception.
2. **Activation persists with per-pump exponential decay.** Retain `0a0ed5424f`: each pump adds new evidence without resetting live activations; the delay copy fades live symbols by `primingDecay` once per pump; the clock counts pumps.
3. **One descent per pump.** Attention selects a budgeted high-order **focus idea** *before* the single downward traversal (`Salience.descend_orders` / `GraphPump.manifest`). There is **no** separate `extend()` pass.
4. **`.where` is learned purely from concepts.** `.where` and `.when` are components of concepts at every order, not manipulated directly by special-purpose modules. Pre-train spatial concepts on single-object placement (varied locations, then successive locations) before reading lessons.
5. **Developmental age 5–6 gate for serial reading.** Multi-word serial reading is not expected at model age `1.0–1.5`. Tests and assessment stages requiring serial reading declare their required developmental age (`5.0–6.0`) and report *"not qualified at that age"* for younger models (matching [AssessmentStages.py](../../bin/AssessmentStages.py)).

## 2. Swappable Top-Down × Bottom-Up Blend (`combine_top_down`)

Replace `written_presence` / ad-hoc sensory masking with a **single swappable helper** `combine_top_down(bottom_up, top_down, alpha, mode='quadratic')`, applied uniformly across both **sensory cortex** and **conceptual orders** whenever top-down attention $O$ meets bottom-up input $I$.

Here $\alpha \in [0, 1]$ is the **attention weight** ($\alpha = 0$: pure input $I$; $\alpha = 1$: pure attention $O$, matching `sensoryPermeability`). Isolating the combination behind `mode` ensures future experiments require changing only one function — with zero caller churn.

### Default Mode (`'quadratic'`, Symmetric Polynomial with Interaction Term)

For each evidence lane $p \in \{+, -\}$ (`For`, `Against`), bottom-up input $I^p \in [0, 1]$, and top-down attention $O^p \in [0, 1]$:

$$f_p(I, O) = (1 - \alpha)^2\, I^p + 2\alpha(1 - \alpha)\, O^p I^p + \alpha^2\, O^p.$$

The middle interaction term $2\alpha(1 - \alpha)\, O^p I^p$ captures the dependent co-origination of perception and attention — rewarding agreement directly rather than treating the two streams as strictly additive.

| $(I^p, O^p)$ | Value $f_p(I, O)$ | At $\alpha = 0.1$ | At $\alpha = 0.5$ | Meaning |
| --- | --- | --- | --- | --- |
| $(0, 0)$ | $0$ | $0.00$ | $0.00$ | Absent in both streams |
| $(1, 0)$ | $(1 - \alpha)^2$ | $0.81$ | $0.25$ | Unattended input |
| $(0, 1)$ | $\alpha^2$ | $0.01$ | $0.25$ | Pure attention / hallucination (suppressed quadratically at small $\alpha$) |
| $(1, 1)$ | $1$ | $1.00$ | $1.00$ | Coincidence ($4\times$ boost over either solo term at $\alpha = 0.5$) |

**Key invariants:**
- **Exact $[0, 1]$ range with zero clamping:** $(1 - \alpha)^2 + 2\alpha(1 - \alpha) + \alpha^2 = 1$ identically.
- **Exact symmetry:** invariant under $(I, \alpha) \leftrightarrow (O, 1 - \alpha)$.
- **Quadratic hallucination suppression at small $\alpha$:** at $\alpha = 0.1$ ($0.81 I + 0.18 OI + 0.01 O$), pure hallucination ($O$ with $I = 0$) is only $1\%$ while genuine attention–perception coincidence receives $18\%$.
- **Smooth regime shift:** $\alpha = 0$ is pure perception ($I$), $\alpha = 0.5$ is a symmetric coincidence detector ($0.25 I + 0.50 OI + 0.25 O$), and $\alpha = 1$ is pure imagination ($O$).
- **Two-lane symmetry:** `For` and `Against` remain strictly separate per lane unless explicitly masked on $I^p$ (e.g., `Against`-lane latch clearing / negation in §4).

### Swappable Comparison Modes

- **`'multiplicative'` (zero-hallucination gate):** With opposite lane $\bar{p}$ and baseline pass-through $\bar{\alpha} = 1 - \alpha$:
  $$g_p(O) = \operatorname{clamp}_{[0, 1]}\!\Bigl(\bar{\alpha} + \alpha\, O^p - \bar{\alpha}\, O^{\bar{p}}(1 - O^p)\Bigr), \qquad f_p(I, O) = I^p \cdot g_p(O).$$
  Guarantees $I^p = 0 \implies f_p = 0$ identically; reduces to `SensoryField.encounter` when $O^{\bar{p}} = 0$ and to `written_presence` when $\alpha = 0$.
- **`'linear'` (no interaction term):** $f_p(I, O) = (1 - \alpha)\, I^p + \alpha\, O^p$. Exact idempotence ($f(x, x) = x$) everywhere, but no coincidence bonus (only $2\times$ at $(1, 1)$) and linear $O(\alpha)$ hallucination when $I^p = 0$.

Future variants register in `combine_top_down` behind an XML/config switch without changing `SensoryField`, `BasicPercepts`, `Salience`, or `GraphPump`.

## 3. Budgeted Focus Idea & Oculomotor Proprioception

Within each pump:

1. **Sparse budgeted read.** Attention reads a fixed-total budget $B_{\text{read}}$ of active high-order Cognitive State rows (keeping cost flat as the codebook grows from ~99 to 7,500+ rows).
2. **Focus idea write (pre-descent).** Attention outputs a budgeted high-order **focus idea** (an opaque conceptual vector whose `.where` and `.when` are carried inside its trained content) *before* the single downward pass.
3. **Single descent.** `Salience.descend_orders` / `GraphPump.manifest` projects that focus idea down through conceptual orders and into sensory cortex, applying `combine_top_down` at each interface.
4. **Oculomotor proprioception.** That same focus vector (carrying `.where` and `.when` implicitly) is written to proprioception alongside the clock and last motor stroke, so round $t+1$'s Attention knows *where* and *when* it just looked without sidecar `.where` trackers.

## 4. Proprioceptive RNN Latch for Verbs Beyond the Unit Delay

Reserve $K$ internal (non-sensor-overwritten, e.g. $K = 16$ or $32$) two-lane proprioceptive rows $r_t \in [0, 1]^{K \times 2}$ inside `Proprioception.SEATS = 256`:

1. **Ascent ($t$):** $r_{t-1}$ enters order-0 $\Sigma$ alongside external proprioceptive rows. A verb or higher-order concept reads $r_{t-1}$ together with current input and activates a high-order state.
2. **Single descent ($t$):** The ordinary downward pass writes descended activation back onto those $K$ internal rows, producing $r_t$.
3. **State dynamics:**
   - **Set / hold:** A verb lighting a row's `For` lane refreshes $r_t$, counteracting `primingDecay` so state persists arbitrarily past the 1-step unit delay.
   - **Fade:** Unrefreshed rows decay smoothly by `primingDecay`.
   - **Reset:** Lighting the `Against` lane clears the latch via `combine_top_down` negation.
4. **Normalization safeguard:** Under reversible divisive normalization (`DividingNeuron`, `normalizationUnexplainedMass=true`), update the $K$ internal RNN rows from **reverse-restored (undivided)** descended evidence clamped to $[0, 1]$ before applying `primingDecay`, so a self-exciting verb loop does not attenuate purely from order-0 denominator crowding.

## 5. Staged Implementation Plan

### Stage A — Inside the Existing Single Pump (Next)
1. Implement `combine_top_down(bottom_up, top_down, alpha, mode='quadratic')` in a single module (e.g. `bin/SensoryField.py` or `bin/BasicPercepts.py`) with `'multiplicative'` and `'linear'` registered as swappable modes, and route both sensory and conceptual top-down/bottom-up merges through it.
2. Keep `0a0ed5424f` activation persistence + `primingDecay` + pump-counted clock; keep `modifier(subject, predicate)` (`89e9cd9e20`).
3. Reserve $K$ internal two-lane proprioceptive RNN rows in `Proprioception.py` (with reverse-restored descent write + `primingDecay` + `Against`-lane reset) and verify a synthetic multi-round verb-carry test beyond unit delay.
4. Replace dense sidecar `.where`/look-history inputs with the budgeted high-order focus idea emitted before the single descent and fed back into proprioception.
5. Remove `fixation_gain`, `scan_counts`, `observe_adjacency`, `scan_drive`, and `GraphPump.turn`; gate multi-word serial reading checks to developmental age `5.0–6.0` (*"not qualified at that age"* below that threshold).
6. Keep `architecture.normalizationUnexplainedMass=true` (now default on `main`) and do **not** regress `mlx-native` / Inductor `B=48 S=4` warm speed or `0/0/0` host-boundary counts.

### Stage B — Attention as a Sparse $\Sigma/\Pi$ Subgraph (Optional Final Unification)
Once Stage A passes all pre-reading gates, `.where` pre-training, and age 5–6 reading certification:
- Express Attention itself as a sparse $\Sigma/\Pi$ subgraph over Cognitive State using the same `DividingNeuron` + `normalizationUnexplainedMass=true` path as the conceptual orders (retiring dense `Sigma4`/`Pi4` projections and their separate hard-`partition` normalization).

## 6. Open Experimental Checks
1. Optimal attention weight $\alpha$ (and whether sensory cortex and conceptual orders should share $\alpha$ or have separate defaults).
2. Internal RNN bank size $K$ (start with $16$ or $32$) and whether `Against`-lane reset fully prevents latch lockup across long sequences.
3. Minimum `.where` spatial pre-training curriculum (single-object placement → successive locations) required before age 5–6 reading converges without `fixation_gain`.
4. Controlled comparison of default `'quadratic'` against swappable `'multiplicative'` and `'linear'` `combine_top_down` modes (sparse recall vs. hallucination precision, including whether weak mid-value sharpening in `'quadratic'` helps or hurts calibration).
