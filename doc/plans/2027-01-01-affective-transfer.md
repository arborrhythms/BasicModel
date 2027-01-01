# Affective Transfer: Signed Remembered Cost on Concepts and Memories

**Status:** Design specification (no runtime code changed yet).  
**Related:** [LessonPlan.md](../LessonPlan.md), [ModelAge.md](../ModelAge.md),
[`ViterbiCredit.py`](../../bin/ViterbiCredit.py),
[`AnimusConditioning.py`](../../bin/AnimusConditioning.py),
[`Memory.py`](../../bin/Memory.py), [`EpisodicMemory.py`](../../bin/EpisodicMemory.py),
[`AttentionRF.py`](../../bin/AttentionRF.py), [`Sleep.py`](../../bin/Sleep.py).

---

## 1. Problem Statement

Current online credit in [`ViterbiCredit.py`](../../bin/ViterbiCredit.py)
tracks **present-trial, non-negative costs** (round cost, illegal-operator
penalty, and terminal answer error). That works for single-step sensorimotor
tasks (`s1_activate`), but breaks down on **delayed stimulus–response chains**:

- **Classical second-order conditioning:** `bell → food → reward`. When the
  bell rings, no external reward occurs yet. If the concept `bell` carries no
  remembered value, the Bellman backup must bridge the entire delay on a single
  episode trace.
- **Explicit memory chains (`store → recall`):** Storing a stimulus on Turn 0
  pays an immediate operator cost (`cost > 0`) with zero immediate reward.
  On Turn 9, recalling a helpful stimulus is *only* reinforced if the mind
  remembers that recalling that concept previously reduced cost / resolved
  uncertainty — even when it is not immediately emitted to output.

At the same time, injecting **artificially joyful stimuli** into the world
corpus would corrupt the mind's epistemic fidelity: the world should not lie to
the mind just to make `store`/`recall` easier to train.

---

## 2. Core Principle: Orthogonality of Truth and Affect

> **Non-reinforcement learning maximizes truth accuracy and luminosity.
> Reinforcement learning tracks signed cost and remembered valence.**

Affective Transfer attaches a **separate signed scalar channel** to concepts
and episodic traces — **never** modifying:

- perceptual codes or sensory reconstruction ([`SensoryField.py`](../../bin/SensoryField.py)),
- sparse graph structure or binding weights ([`SparseGraph.py`](../../bin/SparseGraph.py)),
- truth poles (`true` / `false` / `luminosity`) or `LTM0.trust` ([`Spaces.py`](../../bin/Spaces.py), [`Sleep.py`](../../bin/Sleep.py)).

A concept can be *true and painful* (`cost > 0`), *true and beneficial*
(`cost < 0`), or *true and neutral* (`cost = 0`). Because affect lives on an
orthogonal register, a beneficial concept never becomes "more true," and an
aversive concept never becomes "less true."

---

## 3. Signed Cost Convention

| Quantity | Domain | Meaning |
| :--- | :--- | :--- |
| `c_immediate` | `ℝ` (bounded) | Present-step cost: **positive (`> 0`)** = effort, error, illegal op, aversion; **negative (`< 0`)** = reward, relief, benefit, error reduction; **zero (`= 0`)** = neutral. |
| `v(x)` (remembered cost) | `[-1, +1]` | Historical discounted cost associated with concept / memory `x`. Same sign convention: `v(x) < 0` is beneficial/approach-worthy ("joyful"), `v(x) > 0` is aversive/costly. |
| `v_delay(x, Δt)` | `[-1, +1]` | Remembered cost carried on a **delayed concept trace** (in `STM` / `perceptDelay`), attenuated smoothly by trace age or discount `γ`. |

Using one unified signed-cost convention (`minimize cost`, so negative cost =
reward) keeps [`ViterbiCredit.py`](../../bin/ViterbiCredit.py) consistent with
existing Bellman equations without sign inversions.

---

## 4. How Cost Associates with Mental Content (Independent of External Reward)

A concept does **not** need an explicit external reward function to acquire a
meaningful remembered cost. Three purely local mechanisms produce affective
transfer:

### 4.1 Temporal-Difference Affective Backup (Second-Order Conditioning)

Whenever concept or event `A` is active immediately prior to (or reliably
predicts) concept or event `B`, `A`'s remembered cost updates locally:

$$v(A) \leftarrow \operatorname{clamp}_{[-1,1]}\!\Big((1 - \eta)\, v(A) + \eta\, \big(c_{\text{imm}}(A \to B) + \gamma\, v(B)\big)\Big)$$

- **External-reward chain (`bell → food`):** When `food` carries `v(food) < 0`
  (from an external reinforcement signal or loss drop), repeated `bell → food`
  pairings automatically transfer negative cost (`benefit`) to `bell`:
  `v(bell) ≈ γ v(food) < 0`.
- **Extinction:** If `bell` stops predicting `food` (`c_imm ≈ 0`, `v(next) ≈ 0`),
  the exact same update decays `v(bell) → 0` naturally without forgetting `bell`'s
  sensory/truth identity.
- **Temporal carry on delayed concepts:** When a concept is held across turns
  (via `perceptDelay` or `STM`), its delayed trace retains `v_delay(A)` so
  associations can bridge multi-turn gaps.

### 4.2 Intrinsic Epistemic & Homeostatic Relief (Reward-Free Affect)

Even with **zero external reward function**, the mind experiences real internal
cost changes whenever it observes, predicts, recalls, or thinks:

$$c_{\text{intrinsic}, t} = c_{\text{effort}, t} + \alpha_E\, (E_t - E_{t-1}) - \alpha_L\, (L_t - L_{t-1})$$

where:
- `c_effort, t >= 0` is the operator/compute step cost,
- `E_t` is current **prediction / reconstruction / expectation error**
  (so a sudden drop in surprise or error gives `E_t - E_{t-1} < 0` → **negative
  cost = epistemic relief**), and
- `L_t` is current **luminosity / coherence** (so gaining clarity gives
  `-(L_t - L_{t-1}) < 0` → **negative cost = epistemic benefit**).

This means any concept or memory whose activation or recall *reliably resolves
uncertainty or reduces error* acquires a genuine negative remembered cost purely
from the mind's own truth-seeking dynamics — **no artificial joyful stimuli
required**.

### 4.3 Remembered Cost of Recalled Memories (Closing `store → recall`)

When `recall` retrieves a stored memory `m` from `LTM`/`MTM` back into
`STM`/`MTM`, the retrieved memory brings its stored signed valence `v(m)` into
the current round's Bellman state:

- On the **`recall` step**, recalling a beneficial or uncertainty-resolving
  memory contributes `γ · v(m) < 0` to the local TD target *immediately* — even
  if `m` is not emitted to output on that same tick.
- That immediate remembered benefit propagates backward via TD(0) to the
  earlier **`store` step** that placed `m` in memory in the first place.
- Thus stimulus–response chains (`store` → distractors → `recall` → answer)
  become learnable through local affective transfer rather than brute-force
  multi-turn credit assignment or rigged external rewards.

---

## 5. Integration Points in the Four-Cortex Architecture

| Component | Role in Affective Transfer | Opacity / Invariant Constraint |
| :--- | :--- | :--- |
| [`ViterbiCredit.py`](../../bin/ViterbiCredit.py) | Allow **signed** `step_costs` and `terminal_cost` (`cost < 0` = reward/benefit). Add `v_concept` term into `OnlineCredit` TD(0) target (`r_t + γ V(s_{t+1}) + β v(recalled)`). | Strictly detached scalar/per-lane values; no cross-sentence bleed in `S > 1` bricks. |
| [`Memory.py`](../../bin/Memory.py) / [`EpisodicMemory.py`](../../bin/EpisodicMemory.py) | Store a single bounded `float` buffer `valence ∈ [-1, 1]` (plus optional hit/update count or exponential recency) alongside `MTM` and `LTM` entries. Subject to normal forgetting. | Never stored inside the perceptual/truth vector; never alters `LTM0.trust` or symbol identity. |
| [`AttentionRF.py`](../../bin/AttentionRF.py) | Surface aggregated signed valence of active/recalled `STM`/`MTM` concepts strictly on the **proprioceptive / cost-critic side** (e.g., `SigmaPiCostCritic` input), never inside raw `Cortex.learned` perceptual slots. | Preserves concept opacity and keeps `Cortex` strictly graph-only. |
| [`AnimusConditioning.py`](../../bin/AnimusConditioning.py) | Route signed reinforcement (`cost < 0` for pellet/relief, `cost > 0` for aversion/effort) through `LocalTrainingStep` and `OnlineCredit`; track `v(CS)` across `acquisition`, `second-order`, `extinction`, and `chain`. | Keeps `intensity` and `text` protocols symmetric and truth-neutral. |
| [`Sleep.py`](../../bin/Sleep.py) | When `age >= 1.0` (`CONSOLIDATION_MIN_AGE`), optionally decay/calibrate unreinforced stale valences during offline replay while keeping `LTM0.trust` strictly read-only. | Below `1.0`, only online TD affective updates run (no offline sleep consolidation). |

---

## 6. Safeguards & Failure Modes

| Failure Mode | Mitigation |
| :--- | :--- |
| **Wishful thinking / truth warping** (preferring pleasant falsehoods) | Strict orthogonality: `v(x)` is never read by truth layers, luminosity scoring, or sensory reconstruction. Non-RL losses remain purely epistemic. |
| **Wireheading / runaway positive feedback** (`recall` looping on a "joyful" memory forever) | Bound `v(x) ∈ [-1, +1]`; apply immediate step effort cost `c_effort > 0` on repeated `recall`; apply TD extinction (`v(x) → 0`) when recalling `x` does not actually reduce error `ΔE`. |
| **Stale affect after contingency reversal** | Continuous online update with non-zero learning rate `η` and gentle decay ensures `extinction` and `switch` arenas erase outdated valence. |
| **Premature consolidation bias** | Gate offline affective calibration behind `age >= 1.0` alongside memory consolidation in [`Sleep.py`](../../bin/Sleep.py). |
| **Cheat-code collapse** | Combine signed cost with [LessonPlan.md](../LessonPlan.md) anti-cheat rules (balanced targets, disjoint games, per-class accuracy floors). |

---

## 7. Verification Plan

Before enabling Affective Transfer on the full age ladder, verify four targeted
contracts (no fixed RNG seeds, no `xfail`/`skip`):

1. **Signed-cost Bellman test (`test_viterbi_credit` / `test_attention_rf.py`):**
   Confirm `OnlineCredit` and `bellman_trace_backup` propagate both positive
   (`> 0`) and negative (`< 0`) costs cleanly without sign flips or clamping
   to zero, and respect `S > 1` segment boundaries.
2. **Second-order conditioning & extinction (`test_animus_conditioning.py`):**
   Verify `bell → food` transfers `v(bell) < 0` on both `intensity` and `text`
   modalities, and subsequent unreinforced `bell` presentations extinguish
   `v(bell)` back toward `0`.
3. **Intrinsic epistemic relief (`test_affective_transfer.py`):**
   With zero external reward, confirm a memory whose recall consistently reduces
   prediction error `E_t` acquires `v(m) < 0`, while a repeated non-informative
   recall decays toward `0` (no wireheading loop).
4. **Truth & luminosity invariance (`test_affective_transfer.py`):**
   Attach extreme `v(x) = -1.0` and `v(x) = +1.0` to concepts and assert that
   truth-layer scores, `LTM0.trust`, luminosity, and sensory reconstructions
   remain bit-for-bit identical.
