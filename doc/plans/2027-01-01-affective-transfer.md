# Affective Transfer: Proprioceptive UCS, Remembered Experience, and Signed Cost

**Status:** Verified & complete on `main` (`a746e63b3c`; CPU tests + `scan-cpu` 2-brick parity passing; `s1_store_recall` age-gate qualification tracked under Item 0.5 System 1 age progression).  
**Related:** [LessonPlan.md](../LessonPlan.md), [ModelAge.md](../ModelAge.md),
[`Proprioception.py`](../../bin/Proprioception.py),
[`data.py`](../../bin/data.py),
[`ViterbiCredit.py`](../../bin/ViterbiCredit.py),
[`AnimusConditioning.py`](../../bin/AnimusConditioning.py),
[`Memory.py`](../../bin/Memory.py), [`EpisodicMemory.py`](../../bin/EpisodicMemory.py),
[`SentenceAttends.py`](../../bin/SentenceAttends.py),
[`AttentionRF.py`](../../bin/AttentionRF.py), [`Sleep.py`](../../bin/Sleep.py).

---

## 1. Problem Statement

Current online credit in [`ViterbiCredit.py`](../../bin/ViterbiCredit.py)
tracks **present-trial, non-negative costs** (round cost, illegal-operator
penalty, and terminal answer error). That works for single-step sensorimotor
tasks (`s1_activate`), but breaks down on **delayed stimulus–response chains**:

- **Classical second-order conditioning:** `bell → food → reward`. When the
  bell rings, no external reward occurs yet. Without a proprioceptive
  unconditioned stimulus (UCS) channel and signed cost convention, `bell` can
  only be credited by bridging the entire delay on a single episode trace.
- **Explicit memory chains (`store → recall`):** Storing a stimulus on Turn 0
  pays an immediate operator cost (`cost > 0`) with zero immediate reward.
  On Turn 9, recalling a helpful stimulus is *only* reinforced if the mind
  remembers that experiencing/recalling that episode coincided with reward or
  reduced error — even when it is not immediately emitted to output.

In addition, live diagnosis of `s1_store_recall` in
[`SentenceAttends.py`](../../bin/SentenceAttends.py) (lines 3451–3464) shows
why `store` and `recall` currently execute **0 times**:

1. `OnlineCredit` closes at the sentence boundary, so Turn 0's `store` receives
   zero Bellman credit from Turn 9's outcome.
2. `ready['store']` requires a closed grammatical `ParseFrontier` root even on
   non-grammatical early-age scenes.
3. `ready['recall']` is gated on `ltm_has_entries`, so it stays closed until a
   store has already occurred.

At the same time, injecting **artificially joyful stimuli** into the world
corpus would corrupt the mind's epistemic fidelity: the world should not lie to
the mind just to make `store`/`recall` easier to train.

---

## 2. Core Principle: Concepts Are Valence-Free; Proprioception Carries UCS

> **Non-reinforcement learning maximizes truth accuracy and luminosity.
> Reinforcement learning tracks signed cost via proprioceptive UCS and
> remembered experience — never by stamping valence onto concepts.**

An earlier draft proposed a permanent signed valence scalar `v(c)` directly on
each concept node. That is rejected because concepts appear across mixed and
conflicting contexts: a concept's valence scalar would wear itself out or
distort the concept's neutral meaning.

Instead, Affective Transfer follows three architectural rules:

1. **Concepts stay 100% valence-free.** There is no valence scalar, attribute,
   or buffer bolted onto concept nodes. Concepts such as `money` or `bell`
   become *signs* of the good through ordinary graph co-occurrence and
   prediction (`order_zero` Sigma + `perceptDelay`) with the proprioceptive
   UCS seats.
2. **Proprioception carries unconditioned stimuli (UCS).** Two reserved `[0, 1]`
   seats — `pleasure` (food pellet / reward UCS) and `pain` (electric shock /
   punishment UCS) — are computed on the input/bodily state alongside
   `errors` in `summit_record`. Philosophically, these bodily UCS signals are
   optimistically aligned with mind–world superposition, though the mind does
   not yet recognize them as such during early conditioning.
3. **Memories (`LTM`/`MTM`) are a log of what was experienced.** Because
   proprioception is part of `CognitiveState`, episodic memories naturally log
   the experienced `pleasure`/`pain` (and an optional bounded signed episode
   outcome trace) and surface it upon `recall()` without mutating any
   concept's own representation.

### Strict Orthogonality of Truth and Affect

Affective Transfer **never** modifies:

- perceptual codes or sensory reconstruction ([`SensoryField.py`](../../bin/SensoryField.py)),
- sparse graph structure or binding rules ([`SparseGraph.py`](../../bin/SparseGraph.py)),
- truth poles (`true` / `false` / `luminosity`) or `LTM0.trust` ([`Spaces.py`](../../bin/Spaces.py), [`Sleep.py`](../../bin/Sleep.py)).

A concept can be *true and associated with pain* (`c_ucs > 0`), *true and
associated with pleasure* (`c_ucs < 0`), or *true and neutral* (`c_ucs = 0`).
Because affect lives strictly on proprioceptive UCS seats, memory logs, and
signed credit targets, a pleasant experience never becomes "more true," and an
aversive experience never becomes "less true."

---

## 3. Proprioceptive UCS Channel & XML `<turn valence="...">`

### 3.1 Reserved UCS Seats Inside `Proprioception.SEATS = 256`

[`Proprioception.py`](../../bin/Proprioception.py) reserves `SEATS = 256` fixed
rows on `+z` (currently using ~75 rows for operators, `LOOP_ROWS`, and `now`,
plus the last `2 * LATCH_ROWS = 32` rows at `latch_seats() = slice(224, 256)`).

Reserve two fixed `[0, 1]` seats immediately before `latch_seats()`:

```python
UCS_ROWS = 2  # ('pleasure', 'pain')

def ucs_seats():
    """Seats for proprioceptive UCS: pleasure then pain (seats 222:224)."""
    end = latch_seats().start
    return slice(end - UCS_ROWS, end)
```

For an input/bodily valence signal `valence ∈ [-1, +1]`:

- `pleasure = (+valence).clamp_min(0)` ∈ `[0, 1]` (food pellet / reward UCS)
- `pain = (-valence).clamp_min(0)` ∈ `[0, 1]` (electric shock / punishment UCS)

Because `SEATS = 256` is unchanged and `ucs_seats()` (`222:224`) sits in
previously zero-padded seats before `latch_seats()` (`224:256`):

- **zero** existing `operators`, `LOOP_ROWS`, `now`, or `latch_seats` columns shift;
- **100% checkpoint-compatible** with existing checkpoints (e.g., age `0.54`);
- **zero** tensor-shape changes to `InputSpace`, `SensoryField`, `SparseGraph`,
  or `NativeScan` port widths.

### 3.2 Optional XML `<turn trust="1.0" valence="...">`

In [`data.py`](../../bin/data.py) (`read_conversations` and `Data.loadXML`),
accept an optional `valence` attribute on `<turn>`:

```xml
<turn trust="1.0" valence="1.0"><text>food</text></turn>
<turn trust="1.0" valence="-1.0"><text>shock</text></turn>
```

- Finite float in `[-1.0, +1.0]`, defaulting to `0.0` when omitted.
- Out-of-range or non-finite values raise `ValueError` (matching `trust`
  validation).
- 100% backwards-compatible with every existing XML corpus.
- Routed directly to `Proprioception.ucs_seats()` (`pleasure`, `pain`) — never
  mixed into text tokens, scene pixels, or truth poles.

---

## 4. Unified Signed Cost Convention & Local Mechanisms

### 4.1 Signed Cost & Smooth Terminal Scaling

Using one unified signed-cost convention (`minimize cost`, so negative cost =
reward/relief) keeps [`ViterbiCredit.py`](../../bin/ViterbiCredit.py) consistent
with existing Bellman equations without sign inversions:

| Quantity | Domain | Meaning |
| :--- | :--- | :--- |
| `pleasure`, `pain` | `[0, 1]` each | Proprioceptive UCS seats (`ucs_seats()`). |
| `c_ucs = pain - pleasure` | `[-1, +1]` | Immediate signed UCS cost: **positive (`> 0`)** = pain/shock/aversion; **negative (`< 0`)** = pleasure/food/reward; **zero (`= 0`)** = neutral. |
| `c_immediate` | `ℝ` (bounded) | Total step cost combining effort/error penalties (`>= 0`), `c_ucs`, and optional intrinsic epistemic relief. |
| `m_ucs` (remembered experience) | `[-1, +1]` | Logged signed UCS / outcome trace stored on an **episodic memory** (`MTM`/`LTM`), never on a concept node. |

Signed smooth terminal scaling in `OnlineCredit.scale_terminal`:

$$s(t) = \frac{0.5\, t}{1 + |t|} \in (-0.5, +0.5)$$

For `t >= 0`, this is identical to the existing `0.5 * t / (1 + t)`. For
`t < 0`, it preserves monotonicity and bounds rewards smoothly above `-0.5`
without clamping negative rewards to zero. `DecisionBatch.returns` and any
critic target clamps in `LocalLearning.py` / `AttentionNetwork.py` must likewise
allow signed targets rather than clamping to `>= 0`.

### 4.2 Three Purely Local Mechanisms

1. **Graph-mediated second-order conditioning (`bell → food`):**
   Because `ConceptualSpace.proprioceptive_input` feeds every proprioceptive
   seat into `order_zero` Sigma alongside basic percepts and `perceptDelay`
   delayed percepts, repeated `bell → food + pleasure` pairings associate
   `bell` with the `pleasure` seat through **ordinary graph co-occurrence and
   prediction**. No concept valence scalar is required; when `bell` stops
   predicting `pleasure`, ordinary extinction weakens the link without erasing
   `bell`'s perceptual or truth identity.
2. **Intrinsic epistemic & homeostatic relief (reward-free affect):**
   Even with zero external valence, the mind experiences internal cost changes:
   $$c_{\text{intrinsic}, t} = c_{\text{effort}, t} + \alpha_E\, (E_t - E_{t-1}) - \alpha_L\, (L_t - L_{t-1})$$
   where `c_effort, t >= 0` is operator step cost, `E_t` is prediction /
   reconstruction / expectation error (`ΔE < 0` → epistemic relief, negative
   cost), and `L_t` is luminosity / coherence (`ΔL > 0` → epistemic benefit,
   negative cost).
3. **Memory-logged UCS on `recall` (closing `store → recall`):**
   When `store` writes an episode `m` to `MTM`/`LTM`, the memory logs the
   experienced cognitive state including its proprioceptive `pleasure`/`pain`
   (and bounded signed episode outcome trace `m_ucs ∈ [-1, +1]`). When `recall`
   retrieves `m`, the remembered UCS trace is surfaced onto the proprioceptive /
   cost-critic side of the current round:
   - `recall` receives immediate signed TD credit (`γ · m_ucs` when helpful or
     error-reducing) even if `m` is not emitted to output on that tick.
   - That credit propagates backward via TD(0) to the earlier `store` decision
     that wrote `m` into memory.

---

## 5. Integration Points in the Four-Cortex Architecture

| Component | Role in Affective Transfer | Opacity / Invariant Constraint |
| :--- | :--- | :--- |
| [`Proprioception.py`](../../bin/Proprioception.py) | Add `UCS_ROWS = 2` and `ucs_seats()` (`222:224`, `pleasure` then `pain`) right before `latch_seats()`. Write `(pleasure, pain)` in `[0, 1]` from active valence. | `SEATS == 256` unchanged; `now` and `latch_seats` unshifted; 100% checkpoint-compatible. |
| [`data.py`](../../bin/data.py) | Parse optional XML `<turn trust="1.0" valence="...">` (`[-1, 1]`, default `0.0`) in `read_conversations` and `Data.loadXML`, forwarding to proprioceptive UCS seats. | Backwards-compatible; never alters text tokens, scene pixels, or `trust`. |
| [`ViterbiCredit.py`](../../bin/ViterbiCredit.py) | Support signed `step_costs` and `terminal_cost` (`c_ucs = pain - pleasure ∈ [-1, 1]`). Update `OnlineCredit.scale_terminal` to `0.5 * t / (1. + t.abs())` and allow signed targets in `DecisionBatch.returns`. | Detached per-lane values; no cross-sentence bleed in `S > 1` bricks. |
| [`Memory.py`](../../bin/Memory.py) / [`EpisodicMemory.py`](../../bin/EpisodicMemory.py) | Log experienced proprioceptive `pleasure`/`pain` (and bounded signed outcome trace `m_ucs ∈ [-1, 1]`) inside episodic `MTM`/`LTM` records; surface remembered UCS on `recall()`. | **Concepts remain 100% valence-free**; never stored in truth vectors; never alters `LTM0.trust` or symbol identity. |
| [`SentenceAttends.py`](../../bin/SentenceAttends.py) | Route active `pleasure`/`pain` into `record` at `ucs_seats()` and surface recalled `m_ucs` to the critic/proprioceptive side. Fix cold-start `ready['store']` / `ready['recall']` gating (lines 3451–3464) so focused non-grammatical early-age scenes can execute `store` and `recall`. | Preserves `remember`/`forget` disabled; keeps `Cortex` strictly graph-only. |
| [`AnimusConditioning.py`](../../bin/AnimusConditioning.py) | Emit `pleasure` (`pellet`/`relief`) and `pain` (`shock`/`aversion`) onto `Proprioception.ucs_seats()` and route signed `c_ucs = pain - pleasure` through `LocalTrainingStep` and `OnlineCredit`. | Symmetric across `intensity` and `text` modalities; truth-neutral. |
| [`Sleep.py`](../../bin/Sleep.py) | Keep `CONSOLIDATION_MIN_AGE = 1.0`. Below `1.0`, only online updates run. Above `1.0`, offline sleep may gently decay stale unreinforced memory UCS logs (and supports Phase 3 affective deconditioning from [LessonPlan.md](../LessonPlan.md)). | `LTM0.trust` remains strictly read-only. |

---

## 6. Safeguards & Failure Modes

| Failure Mode | Mitigation |
| :--- | :--- |
| **Concept wear-out** (conflicting contexts overwriting a concept's scalar) | Solved structurally: **concepts carry zero valence**. Affect lives only on proprioceptive UCS seats and episodic memory logs. |
| **Wishful thinking / truth warping** (preferring pleasant falsehoods) | Strict orthogonality: UCS seats and `m_ucs` are never read by truth layers, luminosity scoring, or sensory reconstruction. Non-RL losses remain purely epistemic. |
| **Wireheading / runaway positive feedback** (`recall` looping on a pleasant memory) | Bound `pleasure`, `pain ∈ [0, 1]` and `m_ucs ∈ [-1, 1]`; keep immediate step effort cost `c_effort > 0` on repeated `recall`; apply extinction when recalling `m` fails to reduce error `ΔE`. |
| **Stale affect after contingency reversal** | Continuous online graph/memory updates and gentle decay allow `extinction` and `switch` arenas to erase outdated associations. |
| **Premature consolidation bias** | Gate offline replay/calibration behind `age >= 1.0` (`CONSOLIDATION_MIN_AGE = 1.0`) in [`Sleep.py`](../../bin/Sleep.py). |
| **Cheat-code collapse** | Combine signed cost with [LessonPlan.md](../LessonPlan.md) anti-cheat rules (balanced targets, disjoint games, per-class accuracy floors). |

---

## 7. Verification Plan

Targeted CPU unit tests (no fixed RNG seeds, no `xfail`/`skip`):

1. **`Proprioception.ucs_seats()` layout & checkpoint compatibility:**
   Assert `SEATS == 256`, `ucs_seats() == slice(222, 224)`, `now` and
   `latch_seats()` indices are unchanged, `pleasure`/`pain` clamp cleanly to
   `[0, 1]`, and existing checkpoints (including age `0.54`) load cleanly.
2. **XML `<turn valence="...">` parsing & validation (`data.py`):**
   Confirm omitted `valence` defaults to `0.0`, valid positive/negative values
   in `[-1, 1]` parse cleanly, and NaN/inf/out-of-range values raise
   `ValueError`.
3. **Signed-cost `ViterbiCredit`:**
   Confirm `OnlineCredit.scale_terminal` matches `0.5 * t / (1 + t)` for
   `t >= 0`, preserves negative rewards strictly in `(-0.5, 0)` for `t < 0`,
   and `bellman_trace_backup` / `DecisionBatch.returns` propagate both positive
   and negative costs without clamping to zero or bleeding across `S > 1`
   segments.
4. **Second-order conditioning & extinction (valence-free concepts):**
   Verify `bell → food + pleasure` associates `bell` with the proprioceptive
   `pleasure` seat with zero valence attribute/buffer on concept nodes, and
   unreinforced `bell` presentations extinguish the association toward neutral.
5. **Intrinsic epistemic relief & `store`/`recall` cold-start execution:**
   Confirm `ready['store']` / `ready['recall']` can open and execute on focused
   early-age scenes (`s1_store_recall`), recalling a memory that logged
   `pleasure` or reduced error `E_t` yields immediate negative cost credit, and
   repeated non-informative recalls do not trigger a wireheading loop.
6. **Truth & luminosity invariance:**
   Drive extreme `pleasure = 1.0` and `pain = 1.0` through the UCS seats and
   assert that truth-layer scores, `LTM0.trust`, luminosity, and sensory
   reconstructions remain bit-for-bit identical.
