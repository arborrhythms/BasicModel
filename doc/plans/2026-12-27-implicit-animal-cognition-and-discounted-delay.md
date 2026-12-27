# Implicit Animal Cognition, Discounted Unit-Delay Credit & Personality Student API

*Design spec, 2026-12-27. Accompanies [operator-ages.json](../../data/lessons/operator-ages.json), [ModelAge.md](../ModelAge.md), and `Teacher.student(personality=..., age=...)`.*

## 1. Animal vs. Human Operator Division

Every declared operator in [operator-ages.json](../../data/lessons/operator-ages.json) (55 entries, one distinct floating-point age per operator) is partitioned by whether it requires recursion, multi-time state, or order-hierarchy traversal:

- **Animal Cognition (`< 1.50`, 25 operators):** Non-recursive, flat-field, single-time operations, Peircean signs (`sign`, `implies`), episodic retrieval, and general Mind passes (`conceptualize`, `cognize`, `visualize`, `imagine`) that run Ascent/Descent over however many orders exist (including `conceptLayers = 1` in [Animus.xml](../../data/Animus.xml)).
- **Human Cognition (`>= 1.50`, 30 operators):** Symbols (`interpret`, `symbolize`, `define`), multi-time verbs (`verb` at `1.80` before irregular `surface` at `2.05`), role binding (`bind`, `pending`, `modifier`, `swap`), order-hierarchy traversal (`part`, `whole`, `parts`, `wholes`, `extend`, `intend`, `apply`, `lift`, `lower_unary`, `non`), identities, symbolic arithmetic, and explicit inference.
- **Planned grammar consolidations (separate grammar refactor):**
  - Replace `is-a` (`2.85`) → `equals()`
  - Replace `has-a` (`2.90`) → `comprises()`
  - Replace `infer` (`4.50`) → `implies()` (no separate `impliedBy` in Animal Cognition; strict behaviorism is forward-chaining at execution time)

## 2. Discounted Cost Propagation Through the Unit Delay

### Motivation
`perceptDelay` exposes a 1-tick ($t-1 \to t$) temporal link. Propagating local error backward through that unit delay with a discount factor $\gamma$ bridges multi-tick sequences (e.g., `"Felix ran, Ciao stayed"` → `"who stayed?"`) without a backpropagation-through-time tape and with constant $O(1)$ memory per active connection.

### Formulation
Maintain a local eligibility trace tensor $z_t$ with static shape matching the delayed weights $W_{\text{delay}}$ (MLX-safe, no dynamic allocation):

$$z_t = \gamma z_{t-1} + \nabla_{\text{local}}(a_t, a_{t-1})$$
$$\Delta W_{\text{delay}} \propto e_t \cdot z_t$$

Guardrails:
1. Choose moderate decay $\gamma \in [0.5, 0.85]$ (or gate $\gamma$ by STM/attention salience) so credit spans 4–12 ticks without smearing unrelated earlier noise.
2. Zero $z_t$ on `dispatch_per_row_reset` (episode/document boundaries) so error from sentence $k$ never leaks into sentence $k-1$.
3. Keep updates strictly inside the local learning commit path (`LocalLearning.py`), preserving `noBackprop=true` and `sigmaPiCostCritic=true`.

## 3. Implicit Animal Cognition & Retiring Explicit `enqueue`

In the target architecture, all of Animal Cognition is **implicit**:
- Attention marches over the sensory field automatically.
- **Salience + `DecayingSTM` replaces explicit `enqueue`:** low-salience distractors (delimiters, background, irrelevant pixels) decay immediately, while salient percepts and proprioceptive `act` traces persist with recency decay $(a_t, \gamma a_{t-1}, \gamma^2 a_{t-2}, \dots)$.
- **STM acts as the fast behavioral-chaining workspace:** co-active decaying traces + `perceptDelay` + the TD(0) Sigma/Pi cost critic form classical and operant chains implicitly without explicit `enqueue` or `implies` calls.
- **Eliminates `intakeFirst` at the root:** once intake is implicit, tree manipulators like `surface()` can no longer compete with or displace `enqueue` on an empty STM stack.

Because [SentenceAttends.py](../../bin/SentenceAttends.py) and existing echo/reading tests still wire `enqueue` explicitly, retiring `enqueue` should land as a dedicated refactor separate from the operator-age table.

## 4. Early `Animus` Testing & `Teacher.student(personality=..., age=...)`

[Teacher.py](../../bin/Teacher.py) now provides:
- `Teacher.personality_config(name)` resolving `animus`, `basho`, `basis`, `cloud`, `erasmus`, `heraclitus`, `paradox`, `plato`, `shankar` (and `early`/`default` → `MM_early.xml`).
- `Teacher.student(personality=..., age=..., checkpoint=..., open_operators=...)` returning a student built from the requested personality XML, optionally educated/verified to at least `age`, and optionally unlocking operators up to `age` via `Assessment.open_assessed_operators`.
- `--personality` flag on `Teacher.main()`.

This enables testing **Animus** (`conceptLayers=1`, single-order animal mind) directly on sensory/text/delay tasks *before* aging the multi-order human model.
