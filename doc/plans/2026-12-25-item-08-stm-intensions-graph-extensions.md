# Item 0.8 — Double-Operation Negation, 4-Place `.state`, Collapse Operators, and STM/Graph Separation

## 1. Defect: `NotLayer` Only Performs Extensional Pole-Swap

In `bin/Language.py` (`NotLayer`), `NotLayer` subclasses `UnaryOperation` but does not transform the intension/form at all:

- In `'code'` representation: `self.compose_blocks(lambda form: form, x)` leaves the form vector untouched (`lambda form: form`) and only swaps the positive and negative halves of the meaning face.
- In `'poles'` representation: `x[..., :2].flip(dims=(-1,))` only swaps `(t, f) -> (f, t)`.

**Why this is a defect:**
1. `"not X"` and `"X"` have the exact same intensional form vector.
2. Negation cannot act as a true unary operator on a single scalar/intension (e.g. `0.8`) — it only exists as a swap between two already-split extensional channels.

**Fix — Negation as a Double Operation:**
- **Intensional (on the form/idea vector `v`):** unary sign inversion, `v -> -v` (e.g. `0.8 -> -0.8`).
- **Extensional (on the graph / meaning face `(t, f)`):** channel swap, `(t, f) -> (f, t)` (or crossed edge wiring between two nodes).

Both halves are lossless involutions (`-(-v) = v` and `swap(swap(t, f)) = (t, f)`), so negation has both an intensional meaning and an extensional graph action.

---

## 2. Four-Place `.state` Vector at Every Node

Every node in perception/conception carries a **4-place `.state` vector** separating world-determined evidence from mind-determined attention:

```text
.state = (t_perc, f_perc, t_attn, f_attn)
```

- **Perception half (`OA`, Open Awareness):** `(t_perc, f_perc)` — grounded world evidence.
- **Attention half (`FA`, Focused Attention):** `(t_attn, f_attn)` — mind/perspective stance.

**Key properties:**
1. **Lossless provenance:** Changing attention never overwrites perception; world-falsity (`f_perc`) and attentional negation (`f_attn`) remain distinct.
2. **World-mind interaction (quadratic readout):**
   - `IS` (parallel wiring): `(t_p * t_a + f_p * f_a,  t_p * f_a + f_p * t_a)`
   - `IS NOT` (crossed wiring): `(t_p * f_a + f_p * t_a,  t_p * t_a + f_p * f_a)`
3. **Trust / speaker alignment (`OA` vs. `FA(speaker)`):** Measured directly as congruence vs. interference (luminosity reduction) between the perception half and the speaker-conditioned attention half:
   - Alignment (`tau_pos`): `t_p * t_a + f_p * f_a`
   - Interference (`tau_neg`): `t_p * f_a + f_p * t_a`

---

## 3. Collapse Operators: Intensional & Extensional Definitions

Because `measure` and `collapse` are **lossy**, they cannot be recovered from their extensional outputs alone; they must be represented **intensionally** as explicit relational operators (leaving a syntactic trace in the graph) while their **extensional** action transforms dual-rail truth pairs `x = (t, f)` in `[0, 1]^2`.

Using 4-logic self-combinations of `x = (t, f)` and `not(x) = (f, t)`:
- `x AND not(x) = (min(t, f), max(t, f))`  (positive lane = conflict mass `Both`)
- `x OR  not(x) = (max(t, f), min(t, f))`  (positive lane = knownness `not-Neither`)

| Operator | Intensional Definition (Syntax / Self-Relation) | Extensional Action on `x = (t, f)` | Surviving Subspace |
| :--- | :--- | :--- | :--- |
| `IS` (4-logic / FDE) | Identity `x` (parallel wiring) | `(t, f) -> (t, f)` | Full `[0, 1]^2`: `{N, T, F, B}` |
| `IS NOT` (Negate) | Form: `-v`; Relation: `not(x)` (crossed wiring) | `(t, f) -> (f, t)` | Full `[0, 1]^2` (reflection across `t = f`) |
| `MEASURE` (`not-both`, K3) | `not(x AND not(x))` — excludes contradiction | `(t - min(t, f), f - min(t, f))` | Lower-left L (`t = 0` or `f = 0`); diag -> `N (0, 0)` |
| `MEASURE` (`not-neither`, LP) | `x OR not(x)` — excludes unknowing | `(t + 1 - max(t, f), f + 1 - max(t, f))` | Upper-right L (`t = 1` or `f = 1`); diag -> `B (1, 1)` |
| `COLLAPSE` (2-logic / XOR) | `(x OR not(x)) AND not(x AND not(x))` — excludes both | `t > f -> (1, 0)`, `f > t -> (0, 1)` (tie via bias `beta`) | Only `{T (1, 0), F (0, 1)}` |

**Architectural summary:**
- Base nodes (`S0`) remain uncollapsed in 4-logic with a 4-place `.state = (t_perc, f_perc, t_attn, f_attn)`.
- `IS`, `IS NOT`, `MEASURE`, and `COLLAPSE` act as **explicit relational operators** so the intensional trace is preserved in the graph.
- To evaluate all three n-logics (`4`, `3`, `2`) in a single pass without loss, run them as parallel `(3, 2)` lanes sharing one attention pass, with selective per-phrase `IS NOT` (which commutes with `measure` and `collapse`) applied at the specific phrase heads where negation occurs.

---

## 4. Clean Separation: STM (Intensions) vs. Graph (Extensions over Defined Nodes)

Audit of `<compose>` in [data/complete.grammar](../../data/complete.grammar) against this spec:

1. **Intensional unary operators (`non`, `lift`, `lower`, `marker`, `measure`):**
   - Tightened from `S:I1` to `IDEA:IDEA` so intensional operations cannot consume `REL`s.
   - Note: `non` (`IDEA:IDEA`) and `not` (`REL:REL`) now cleanly reflect the intensional (`-v`) vs extensional (`(t, f) -> (f, t)`) split, while `NotLayer` still needs the intensional `-v` half implemented.
2. **Grounding / projection unaries (`symbolize`, `interpret`, `sign`, `project`):**
   - Still typed `S:I1` (`orders="k:k"` or `k:0`), mixing STM intensions and defined graph nodes.
3. **Binary head-preserving modifiers (`modifier`, `surface`, `bind`):**
   - Still typed `S S:I1` / `S S:I2`, accepting `REL` in `S` slots.
4. **Extensional graph relations (`part`, `whole`, `implies`, `define`, `overlap`, `underlap`, `complement`, `connected`, `internalIdentity`, `externalIdentity`, `referentialIdentity`):**
   - Typed `S S:REL` (with the 7 mereological/identity relations also carrying `stm="field"`), accepting unresolved `S` instead of requiring defined graph nodes (plus preallocated temporary `bind_links` nodes).
   - Under this spec, `IS` / `IS NOT` / `MEASURE` / `COLLAPSE` should operate on the 4-place `.state` and leave explicit relational traces in the graph while STM handles intensional composition.
