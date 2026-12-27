# Leśniewskian Ordered Grammar, `Sk` / `R` Terminology & Unseated-Idea Order

**Date:** 2026-12-27  
**Owner:** Antigravity  
**Sequencing:** Deferred until **after** integrating Codex's (`codex/animus-conditioning-battery` rework) and Claude's current scalar/scene→STM unification jobs.  
**Status:** Planned specification — no code changes yet.

---

## 1. Leśniewskian Philosophical Alignment Audit

Before modifying grammar or memory code, audit [`data/complete.grammar`](../../data/complete.grammar), [`bin/OrderContract.py`](../../bin/OrderContract.py), [`bin/PartsOfSpeech.py`](../../bin/PartsOfSpeech.py), [`bin/ThoughtStream.py`](../../bin/ThoughtStream.py), [`bin/IntensionProjection.py`](../../bin/IntensionProjection.py), and [`bin/MTMSuperposition.py`](../../bin/MTMSuperposition.py) against all four pillars of Leśniewski's systems:

1. **Nominalism & collective mereology:**
   - Every object in the conceptual graph is grounded in concrete mereological individuals and collective wholes — no abstract set-theoretic empty-set / singleton paradoxes.
   - `part`, `whole`, `overlap`, `underlap`, `complement`, and `connected` already reflect Leśniewski's Mereology; verify that every rule preserves mereological partial order and avoids artificial set-membership wrappers.
2. **Ontology ($\varepsilon$ / `is`):**
   - Singular and general names connect via mereological/ontological inclusion (`is` / `equals` / `comprises` / `define`) rather than Russellian type-disconnected set membership.
   - Confirm `"a cat"` / `"Felix is a cat"` maps cleanly onto inclusion over ordered nominal categories without collapsing names of different orders into an untyped `NP`.
3. **Semantic Categories (Leśniewski → Ajdukiewicz):**
   - Every functor carries an explicit semantic category and order specifying the categories/orders of its arguments and result.
   - Eliminate order-blind syntactic collapses such as `NP` where `Felix`, `a cat`, `cats`, and `feline` are conflated.
4. **Protothetic (propositional functors):**
   - Truth-functional connectives (`not`, `conjunction`, `disjunction`, `implies`) operate over relations/judgments (`R`), with dual-rail K3/LP/Boolean collapse at the graph boundary.

---

## 2. Terminology Update (`S0`, `S1`, `Sk`, `R`)

Retire the old overloaded `S0` ("any `IDEA` regardless of order") / `S1` ("`REL`") naming in favor of order-explicit terminology:

| New Term | Definition | Replaces |
| --- | --- | --- |
| **`S0`** | A single idea of **order 0** (individual / basic-order idea) | Old `S0` restricted to order 0 |
| **`S1`** | A single idea of **order 1** (first-order type/kind over `S0` individuals) | Old `S0` at order 1 |
| **`Sk`** | A single idea of **order `k`** (any nominal/idea order $k \ge 0$) | Old order-blind `S0` / `IDEA` |
| **`R`** | A **relation** (judgment / proposition). Does **not** carry an order unless later proven necessary. | Old `S1` / `REL` |

When implementing, update docs, comments, and grammar labels cleanly while preserving checkpoint backward compatibility.

---

## 3. Order-Indexed Grammar Rules

1. **Nouns & determiners (retiring untyped `NP`):**
   - Count nouns sit at order $k \ge 1$ (e.g., `cat` at `S1`, or abstract higher-order kind `N3` at order $k$).
   - Determiners (`a`, `the`, `this`) are typed `lower` functors stepping down exactly one order: `Sk → S{k-1}` with precondition $k \ge 1$.
   - Example: `det(N3) -> N2` is **legal**, while `det(N2)` (when `N2` is already lowered / non-count) and `det(det(N3))` (when the floor is reached or already determined) are **rejected** by order typing rather than ad-hoc `[±count]` / `[±det]` feature hacks.
2. **Verbs attach to orders:**
   - Verbs are typed to the order of their argument/subject domain — e.g., `"fly"` operates on `"flying things"` — enforcing order compatibility rather than ignoring order.
3. **Relations (`R`) preserve partial order without carrying a fixed order:**
   - `R` itself carries no fixed order unless future evidence requires it.
   - Mereological relations enforce partial-order constraints across their arguments:
     - `part(x, y)` requires `order(x) <= order(y)`.
     - `whole(x, y)` requires `order(x) >= order(y)`.
4. **Unseated `Sk` in MTM & LTM (`Ideas.order`):**
   - Every composed idea — seated **or** unseated (e.g., existentially quantified `"a cat"` = `lower(cat)`) — propagates its grammatical order `k` directly into STM, MTM discourse witnesses, and `LTM.Ideas.order`.
   - Eliminates the `idea_order = -1` fallback in [`bin/ThoughtStream.py`](../../bin/ThoughtStream.py#L578-L590), where `alloc.order_of(cid)` returns nothing for unseated ideas.
   - On recall, [`IntensionProjection.project()`](../../bin/IntensionProjection.py#L23) always receives the exact target order `k` before descending/visualizing to percepts.

---

## 4. Persona Implication — Basho

- **Basho** ([`doc/Personalities.md`](../Personalities.md)) is differentiated by having **no `Sk` of order greater than 1**: Basho operates strictly on `S0` and `S1` (no `S2+` higher-order ideas), alongside disallowing `R` in speech.
- Record and enforce this bound cleanly once ordered grammar categories land.

---

## 5. Implementation & Verification Plan

### Files to audit & update (after current Codex/Claude integrations)
- [`data/complete.grammar`](../../data/complete.grammar)
- [`bin/OrderContract.py`](../../bin/OrderContract.py)
- [`bin/ThoughtStream.py`](../../bin/ThoughtStream.py)
- [`bin/IntensionProjection.py`](../../bin/IntensionProjection.py)
- [`bin/Memory.py`](../../bin/Memory.py)
- [`bin/PartsOfSpeech.py`](../../bin/PartsOfSpeech.py)
- [`doc/FormalSpec.md`](../FormalSpec.md)
- [`doc/OperatorCatalogue.md`](../OperatorCatalogue.md)
- [`doc/Personalities.md`](../Personalities.md)

### Required tests
- `det(Sk) -> S{k-1}` legality and rejection of `det(S0)` / invalid double-determiner application.
- Verb order attachment (`"fly"` operating on its compatible order domain).
- `part(x, y)` enforcing `order(x) <= order(y)` (and `whole(x, y)` enforcing `order(x) >= order(y)`) while leaving `R` orderless.
- Unseated `Sk` (e.g., `"a cat"`) stored in LTM with exact `Ideas.order == k` (never `-1`) and recalled cleanly through `IntensionProjection.project()` at order `k`.
- Basho `max_order <= 1` (`no Sk of order > 1`) constraint.

### Gates & guardrails
- Follow the standing rule in [`todo.md`](../../todo.md): no architectural bypasses, side-car readouts, or `.eval()` workarounds.
- Keep `make age_gate` (no hardcoded `--min-age` in `Makefile`) and `make speed_gate` (`>= 290.98 w/s` steady, `0` rebuilds) green.
