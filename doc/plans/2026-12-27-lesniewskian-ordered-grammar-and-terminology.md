# Leśniewskian Ordered Grammar, `S0`/`N0`/`E0`/`V1`/`N1`/`R` Terminology & Order Pressure

**Date:** 2026-12-27  
**Owner:** Codex (branch `codex/lesniewskian-ordered-grammar` off `origin/main`)  
**Status:** Audited & ready for implementation (unblocked after `b35c2dddf8`).

---

## 1. Leśniewskian Philosophical Alignment Audit

Audit [`data/complete.grammar`](../../data/complete.grammar), [`bin/OrderContract.py`](../../bin/OrderContract.py), [`bin/PartsOfSpeech.py`](../../bin/PartsOfSpeech.py), [`bin/ThoughtStream.py`](../../bin/ThoughtStream.py), [`bin/IntensionProjection.py`](../../bin/IntensionProjection.py), and [`bin/MTMSuperposition.py`](../../bin/MTMSuperposition.py) against all four pillars of Leśniewski's systems:

1. **Nominalism & collective mereology:**
   - Every object in the conceptual graph is grounded in concrete mereological individuals and collective wholes — no abstract set-theoretic empty-set / singleton paradoxes.
   - `part`, `whole`, `overlap`, `underlap`, `complement`, and `connected` already reflect Leśniewski's Mereology; verify every rule preserves mereological partial order and avoids artificial set-membership wrappers.
2. **Ontology ($\varepsilon$ / `is`):**
   - Singular and general names connect via mereological/ontological inclusion (`is` / `equals` / `comprises` / `define`) rather than Russellian type-disconnected set membership.
   - Confirm `"a cat"` / `"Felix is a cat"` maps cleanly onto inclusion over ordered nominal categories without collapsing names of different orders into an untyped `NP`.
3. **Semantic Categories (Leśniewski → Ajdukiewicz):**
   - Every functor carries an explicit semantic category and order specifying the categories/orders of its arguments and result.
   - Eliminate order-blind syntactic collapses such as `NP` where `Felix`, `a cat`, `cats`, and `feline` are conflated.
4. **Protothetic (propositional functors):**
   - Truth-functional connectives (`not`, `conjunction`, `disjunction`, `implies`) operate over relations/judgments (`R`), with dual-rail K3/LP/Boolean collapse at the graph boundary.

---

## 2. Order-Suffixed Taxonomy Grounded in `.when` (Alec, 2026-12-27)

At order 0, `.when` is a **single value** (one moment, or a simple modification of it). That supports nouns (`N0`) and single-moment events (`E0`), **not verbs** — change and persistence require $\ge 2$ moments.

| Order | Ideas (`Sk`) | Order-suffixed categories | Temporal / mereological basis |
| ---: | --- | --- | --- |
| **0** | **`S0`** | **`N0`** (basic noun / individual), **`E0`** (basic event at a moment) | `.when` is a single moment. **`S0` = `N0 \| E0`.** No verbs exist at order 0. |
| **1** | **`S1`** | **`N1`** (second-level noun / count noun / first-order kind), **`V1`** (first verbs), **`E1`** (durative/composite event) | `N1` collects `N0` individuals (`det(N1) -> N0`). `V1` spans $\ge 2$ moments over `S0` (e.g., *ran*, *moved*, *stayed*, *flies* on *flying things*). **`S1` = `N1 \| V1 \| E1`.** |
| **$k \ge 2$** | **`Sk`** | **`Nk`**, **`Vk`**, **`Ek`** | Higher-order kinds, meta-verbs/actions, and higher-order events. |
| *(orderless)* | **`R`** | Relations / judgments (`part`, `whole`, `implies`, `equals`, `comprises`, `conjunction`, ...) | Replaces the old `S1`/`REL`. **`R` does not carry an order** unless later proven necessary; it enforces partial-order constraints across its arguments. |

**Alignment with personalities:**
- **Animus** (`conceptLayers=1`, `< 1.50`): lives purely in **`S0 = {N0, E0}`** (objects and single-moment events; implicit decaying traces rather than explicit `V1` verbs).
- **Basho** ([`data/Basho.xml`](../../data/Basho.xml), [`doc/Personalities.md`](../Personalities.md)): differentiated by having **no `Sk` of order greater than 1** — i.e., `S0 = {N0, E0}` and `S1 = {N1, V1, E1}` only (no `S2+`), alongside `eventLevelSpeech=true` (disallowing `R` in speech).

---

## 2.5 System 1 (Animal Cognition) vs. System 2 (Human Cognition) Grammar Division

Every `<operator>` and `<rule>` inside `<compose>`, `<thought>`, and `<generate>` in [`data/complete.grammar`](../../data/complete.grammar) carries a schema-validated `system="1"` or `system="2"` attribute ([`data/grammar.xsd`](../../data/grammar.xsd), exposed by `Grammar.operator_systems` / `Grammar.system_operators()`), aligned 1-to-1 with [`data/lessons/operator-ages.json`](../../data/lessons/operator-ages.json):

- **System 1 (`system="1"`, animal cognition, `age < 1.50`):**
  - Loop operators: `look`, `enqueue`, `dequeue`, `conceptualize`, `visualize`, `cognize`, `imagine`, `intersection`, `union`, `nothing`, `everything`, `remember`, `noun`, `act`, `done`.
  - Compose rules: `sign`, `implies`, `not`, `conjunction`, `disjunction`, `measure`, `overlap`, `underlap`, `complement`, `connected`.
  - Thought rules: `recall`, `not`, `implies`, `act`, `measure`, `boundary`.
  - Generate: `act`, `implies`, `not`, `conjunction`, `disjunction`.
- **System 2 (`system="2"`, human cognition, `age >= 1.50`):**
  - Loop operators: `apply`, `parts`, `wholes`, `extend`, `intend`, `verb`.
  - Compose rules: `symbolize`, `interpret`, `part`, `whole`, `define`, `non`, `pending`, `lift`, `lower` (`lower_unary`), `add`, `subtract`, `multiply`, `divide`, `modifier`, `surface`, `swap`, `marker`, `bind`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `project`, `is`, `is_not`, `measure_rel`, `measure_lp`, `collapse`.
  - Thought rules: `part`, `whole`, `non`, `bind`, `define`, `is-a` *(planned consolidation: `equals`)*, `has-a` *(planned consolidation: `comprises`)*, `infer`, `inferBackward` *(planned consolidation: `implies`)*, `intuit`, `internalIdentity`, `externalIdentity`, `referentialIdentity`.
  - Generate: `interpret`, `symbolize`, `part`, `whole`, `non`, `lift`, `lower`, `add`, `subtract`, `multiply`, `divide`, `marker`, `modifier`, `surface`, `swap`.

*(Existing `<thought>` surface names `is-a`, `has-a`, `infer`, `inferBackward` are retained for test/checkpoint compatibility until their consolidation lands.)*

---

## 3. Order-Parsimony Pressure (Alec, 2026-12-27)

Add a slight, configurable **order-parsimony pressure** (`architecture.training.orderPressure` in `data/model.xsd` / `LocalLearning` / operator cost) that gently prefers the **lowest order capable of holding an object** and discourages unnecessary `lift` / higher-order drift.

- Keep the pressure mild so genuine higher-order structure (`N1` count nouns, `V1` verbs, `S2+` abstractions when forced by the task) still forms cleanly.
- Default value must preserve `make age_gate` (`>= 1.75`) and `make speed_gate` (`>= 290.98 w/s`, `0` rebuilds).

---

## 4. Order-Indexed Grammar Rules

1. **Nouns & determiners (retiring untyped `NP`):**
   - Count nouns sit at order $k \ge 1$ (`N1` over `N0`, or higher `Nk` over `N{k-1}`).
   - Determiners (`a`, `the`, `this`) are typed `lower` functors stepping down exactly one order: `Sk → S{k-1}` with precondition $k \ge 1$.
   - `det(N1) -> N0` (and `det(N3) -> N2`) is **legal**; `det(N0)` and invalid double-determiner application are **rejected** by order typing rather than ad-hoc `[±count]` / `[±det]` feature hacks.
2. **Verbs attach to orders:**
   - The first verbs are **`V1`** (`order >= 1`): e.g., `"fly"` operates on `"flying things"`, and verbs require multi-moment temporal support (`>= 2` moments) unavailable to order-0 `S0 = {N0, E0}`.
3. **Relations (`R`) preserve partial order without carrying a fixed order:**
   - `R` itself carries no fixed order unless future evidence requires it.
   - Mereological relations enforce partial-order constraints across their arguments:
     - `part(x, y)` requires **`order(x) <= order(y)`**.
     - `whole(x, y)` requires **`order(x) >= order(y)`**.
4. **Unseated `Sk` in MTM & LTM (`Ideas.order`):**
   - Every composed idea — seated **or** unseated (e.g., existentially quantified `"a cat"` = `lower(N1)` → `order=0`) — propagates its grammatical order `k` directly into STM, MTM discourse witnesses, and `LTM.Ideas.order`.
   - Eliminates the `idea_order = -1` fallback in [`bin/ThoughtStream.py`](../../bin/ThoughtStream.py#L578-L590), where `alloc.order_of(cid)` returns nothing for unseated ideas.
   - On recall, [`IntensionProjection.project()`](../../bin/IntensionProjection.py#L23) always receives the exact target order `k` before descending/visualizing to percepts.

---

## 5. Codebase Audit Findings & Exact Touchpoints

1. **[`data/complete.grammar`](../../data/complete.grammar) & [`bin/OrderContract.py`](../../bin/OrderContract.py):**
   - `Contract.parse`, `Contract.result`, and `_tables` currently encode `(source, delta)` rules (e.g., `i j:j`, `i j:max(i,j)`, `k:k-1`, `k:k+1`) with **no partial-order constraint field** between operand orders (`i <= j` / `i >= j`).
   - **Change:** add optional `constraint` attribute support (e.g., `constraint="i<=j"` on `part`, `constraint="i>=j"` on `whole`), compiled statically into `_tables` (zero runtime overhead on `GraphTree` / compiled fast paths).
   - Enforce `lower` (`det`) floor (`k >= 1`, rejecting `lower(S0)`) and `verb` (`V1+`, `order >= 1`) domain attachment.
   - Represent `R` (relations) cleanly without requiring a spurious order index in docs/contracts while preserving compiled tensor table compatibility for `GraphTree` / `OrderContract`.
2. **[`bin/ThoughtStream.py`](../../bin/ThoughtStream.py#L578-L590) & [`bin/IntensionProjection.py`](../../bin/IntensionProjection.py#L23):**
   - `ThoughtStream.py` sets `idea_order = -1` whenever `meaning.role_refs` does not contain a seated graph concept.
   - **Change:** propagate the parse/STM node's grammatical order `k` into `LTM.Ideas.order` for every composed `Sk` (seated or unseated) so `IntensionProjection.project()` always knows the exact target order `k`.
3. **[`data/model.xsd`](../../data/model.xsd) & local cost / learning (`bin/LocalLearning.py` / operator cost):**
   - **Change:** add `architecture.training.orderPressure` (mild default, configurable) to apply gentle lowest-order parsimony pressure without hurting `age_gate` or `speed_gate`.
4. **[`data/Basho.xml`](../../data/Basho.xml) & [`doc/Personalities.md`](../Personalities.md):**
   - `data/Basho.xml` currently sets `<conceptLayers>3</conceptLayers>` and `<eventLevelSpeech>true</eventLevelSpeech>`.
   - **Change:** enforce/configure Basho's `max_order <= 1` (`no Sk of order > 1`, allowing `S0 = {N0, E0}` and `S1 = {N1, V1, E1}` only, alongside disallowing `R` in speech).
5. **Docs & terminology:**
   - Update [`doc/FormalSpec.md`](../FormalSpec.md), [`doc/OperatorCatalogue.md`](../OperatorCatalogue.md), and [`doc/Personalities.md`](../Personalities.md) to use `S0` (`N0`/`E0`), `S1` (`N1`/`V1`/`E1`), `Sk`, and orderless `R` (preserving checkpoint backward compatibility).

---

## 6. Verification Contract

### Required tests
- `det(N1) -> N0` (and `det(Nk) -> N{k-1}` for $k \ge 1$) legality and rejection of `det(S0)` / invalid double-determiner application.
- `V1` verb order attachment (`order >= 1`, rejected at order `0`; `"fly"` operating on its compatible order domain).
- `part(x, y)` enforcing `order(x) <= order(y)` and `whole(x, y)` enforcing `order(x) >= order(y)` while leaving `R` orderless.
- Unseated `Sk` (e.g., `"a cat"` = `lower(N1)`) stored in LTM with exact `Ideas.order == k` (never `-1`) and recalled cleanly through `IntensionProjection.project()` at order `k`.
- Order-parsimony pressure gently favors lowest valid order (e.g., preferring `order=0` over unnecessary `lift` to `order=1` when `order=0` suffices).
- Basho `max_order <= 1` (`S0` and `S1` allowed, `S2+` disallowed; `R` disallowed in speech).

### Gates & guardrails
- Follow the standing rule in [`todo.md`](../../todo.md): no architectural bypasses, side-car readouts, or `.eval()` workarounds; no `xfail`, `skip`, or fixed seeds; zero new `_concept_row_of(` outside `CONCEPTUAL`.
- Keep `make age_gate` (`>= 1.75`; no hardcoded `--min-age` in `Makefile`) and `make speed_gate` (`>= 290.98 w/s` steady, `0` rebuilds; report 4-line warm steady-brick breakdown) green.
