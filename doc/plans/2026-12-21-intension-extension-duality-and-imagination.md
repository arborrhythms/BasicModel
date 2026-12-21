# Intension/Extension Duality, Neighbor Projection & Imagination

Status: **Design spec (2026-12-21) — deferred / not yet scheduled for implementation.**

## 1. Overview & Motivation

In BasicModel's fixed-shape compiled graph (`PS ↔ CS ↔ SS`), concept rows are allocated at a fixed inventory boundary, and rounds execute without dynamic row minting. Named nouns already own a row at their referent's order, whereas verb-composed phrases, mereological operations, and unexperienced descriptions produce **novel continuous intensions** that correspond to no single existing graph node.

This spec unifies four pieces of that design:

1. Decoupling word (signifier) order from object (signified) order across the `interpret` / `symbolize` bridge.
2. Approximating novel composed intensions inside the existing graph via order-scoped sparse **von Neumann neighbor projection**, allowing `extend()` to emerge naturally as the pump unrolls.
3. Giving every **mereological operator** an explicit **extension form** beside its continuous **intension form**, aligned by a commuting-square homomorphism.
4. Handling **empty-extension intensions** (e.g., *ice* in a hot climate) through a three-stage **Project → Imagine → Examine** loop kept strictly isolated from waking perception (`alpha = 0`).

---

## 2. Word Order vs. Object Order (`interpret` / `symbolize` Bridge)

A constraint like `order(word) == order(object)` works for a noun whose lexical representation already sits at its referent's order, **but does not generalize across the full lexicon**:

- **Signifiers live at a uniform surface level:** Every spoken, written, or perceived word is a low-order sensory/lexical pattern at the same flat order.
- **Signified objects span arbitrary mereological orders:** `"Felix"` refers to an order-1 individual, `"cat"` to an order-2 kind, `"mammal"` or `"species"` to higher orders, and composed clauses higher still. Forcing `order(word) == order(object)` would either prevent flat spellings from naming higher-order concepts or duplicate lexical entries across every order.

Instead, `interpret` and `symbolize` act as the **order-crossing bridge**:

- **Upward (reading):** Words enter flat at the lexical surface and cross via `interpret` ([Interpret.py](../../bin/Interpret.py)) into their objects' natural conceptual orders. Multi-order STM trees then compose under the object-level rules in [OrderContract.py](../../bin/OrderContract.py) (`lower_unary`, `lift`, `i j:i`, `max(i,j)`).
- **Downward (generation / top-down pump):** Branches at different conceptual orders descend independently through `descend_orders` and `symbolize` / `sign` so all spoken or predicted words land together at the same flat surface level.

---

## 3. Novel Composed Intensions: Von Neumann Neighbor Projection & Natural Unrolled `extend()`

### Problem
When a verb or relational operator composes two arguments (e.g. `"saw a bird"`), the resulting continuous intension has no single existing concept row (`row == -1`). Minting a row mid-loop would break fixed tensor shapes and pollute the durable inventory with transient phrases.

Today:
- In the serial path, [GraphTree.py](../../bin/GraphTree.py) (`highlight`) drops any node with `row == -1`, so a freshly composed intension never enters the concept field for downstream operators.
- In the parallel path, [WffCompiler.py](../../bin/WffCompiler.py) (`projection`) performs a dense `idea @ codes.T` across all live rows regardless of order.

### Design
1. **Order-scoped sparse von Neumann projection:**
   - Given a novel composed intension vector $v$ at order $k$ (determined by `OrderContract`), project $v$ onto its **top-$m$ positive-overlap existing neighbors strictly within order $k$**.
   - Keep the support fixed-shape, sparse, and nonnegative so the result resides entirely inside the existing graph with zero dynamic allocation and zero graph breaks.
   - Immediately expose those lit order-$k$ rows in the cognitive field so downstream operators in the same sentence can compose with or bind against the approximate presence of $v$.
2. **Natural `extend()` on pump unroll:**
   - Once the order-$k$ neighbors are lit in the field, **no separate explicit `extend()` pass is required**: subsequent pump descents (`Salience.imagine` / `descend_orders`) naturally spread downward into subordinate parts and instances (`extend()`), while subsequent ascents spread upward into superordinate wholes.
3. **Learning safeguard:**
   - Projected transient intensions participate in forward/backward inference and Attention credit.
   - Permanent neighbor definitions must **not** be overwritten by `WorldReceipts` solely because a neighbor acted as a basis vector for a novel composed phrase; only grounded witnesses may update durable concept rows.

---

## 4. Dual Mereological Algebra & Commuting-Square Homomorphism

### Two Passes, Two Forms
- **Upward pass (continuous conceptual space — Intension):** Composing upward in the sentence tree applies continuous operators $\text{op}_{\text{int}}(u, v)$, producing intension vectors that need not match any single existing node.
- **Dereferencing + downward pass (discrete concept graph — Extension):** Dereferencing words to graph nodes and walking down produces distributed two-lane activations (`ConceptSet` / field) over existing nodes.

For graph-side evaluation to stay closed inside existing nodes, every mereological operator requires an **extension form** $\text{op}_{\text{ext}}$ beside its intension form $\text{op}_{\text{int}}$:

- `part`, `whole`, `overlap`, `underlap`, `complement`, `connected`
- `internalIdentity`, `externalIdentity`, `referentialIdentity`

[Extension.py](../../bin/Extension.py) (`restrict`, `combine`) already implements graph-extension forms of these operators via `project_reference` and `FieldLogic.reduce`, but currently runs post-parse in `understand()` rather than inside the compiled round loop.

### Commuting Square (Graph–Idea Homomorphism)
Both forms are intended to converge on the same semantics — one operating over the discrete concept graph, the other over continuous conceptual space:

$$\text{ext}\big(\text{op}_{\text{int}}(u, v)\big) \;\approx\; \text{op}_{\text{ext}}\big(\text{ext}(u),\, \text{ext}(v)\big)$$

```mermaid
flowchart LR
    UV["(u, v) in conceptual space"] -->|"op_int (upward)"| INT["composed intension op_int(u, v)"]
    UV -->|"ext (dereference + descend)"| EXTUV["(ext(u), ext(v)) on graph"]
    INT -->|"ext (neighbor proj + descend)"| L["ext(op_int(u, v))"]
    EXTUV -->|"op_ext (graph algebra)"| R["op_ext(ext(u), ext(v))"]
    L <-. "consistency error" .-> R
```

- **Closure:** Both paths operate strictly within existing graph nodes.
- **Self-supervised alignment:** Disagreement between $\text{ext}(\text{op}_{\text{int}}(u, v))$ and $\text{op}_{\text{ext}}(\text{ext}(u), \text{ext}(v))$ defines a consistency error that drives continuous conceptual space and the discrete graph toward computing the same result.

---

## 5. Empty-Extension Intensions: Project → Imagine → Examine ("Ice in a Hot Climate")

A listener in a hot climate who has never encountered ice can still hear *"ice is cold, solid water"* and understand it meaningfully:

- **Nonempty intension, empty direct extension:** The linguistic composition forms $v = \text{solid} \cap \text{cold} \cap \text{water}$, yet $\text{ext}(v) = \emptyset$ because no lived perceptual node combines all three properties.

Rather than leaving $v$ inert or letting top-down expectation hallucinate into waking perception, the model handles an empty-extension intension via a three-stage cycle:

1. **Project (onto known fields/neighbors):** Project $v$ onto the existing graph's known order-$k$ neighbors and component extensions (`water`, `cold`, `solid`/`stone`/`glass`), establishing an operable foothold inside the current lattice.
2. **Imagine (intentional top-down descent):** Run top-down descent (`Salience.imagine` / `imagine`, with attachment $\alpha > 0$) onto a **separate, explicitly marked imagined surface** (never raw `InputSpace`), synthesizing a counterfactual sensory field combining the projected components.
3. **Examine (re-ascend):** Re-read the imagined surface back upward so downstream operators can reason over it (e.g., *"would it melt in the sun?"*, *"could it crack?"*), yielding a **hypothetical / simulated extension** — knowledge by description bootstrapped into simulated acquaintance.

### Anti-Hallucination & Grounding Boundary
- Waking perception retains default $\alpha = 0$ in `combine_top_down` ([SensoryField.py](../../bin/SensoryField.py)) so an unexperienced intension never fabricates evidence when bottom-up input $I = 0$.
- Simulated extensions produced by the imagination surface carry distinct provenance from direct perceptual evidence and are updated or superseded by World Error upon first real perceptual encounter with the referent.

---

## 6. Open Questions & Non-Goals (Before Implementation)

Deferred until after Item 1.0 closes:

- **Neighbor budget $m$ and weighting:** How many order-$k$ neighbors balance expressiveness against blur when unrolled across multiple orders (and cosine vs. Gram-resolved projection weights)?
- **Provenance representation:** Minimal fixed-shape flag/tag separating direct perceptual extensions from imagined/hypothetical extensions inside STM, LTM, and `WorldReceipts`.
- **Consistency objective wiring:** When and where to measure $\text{ext}(\text{op}_{\text{int}}(u, v)) - \text{op}_{\text{ext}}(\text{ext}(u), \text{ext}(v))$ without adding runtime overhead or dynamic graph breaks.
- **Trigger for empty-extension imagination:** Exact threshold (e.g., total direct support mass below $\epsilon$ with an active descriptive intension) that prompts Attention to invoke the `imagine` surface instead of relying purely on neighbor projection.
- **Non-goal:** No dynamic row allocation mid-round, no change to waking $\alpha = 0$ defaults, and no mandatory `order(word) == order(object)` constraint.
