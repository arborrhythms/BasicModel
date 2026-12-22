# Intension/Extension Duality, Neighbor Projection & Imagination

Status: **Design spec (2026-12-21) — scheduled as Item 0.9 (next item after Item 1.0 closes).**

## 1. Overview & Motivation

In BasicModel's fixed-shape compiled graph (`PS ↔ CS ↔ SS`), concept rows are allocated at a fixed inventory boundary, and rounds execute without dynamic row minting. Named nouns already own a row at their referent's order, whereas verb-composed phrases, mereological operations, and unexperienced descriptions produce **novel continuous intensions** that correspond to no single existing graph node.

This spec unifies four pieces of that design:

1. Aligning word-tree and object-tree orders (`k:k` above flat lexical leaves) across the `interpret` / `symbolize` bridge.
2. Preserving a dynamic intension in STM while an explicit **`project()`** (`1 → 1`, `orders="k:k"`) operator performs von Neumann neighbor projection on demand, letting unseated intensions influence the conceptual graph without accumulating blur during composition. Downward traversal can supply its extension where the graph has witnesses.
3. Giving every **mereological operator** an explicit **extension form** beside its continuous **intension form**, aligned by a commuting-square homomorphism.
4. Handling **empty-extension intensions** (e.g., *ice* in a hot climate) through a three-stage **Project → Imagine → Examine** loop kept strictly isolated from waking perception (`alpha = 0`).

---

## 2. Word Order vs. Object Order (`interpret` / `symbolize` Bridge)

A constraint like `order(word) == order(object)` works for a noun whose lexical representation already sits at its referent's order, **but does not generalize across the full lexicon**:

- **Signifiers live at a uniform surface level:** Every spoken, written, or perceived word is a low-order sensory/lexical pattern at the same flat order.
- **Signified objects span arbitrary mereological orders:** `"Felix"` refers to an order-1 individual, `"cat"` to an order-2 kind, `"mammal"` or `"species"` to higher orders, and composed clauses higher still. Forcing `order(word) == order(object)` would either prevent flat spellings from naming higher-order concepts or duplicate lexical entries across every order.

Instead, `interpret` and `symbolize` act as the **order-crossing bridge** ([complete.grammar](../../data/complete.grammar) already declares both `orders="k:k"`):

- **Flat sensory leaves:** Raw word tokens still enter flat at the lexical surface (no duplication of spellings across orders in the lexicon).
- **Word-tree ↔ object-tree alignment (`k:k` above the leaves):** Traversing a composed word-tree constructs the corresponding **object-tree** via `interpret()` ([Interpret.py](../../bin/Interpret.py)). Aligning the orders of internal and root word-tree nodes (including the top-level intension $S_0$) with the constructed object-tree makes that traversal structure-preserving (`k:k`). When the referent already exists in the graph, `interpret()` lands on that row at order $k$; when it is a novel verb-composed or descriptive intension, it remains an exact unseated intension at order $k$ in STM. Multi-order STM trees compose under [OrderContract.py](../../bin/OrderContract.py) (`lower_unary`, `lift`, `i j:i`, `max(i,j)`).
- **Downward (generation / top-down pump):** Branches at different conceptual orders descend independently through `descend_orders` and `symbolize` / `sign` so all spoken or predicted words land together at the same flat surface level.

---

## 3. Novel Composed Intensions: Explicit `project()` & Natural Unrolled `extend()`

### What persists, and where

**A dynamic intension may exist in STM without being a node in the conceptual
graph.** A phrase can have a syntax tree, a determinate meaning and an empty
grounded extension. These three representations have different lifetimes.

| Representation | Location | What it preserves |
|---|---|---|
| Composed intension | The expression in STM and its evaluated value | What was meant, including the operator, ordered operands and bindings |
| Neighbor projection | Activations on existing rows of the expression's order | Which familiar concepts the expression brings to mind |
| Extension | Evidence on aligned graph nodes at the order being examined | Which known objects or parts satisfy the expression in this context |

[STMChunks](../../bin/Memory.py) already provides a bounded tree bank per
stream. A word occurrence can be a leaf and a composition can occupy an
internal slot. `ROOTS` indexes those slots. `BUFFER` holds node values, but
[GraphTree](../../bin/GraphTree.py) can carry a grammatical head there until
evaluation. [WffCompiler](../../bin/WffCompiler.py) already separates that head
from an evaluated two-lane idea in `cache.idea`, exposed through `IDEA` and
`READY`. A valid `ROWS` address may identify the operator itself. It need
not name the result. Keep [OrderContract](../../bin/OrderContract.py) strict.
An invalid row is never an address or a source of order information.

**Proposed storage contract.** Keep the expression in its existing STM slot
and retain its evaluated idea for the lifetime of that expression. **Both
serial (`parallelWff=false`) and parallel (`parallelWff=true`) evaluation must
share the same canonical `STMChunks[IDEA]` / `STMChunks[READY]` interface**
(today `WffCompiler.view` populates those fields only under `parallelWff=true`;
serial evaluation should write evaluated two-lane ideas into the same slots
rather than maintaining a separate path). Do not allocate another vector per
vocabulary word or per round. A newly composed result must not overwrite the
lexical head, its operands or a permanent neighbor. Invalidate cached values on
dependency changes, slot reuse and lane rollover. The optional WFF view is not
a checkpoint field. If an expression must survive eviction or reload, preserve
its construction, bindings and any value that cannot be reproduced exactly.

### Who reads the idea

The evaluator reads the exact operand when composing another expression.
The projection step reads the result when it first enters the field or needs
to be projected again. Explicit recall, comparison or expression can also
require the exact value. For example, [MotorCortex](../../bin/MotorCortex.py)
already reads a ready root idea. Ordinary graph propagation needs only the
projected activations. It should never scan STM for unseated intensions or
recover the original meaning by inverting a lossy projection.

### Explicit `project()` (`1 → 1`, `orders="k:k"`) and descent

Make von Neumann neighbor projection an **explicit unary operator `project()`**
at order `k` (`orders="k:k"`) rather than silent auto-projection on every
composition:

- **Exactness during composition:** Chained operators (`modifier`, `verb`,
  `conjunction`, `part`) keep reading the exact STM intension without
  accumulating projection blur.
- **Referring vs. describing / analogizing:** `interpret(w)` dereferences from
  word-tree to object-tree at order `k`; `project(x)` approximates an unseated
  intension onto its top-`m` occupied graph neighbors at order `k`;
  `symbolize(project(x))` describes an unexperienced concept in familiar words;
  `imagine(project(x))` feeds the imagined surface (§5). Seated concepts skip
  `project()` at zero extra cost.

1. Resolve the result order from the typed expression. Use its own concept
   row if one exists. Otherwise, when `project()` is invoked, select up to
   the fixed neighbor budget `m` of positive matches among occupied rows at
   that order. **Preserve two-lane `(for, against)` polarity** by matching
   positive similarity independently per lane (or routing negative similarity
   to the opposite lane) so negated/two-lane intensions (`not(liquid)`,
   `cold and not(wet)`) keep their polarity. Mask unused slots. No match
   leaves the projection empty and the STM expression intact.
2. Publish this sparse approximation for graph propagation. Keep the STM
   reference even if two expressions project onto exactly the same rows.
   Today `GraphTree.highlight` lights valid operator and child rows, while
   `WffCompiler.projection` scores a dense inventory. Both should follow
   the same order, polarity, and identity rules.
3. Reuse pump descent for extension when it preserves operand identity and
   reaches the required order. A single blended field cannot recover which
   operand supported which object. Because the single pump runs one
   `model.reverse` per tick, execute binary separate-operand descent across
   **two sequential ticks** using a fixed-shape extension carry slot (descend
   left operand on tick `t`, descend right on tick `t+1`, and combine on tick
   `t+1`), preserving static MLX scan shapes. Batched two-column descent may
   be considered later as a speed optimization.
4. Projected neighbors may guide Attention and inference. Projection alone
   supplies no grounded witness and cannot authorize `WorldReceipts` to
   update a neighbor's definition. Consolidation may later seat a recurring
   concept at an inventory boundary.

---

## 4. Dual Mereological Algebra & Commuting-Square Homomorphism

### At which order do intersection and union operate?

**Choose the order of the entities the question is about.** Conjunction
and disjunction compose descriptions in STM. To realize either description
on the graph, extend the operands separately to a common order and combine
the two readings **at each corresponding node**. Coordinate-wise operations
on similarity vectors cannot establish that two predicates hold of the same
object.

1. Determine the required witness from the typed operands and requested
   relation. For "which individuals?" descend to individuals. For "which
   parts?" descend to parts of the specified whole. For a question about
   kinds, compare kinds. There is no universal bottom order for the operation.
2. Align the operands by the same bearer at that order, respecting bindings,
   occurrence, time and scope where relevant. Resolve raised copies to the
   same identity. Keep distinct occurrences separate when the query requires
   it. If there is no valid alignment, leave the query unresolved.
3. Apply the existing graph operations (`graph_intersection`, `graph_union` in
   [IntensionProcess.py](../../bin/IntensionProcess.py)) to the aligned truth
   lanes. Preserve the resulting field as the graph answer.
4. Descend further if a later operation needs the parts or a visualization
   of the result. Combining after that descent answers a different question.

| STM expression | Graph operation | For | Against |
|---|---|---|---|
| Conjunction | Intersection | Minimum | Maximum |
| Disjunction | Union | Maximum | Minimum |

**Example.** A red square and a blue circle give two individual witnesses.
At the individual order, *red and round* has no positive witness, while
*red or round* selects both. Pooling redness and roundness across the scene
first would lose the bearer. Adding a red circle makes that individual alone
a positive witness to the conjunction. Its identity must survive a further
descent to its color and contour.

### Two forms for other operators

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
    UV -->|"descend separately"| EXTUV["Aligned witnesses at the requested order"]
    INT -->|"retain"| STM["Original intension in STM"]
    STM -->|"project and descend"| L["Approximate field at the same order"]
    EXTUV -->|"op_ext (graph algebra)"| R["op_ext(ext(u), ext(v))"]
    L <-. "compare where grounded" .-> R
```

The square is a test of agreement where both paths have comparable evidence.
The operand-wise graph result determines grounded membership. The neighbor
path is an approximation. Compare only at the same order, scope and binding,
with independently grounded evidence. Missing grounding is not a negative
example. An empty extension must never train a novel intension away or pull
it toward the nearest familiar object. A discrepancy can indicate a missing
concept, a poor projection or a mistaken composition.

---

## 5. Empty-Extension Intensions: Project → Imagine → Examine ("Ice in a Hot Climate")

A listener in a hot climate who has never encountered ice can still hear *"ice is cold, solid water"* and understand it meaningfully:

- **Nonempty intension, empty direct extension:** The linguistic composition forms $v = \text{solid} \cap \text{cold} \cap \text{water}$, yet $\text{ext}(v) = \emptyset$ because no lived perceptual node combines all three properties.

Rather than leaving $v$ inert or letting top-down expectation hallucinate into waking perception, the model handles an empty-extension intension via a three-stage cycle:

Keep the original description in STM through all three steps. A later
examination must still be able to ask whether the imagined object satisfies
*cold*, *solid* and *water* together.

1. **Project (`project(v)`):** Apply explicit `project()` at order $k$ onto the existing graph's known neighbors and component extensions (`water`, `cold`, `solid`/`stone`/`glass`), establishing an operable foothold inside the current lattice (and enabling verbal description via `symbolize(project(v))`).
2. **Imagine (`imagine(project(v))`):** Run top-down descent (`Salience.imagine` / `imagine`, with attachment $\alpha > 0$) onto a **separate, explicitly marked imagined surface** (never raw `InputSpace`), synthesizing a counterfactual sensory field combining the projected components. **Property conflicts:** when projected neighbors carry default associations that contradict an explicit STM predicate (e.g., `water` bringing `liquid` / `not(solid)` alongside explicit `solid` in *ice*), explicitly asserted STM predicates take precedence on the imagined surface, or any residual `(+, +)` contradiction is preserved explicitly for `Examine` to resolve rather than silently erasing `solid`.
3. **Examine (re-ascend):** Re-read the imagined surface back upward so downstream operators can reason over it (e.g., *"would it melt in the sun?"*, *"could it crack?"*), yielding a **hypothetical / simulated extension** — knowledge by description bootstrapped into simulated acquaintance.

### Anti-Hallucination & Grounding Boundary
- Waking perception retains default $\alpha = 0$ in `combine_top_down` ([SensoryField.py](../../bin/SensoryField.py)) so an unexperienced intension never fabricates evidence when bottom-up input $I = 0$.
- Simulated extensions produced by the imagination surface carry distinct provenance from direct perceptual evidence and are updated or superseded by World Error upon first real perceptual encounter with the referent.

---

## 6. Acceptance Checks

1. Give two expressions the same neighbors and no grounded witnesses. Compose
   again with each original STM operand and verify the meanings remain distinct.
2. Run the red square / blue circle example before and after adding the red
   circle. Check both lanes, both operations (`graph_intersection`, `graph_union`),
   and the identities returned.
3. Compare two wholes sharing a part. Intersection of their individual
   identities is empty even though intersection of their parts is nonempty.
4. Reuse an STM slot in one lane while another retains its expression. Verify
   no stale idea is read and no neighbor definition is changed by projection.
5. **Explicit `project()` & `symbolize(project(x))`:** Verify seated concepts
   skip `project()` with zero extra work, unseated expressions retain their
   exact STM intension across chained compositions until `project()` is called,
   two-lane polarity (`not(liquid)`) is preserved under projection, and
   `symbolize(project(x))` emits familiar neighbor descriptions without altering
   neighbor definitions.
6. ***Ice* — Project → Imagine → Examine:** With empty direct extension for
   `solid ∩ cold ∩ water`, verify `project()` → `imagine()` → `Examine` yields
   a non-empty imagined surface whose re-ascent satisfies all three predicates
   (without `water`'s default liquidity erasing `solid`), while waking
   `InputSpace` (`alpha = 0`) and `WorldReceipts` remain untouched.

---

## 7. Open Questions & Non-Goals (Before Implementation)

Scheduled as Item 0.9 (immediately after Item 1.0 closes):

- **Neighbor budget $m$ and weighting:** How many order-$k$ neighbors balance expressiveness against blur when unrolled across multiple orders (and cosine vs. Gram-resolved projection weights)?
- **Provenance representation:** Minimal fixed-shape flag/tag separating direct perceptual extensions from imagined/hypothetical extensions inside STM, LTM, and `WorldReceipts`.
- **Consistency objective wiring:** When and where to measure $\text{ext}(\text{op}_{\text{int}}(u, v)) - \text{op}_{\text{ext}}(\text{ext}(u), \text{ext}(v))$ without adding runtime overhead or dynamic graph breaks.
- **Trigger for empty-extension imagination:** Exact threshold (e.g., total direct support mass below $\epsilon$ with an active descriptive intension) that prompts Attention to invoke the `imagine` surface instead of relying purely on neighbor projection.
- **Non-goal:** No dynamic row allocation mid-round, no change to waking $\alpha = 0$ defaults, and no mandatory `order(word) == order(object)` constraint.
