# Graph vs. Idea Operators (`intersection`/`union`, `conjunction`/`disjunction`, `extend`, `intend`) and the Mereology–Codebook Homomorphism

**Date:** 2026-12-10  
**Status:** Active (Item 1.15 follow-up / Item 1.1–1.25 readiness)  
**Scope:** Strictly in [bin/IntensionProcess.py](../../bin/IntensionProcess.py), [bin/Language.py](../../bin/Language.py), [bin/SentenceAttends.py](../../bin/SentenceAttends.py), [data/complete.grammar](../../data/complete.grammar), [data/lessons/age-chart.json](../../data/lessons/age-chart.json), [doc/OperatorCatalogue.md](../OperatorCatalogue.md), [doc/ModelLoop.md](../ModelLoop.md), [doc/Glossary.md](../Glossary.md), and [test/test_graph_idea_homomorphism.py](../../test/test_graph_idea_homomorphism.py).

---

## 1. Architectural Split: Ideas vs. Graph

BasicModel distinguishes **structural/intensional operations on ideas** (concept vectors in STM / parse trees) from **extensional operations on the cognition graph** (live symbol activations in `CognitiveState.symbols`):

| Domain | Operations | Where they live | Operand & Output |
| :--- | :--- | :--- | :--- |
| **Ideas / Intensions** | `conjunction`, `disjunction` | `<compose>` and `<generate>` rules in [complete.grammar](../../data/complete.grammar) (`ConjunctionLayer`, `DisjunctionLayer`) | Binary compose/generate over two STM concept vectors `I1, I2 -> O1` producing a new intension vector. |
| **Graph / Extensions** | `intersection`, `union`, `extend`, `intend` | Loop controls (`FIELD_OPERATORS` / `<operator>`) in [LanguageSpace](../../bin/Language.py) & [Attends._field_step](../../bin/SentenceAttends.py) | Live graph activations `[B, V, 2]` in `CognitiveState.symbols` (and incoming STM root extension). |
| **Graph State → Input** | `visualize` (`imagine`) | `FIELD_OPERATORS` | Projects live graph activations (including an intersected/extended overlap field) top-down into the sensory `AttendBuffer` so LTM/cognition can read its own graph activation back as input. |

### Why this matters for Parthood & Overlap
- Defining **overlap** directly on the cognition graph (`graph_overlap(A, B)` / `graph_intersection(extend(A), extend(B))`) avoids needing a separate boolean `isPart` traversal operator on edges: two concepts overlap iff their graph extensions share positive node support, and `visualize()` makes that shared extension perceptible as input.
- At the same time, performing `conjunction(A, B)` / `disjunction(A, B)` on concept vectors tests whether the taxonomic codes in `ConceptualSpace` (`similarity_codebook` / `MereologicalCodes`) have internalized the same mereology as the graph.

---

## 2. Exact Operator Definitions & Fullgraph Semantics

All four graph operators run on dense tensor fields `[V, B, R, 2]` (`(for, against)` lanes) with no Python host-read loops (`.tolist()`, `.item()`) and full `torch.compile(fullgraph=True)` + `bf16` compatibility:

1. **`extend(owner, current, *, stm=None, quantize_unidentified=True)`:**
   - Illuminates **parts** via `.reverse()` (`process(..., present_only=True, include_wholes=False, include_parts=True)`) and **wholes** via `.forward()` (`process(..., present_only=True, include_wholes=True, include_parts=False)`) independently from the seed, returning `torch.maximum(up, down)`.
   - Computing `up` and `down` independently from `field` prevents sideways bleed to sibling concepts through a shared higher-order parent (e.g. extending `bicycle` lights `vehicle` above and `{wheel, pedal}` below, without lighting `airplane` or `wing`).
   - Inside `_field_step`, if `current` is all-zero on a stream and STM has a root (`root >= 0`), `extend` seeds that stream from `present_stm_root(owner, stm, current, ...)` first before computing `maximum(up, down)`.
   - Uses `present_only=True` and applies **no** temporal unit-delay advance and **no** STM recency decay (keeping `cognize()`'s delayed temporal pump distinct).

2. **`intend(owner, current)` (Dual Triangulation):**
   - Computes `up` (`include_wholes=True, include_parts=False`), `down` (`include_wholes=False, include_parts=True`), and `extended = torch.maximum(up, down)`.
   - Measures pure spreading-activation gain above the current field:
     $$\Delta_{\text{for}} = (up_{\text{for}} - F_{\text{for}})_+ + (down_{\text{for}} - F_{\text{for}})_+, \qquad \Delta_{\text{against}} = (up_{\text{against}} - F_{\text{against}})_+ + (down_{\text{against}} - F_{\text{against}})_+$$
     $$\text{propagated\_net} = \Delta_{\text{for}} - \Delta_{\text{against}}, \qquad \text{direct\_net} = F_{\text{for}} - F_{\text{against}}$$
   - When at least 2 seed nodes are directly active and propagation is non-zero (`propagated_net.amax(dim=0) > 1e-4`), scores by `propagated_net` so triangulated shared wholes (from `{wheel, pedal}` $\to$ `bicycle`) or shared parts (from `{bicycle, airplane}` $\to$ `wheel`) win over the seed nodes; otherwise uses `maximum(direct_net, propagated_net)`.
   - Selects the single peak concept seat per stream via branchless `F.one_hot(argmax, num_classes=V)` masked by `best_val > 0`, returning `extended * mask[..., None]` (preserves gradients through `extended`, zero Python loops).

3. **`graph_intersection(left, right)` & `graph_union(left, right)` (and `graph_overlap(left, right)`):**
   - Two-lane bilattice operations over `[V, B, R, 2]`:
     - `graph_intersection`: `(minimum(for_L, for_R), maximum(against_L, against_R))`
     - `graph_union`: `(maximum(for_L, for_R), minimum(against_L, against_R))`
     - `graph_overlap`: returns `{"field": inter, "support": (for - against)+, "score": sum(support) / sum(max(sup_L, sup_R))}` in `[0, 1]`.
   - Inside `Attends._field_step` (`intersection` / `union`): Operand 1 is the live graph field (`CognitiveState.symbols`), and Operand 2 is `extend(present_stm_root(stm))` when the stream has an STM root (`STMChunks.root(stm) >= 0`), falling back branchlessly via `torch.where` to `inputs.previous` when unrooted (or zeros if `previous is None`). Neither operator pops STM.

4. **Idea-level `conjunction` & `disjunction`:**
   - Declared in [complete.grammar](../../data/complete.grammar) as `<rule>O1 = conjunction(I1, I2)</rule>` and `<rule>O1 = disjunction(I1, I2)</rule>` (and their `<generate>` reverses) using `ConjunctionLayer` and `DisjunctionLayer`.
   - Over raw code vectors, executes `Ops._conjunction_kernel` / `Ops._disjunction_kernel`; over `MereologicalCodes`-backed `[form | meaning]` representations (`meaning_layout`), executes `MeaningCodes.compose('conjunction'/'disjunction', ...)` (lattice `(min for, max against)` and `(max for, min against)` on the meaning block plus leaf centroid on the form block).

---

## 3. Mereology–Codebook Homomorphism Check

Having both intensional (`conjunction` / `disjunction`) and extensional (`extend` + `intersection` / `union`) pathways yields a direct structural homomorphism check in `IntensionProcess.check_mereological_homomorphism(owner, row_a, row_b)`:

$$\operatorname{extend}\bigl(\operatorname{conjunction}(A, B)\bigr) \;\stackrel{?}{\approx}\; \operatorname{intersection}\bigl(\operatorname{extend}(A),\; \operatorname{extend}(B)\bigr)$$

$$\operatorname{extend}\bigl(\operatorname{disjunction}(A, B)\bigr) \;\stackrel{?}{\approx}\; \operatorname{union}\bigl(\operatorname{extend}(A),\; \operatorname{extend}(B)\bigr)$$

Before training trials (unplaced / random taxonomic codes), the graph extension path knows which parts and wholes are shared while raw taxonomic code combinations do not match graph mereology. After repeated placement trials (`MereologicalCodes.place_rows` / `place_groups` + `derive()`), taxonomic codes align with the graph structure so:
1. Both `conjunction` and `disjunction` homomorphism cosine similarities increase and L1 errors drop toward the graph extensions.
2. Both paths separate overlapping concepts (e.g., `bicycle` & `airplane` sharing `wheel`) from disjoint concepts (`bicycle` & `boat`).
