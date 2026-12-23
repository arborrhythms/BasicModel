# Item 0.9 — `Attention` Replaces `LanguageSpace` (Dual to `InputSpace`, Called in `Model.Summit()`)

Status: **Design & Legacy-Removal Spec (Alec, 2026-12-23) — scheduled under Item 0.9.**

Pairs with [FormalSpec §4](../FormalSpec.md), [Four Cortices](2026-12-22-attention-cortex-and-unified-descent.md), and [Ascent, Summit & Tree Descent](2026-12-23-ascent-summit-and-tree-descent.md).

## 1. Architectural Motivation & Target Topology

`LanguageSpace` was originally designed to hold STM and parts of speech. Now that:
- `Model` (`BasicModel`) owns `stm`, `mtm`, and `ltm` directly,
- parts of speech are formal argument and operator concepts inside the native concept graph, and
- answers are rendered through the motor stack rather than a separate legacy generate walk,

`LanguageSpace` is no longer a Space and must not live inside `SymbolSpace`.

### Target Ownership & Boundaries

| Owner | Responsibilities | Does NOT Own |
| --- | --- | --- |
| **`Model` (`BasicModel`)** | Owns **`ltm`** (not needed inter-sentence), the Space stack (`inputSpace`, `partSpace`, gated `propertySpace`, `conceptualSpaces`, `symbolSpace`, `motorSpace`), and `attention`. Handles the symbolic subspace returned by `SymbolSpace.forward()`. Orchestrates the 3-phase cycle: `forward()` (Ascent) → `Summit()` → `reverse()` (Descent). | Chooser internals, attention cortex scoring, `CognitiveState` mutation internals, `stm`, or `mtm`. |
| **`Attention` (replaces `LanguageSpace`)** | Top-level non-Space module sitting **adjacent** to the percept/concept/symbol spaces and operating *on* the graph. Holds the **chooser** (`OperationSelectionLayer` / `MLPTransformChooser`), **attention networks** (`AttentionNetwork`, `AttentionRF` / `Cortex`, `OperatorCritic`), surviving live **operator kernels**, **`CognitiveState`**, **`stm`** (with `ClauseScope` flags and necessary `ChunkJournal` fields folded directly into the STM slot tensor, plus the shared per-lane `STMParse` tree), and **`mtm`** (one-step bidirectional read+write cache communicating with `Model.ltm` at brick boundaries). Called by `Model.Summit()` between `forward()` and `reverse()`. | `ltm`, symbol graph weights, or `SymbolSubSpace` ownership. |
| **`SymbolSpace` / `SymbolSubSpace`** | Pure symbol graph (principal pass-through symbols + multi-member symbols). Returns the symbolic subspace from `forward()` for `Model` to hand to `Attention` at `Summit()`. | `languageLayer`, chooser, grammar policy, or `PartsOfSpeech` bookkeeping. |

### Input / Attention Duality

`Attention` serves as the architectural dual to `InputSpace`:

$$\text{attentionCortex} : \text{sensoryCortex} \;\;::\;\; \text{input} : \text{graphState}$$

- **Ascent (`Model.forward()`):** `InputSpace` / `sensoryCortex` lifts external sensory input up through the Space stack to produce the active symbolic subspace (`graphState`).
- **Summit (`Model.Summit()`):** `Model` hands the symbolic subspace from `SymbolSpace.forward()` to `Attention`, which updates `CognitiveState`, runs MTM summit co-activation, reads `attentionCortex`, and selects one legal operator/control action (plus attention head requests and motor drive).
- **Descent (`Model.reverse()`):** `Model` executes the selected tree operation and descends downward projections back through the Space stack to `sensoryCortex` / `motorCortex`.

## 2. Investigation & Legacy Inventory

Before deleting or moving code, audit every component currently inside `bin/Language.py`, `bin/PartsOfSpeech.py`, `bin/Attention.py`, `bin/AttentionNetwork.py`, and `bin/Models.py` into four buckets:

### Bucket A — Move into `Attention` (Out of `SymbolSubSpace` and `LanguageSpace`)
1. **`OperationSelectionLayer` / `MLPTransformChooser`** (currently attached under `SymbolSubSpace.languageLayer.operation_layer` and referenced via checkpoint prefix `symbolSpace.subspace.languageLayer.operation_layer.*`).
2. **`AttentionNetwork`, `Cortex` (`AttentionRF`), and `OperatorCritic`** (currently installed on `BasicModel.attention_network` by `AttentionNetwork.install(self)`).
3. **`CognitiveState` ownership** (currently threaded as a transient value in `SentenceAttends.py` rather than held by `Attention`).
4. **Legality, compose-round control, and cost accounting** (`learned_legality`, `illegal_operator_cost`, `not_trying_cost`, `reduction_cost`, `ComposeRounds`).

### Bucket B — Audit `PartsOfSpeech` (`bin/PartsOfSpeech.py`) for Graph Integration
`PartsOfSpeech` already declares formal arguments (`<op>_argin*` / `<op>_argout*` at order 1) and operators (at order 2) as native concepts in `ConceptualSpace`, with no word-by-role frequency table. Audit and clean up remaining non-graph residue:
- Verify whether every declared argument/operator concept is read exclusively through the graph (`ConceptualSpace` / `SymbolSpace`) rather than host-side `PartsOfSpeech.concepts` dicts or `self.uses = Counter()`.
- Verify whether `observe_kept`, `_place_groups`, `_occupied_field`, and `update_flow` are still required by active grammar/occupation rules or duplicate graph/STM state.
- Move any remaining graph-side concept registration to `ConceptualSpace` / `SymbolSpace` initialization so `Attention` reads formal arguments and operators strictly as graph concepts.

### Bucket C — Audit & Retire Legacy `LanguageSpace` / `LanguageLayer` Code
Investigate each item in `bin/Language.py` (`15,214` lines) for active callers outside legacy tests:
1. **Legacy generate-walk policy (`generate_policy_logits`, `generate_parameters()`, `chooser.generate_embedding`, `chooser.feature_projection`, `LocalLearningSession.terminal_targets`):**
   - Under the two-way pump, answers render directly through the motor (`output:single`) and `_last_output_walk_trace` is `None`.
   - Confirm whether any live path still runs a generate walk; if not, retire the generate-walk tensors and update `test/test_output_walk.py` accordingly.
2. **Legacy grammar/stack classes in `bin/Language.py`:**
   - `CategoryStack`, `ReconstructionStack`, `SyntacticLayer`, `DecompositionChooser`, `RuleCodebook`, `_BinaryGrammarOpAdapter`, `_UnaryGrammarOpAdapter`, and the ~30 standalone `*Layer` operator wrappers (`NotLayer`, `MeasureLayer`, `IntersectionLayer`, `VerbLayer`, `ModifierLayer`, `SurfaceLayer`, `PrepositionLayer`, `MarkerLayer`, `ChartArithmeticLayer`, `WitnessFieldLayer`, `BindLayer`, `ImpliesLayer`, etc.).
   - Classify each as: (i) live operator kernel executed during `Model.reverse()` / Descent, (ii) compatibility shim for checkpoints/tests, or (iii) dead legacy code to move to `bin/Legacy.py` or delete.
3. **Checkpoint key migration (`bin/checkpoint_migrations.py`):**
   - Map `symbolSpace.subspace.languageLayer.operation_layer.*` and `attention_network.*` cleanly onto `attention.*` without breaking `Teacher.py --gate` reload or existing checkpoint tests.

### Bucket D — Move `Model.Summit()` Orchestration into `BasicModel`
- Extract a clean `BasicModel.Summit(...)` method called between `forward()` (Ascent) and `reverse()` (Descent):
  1. Receives the symbolic subspace returned from `SymbolSpace.forward()`.
  2. Updates `self.attention` (`CognitiveState` + MTM summit co-activation).
  3. Invokes `self.attention.step(...)` to choose the legal operator/control action, attention requests, and motor drive.
  4. Returns the Summit decision packet to `Model.reverse()` (Descent).

## 2a. Historical Baseline vs Accumulated Legacy (from Original Handwritten `Spaces.py` / `Layers.py` / `Models.py`)

Comparing the current tree against the earliest handwritten baseline (`d5191b79a4`) makes clear which structures belong to the core architecture and which accumulated as misplaced or legacy scaffolding:

- **Original handwritten architecture (`d5191b79a4`):**
  - Linear invertible `Space` / `SubSpace` stack: `InputSpace` → `PerceptualSpace` → `ModalSpace` → `ConceptualSpace` → `SymbolicSpace` → `OutputSpace`.
  - Clean two-phase model contract: `BasicModel.forward(inputData) -> symbols` and `BasicModel.reverse(symbols, outputData)`.
  - There was **no `LanguageSpace`**, **no `languageLayer` inside `SymbolicSpace`**, and `AttentionLayer` operated on activations rather than living inside `SymbolicSpace`.
- **Explicit legacy structures to audit/retire:**
  1. **`LanguageSpace` (`bin/Language.py:12142`)** — pseudo-Space wrapper owning no `SubSpace`.
  2. **`SymbolSubSpace.languageLayer` (`LanguageLayer`, `bin/Language.py:5507`)** — misplaced inside `SymbolSpace`.
  3. **`OperationSelectionLayer` / `MLPTransformChooser` (`bin/Language.py:6366, 7118`)** — buried under `languageLayer.operation_layer` instead of owned by `Attention`.
  4. **Legacy generate-walk structures** (`generate_policy_logits`, `generate_parameters()`, `generate_embedding`, `feature_projection`, `ReconstructionStack`, `CategoryStack`, `DecompositionChooser`, `LocalLearningSession.terminal_targets`) — bypassed by direct two-stage motor Sigma/Pi rendering (`8247f15226`).
  5. **Legacy grammar/syntax wrappers in `bin/Language.py`** (`SyntacticLayer`, `RuleCodebook`, `_BinaryGrammarOpAdapter`, `_UnaryGrammarOpAdapter`, `RoutingState`, `Grammar`, and ~30 standalone `*Layer` operator subclasses).
  6. **`PartsOfSpeech` (`bin/PartsOfSpeech.py`) host-side residue** (`self.uses = Counter()`, `self.concepts = {}`, `observe_kept`, `_place_groups`, `_occupied_field`, `update_flow`) now that formal arguments (order 1) and operators (order 2) live as native concepts in `ConceptualSpace`.
  7. **External `SentenceAttends.py` Ascent/Summit/Descent orchestration** replacing `Model.forward()` → `Model.Summit()` → `Model.reverse()`.

## 3. Phased Execution Plan

1. **Phase 1 — Audit & Inventory Receipt (read-only + doc):**
   - Produce a caller matrix for every class/method in `bin/Language.py`, `bin/PartsOfSpeech.py`, and `SymbolSubSpace.languageLayer` (live training/eval callers vs test-only callers vs dead code).
   - Confirm which `PartsOfSpeech` mechanisms are already in the graph vs still host-side.
   - Record findings in [Testing.md](../Testing.md) and confirm the exact deletion list before removing any public class.
2. **Phase 2 — Introduce `Attention` Module & `Model.Summit()`:**
   - Create `bin/Attention.py` top-level `Attention(nn.Module)` owning `CognitiveState`, chooser (`OperationSelectionLayer`), and `AttentionNetwork` (`Cortex` + `OperatorCritic`).
   - Detach `languageLayer` from `SymbolSubSpace` so `SymbolSpace.forward()` returns the symbolic subspace directly to `Model`.
   - Wire `Model.Summit()` between `Model.forward()` and `Model.reverse()`, preserving the lag-one contract `C(t) ≡ A(t + 1)` and zero graph breaks / zero warm MLX rebuilds.
   - Add temporary compatibility aliases (`model.languageSpace`, `model.attention_network`) only while migrating callers, with a ratchet test preventing new references.
3. **Phase 3 — Remove Legacy `LanguageSpace` & `PartsOfSpeech` Residue:**
   - Fold remaining `PartsOfSpeech` graph registration into `ConceptualSpace` / `SymbolSpace` and delete host-side duplicate tables.
   - Delete or archive to `bin/Legacy.py` all confirmed dead generate-walk and grammar-wrapper classes from `bin/Language.py`.
   - Remove temporary `languageSpace` / `languageLayer` compatibility aliases and add checkpoint migration coverage.

## 4. Acceptance Checks

1. `SymbolSpace` / `SymbolSubSpace` contains zero references to `languageLayer`, `OperationSelectionLayer`, `AttentionNetwork`, or `PartsOfSpeech`.
2. `Model` owns `ltm`, the Space stack, and `attention` (`Attention`), with `Model.Summit()` situated cleanly between `forward()` and `reverse()`.
3. `Attention` owns `CognitiveState`, the chooser, the attention networks, surviving live operator kernels, `stm` (with `ClauseScope` flags and necessary `ChunkJournal` fields folded into the STM slot tensor, plus the shared per-lane `STMParse` tree), and `mtm` (one-step bidirectional read+write cache to `Model.ltm`), operating on the symbolic subspace passed from `Model`.
4. `PartsOfSpeech` formal arguments and operators live natively in the graph with zero duplicate host-side word-by-role tables.
5. Full CPU suite (`test_push_gate.py`, `test_doc_links.py`, `test_document_covers.py`, `test_item135_symbol_access.py`, `test_four_cortices.py`, `test_output_walk.py`) and live `ArborStudio.local` `make age_gate speed_gate` pass (`exit 0`, `0` graphs/program/MLX rebuilds, `STEADY >= 95%` of `SPEED_GATE_BEST_WPS`).

## 5. Design Rulings (Alec, 2026-12-23)

1. **Modalities & base class (Ruled):** `ModalSpace` was the integration layer (currently zeroth-order concepts). No separate runtime `ModalSpace` layer is required as long as there is a clean base class (e.g., `ModalSpace` / `BasicSpace`) for the modalities beneath it (`proprioception`, `intensity`, `words`), each containing a modality-specific mereological space.
2. **Surviving operator kernels (Ruled):** Live **inside `Attention`**.
3. **Retiring the legacy generate walk (Ruled):** **Retire** `generate_policy_logits`, `generate_parameters()`, `chooser.generate_embedding`, `chooser.feature_projection`, `CategoryStack`, `ReconstructionStack`, and `LocalLearningSession.terminal_targets`. **Keep** the pyramidal mechanism that separates content and location to train error (`OutputPerceptPyramid` / motor field error).
4. **`PartsOfSpeech` (Ruled):** **Keep** formal-argument and operator signals for the chooser; do not strip them prematurely. Complete integrating operators and parts of speech natively into the graph (evolving on top of words in `ConceptualSpace`, building on the existing order-1 formal arguments and order-2 operator concepts).
5. **`STM`, `MTM`, `LTM`, `ChunkJournal`, `ClauseScope`, `STMParse` ownership (Ruled, Alec 2026-12-23):**
   - Move **`STM`**, **`MTM`**, **`ClauseScope`**, **`ChunkJournal`**, and **`STMParse`** into **`Attention`**; leave **`LTM`** on **`Model`** (not needed inter-sentence).
   - Fold `ClauseScope` flags (per-slot parse helpers, like parts of speech) and any necessary `ChunkJournal` per-slot metadata directly into the STM slot tensor, eliminating unnecessary 74-column per-step LTM transaction replay.
   - Use **`MTM`** as the one-step bidirectional **read+write** cache communicating with `Model.ltm` at brick boundaries.
   - Use `STMChunks` as the only live parse. A physical node carries its clause flags, reference, head provenance, operator and child links. At sentence close, derive the roots from the vine and the pairs from those links. Keep `copy_pairs` compaction at the host boundary.
6. **3-tier operator classification (`bin/OperationSeats.py`, `OperatorTier`; Ruled, Alec 2026-12-23):**
   - **Tier 1 (`WFF_DESCENT`):** extensional / WFF operators **only** (`intersection`, `union`, `conjunction`, `disjunction`, `not`, `non`, `overlap`, `underlap`, `complement`, `connected`, `part`, `whole`, `internalIdentity`, `externalIdentity`, `referentialIdentity`, `implies`, `modifier`, `surface`, `project`, `equal`, `generic`, `assertPart`, `boundary`, `is-a`, `has-a`, `define`, `nothing`, `everything`, `add`, `subtract`, `multiply`, `divide`). They live in the STM AST/WFF and execute automatically in lock-step with Descent (`apply()` / `visualize()` under the operator node; order-2 graph nodes above order-1 POS word classes).
   - **Tier 2 (`THOUGHT_DESCENT`):** thinking operators (**not** interleaved in the WFF; `symbolize`, `interpret`, `sign`, `lift`, `lower`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`, `extend`, `intend`, `imagine`, `measure`, `infer`, `inferBackward`, `intuit`, `noun`, `verb`). They orchestrate thought to produce the final `CognitiveState`, which then undergoes Descent (and Ascent when computing model error).
   - **Tier 3 (`SUMMIT_CONTROL`):** thinking/control operators performed at Summit (`look`, `enqueue`, `dequeue`, `apply`, `swap`, `pending`, `marker`, `remember`, `recall`, `bind`, `act`, `done`, `Delimiter1`–`Delimiter16`), decoupled from order-2 POS verb seats.
7. **Unified `bind` / identity mechanism & shared-scale, non-additive option-cost rule (Ruled, Alec 2026-12-23):**
   - `bind` and identity over bound elements are the same mechanism; unify MTM's `bind_links` and `MTMIdentitySuperposition` into one canonical MTM identity structure.
   - **Shared-scale option-cost rule (tentative for `bind`, `look`, `act`, `remember`):** for any operator with an inner chooser over targets/actions $u$, do **not** stack an extra additive penalty onto the outer bid. Instead, price inner and outer on the **same** expected episode-cost scale: $Q_{\text{outer}}(s, a) = \mathbb{E}_u[Q_{\text{inner}}(s, a, u)]$, settling both from the same realized outcome $y$. Operators without inner choosers already adapt their per-operand costs to context via Attention Cortex's read of the graph (`AttentionNetwork.forward()` / `decide()`).
8. **Phase 3 cleanup scheduled (Ruled, Alec 2026-12-23):**
   - Immediately after the current Codex (`bind` credit/parity) and Claude (Stage 5 curriculum/Felix sub-goals) branches land, run Phase 3 cleanup: remove `model.languageSpace` / `model.attention_network` compatibility aliases, retire/archive dead generate-walk and legacy grammar classes in `bin/Language.py`, strip remaining host-side `PartsOfSpeech` dicts/counters, and collapse `bind_links` + `MTMIdentitySuperposition`.
