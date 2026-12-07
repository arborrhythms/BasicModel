# Item 1.3 Operator Specification: Unified `OPERATION` and `MUX` (`extend()`)

*Companion specification to [the shared `extend()` proposal](../extend_proposal.md) and prototype [ExtendPrototype.py](../../bin/ExtendPrototype.py) (2026-11-28).*

## 1. Core Unification: Two Primitives Across Two Subspaces

The grammatical system reduces noun phrases, adjectives, verb phrases, and adverbs to **one kind of operator (`OPERATION`)** acting inside a subspace and **one kind of combiner (`MUX`, realized by shared `extend()`)** that joins subspaces back into the basic space of phenomena over Π–Not–Σ:

- **Spatial / entity subspace $\mathcal{S}$** (within one time slice $t$): encodes intrinsic properties, part structure, and `.where` coordinates (`legs`, `horn`, `mane`, `wings`, `fur`, `whiskers`, `claws`, `hooves`).
- **Temporal / change subspace $\mathcal{T}$** (across the unit delay $t_0 \to t_1$): encodes dynamic transitions, behavioral changes, and `.when` coordinates (`gait_stride`, `speed_fast`, `speed_moderate`, `posture_upright`, `arousal_alert`, `contact_pursuit`, `evading`, `resting_calm`).

With $\mathcal{S}$ and $\mathcal{T}$ separated at the conceptual level, `NP` and `VP` stand on a par—each is a set of active nodes (or a point) produced by `OPERATION` from the identity element of its own subspace, and modifiers (`ADJ`, `ADV`) are the exact same `OPERATION` applied before `MUX`:

| Expression | Subspace | Operational Form |
|---|---|---|
| `NP` (`unicorn`) | $\mathcal{S}$ | `OPERATION(unicorn, e_S)` |
| `ADJ(NP)` (`horned horse`) | $\mathcal{S}$ | `OPERATION(horned, OPERATION(horse, e_S))` |
| `VP` (`run`, `walk`) | $\mathcal{T}$ | `OPERATION(run, e_T)` |
| `ADV(VP)` (`quickly(walk)`, `slowly(run)`) | $\mathcal{T}$ | `OPERATION(quickly, OPERATION(walk, e_T))` |
| Clause (`the horned horse ran quickly`) | $\mathcal{S} \times \mathcal{T} \to \text{basic}$ | `MUX(NP, VP)` = `extend(s_point, t_point)` |

Because `VP` is materialized in $\mathcal{T}$ independently of `NP`, an adverb (`quickly`, `slowly`) modifies `VP` directly in $\mathcal{T}$ **before** `MUX` combines participant and action—requiring neither four operator forms (`compose_extend`, `generate_extend`) nor a separate adverb-specific matrix mechanism.

Every operator keeps **two forms only**:
- `compose(*operands)` (forward action on points in its subspace or role space)
- `generate(parent)` (exact or role-preserving inverse recovering operand points)

### Conceptual orders and the two towers

The target grammar exposes two operations over the current look. `synthesize(parts)` calls Σ. It forms a whole from the selected constituents and gives their equivalence class a code in the next order's conceptual space. `analyze(whole)` calls Π. It reads which properties the attended whole supports using the concept codes of its order. A property symbol refers to a collection of Σ concepts at that order. Its address lets the grammar and the next Σ use the reading without assigning the symbol coordinates of its own.

Π weights the contributions of the referenced codes by the evidence present at that look. Each output uses the same multiplicative collection rule and can draw on **both** input lanes within its product. The weight matrix determines how evidence FOR or AGAINST any input bears on each output. For example, evidence FOR red and AGAINST blue can both support one output. An input lane with no evidence makes a neutral contribution to that product. A look with no contributing evidence supplies no support. Both output lanes may carry evidence at once.

| Tower | Path through two orders | What the intermediate reference preserves |
|---|---|---|
| Parts and wholes | Σ → pass-through symbol → Σ | The first Σ forms a wheel from its parts. Its symbol presents that particular whole as one constituent of a bicycle, retaining which parts belong to the wheel. |
| Properties and types | Π → pass-through concept → Π | The first Π reads red from a scarlet instance. Its reference is available as a concept at the next order, so a higher Π can read warm colour through red. Crimson can also qualify through red on a different look. |

A pass-through concept must provide an address at the receiving order, preserve the symbol it carries, and deliver both evidence values unchanged, including when both are active. Existing concept ladder rungs provide a starting point for the wiring. The existing symbol read multiplies selected scalar lanes, while the symbol cone already reads conceptual coordinates. Item 1.3 requires the symbol's activation itself to use the conceptual codes and evidence specified above.

**Ramsification.** Π may select members anywhere in one conceptual order. A symbol stays in its members’ order. Σ advances order: a concept at order n may take symbols from any order strictly below n as constituents. The current store wires Σ directly to order n − 1 and raises stated inputs from earlier orders through pass-through rungs. Eligibility follows order boundaries, independent of the allocation order of rows within a level. A read across the unit delay uses a previous value and is separate from same-look constituency. Apply the same order rule when exposing the perceptual operations. See [Orders §1](../Orders.md#1-orders-are-sets-of-symbols).

**Cognition and relation learning.** In the target run loop, a single `cognize()` evaluates the alternating stages for the current look through the available orders. The grammar need not issue a separate `analyze()` and `synthesize()` at each order. Keep both operations individually addressable for learning from specific English relations retained in M1 (LTM1). The grammar records is-a relations with `define()` and has-a relations with `part()`. Replaying a `define()` example such as “a robin is a bird” trains Π with robin as the instance and bird as the type. Replaying a `part()` example such as “a bicycle has a wheel” trains Σ with wheel as a constituent and bicycle as the whole. Preserve the relation's roles and evidence in replay. A has-a example supervises one constituent of the whole and need not supply a complete decomposition. Either stage can be trained with the other stage held fixed.

**Future perceptual work.** Expose the part chunking and property splitting of `PerceptualSpace` as grammar operations. Evaluate Σ chunking and Π property splitting in an isolated prototype before deciding whether to combine the perceptual and conceptual implementations. Compare the current and candidate paths on identical sentence batches, looks, starting state, device and execution mode. First verify matching located spans, ordered reconstruction and evidence on both lanes. Then time repeated paired end-to-end runs after warm-up, synchronizing the accelerator at timing boundaries. Report cognition latency, training throughput and run-to-run variation separately. Adopt the combined implementation only where the target workload shows a repeatable end-to-end improvement beyond that variation. The existing `synthesize.analyze(U)` rule in [complete.grammar](../../data/complete.grammar) recovers constituents of a structural composition. Keep that reconstruction available when introducing the property reading of `analyze(whole)`.

### Reconciliation with Item 1.4 §9.17.5.17 ("Verbs as operations" moved to Item 1.3)

Commit `71441ceec9` moved Step 4 of Item 1.4 ("Verbs as operations", [the item 1.4 plan](2026-11-23-item1-4-verbs-in-the-field.md#917517-verbs-as-operations-move-to-item-13-alec-2026-11-29) §9.17.5.17, §9.6 item 3, §9.17.1, and §8) into Item 1.3 so that verb operations and shared `extend()` are designed together:

- **~24 learned verb classes over `(now, one step back)` pairs (§9.6.3, §9.17.1) ↔ subspace `OPERATION(e_T)` + `MUX`:** The ~24 learned verb classes in Π–Not–Σ over `(now, delayed)` pairs form the learned basis and attractors of the temporal-change subspace $\mathcal{T}$. Placing a verb word on the stack selects/invokes its class's `OPERATION` inside $\mathcal{T}$ (allowing `ADV(VP)` modification before participant binding), and `MUX(NP, VP)` applies the change to the noun with Π–Not–Σ affordance gating.
- **Verb extension ("map of `running()` to the extension of 'things that run'"):** `extend(e_S, VP)` maps a verb's temporal intension in $\mathcal{T}$ to its generic event/change extension, while `TemporalVerbPiNotSigma` over `(before, now)` concept pairs classifies observed transitions into the verb's extension.
- **Toy test of "verbs as the Not on the pair of now and one step back":** [ExtendPrototype.py](../../bin/ExtendPrototype.py) exercises this toy directly via `TemporalVerbPiNotSigma` (`PiLayer3` + `NotLayer3` + `SigmaLayer3` over `(before_pt, now_pt)`, recognizing held-out `(unicorn_before, unicorn_running)` as `'run'`); wiring this into the live unit-delay columns of the production concept store remains for the production build.

---

## 2. Redefining Intension and Extension

Under the previous four-form architecture ([Extend](../Extend.md)), nouns carried intensions as conceptual vectors, verbs carried intensions as opaque matrix transforms over noun vectors, a sentence's intension ("the idea") was flattened to one root vector, and extensions required per-operator `compose_extend` / `generate_extend` methods. Separating $\mathcal{S}$ and $\mathcal{T}$ under `OPERATION` + `MUX` gives a unified, two-form definition of intension and extension:

- **Operator intension (lexical or phrasal):** Every grammatical operator (`NP`, `ADJ`, `VP`, `ADV`, determiner, preposition, negation) has as its intension a two-form `OPERATION` (`compose`, `generate`) acting inside its native subspace ($\mathcal{S}$ or $\mathcal{T}$). Applying an operator to its subspace identity (`OPERATION(e_S)` or `OPERATION(e_T)`) materializes a **subspace intension point** (`NP` in $\mathcal{S}$, `VP` in $\mathcal{T}$); modifying it (`ADJ(NP)` in $\mathcal{S}$, `ADV(VP)` in $\mathcal{T}$) is intension composition `(OP_2 ∘ OP_1)(e)` within that subspace.
- **Clause / sentence intension ("the idea"):** A structured point `(s_point, t_point)` in $\mathcal{S} \times \mathcal{T}$ (or, for transitive clauses, an orthogonally role-bound tuple `(agent: s_a, patient: s_p, relation: t_v)` via `RoleSubspaces`), with no stored concept row required. Keeping $\mathcal{S}$ and $\mathcal{T}$ factored in the clause intension makes both `ADJ` and `ADV` composable before binding and makes inverse recovery (`generate`) exact without losing participant bindings.
- **Extension (one shared map):** `MUX` = `extend()` is the single operation mapping any intension in $\mathcal{S} \times \mathcal{T}$ down to a Π–Not–Σ basic phenomenal field and affordance evidence:
  - `extend(NP, e_T)` is the static extension of a noun phrase (its illuminated traits, parts, and kinds);
  - `extend(e_S, VP)` is the generic event extension of a verb phrase (the change-profile of "things that run");
  - `extend(NP, VP)` = `MUX(NP, VP)` is the bound clause extension (*this unicorn running quickly*), gated by Π–Not–Σ affordances.

---

## 3. Identity Duality (`everything` vs `ignoto`)

The identity element $e$ of `OPERATION` depends on whether a calculation is read in the **extensional** (node-gating) view or the **intensional** (chart-space) view:

1. **Extensional view (`everything`):** In node-gating / Π-intersection over active concepts, the identity is **`everything`** — all nodes open (`for = 1, against = 0`), so narrowing `OP(everything)` leaves the operator's own selected node-set (`NP = ADJ(everything)`, `VP = ADV(everything)`).
2. **Intensional view (`ignoto` / zero chart):** In `cube_chart` action space (`SubspaceOperation`), the identity is **`ignoto`** — `0.5` on both lanes (`cube_chart(0.5) == 0.0`). An unperturbed coordinate stays neutral, and `OP(ignoto)` writes only the operator's active dimensions (`NP = OP(e_S)`, `VP = OP(e_T)`).

Keeping this duality explicit prevents rail saturation (`0` or `1` clamping in `cube_chart`) and ensures `MUX(NP, e_T)` reproduces `NP` unchanged.

---

## 4. Specification Across Grammatical Classes

Every grammatical operator in the language reduces to `OPERATION` (forward `compose` and inverse `generate` within a subspace) and `MUX` (shared `extend()` across subspaces or role slots):

| Class | Subspace | Forward (`compose`) & Inverse (`generate`) Contract |
|---|---|---|
| **`NP`** (`horse`, `unicorn`, `fish`) | $\mathcal{S}$ | `OPERATION(e_S)` selects/places the entity's spatial concept nodes; `generate` inverts back to `e_S`. |
| **`ADJ`** (`horned`, `large`, `white`) | $\mathcal{S}$ | Same `OPERATION` applied to an `NP` point at time $t$ (no delayed $t_0 \to t_1$ links); shifts/narrows $\mathcal{S}$ features while leaving untouched dimensions at identity. `generate` recovers the unmodified `NP`. |
| **`VP` (intransitive)** (`run`, `walk`, `sleep`, `leap`) | $\mathcal{T}$ | `OPERATION(e_T)` selects/places a learned `(t0 -> t1)` change pattern in $\mathcal{T}$; `generate` recovers `e_T`. |
| **`ADV`** (`quickly`, `slowly`, `calmly`) | $\mathcal{T}$ | Same `OPERATION` applied to a `VP` point inside $\mathcal{T}$ *before* `MUX` (e.g., `quickly(walk) -> run`, `slowly(run) -> walk`). `generate` recovers the unmodified `VP`. |
| **Determiners** (`every`, `a`, `the`, `some`) | $\mathcal{S}$ | Order/reference case of `ADJ` (`OPERATION` in $\mathcal{S}$): `every` = identity on kind extension; `a` = lower kind by one order (centroid); `the` = intersect with held MTM identity; `some` = proper subset selection. |
| **Transitive `VP`** (`chase`) | $\mathcal{T}_{\text{agent}} \times \mathcal{T}_{\text{patient}}$ | Two-role temporal point `(VP_agent, VP_patient)` bound in orthogonal `RoleSubspaces`. Combining `V + NP_obj` runs `MUX` on the patient slot; combining `NP_subj + VP_phrase` runs `MUX` on the agent slot. `generate` unbinds role subspaces to recover `(agent, patient)` in order. |
| **Prepositions** (`on`, `in`, `toward`, `after`) | `.where` ($\mathcal{S}$) or `.when` ($\mathcal{T}$) | Two-role relational modifier: `MUX` binds the ground `NP` into the preposition's ground slot (`on the mat`), producing a unary `OPERATION` that acts on either `NP` (spatial) or `VP` (temporal/trajectory). |
| **Negation** (`not`, `never`) | $\mathcal{S}$ or $\mathcal{T}$ | Involution `OPERATION` flipping `(for, against)` lanes inside the operand's subspace (`not(NP)` in $\mathcal{S}$, `not(VP)` in $\mathcal{T}$). |
| **Conjunction / Disjunction** (`and`, `or`) | $\mathcal{S}$, $\mathcal{T}$, or muxed | Π (intersection) or Σ (union) `OPERATION` over two node-sets in the same subspace (`FieldLogic.reduce`). |
| **Tense / aspect** | $\mathcal{T}$ | Locate the event in time or select a phase of the process. |
| **Likelihood modals** | Evidence for and against the constituent in scope | The phrase cues a learned verb-like transformation of the scoped evidence. For a clause in scope, read the two activations of the role-bound event. |
| **Pronouns / `bind`** (`he`, `it`) | $\mathcal{S}$ | `NP` whose `OPERATION` reads the active MTM referent node rather than static lexical anatomy. |
| **Questions** (`who`, `what`, `how`) | $\mathcal{S}$ or $\mathcal{T}$ | Leaves one operand at identity (`e_S` for `who`/`what`, `e_T` for `how`) so `MUX` extends the constrained half and recall fills the open operand. |

---

### 4.1 What each operator contributes to the extension

The [integrated language design](2026-12-04-new-proposal-for-language.md#what-each-operator-contributes-to-the-extension) now maintains the operator inventory, scope examples and storage contract. The prototype and its measurements follow.

---

## 5. `MUX` = Shared `extend()` with Π–Not–Σ Affordance Gating

`MUX(s_point, t_point)` cannot be blind vector addition: pasting `run`'s dynamic change onto a legless `fish` would hallucinate `gait_stride=FOR`. Instead, `MUX` performs three coordinated steps inside the Π–Not–Σ hierarchy (`PiNotSigmaMux` in [ExtendPrototype.py](../../bin/ExtendPrototype.py)):

1. **Spatial descent (once):** `base_ext = hierarchy.extend(s_point)` descends from $\mathcal{S}$ through order-2 kinds to phenomenal traits (`legs`, `horn`, `hooves`, `mane`, ...).
2. **Temporal change decoding:** `temporal_stage(t_point)` decodes $\mathcal{T}$ centered at `e_T` into proposed phenomenal deltas (`delta_basic`, `delta_kinds`) and learned replace-gates (`replace_basic`, `replace_kinds`) so dynamic features can be overwritten regardless of starting state (`rest_before` vs `calm_before`) while untouched intrinsic coordinates keep zero change.
3. **Π–Not–Σ affordance gating:** `affordance_stage` reads the spatial phenomena (`base_ext.basic`) together with the proposed phenomenal change (`cube_unchart(delta_basic)`), producing two-lane affordance evidence `[for, against]`. Its positive lane `compat` gates the temporal update:
   - `basic = cube_unchart(cube_chart(base_ext.basic) * (1 - compat * replace_basic) + compat * delta_basic)`
   - Because `run`, `walk`, and held-out `leap` all propose `gait_stride=HI` in `delta_basic`, a legless creature (`fish`, `legs=LO`) suppresses `compat` (`< 0.25`) on `run`, `walk`, and zero-shot `leap`, while affording `sleep` (`resting_calm=HI, gait_stride=LO`).

---

## 6. Soft-Superposition Under `OPERATION` + `MUX`

With `OPERATION` factored by subspace and `MUX` shared across candidates:
- `NP` (and `ADJ(NP)`) runs `hierarchy.extend(s_point)` **once** per batch.
- Multiple candidate `VP` / `ADV(VP)` points `[K, B, 2, D_T]` share that single spatial descent (`PiNotSigmaMux.mux_superposed` and `SuperposedOperatorField.open_pass` / `select`), evaluating affordance gates and temporal deltas across all $K$ readings in parallel without repeating spatial descent $K$ times.

---

## 7. Prototype Measurements

Observed on [ExtendPrototype.py](../../bin/ExtendPrototype.py) and [test_item13_extend_prototype.py](../../test/test_item13_extend_prototype.py) (unpinned runs):

- **Experiment 1A (held-out *the unicorn ran*, `unicorn` unseen in all intransitive verbs and `chase`):**
  - Shared `extend(run(unicorn))`: `dynamic_acc=1.000`, `intrinsic_acc=1.000`, `mse=0.0001`, `horn_for=0.904`, `gait_for=0.943`, `fast_for=0.941`, `horned=0.875`, `running_event=0.912`, `kinds_acc=1.000`.
  - Nearest-row `ConceptSpread` ablation: `mse=0.0479`, `acc=0.938`, `horn=0.062`, `fast=0.938`.
  - Inverse `extend(run.generate(...))`: `mse=0.0000`; `TemporalVerbPiNotSigma` classifies `(unicorn_before, unicorn_running)` as `'run'`.
- **Experiment 1B (transitive role reversal, held-out `dog <-> cat`):**
  - `dog -> cat` and `cat -> dog`: `agent acc=1.000`, `patient acc=1.000`, `whiskers` cleanly swapped (`0.063`/`0.938` vs `0.938`/`0.063`), inverse recovery `mse=0.0000`.
- **Experiment 1C (Separate vs Soft-Superposition at batch width `B=64`):**
  - `K=2 (run/sleep)`: `bound_agree=0.992`, `changed_agree=0.992`, `chooser_agree=1.000`, `2.06x` complete-update speedup (`4.78` vs `2.32 ms/step`).
  - `K=2 (run/walk)`: `bound_agree=1.000`, `changed_agree=1.000`, `chooser_agree=1.000`, `2.20x` speedup (`4.89` vs `2.22 ms/step`).
  - `K=4 (all)`: `bound_agree=1.000`, `changed_agree=1.000`, `chooser_agree=1.000`, `3.75x` speedup (`9.77` vs `2.60 ms/step`).
- **Experiment 2 (Unified `OPERATION` + `MUX`):**
  - Zero-shot `ADJ`: `horned(horse)` → `unicorn` (`acc=1.000`, `horn=0.935`, `inv_horse_acc=1.000`).
  - Zero-shot `ADV` in $\mathcal{T}$ before `MUX` on held-out `unicorn`: `quickly(walk) + unicorn` → running unicorn (`acc=1.000`, `horn=0.931`, `fast=0.911`); `slowly(run) + unicorn` → walking unicorn (`acc=1.000`, `horn=0.931`, `mod=0.925`, `fast=0.067`).
  - Joint novel composition `horned(horse) + quickly(walk)`: `acc=1.000`.
  - Π–Not–Σ affordance gating: `unicorn+run=0.904`, `fish+sleep=0.950` (`calm=0.938`), `fish+run=0.069`, held-out `fish+leap=0.070` (`gait=0.177`).
  - `mux_superposed` matches individual `mux` calls (`max diff=0.00e+00`).

---

## 8. Chained Derivations, Embedding, and Episodic Continuity

Because `OPERATION` acts inside a subspace and `MUX` maps `(s_point, t_point)` back to basic phenomena, multi-clause and cross-sentence derivations compose without special machinery:

- **Relative and embedded clauses** (*"the unicorn that ran slept"*, *"the dog saw the cat run"*): a muxed clause's phenomenal field `MUX(NP, VP).basic` can be re-encoded upward through Π–Not–Σ into $\mathcal{S}$ (yielding an updated participant point for a relative clause) or into $\mathcal{T}$ / LTM (yielding an embedded event operand for a perception or attitude verb).
- **Sequential sentences via MTM:** committing `MUX(NP, VP)` at sentence close updates the referent's active state (`t1 -> t0`) in MTM. At the next sentence (*"then it slept"*), `it` resolves via MTM `bind` and the next `VP` applies through `MUX`'s learned replace-gate (`1 - compat * replace_basic`), overwriting dynamic state without erasing persistent traits.
- **Batching dependent turns:** where a selected reading feeds a downstream operator in the parse tree, the next conceptual turn batches the resulting points (as noted in [the proposal](../extend_proposal.md#superposition-as-selection-from-the-active-field)).

---

## 9. Production Migration Contract (4 Forms → 2 Forms)

Once Item 1.4's verbs are built, Item 1.3 collapses the four-form operator contract into two forms (`compose` and `generate`) plus shared `extend()` = `MUX` across the production codebase:

| Module | Current State | Item 1.3 Migration |
|---|---|---|
| [Language.py](../../bin/Language.py) (load check) & [Layers.py](../../bin/Layers.py) (`GrammarLayer`) | Requires `compose_extend` and `generate_extend` alongside `compose` and `generate` on every structural operator. | Drop `compose_extend` / `generate_extend`; enforce the two-form `compose` / `generate` contract on subspace intensions and delegate extension to shared `extend()`. |
| [MeaningKernels.py](../../bin/MeaningKernels.py) (`MeaningAction`) | Multiplicative chart gain in verb-group or object basis; `teacher` skips zero coordinates (`before.ne(0) & observed.ne(0)`). | Add chart shift `s` alongside log-gain `w` and paired-reflection identity regularization so zero/absent transitions learn cleanly and unchanged dimensions stay at identity. |
| [Extension.py](../../bin/Extension.py), [ExtendedRecall.py](../../bin/ExtendedRecall.py), [ThoughtFaces.py](../../bin/ThoughtFaces.py) | Walks compose/generate trees calling per-operator `compose_extend` / `generate_extend`. | Compose and invert points in $\mathcal{S}$, $\mathcal{T}$, and `RoleSubspaces`, then run one shared `extend()` = `MUX` pass for phenomenal fields and recall matching. |
| [ConceptSpread.py](../../bin/ConceptSpread.py) | `spread` propagates node-indexed evidence across `Structure`; `_flow` supports `mask` for selective reading. | Connect graded composed-point activation to downward spread (avoiding nearest-row collapse) and use `_flow(..., mask=...)` for candidate selection under soft-superposition. |

---

## 10. Prototype Lessons, Open Questions, and Landing Gates

### Four engineering lessons from [ExtendPrototype.py](../../bin/ExtendPrototype.py)

1. **OOD disentanglement in Π–Not–Σ:** Atomic 1-hot Π seats (`[:atomic]`) must start clean (no off-diagonal init noise) and carry lower L1 regularization than `few=2` conjunctive seats (`[atomic:]`). Otherwise unseen compositions (`unicorn + run`) entangle rare traits (`horn`) with resting features (`¬speed_fast`).
2. **Constant-feature nullspace in affine chart operators:** On dimensions constant across training (`before == after == -1.35`), `gain * (-1.35) + shift = -1.35` leaves a nullspace that shrinks unseen `+1.35` toward `0.50` unless `log_scale` (L1 + L2) and paired Householder reflections `(ref[0::2] - ref[1::2])^2` are regularized toward identity.
3. **Step-0 saddle point in joint `VP` + `MUX` training:** Initializing both `vp_ops.shift = 0` (`e_T`) and `delta_basic_head = 0` produces `0 * 0` gradients at step 0. Small symmetry-breaking initialization on `vp_ops.shift` and `delta_basic_head` paired with `(t_signed - e_signed)` centering breaks the saddle while keeping exact zero delta at `e_T`.
4. **Phenomenal grounding of affordance gating:** `affordance_stage` generalizes zero-shot to unseen `(entity, verb)` pairs (such as `fish + leap`) when it reads decoded phenomenal traits (`base_ext.basic`) paired with proposed phenomenal changes (`cube_unchart(delta_basic)`), rather than raw ungrounded latent `t_point` coordinates.

### Open questions for Alec before production integration

1. Whether $\mathcal{T}$ lives as a dedicated partition of the existing concept store ([Item 1.4 §9.17.1](2026-11-23-item1-4-verbs-in-the-field.md#9171-a-verb-is-a-learned-pi-not-and-sigma-over-its-nouns-alec-2026-11-27)) or as a separate temporal width.
2. Plausibility is addressed by the [open-evidence and semantic-write design](2026-12-04-new-proposal-for-language.md#what-an-m0-must-preserve). A parse may be read with opposing evidence still live.
3. Whether [ExtendedRecall.py](../../bin/ExtendedRecall.py) cuts over from `generate_extend` to `generate` + shared `extend()` in one commit or via a staged migration after Item 1.4 lands.

### Production discussion after the 1.35 merge (2026-12-02)

Consider *the horned horse slowly chased the cat*. The adjective acts on the horse. The determiner selects a referent in MTM. The manner adverb acts on the pursuit before the clause binds the horse and the cat. Descent should recover whose motion is pursuit and whose is evasion. Reversing the two noun phrases should move the horn evidence to the patient. A generated description should be able to recover both participants from the structured idea even when several events have similar basic fields.

The first design question is what a verb generalizes. For *run*, current and one-step-back readings of the same individual can teach which features change. For *remains still*, those readings can support a state that persists. For *resembles*, the relation can hold between two participants in one time slice. Should the learned verb class select the evidence it needs from the current and delayed readings? This would let grammatical role determine which operands to bind while the learned predicate determines their phenomenal consequences. The S and T notation would describe those readings while leaving their physical arrangement in the store open.

Production already carries information needed for generation. `VerbLayer` takes its object's basis when building a VP, and its inverse requires an operand witness. `Extension.reading` walks the kept operands, while `Extension.generate` uses each operand's evidence to select its share of the parent's field. A replacement must carry the corresponding role and operand tensors through STM, MTM, LTM and the cognition graph. For determiners and other selections that discard alternatives, specify which operand must be retained for generation. A bare selected member can belong to many kinds.

Two prototype paths answer different timing questions. `SuperposedOperatorField.open_pass` builds one activation from a noun and `select` reads it with learned verb gates. `PiNotSigmaMux.mux_superposed` shares the spatial descent, then evaluates temporal and affordance calculations over a candidate axis. Measure the former against separate composition and descent. Record the first evaluation meeting the common accuracy and error thresholds for each arm, as well as complete update time. The prototype's stage explicitly takes a lane difference. The production experiment must exercise both model-wide settings. For Erasmus a contrary read exchanges For and Against and the resulting piles survive separately. For Basic the readout subtracts Against from For before charting. Include simultaneous, equal nonzero evidence: Erasmus retains both contributions and Basic reduces the pair to zero. Apply the same contract to temporal recognition, descent and candidate selection.

### First production lesson, written as tests

Each block is pseudocode for an observation through the model's ordinary input, training and generation paths. Share the learned state across the lesson. Record which stage first fails and read the earlier stages again after verb training. The intensity lesson makes a change measurable before the richer unicorn transfer test. Put aside the evaluation episodes before teaching.

1. **Learn a noun as a higher-order symbol.**

   ```text
   present the noun form among other forms, then probe fresh occurrences
   record the higher-order symbol activations under the model's L1 regularization
   identify the strongest symbol on training occurrences
   on held-out occurrences, check its identity, order and selectivity against other forms
   compare noun readback with the full activation, with that symbol alone, and with it withheld
   ```

   A repeatable winner and readback from that winner support the single-symbol hypothesis. Record competitors and the effect of withholding it. Decide the quantitative sparsity criterion from the first measurements. The order of this learned symbol and the orders of the word and intensity entries in the existing naming fixture are separate measurements.

2. **Ground the noun in an intensity, in both directions.**

   ```text
   before pairing, probe each word and each level alone
   alternate word → intensity and intensity → word across distinguishable pairings
   with training off, present each word alone and measure predicted intensity error
   present each level alone and score its generated word against the other names
   check that interpretation and the object named by the answer recover the taught referent
   ```

   The [ordinary naming lesson](../../test/test_item14_meta_concept.py) learns the association at stage B. Stage C explicitly supplies a definition as a control. Consecutive, isolated word and pixel readings in one training stream give a directed LTM1 transition between two M0 occurrences. Each occurrence keeps its own time and the admitted concept in its episodic extension. The same links train the sequence predictor during replay.

   Each direction must recur at least twice (or the concept nomination count, if greater), and the partner must have a strict majority among cross-modal successors in each direction. Consolidation then writes the reciprocal concept columns through `interpret.define`. An isolated naming cue resolves to the grounded object. The generate grammar can say its name, and a scalar output can read its learned intensity from the percept alphabet. The [two-name lesson](../../test/test_item13_reciprocal_naming.py) checks both directions with the grader's answers exchanged, after a stream reset and promotion of a teaching occurrence. This lesson covers atomic intensities. Generalization over a collection of objects remains a separate measure.

3. **Learn the sequence over LTM references.**

   ```text
   observe object A at two successive intensities; retain its identity at both times
   inspect the ordered M0 references and resolve each to the observed object and state
   train transitions from those LTM observations; end the teaching episode
   cue the first state in a fresh context and score the neural prediction of the next one
   compare with training on the same observations in shuffled temporal order
   ```

   Include episodes with the same visible intensity sequence split across A and B. Those episodes teach succession. The later verb test must distinguish them from a change in A. Inspect memory references separately from scoring the learned prediction, so a direct read of the next stored row cannot answer the probe.

4. **Learn and name the verb from current and delayed readings.**

   ```text
   teach brightening over multiple objects and starting levels; include steady and dimming episodes
   reserve a new object/start pairing and the matched change-of-identity control
   show the reserved transition without its word; score the event and its generated verb
   present the verb with the starting object; score the predicted change against the later observation
   verify that the A-then-B control does not attribute brightening to A
   ```

   Begin with `brighten` as a directional change. An exact increment needs a lesson that specifies its magnitude. Record both the direction and the observed error before setting a tolerance.

5. **Compose an intension and extend it.**

   ```text
   teach unicorn at rest and running on other animals; reserve all unicorn–run observations
   read "the unicorn ran"; inspect the kept operands and the composed point
   extend that point; score gait and speed against the later observation and horn against the starting one
   compare the field with nearest-row descent; verify the held-out event has no stored row
   swap dog and cat in two chase clauses; read pursuit, evasion and identifying traits per role
   generate from each structured intension and check the recovered participants in order
   ```

6. **Check both personalities and measure the shared pass.**

   ```text
   give a contrary read unequal For and Against evidence and inspect the exchanged contributions
   give both piles equal nonzero totals: Erasmus retains both; Basic reduces them to zero
   trace the observed lanes through temporal recognition, descent and selection
   for one noun evaluate run and sleep separately, then select each from one open activation
   compare each prediction with its held-out target and compare operand binding and chooser decisions
   at equal batch width time forward, loss, backward and step, and time to the same accuracy threshold
   ```

   Synchronize device work at timing boundaries. Record revision, device, batch width and settings with each result so the submitted 1.35 baseline and a GPU/MPS optimization can be compared on the same examples.

Trace one retained participant and its two evidence lanes from the kept STM reading through MTM promotion, LTM recall and the cognition graph. Compare the tensors at the corresponding reads with the original role and lane values, accounting for the operation at each boundary. Run this check on the reference path and repeat it when integrating optimized kernels.

Finally, run the [Assessment](../../bin/Assessment.py) on the trained instance and retain the row results. The [age chart](../../data/lessons/age-chart.json) measures longer and held-out sentences at 4.00. The awarded age depends on consecutive passed groups. Record the first unmet group alongside any later successes. The broader sequence, personality, math and ignoto work remains in [item 1.3](../../todo.md).

### Production landing gates (exit criteria for Item 1.3)

- Zero-shot `NP + VP`, `ADJ(NP)`, `ADV(VP)`, and joint `ADJ(NP) + ADV(VP)` held-out accuracy with persistent-trait retention, decisively beating nearest-row lookup.
- Transitive role reversal distinguishing `chase(dog, cat)` vs `chase(cat, dog)` and exact `generate` operand recovery.
- Zero-shot affordance discrimination on incompatible `(entity, verb)` pairs (`fish + leap`).
- Soft-superposition chooser agreement (`>= 0.95`) and measured wall-clock speedup on complete training updates (`forward + loss + backward + step`) at production batch width.
- The end-to-end input-to-output verb measures of [Item 1.4 §8](2026-11-23-item1-4-verbs-in-the-field.md#8-what-would-show-it-to-be-measured-from-input-to-output) (events nominated from change without a verb word, verbs naming and lighting their events, learning when an object gains a previously absent feature, after-the-fact recall when a noun is taught later, and existing operator tests passing unchanged).
- All targeted Item 1.3, spread, and extend tests passing across unpinned runs (no pinned seeds), plus one complete default sweep before push per `todo.md`.

---

## 11. Aside: Relation to Chomsky's Late Minimalist Syntax (SMT & Merge)

The collapse of many construction-specific grammar layers into one `OPERATION` and one `MUX` mirrors the trajectory of Noam Chomsky's late Minimalist syntax. Early generative grammar (phrase-structure rules, X-bar schemas, Government and Binding) carried a large inventory of construction-specific operations, just as BasicModel's earlier grammar carried four forms across dozens of specialized operator layers. Under the **Strong Minimalist Thesis (SMT)**—developed in Chomsky (2020, *The UCLA Lectures*), Chomsky (2021, *Minimalism: Where Are We Now, and Where Can We Hope to Go*), and Chomsky, Seely, Berwick, Fong, Huybregts, Miyagawa, Romoli & Sugimoto (2023, *Merge and the Strong Minimalist Thesis*, with 2024 follow-ups)—narrow syntax is stripped down to a maximally sparse set of workspace operations (**External Merge**, **Internal Merge**, **Pair-Merge** / **`FormSequence`**, **`FormSet`**, and **`FormCopy`**), offloading asymmetry, selection, and interpretation to third-factor economy and the **Conceptual-Intentional (CI)** and **Sensorimotor (SM)** interfaces.

| Minimalist Syntax (SMT / Merge-Era) | BasicModel (`OPERATION` + `MUX`) | Correspondence |
|---|---|---|
| **Pair-Merge (`⟨α, β⟩`) / `FormSequence`** (separate-plane adjunction, modifying an object without altering its category/label) | **`OPERATION`** (`ADJ(NP)` in $\mathcal{S}$, `ADV(VP)` in $\mathcal{T}$) | Modifies a concept point within its own subspace before participant–predicate binding. |
| **External Merge** | The grammar combines distinct constituents in STM. | The resulting phrase can participate in another Merge. Shared extension reads the phenomenal consequences of the composed idea. |
| **Agree** | `surface()` is the proposed adjacent operation. | For *the lamp beside the screens is bright*, test whether a common controller held in STM or MTM can support agreement with *lamp* across the intervening plural. This is a requirement for extending its reach. |
| **Internal Merge** | Absent. | Binding a referent or opening a question slot does not by itself remerge a constituent. Whether the grammar needs this operation remains open. |
| **Workspace Resource Restriction & Minimal Computation** | **STM + Soft-Superposition (`open_pass` / `mux_superposed`)** | Evaluates competing candidate derivations as selections from one shared Π–Not–Σ activation instead of duplicating workspaces. |

The same algebraic factoring also connects to Minimalist descendants such as Stabler's **Minimalist Grammars** (feature-driven Merge/Move) and Steedman's **Combinatory Categorial Grammar / Lambek Calculus** (where `ADJ` and `ADV` are category-preserving endomorphisms $X/X$ and clauses saturate predicate-argument structure).

**Key divergence:** Chomsky's SMT preserves narrow syntax as an **innate, discrete, syntax-first** combinatorial engine whose outputs are later transferred to an unspecified CI interface. BasicModel inverts that priority: the **learned, continuous Π–Not–Σ CI substrate** ($\mathcal{S}$ and $\mathcal{T}$) is primary, so `OPERATION` and `MUX` are invertible geometric operations directly grounded in perceptual features and temporal changes.
