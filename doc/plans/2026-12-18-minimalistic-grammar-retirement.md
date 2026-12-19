# Minimalistic Grammar: Retire `compound()`, `PrimedSymbolReader`, and `reference_choice`

**Item 1.0 follow-up spec, 2026-12-18.** Complements
[2026-12-18-pre-gpu-lock-cleanup.md](2026-12-18-pre-gpu-lock-cleanup.md) (`ask`/per-sentence
`think` retirement, Option 2 column-normalized Σ/Π) and
[2026-12-18-bind-and-remember-credit.md](2026-12-18-bind-and-remember-credit.md)
(soft bind-everywhere + `remember()` rebate).

Execute after Codex returns from the current pre-GPU-lock round (and alongside/after
soft bind-everywhere lands).

---

## 1. Motivation & Minimalistic Core

Every extra operator and side-channel costs us in four places at once:
1. A wider `OperatorCritic` menu (`[R+1, H, D]`) and slower exploration.
2. Separate Python/side-channel bookkeeping (`CaseView`, `CaseFlow`, `answer_attention`)
   that breaks single-pump purity and Continuous GPU Execution.
3. Redundant local credit rules for non-grammar learners.
4. Harder checkpoint migration and test maintenance.

### Resulting clean credit architecture (zero non-grammar side-channels)

| Surface | How it is taught |
|---|---|
| All active operators | Outer chooser (`OperatorCritic` + `CostTape`) |
| `act()` | Motor output error (`MotorNetwork` / `SparseMotor`) |
| `look()` | Open-attention / closed-root reconstruction error |
| `remember()` | Query reward on LTM return (`c_op - R < 0`, unused eviction `+c_op`) |
| `bind()` | Soft bind-everywhere into normalized temporal-identity subtrees (graph edge-mass credit + `BindTargetCritic` distillation) |
| `symbolize` / `interpret` | Directly from the tied concept in the graph |
| Nouns, compounds & phases | Existing `everything` / `nothing` + subspace restriction in cognitive space (`ADJ(NP(everything))`), plus `verb` and `swap` |

---

## 2. Retire `compound()` (`CompoundLayer`, `CaseSelection.py`, `CaseFlow.py`)

Decision (Alec, 2026-12-18): *"gun oil"* and *"oil gun"* are both `ADJ + NP`.
Nouns are already predicates applied to the `everything` activation, carving out a
valid subspace within cognitive space:
- `oil(everything)` carves out `oil`'s active subspace; `gun(oil(everything))` restricts
  *within* that live subspace.
- `gun(everything)` carves out `gun`'s active subspace; `oil(gun(everything))` restricts
  *within* that live subspace.

### Existing primitives (no new operators needed)

Both `everything` and `nothing` already exist in `FIELD_OPERATORS` / `TREE_OPERATORS`
([Language.py](../../bin/Language.py), line 12550;
[SentenceAttends.py](../../bin/SentenceAttends.py), lines 1293–1296):
- `nothing` zeros the cognitive field `(0, 0)`.
- `everything` illuminates full `for` `(1, 0)` across cognitive space.

### Non-commutativity requirement

Do **not** replace `compound()` with plain symmetric coordinatewise `min`
(`intersection`), which would collapse `gun(oil(everything))` and `oil(gun(everything))`
into the same vector. Each restriction must operate **within the head's active graph
subspace** (e.g., graph projection / `extend` / `parts` or `ModifierLayer` in the head's
basis) so order of application preserves the head:
$$\text{gun}(\text{oil}(\text{everything})) \neq \text{oil}(\text{gun}(\text{everything}))$$

Verb phases (`before` / `change` / `after` for tense, aspect, and prepositions) use the
exact same mechanism — restricting the verb's active event subspace in cognitive space
without staging a separate `CaseView` bank beside the graph.

### Active code footprint to remove (~50 references across 9 files)

- `bin/CaseSelection.py` (retire file once callers removed)
- `bin/CaseFlow.py` (retire file once callers removed)
- `CompoundLayer` and `case_view` / `case_bank` wiring in [Language.py](../../bin/Language.py)
- Case-staging / `CaseFlow` hooks in [Models.py](../../bin/Models.py),
  [Comprehension.py](../../bin/Comprehension.py), [Generative.py](../../bin/Generative.py),
  [Queries.py](../../bin/Queries.py), [ReferenceContext.py](../../bin/ReferenceContext.py),
  and [SentenceAttends.py](../../bin/SentenceAttends.py)
- Documentation & schema updates: [OperatorCatalogue.md](../OperatorCatalogue.md),
  [Language.md](../Language.md), and `data/model.xsd` (if any `compound`-only setting remains)

---

## 3. Retire `PrimedSymbolReader` (`self.answer_attention`)

`PrimedSymbolReader` is **not in the grammar**. It is a leftover pre-single-pump global
free-attention side-channel ([Attention.py](../../bin/Attention.py), lines 483–665)
attached directly in `BasicModel.__init__` ([Models.py](../../bin/Models.py), line 2250)
for the legacy `@torch.compiler.disable` `_answer_attention_step` / old `ask()` /
answer-walk path (lines 11003–11011, 26168). Under `noBackprop=true` (`no_grad`),
`answer_attention.consume` is already skipped.

### Removal scope
- Remove `PrimedSymbolReader` class in [Attention.py](../../bin/Attention.py).
- Remove `self.answer_attention`, `_answer_attention_obs`, `_answer_attention_step`, and
  `_generation_read` references in [Models.py](../../bin/Models.py) (alongside `ask` and
  per-sentence `think` retirement).
- Remove `'PrimedSymbolReader'` from `LocalLearning.bind` in
  [LocalLearning.py](../../bin/LocalLearning.py).
- Ignore legacy `answer_attention.*` keys cleanly in checkpoint loading (`drop_retired_keys`
  with an explicit one-line migration log).

**Bonus:** Removes a `@torch.compiler.disable` host island from the compiler audit.

---

## 4. Retire `MLPTransformChooser.reference_choice`

Inspecting [Language.py](../../bin/Language.py) (lines 6521, 6550, 6845, 7961–7992):
`reference_ctx` is only built when a compose rule is duplicated into separate `mint`
(`-2`) and `bind` (`0`) variants so the old compose chooser can rank which variant to
fire. Under soft bind-everywhere ([2026-12-18-bind-and-remember-credit.md](2026-12-18-bind-and-remember-credit.md))
plus `swap()` for operand ordering, `reference_choice` is redundant.

### Removal scope
- Remove `self.reference_choice` and the `reference_context` builder from
  `MLPTransformChooser` / compose scoring in [Language.py](../../bin/Language.py).
- Stop duplicating compose rules into `mint`/`bind` variants once soft bind-everywhere
  owns referent attachment.
- Ignore legacy `*.reference_choice.*` keys cleanly on checkpoint load.

*(Keep `budget_projection` and `operand_order` only for as long as `MLPTransformChooser`
itself remains active.)*

---

## 5. Sequencing, Migration & Verification Gates

1. **Order:**
   - First: Codex completes the current pre-GPU-lock round (`ask` / per-sentence `think`
     retirement, Option 2 column-normalized Σ/Π, closed-root inverse chain, `Salience.above`
     fix, word read-back fix, reading certification).
   - Second: Soft bind-everywhere + `remember()` rebate ([2026-12-18-bind-and-remember-credit.md](2026-12-18-bind-and-remember-credit.md)).
   - Third (or paired with step 2): Execute §§2–4 of this spec on a single clean branch.
2. **Checkpoint compatibility:**
   - `OperatorCritic.align` drops the retired `compound` row cleanly by name.
   - Legacy `answer_attention.*` and `reference_choice.*` keys drop cleanly with a log line.
3. **Required verification gates:**
   - **Unit test (non-commutativity):** `gun(oil(everything)) != oil(gun(everything))`
     via subspace restriction in cognitive space (zero `CaseView` / `CompoundLayer`),
     plus `nothing` / `everything` idempotence and verb-phase restriction test.
   - **Hygiene grep gate:** zero remaining active references to `CompoundLayer`,
     `CaseSelection`, `CaseFlow`, `PrimedSymbolReader`, or `reference_choice` in `bin/`.
   - **CPU regression & docs:** `test_no_backprop_everywhere.py`, `test_sparse_graph.py`,
     `test_sigma_pi_everywhere.py`, `test_doc_links.py`, `test_document_covers.py` all green
     (no fixed seeds, no skips/`xfail`, no loosened tolerances).
   - **ArborStudio `MPS bf16` (Antigravity):** `0/1/0` reads, `0/0/0` solves, `0` steady
     graphs, driver `< 10.66 GiB`, `3× age_gate` reload `1.00` in `<= 109 s`.
