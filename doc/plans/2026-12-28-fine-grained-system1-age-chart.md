# Fine-Grained System 1 `age-chart.json` (One Operator Per Step, `0.54`–`1.46`)

**Status:** Spec (2026-12-28, Alec)
**Base commit:** `024c35e90a` on `main`
**Goal:** Align [age-chart.json](../../data/lessons/age-chart.json) 1-to-1 with the 24 System 1 operators in [operator-ages.json](../../data/lessons/operator-ages.json) (`0.54`–`1.46`) so `--school` / `age_gate` introduces **at most one new operator per step**, tests each operator via a disjoint multimodal XML lesson (`emit_stage_xml`), and verifies usage strictly black-box from outputs + `rounds.csv` (`qualify_checkpoint`).

---

## 1. Why This Is Needed

Today [operator-ages.json](../../data/lessons/operator-ages.json) already assigns distinct floating-point ages to all 54 operators (24 System 1 operators from `0.54` to `1.46`), but [age-chart.json](../../data/lessons/age-chart.json) jumps in multi-operator batches:

- `0.00 → 0.70` opens **5 operators at once** (`dequeue`, `remember`, `recall`, `conceptualize`, `cognize`).
- `0.75 → 1.00` opens **5 operators at once** (`imagine`, `sign`, `implies`, `noun`, `nothing`). In the live GPU `make age_gate` run on `024c35e90a`, `rounds.csv` logged `{"idle": 19, "nothing": 95}` on `1.00` — opening `nothing` in the same jump let the chooser spam `nothing` instead of learning each operator individually (`18/19`, missed `'Felix' → 'Feli'`).

Making [age-chart.json](../../data/lessons/age-chart.json) fine-grained (`<= 1` new operator per System 1 step) fixes that cleanly inside the declarative XML school pipeline ([Teacher.py](../../bin/Teacher.py), [Assessment.py](../../bin/Assessment.py)) with zero model intrusion.

---

## 2. The 24-Step System 1 Ladder (`0.54`–`1.46`)

Base menu before `0.54`: `look`, `done`, `act` (note `act` sits at `0.90` in `operator-ages.json` for voluntary motor emission; early stages retain `look`/`done`/`act` as currently defined by `Assessment.stage_operators` in [Assessment.py](../../bin/Assessment.py)).

| Age | New Operator | Tier | Stage Measure | Multimodal Lesson Design (`32×32×1` + text, disjoint `train.xml` / `test.xml`) |
| --- | --- | --- | --- | --- |
| `0.54` | `dequeue` | THINKING | `s1_dequeue` | Two-turn sequence: present two items (`A`, `B`), prompt for the earlier item after dropping top of STM. |
| `0.58` | `remember` | THINKING | `s1_remember` | Present a grounded word/scene pair, consolidate into LTM (`nap()` / `trust="1.0"`), confirm retention on a fresh turn. |
| `0.62` | `recall` | THINKING | `s1_recall` | Present a grounded cue-item pair, clear/shift context, prompt with the cue to retrieve the associated item. |
| `0.66` | `conceptualize` | THINKING | `s1_conceptualize` | Present a `32×32×1` pixel/intensity form paired with a label; ask for the label given the form on held-out spatial shifts. |
| `0.70` | `cognize` | THINKING | `one word` *(kept)* | Existing early milestone (`8/8` certified on `024c35e90a`): 2-turn word recall. |
| `0.74` | `visualize` | THINKING | `s1_visualize` | Present a form/name pair, then prompt with the name alone to verify top-down sensory readout (`visualize` in `rounds.csv`). |
| `0.75` | — | — | `recognise a form` *(kept)* | Existing early milestone (`8/8` certified on `024c35e90a`). |
| `0.78` | `imagine` | THINKING | `s1_imagine` | Present composite/partial concept cues and descend to predicted sensory absence/presence across orders. |
| `0.82` | `sign` | THINKING | `s1_sign` | Peircean sign pair without symbol hierarchy: sensory cue → paired target (fixed stimulus-response mapping, held-out positions). |
| `0.86` | `implies` | WFF | `s1_implies` | Forward behavioral chain: `A → B` then cue `A`, expect `B` across disjoint cast/pixel positions. |
| `0.90` | `act` | THINKING | `s1_act` | Voluntary motor emission: cue a grounded form and verify non-empty matching output (`motor=1` or output match). |
| `0.94` | `noun` | THINKING | `s1_noun` | Single-time entity isolation: present a single static `32×32×1` pixel/name frame with distractor cue; ask which entity is present. |
| `0.98` | `nothing` | WFF | `s1_nothing` | Empty `32×32×1` field (`scene=[]`): distinguish empty field (`"false"` / non-existence) from non-empty field (`"true"`). |
| `1.00` | — | — | `test_echo_a_word_with_its_own_look` *(kept)* | Existing milestone (19-case single-word echo). Now opens **0** new operators so `nothing` cannot hijack it. |
| `1.02` | `everything` | WFF | `s1_everything` | Full `32×32×1` field (`1024` lit pixels) vs. empty/sparse field: identify total presence (`"true"`). |
| `1.06` | `not` | WFF | `not` *(kept)* | Existence-grounded complement (`grounded_not_examples` in [SyntheticMath.py](../../bin/SyntheticMath.py)): present ↔ empty scene + `"not true"`/`"not false"`. |
| `1.10` | `measure` | THINKING | `s1_measure` | Read/collapse field truth state across affirmed, empty, and conflicting observations (`"true"`/`"false"`). |
| `1.14` | `intersection` | WFF | `s1_intersection` | Two `32×32×1` regions: identify whether their overlap is non-empty (flat field AND). |
| `1.18` | `union` | WFF | `s1_union` | Two `32×32×1` regions: identify presence in either region (flat field OR). |
| `1.22` | `complement` | WFF | `s1_complement` | Region `A` minus region `B` on `32×32×1`: identify whether any pixel remains in `A \ B`. |
| `1.26` | `overlap` | WFF | `s1_overlap` | Two `32×32×1` regions: distinguish shared support (`"true"`) vs. disjoint (`"false"`). |
| `1.30` | `underlap` | WFF | `s1_underlap` | Two `32×32×1` regions: distinguish uncovered/disjoint support (`"true"`) vs. full coverage (`"false"`). |
| `1.34` | `connected` | WFF | `s1_connected` | Two `32×32×1` pixels/regions: distinguish 4-adjacent (`"true"`) vs. separated (`"false"`). |
| `1.38` | `boundary` | WFF | `s1_boundary` | Solid vs. interior pixel on a `32×32×1` rectangle: distinguish boundary (`"true"`) vs. interior (`"false"`). |
| `1.42` | `conjunction` | WFF | `s1_conjunction` | Flat relational AND over two grounded presence claims (`"true"` iff both exist). |
| `1.46` | `disjunction` | WFF | `and and or` *(kept)* | Existing milestone expanded with existence-grounded scene pairs alongside `"true"`/`"false"` `and`/`or` cases. |

All System 2 rows (`>= 1.50`) remain unchanged in their current positions.

---

## 3. Implementation Rules

1. **Data-driven chart ([age-chart.json](../../data/lessons/age-chart.json)):**
   - Add the new System 1 rows sorted strictly by `age`.
   - Preserve existing milestone row names (`one word`, `recognise a form`, `test_echo_a_word_with_its_own_look`, `not`, `and and or`) and all `>= 1.50` rows.
2. **Disjoint procedural XML generators ([SyntheticMath.py](../../bin/SyntheticMath.py), [Assessment.py](../../bin/Assessment.py)):**
   - Extend `emit_stage_xml` (routing `s1_*` to a clean generator helper in `SyntheticMath.py`, reusing `grounded_not_examples` patterns: spatial anchor split `x in 0..15` train vs `x in 16..31` test on `32×32×1` with `trust="1.0"` and `<conversation>` boundaries).
   - Zero train/test stimulus overlap (verified by input fingerprint check already in `emit_stage_xml`).
   - Expand `and and or` (`1.46`) similarly with grounded presence/absence scenes beside the existing Boolean pairs.
3. **Pure black-box verification ([Assessment.py](../../bin/Assessment.py)):**
   - `qualify_checkpoint` checks:
     1. Exact output accuracy against `test.xml` targets.
     2. Declarative XML `rulesAvailable` matches `stage_operators(stage)`.
     3. `rounds.csv` operator-usage report is recorded (distinguishing `exercised` vs. `unexercised_configured` without peeking into model tensors).
   - Keep `Teacher.school` ([Teacher.py](../../bin/Teacher.py)) strictly non-intrusive: only writes `config.xml`, runs `runEpoch`, saves checkpoints, and invokes `qualify_checkpoint` (including retention re-certification of earlier stages).
4. **Prevent regressions & keep `speed_gate` fast:**
   - Note that adding 21 rows makes full `Teacher.school` run more stages sequentially on `make age_gate`. Keep `AGE_GATE_EPOCHS` configurable and retain `output/school/<student-type>/stages/<stage>/` checkpoints so failed extensions leave the last certified student intact.
   - Do **not** alter `MODEL_COMPILE=mlx-native`, `B=48`, or `speed_gate` hot loops.

---

## 4. Verification & Acceptance Criteria

### New & Updated Tests
1. In [test_decoupled_school.py](../../test/test_decoupled_school.py) (or [test_mental_age.py](../../test/test_mental_age.py)):
   - **`test_system1_age_chart_opens_at_most_one_operator_per_step`**: walk sorted rows with `age < 1.50` in `age-chart.json` and assert `len(set(stage_operators(curr)) - set(stage_operators(prev))) <= 1` for every consecutive System 1 transition (after base `look`/`done`/`act`).
   - **`test_system1_stages_emit_disjoint_multimodal_xml`**: run `emit_stage_xml` for all 21 new `s1_*` stages (plus `not` and `and and or`), asserting valid `32×32×1` scenes, `trust="1.0"`, `<conversation>` boundaries, non-empty `train.xml` and `test.xml`, and zero input overlap.
2. Update any pinned `next_barrier` / row-count assertions in [test_teacher_gate.py](../../test/test_teacher_gate.py) and [test_mental_age.py](../../test/test_mental_age.py) that assumed the old coarse jump (`0.70`/`0.75`/`1.00`/`1.06`/`1.46`).
3. Verify `test/test_doc_links.py` passes (and link this spec from [todo.md](../../todo.md)).

### CPU Regression Commands (Codex)
```bash
cd WikiOracle/basicmodel && BASICMODEL_DEVICE=cpu .venv/bin/python3 -m pytest \
  test/test_decoupled_school.py \
  test/test_teacher_gate.py \
  test/test_mental_age.py \
  test/test_doc_links.py -q
```
*(Do not drop or skip existing tests; report any pre-existing unrelated failure explicitly.)*

### Live GPU Acceptance (Antigravity, after Codex pushes branch)
- `make age_gate` on MPS (`mlx-native`, `B=48`): verifies each System 1 stage runs cleanly with `<= 1` new operator per step, reports exact certified age + `rounds.csv` operator counts per stage (confirming `nothing` no longer hijacks `1.00`).
- `make speed_gate` on MPS (`mlx-native`, `B=48 S=4`, `--four-cortices`): **`STEADY >= 290.98 w/s`**, `0` program rebuilds, `0` MLX rebuilds.

### Standing Rules
- No `xfail`, no `skip`, no fixed-seed shortcuts, no architectural bypasses, zero new `_concept_row_of(` calls outside `CONCEPTUAL`, and never touch/stage untracked `.claude/` or `* 2.*` files.
