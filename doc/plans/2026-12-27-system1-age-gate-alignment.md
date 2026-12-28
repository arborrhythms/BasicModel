# System 1 Age-Gate Alignment & Operator Enforcement

**Status:** Spec (tracked in [todo.md](../../todo.md)).

## Why We Rewound

Auditing [age-chart.json](../../data/lessons/age-chart.json), [operator-ages.json](../../data/lessons/operator-ages.json), [Assessment.py](../../bin/Assessment.py), and [Teacher.py](../../bin/Teacher.py) exposed three structural disconnects behind the certified `1.75` score:

1. **`make age_gate` never opens or checks `operator-ages.json`.** `Teacher.educate_to_age` only calls `begin_echo_lesson` (`look`, `enqueue`, `done`, `act`), leaving every System 1 reasoning/memory operator and every System 2 operator closed. `Assessment.assess_age` never checks whether a row's required operators are actually open.
2. **Stale `"opens"` metadata contradicted `operator-ages.json`.** Dead `"opens"` arrays in [age-chart.json](../../data/lessons/age-chart.json) (removed with this spec) listed `surface` at `1.0`, `not`/`recall`/`imagine` at `2.0`, and `implies` at `4.5`, contradicting the System 1 (`< 1.50`) / System 2 (`>= 1.50`) split in [operator-ages.json](../../data/lessons/operator-ages.json) and [complete.grammar](../../data/complete.grammar).
3. **Early rows were not legitimate tests of the operators at those ages.**
   - `1.50 Felix` re-echoed the first 10 words of the `1.00` list with no cross-modal grounding (`interpret`/`symbolize`).
   - `1.70 twenty words` re-echoed the same list plus `"cat"` (`define`).
   - `2.00 Felix ran` tested 1-actor text QA (`"Felix ran"` / `"Who ran?"`), which could be gamed by subtracting repeated words (`previous \ current`) at the percept-motor boundary without binding `Felix` to `ran`.

## Measured Diagnostic on `answers_once: True → False`

Probing `MM_early.xml` with `open_assessed_operators(model.attention.control, 0.70)` (opening `dequeue`, `remember`, `recall`, `conceptualize`, `cognize`):

- `answers_once()` flips from `True` to `False` (because `recall` is in `_answer_operators`).
- `motor.temporal_selection[2:4]` learns the **exact same weights** as the `8/8` echo baseline (`[-0.002083, +0.002085]`).
- Yet `one word` returns **`0/8` empty (`b''`)** with `motor_activity == 0.0` and `construction trace: resolve:identity:cold-memory → output:single`, because the untaught chooser/loop lets newly opened tree ops steal rounds away from `act`.

## Target Progression: System 1 (`0.50–1.46`) First

| Rung | Ages | Operators | Legitimate Test |
| --- | --- | --- | --- |
| **S1.1 Memory & Field Loop** | `0.50–0.78` | `enqueue` *(until retired)*, `dequeue`, `remember`, `recall`, `conceptualize`, `cognize`, `visualize`, `imagine` | `0.70` delayed recall (`one word`), `0.75` form discrimination (`recognise a form`), `0.78` 2-pair associative recall (cue either of two stored pairs) |
| **S1.2 Behavioral Chaining & Action** | `0.82–0.94` | `sign`, `implies`, `act`, `noun` | `32×32×1` Animus conditioning / `implies` + `act` (acquisition, discrimination, chaining) + `0.94` `noun` / `1.00` single-word echo |
| **S1.3 Truth & Negation** | `0.98–1.10` | `nothing`, `everything`, `not`, `measure` | Move `not` from `2.25` to `1.06` (`not true`/`not false` + presence flip); `1.10` `measure` (evidence cancellation / collapse) |
| **S1.4 Flat Field & Relational Logic** | `1.14–1.46` | `intersection`, `union`, `complement`, `overlap`, `underlap`, `connected`, `boundary`, `conjunction`, `disjunction` | `32×32×1` spatial region ops; move `and and or` from `3.00` to `1.46` |

## Target Progression: System 2 (`1.50–2.05`)

- **`1.50` (`interpret`) & `1.55` (`symbolize`):** Replace redundant `Felix` echo with held-out cross-modal word ↔ object naming in both directions.
- **`1.65` (`define`):** Reciprocal word-concept definition.
- **`1.75` (two-word reading):** Sequential reading with `interpret`/`symbolize`/`define` open.
- **`1.80` (`verb`) & `1.85` (`bind`):** Multi-actor `32×32×1` 2-tick motion + `"Felix ran, Ciao stayed"` → `"Who ran?"` / `"Who stayed?"`.
- **`2.05` (`surface`):** Separate morphological / irregular verb row after regular `verb`.

## Enforcement Requirement

- `Assessment.assess_age` must verify that every operator in `operator-ages.json` with `age <= row['age']` is open before marking a row `passed`.
- `Teacher.educate_to_age` must open operators progressively via `open_assessed_operators` as each age rung is entered.
- Earning System 1 honestly will temporarily lower the certified `make age_gate` score until each rung passes with its operators genuinely open.
