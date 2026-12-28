# Implicit `enqueue` — Single Acquisition Path

**Status:** Spec (tracked in [todo.md](../../todo.md)).

## Goal

Retire explicit `enqueue` as a chooser/menu operator so every salient `look` implicitly stages its acquired unit into decaying STM (`DecayingSTM`). This eliminates a redundant System 1 choice per percept, aligns animal cognition with implicit behavioral chaining, and leaves **one** acquisition path to teach and debug.

## Design

- On every `look` that acquires a salient unit (`unit >= 0`), `SentenceAttends` invokes the existing `_enqueue` staging step directly inside the acquisition transition.
- Low-salience or empty looks stage nothing and leave STM unchanged except for the normal `1/8` recency decay on `look`.
- Remove `enqueue` from the active chooser menu so teaching, replay, and debugging never have to arbitrate between `look` and `enqueue` for the same unit.
- Move `<operator system="1">enqueue</operator>` to `<retired>` in [complete.grammar](../../data/complete.grammar) rather than deleting the row, preserving chooser column offsets for older checkpoints.

## Exact Touchpoints

1. [complete.grammar](../../data/complete.grammar): move `enqueue` from active loop operators to `<retired>`.
2. [SentenceAttends.py](../../bin/SentenceAttends.py): invoke `_enqueue` directly on salient `look` acquisition instead of waiting for a separate `enqueue` action.
3. [Language.py](../../bin/Language.py): remove active `ENQUEUE_OPERATOR` / `push_open` menu gating (lines `7156–7670`, `12145–12158`).
4. [Articulation.py](../../bin/Articulation.py): drop `_push_menu_column` arbitration from `Temporal.menu` (`lines 316–350`).
5. [Assessment.py](../../bin/Assessment.py): update `ECHO_OPERATORS` from `('look', 'enqueue', 'done', 'act')` to `('look', 'done', 'act')`.
6. [AnimusConditioning.py](../../bin/AnimusConditioning.py) and [MM_early.xml](../../data/MM_early.xml): remove `enqueue` from `rulesAvailable`.
7. [operator-ages.json](../../data/lessons/operator-ages.json) and [test_item135_assessed_operators.py](../../test/test_item135_assessed_operators.py): remove `enqueue` from the scheduled operator table once retired.
8. Test suite migration: update the 132 test files currently referencing `enqueue` (keep assertions covering STM staging, chunk contents, and recency decay via `look`).

## Verification

- Every salient `look` produces the same STM leaf, percept attachment, and `1/8` decay previously requiring `look` followed by `enqueue`.
- No empty or non-salient `look` pushes a blank leaf.
- `test_operator_tiers.py`, `test_operator_catalogue.py`, `test_item135_assessed_operators.py`, `test_animus_conditioning.py`, and migrated STM tests pass (`0` skips, `0` `xfail`).
- `make age_gate` and `make speed_gate` (`>= 290.98 w/s`, `0` warm rebuilds) stay green.
