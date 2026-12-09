# Gemini's review of 2026-12-06, checked against the code

Alec passed a code review from Gemini on 2026-12-06. Each finding was read against the
tree at `301bb5648b` (branch `item1-4`). "Confirmed" below means the code is as the finding
says; it does not mean the effect claimed (an out-of-memory, a crash on MPS, a size in
megabytes) was reproduced. Nothing here was run on MPS: every test of this work ran on CPU.

## 1. The compose loop runs the push and the look at every round (item 1.4's)

Confirmed, and it came from item 1.4's merge of item 1.2 (`e1c5a7ecf9`). Item 1.2's
`_body` (`b266869fdc`) had a `has_look` guard: a round in which no row looked ran neither
the look nor the arrival. The merge with `push` as an action of the round (`34cc7be4af`)
dropped it. `attentionBudget` went from 32 to 64 in the same step (`data/model.xml:131`),
since a word now takes two rounds, `attend` and `push`.

Done in this branch (`bin/SentenceAttends.py`, `_run_compose_loop`):

- The eager loop reads the device once a round: whether any row looks, pushes, takes a rule
  at a word or at the close, or takes a tree operator, in one `tolist()`. It read it twice.
- `_push` runs only at a round where a row pushes (`has_push`). At any other round the
  arrival (`perceive`, `word_step`, `STMChunks.hold`) is not run; `_no_push` gives the
  round's record. The receipt of such a round is not written: receipts are read only at
  rounds that pushed (`for turn in turns: record(...)`, `turns` the rounds with a push).

Not done, and item 1.2's to do with the loop's compilation: `_step_round` still runs at
every round. It cannot simply be skipped where no row looks, as it was in item 1.2's
branch, because a round without a look still does three things through it:

- it appends an occurrence (`-1`) and raises `state.taken`: the turn counts rounds;
- it writes the round's decisions (`choice`, with what `push` recorded) at the turn;
- it writes the round's observations (`field`, `extent`, `active`, `surprise`) at the turn.

A gate needs a round's record made without `read.units`, `attend`, `narrow_field`,
the forecast and `_look_and_spread`: an entry of the look's shapes with `active` false.
The finding's remark that this would also remove the `RequestRead.units` calls on `push`
rounds is right.

## 2. `unique` in `SelectedSigma.back_lanes` and `back_presence` (item 1.2's or 1.3's)

Confirmed as code: `bin/Layers.py:7917` (`unique(dim=0, return_inverse=True)`), `:7924` and
`:7945`; `order_zero` is built `pivotless=True` (`bin/Spaces.py:14956`) and `back_rows`
goes to `back_presence` where pivotless and not floating (`bin/Layers.py:8253`). From
`077c6932c0`. Whether MPS lacks `unique_dim` in the installed PyTorch was not checked.

## 3. `cached_word_sources` reads the device at each call (item 1.2's)

Confirmed as code: `bin/SentenceCompose.py`, `elif bool(missing.any())`, from `e003649bad`.
With `_push` now gated (finding 1) it is reached only at rounds that push.

## 4. `_pile_routes` does not apply `place_negated` (item 1.2's or 1.3's)

Confirmed as code: `_factors` multiplies by `negation.factor(self.place_negated, v)`
(`bin/Layers.py:6559-6561`); `_pile_routes` takes `minimum(value, common[:, 0])` with no
polarity (`:7879-7884`). Whether an order-zero place is ever negated was not checked.

## 5. `order_zero.common` is owned by reconstruction, `order_zero.value` by output

Confirmed as code: `bin/Models.py:2638-2643` adds `cs.order_zero.value` to the output's
parameters and not `common`. Whether that is intended is Alec's or item 1.2's to say.

## 6. `SelectedSigma.common` is allocated in every Sigma; the look history doubled

Confirmed as code: `self.common = nn.Parameter(torch.zeros(E, 2))` (`bin/Layers.py:6498`);
the budget is 64. The sizes given (130 MB, 260 MB) were not measured.

## 7. `SymbolField.replay_transitions` loops on the host

Confirmed as code: `randperm(...).tolist()` (`bin/SymbolField.py:235`), `randint(...).item()`
(`:247`), and `stamp=store.time.index_select(0, before)` with no move to the bank's device
(`:272`). From `cb2fbcbf52`.
