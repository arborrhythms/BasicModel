# Item 1.35: Members Admitted by Consolidation — Implementation Plan (stage 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the wiring space from every Sigma, bound each learned weight by the trust of what taught it, and admit a relation's member in a trust-weighted pass over LTM after the sentence instead of while the sentence is read.

**Architecture:** A concept's list holds only what was admitted to it: an admitted entry is a stored weight, a missing entry is zero, and nothing selects a list again on a period. A sentence trains the chooser, stores its relations in LTM, and teaches what it perceived directly; a new `Consolidation` pass after the sentence replays stored relations, admits their entries and trains them, each bounded by the relation's authority.

**Tech Stack:** Python, PyTorch (eager and `torch.compile` / `torch.while_loop`), pytest.

**Spec:** `doc/Architecture.md`, section "Decided in direction: members are admitted by consolidation (Alec, 2026-12-07)". Read it first; Alec's words there bind this plan.

**Stages.** The spec covers two subsystems. This file is stage 1: the Sigmas (membership, "Sigma has") and the pass. Stage 2, planned after stage 1 lands, is the Pis (identity, "Pi is"): admission into the symbols' Pi and the percepts' Pi by the same pass, and the end of MTM's nomination of rows (`Places.nominate`, 34 test files call a `nominate` helper). Stage 2 needs one answer first (see "For Alec" at the end).

## Global Constraints

- No skipped or xfail tests added, no fixed seeds, no loosened tolerances.
- A removed design leaves no code, parameters, aliases or tests: no name containing `wiring` survives in `bin/`, `test/`, `data/model.xml`, `data/model.xsd` or `doc/Params.md` except in `doc/DevelopmentHistory.md`.
- A config key is added or removed in `data/model.xml`, `data/model.xsd` and `doc/Params.md` in the same commit.
- Code in `bin/` never forces the `retain` action of the compose loop.
- A row holds at most `architecture.sigmaInputs` (8) reads; a full row is extended by a tied concept (`ConceptStore.tied_for`), unchanged.
- "The weight is not the trust value; but the learning cannot cause a weight magnitude which is greater than the trust."
- "all missing entires are assumed zero": no dense matrix of candidates is stored.
- Every doc citation is checked against its source before it goes in.
- Commit messages end with the implementer's own attribution line. No force-push.
- Run a test file with: `OMP_NUM_THREADS=2 BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test:.. .venv/bin/python -m pytest -p no:cacheprovider -q --tb=short test/<file>.py`

## Review Focus

- **A checkpoint saved with a wiring space.** Loading it must fail with a named error that says the checkpoint predates item 1.35, not load with silently missing positions (Task 3).
- **A row whose list is full when the pass admits a ninth member.** It must go to the tied concept, not replace a learned read (Task 6).
- **The same relation replayed twice in one pass or in two passes.** The entry is admitted once and its weight never exceeds its bound (Task 6).
- **A relation whose authority later falls** (an endpoint's trust drops). The entry's bound falls with it at the next pass and the weight is clamped to it (Task 4, Task 6).
- **A sentence with no relation** (a word read alone). The pass does nothing and the direct reading still teaches the concept's weight on its own percept (Task 5).

---

### Task 1: Order zero holds only what was admitted

**Files:**
- Modify: `bin/Layers.py` (`OrderZeroWiring`, about lines 8675-8900), `bin/Spaces.py` (`install_order_zero`, `bring_concept`, `add_concept_feature`, `admit_pending`, about 14960-15415 and 16020-16050), `bin/PerceptCollections.py:17`, `bin/BatchSizing.py:511-515`, `bin/Models.py` (uses of `order_zero_wiring`)
- Test: `test/test_item135_admission.py` (new); `test/test_item14_wiring.py` is renamed `test/test_item135_order_zero_admission.py` and its wiring tests removed

**Interfaces:**
- Produces: `class OrderZeroAdmission(nn.Module)` in `bin/Layers.py`, replacing `OrderZeroWiring`: `admit(row: int, input: int, optimizer=None, *, own: bool = False) -> bool` (was `state`), `dismiss(row: int, input: int) -> int` (was `drop`), `admit_pending(optimizer=None) -> None`, attribute `sigma`. `ConceptualSpace.order_zero_admission` replaces `order_zero_wiring`.
- Removed: `select` by nearness, `step_wiring`, `wiring_loss`, `_observe`, the `wiring` and `selector` attributes.

- [ ] **Step 1: Write the failing tests** in `test/test_item135_admission.py`, using `_cs` and `_mint_row` as `test/test_item14_wiring.py` defines them:

```python
def test_a_row_of_order_zero_reads_only_what_was_admitted():
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = (basic.promote(basic.reserve((k,), ())) for k in (7, 8))
    sigma = cs.install_order_zero()
    assert cs.bring_concept(p, x)
    assert sorted(t for t in sigma.symbol_list()[x].tolist() if t >= 0) == [p]

def test_a_learned_read_keeps_its_weight_through_any_number_of_steps():
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = (basic.promote(basic.reserve((k,), ())) for k in (7, 8))
    sigma = cs.install_order_zero()
    assert cs.bring_concept(p, x) and cs.order_zero_admission.admit(x, q)
    place = sigma.find(x, q)
    optimizer = torch.optim.Adam([sigma.value, sigma.common], lr=2. ** -5)
    with torch.no_grad():
        sigma.value.view(-1)[place] = .25
    for _ in range(2049):
        optimizer.zero_grad(); sigma.value.sum().mul(0.).backward(); optimizer.step()
    assert sigma.find(x, q) == place
    assert float(sigma.value.detach().view(-1)[place]) == pytest.approx(.25)
```

- [ ] **Step 2: Run them.** Expected: FAIL, the first with other inputs in the list (the nearest admitted inputs), the second with `AttributeError: order_zero_admission`.
- [ ] **Step 3: Implement `OrderZeroAdmission`.** Keep `stated`, `reading`, the pending rows and drops, and `statement_drops`; a row's list is its stated inputs in order, written with `SelectedSigma.select`; delete the positions, the selector, the period and the loss. Rename every use in `bin/`.
- [ ] **Step 4: Run** `test/test_item135_admission.py`, `test/test_item135_order_zero_admission.py`, `test/test_item17_order_zero.py`, `test/test_open_attend.py`. Expected: PASS.
- [ ] **Step 5: Commit** (`Order zero holds only what was admitted to it`).

### Task 2: The orders above hold only what was admitted

**Files:**
- Modify: `bin/Layers.py` (`ConceptStore`, about 9286-10330; `WiringSpace`, `WiringSelector`, `_register_wiring`, `_select_after_step`, about 6443-6470 and 8438-8674), `bin/Spaces.py:16249,16282` (parameter lists), `bin/Models.py` (`_wiring_loss` and its two calls, about 10835, 15786, 22843), `bin/BatchSizing.py:511-512`
- Test: `test/test_item135_admission.py`

**Interfaces:**
- Consumes: nothing from Task 1.
- Produces: `ConceptStore.select(rows=None, optimizer=None)` writes each row's stated symbols alone; `ConceptStore.state` and `tied_for` keep their signatures. A floating symbol is pointed at its owner when a statement needs it and stays pointed (`ConceptStore._point(owner: int) -> int | None`, the body of `WiringSelector.assign_stated`).
- Removed: `WiringSpace`, `WiringSelector`, `ConceptStore.wiring`, `selector`, `candidates`, `evidence`, `pinned`, `reassign_owners`, `refresh_candidates`, `step_wiring`, `wiring_loss`, `_observe`, `_renew`, the optimizer post-step hook, `Models._wiring_loss`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_a_concept_above_order_zero_reads_only_its_stated_symbols():
    cs = _cs(nS=64, order=2)
    a, b, c = (_mint_row(cs, 0, k) for k in (9001, 9002, 9003))
    whole = _mint_row(cs, 1, 9010)
    store = _concept_alloc_of(cs).layer(0)
    assert store.state(whole, store.column_of_row(a)) is not None
    store.select()
    owners = {int(store.owners[s]) for s in store.symbols_read(whole)}
    assert owners == {store.column_of_row(a)}

def test_no_optimizer_step_changes_a_list():
    # as above, then 2049 optimizer steps over store.parameters(): the list and its weights are unchanged
```

`symbols_read(row) -> list[int]` is the row's live reads in its order's Sigma; add it to `ConceptStore` if no reader of that shape exists.

- [ ] **Step 2: Run.** Expected: FAIL, the list holding symbols nearest in the wiring space.
- [ ] **Step 3: Remove the wiring from `ConceptStore`** and delete the two classes and the hook.
- [ ] **Step 4: Remove or rewrite the tests that test the wiring.** `grep -lE "wiring|WiringSpace|WiringSelector|reassign_owners|refresh_candidates|step_wiring" test/*.py` lists 48 files (2026-12-07). In each: a test of positions, the period, the selector or owner reassignment is deleted; a test that only built a store through a helper keeps its assertions with the helper updated (`test/symbol_fixtures.py`, `test/conftest.py`).
- [ ] **Step 5: Run** the 48 files. Expected: no failure that names a removed attribute; record each remaining failure with its first error.
- [ ] **Step 6: Commit** (`The concept store holds only what was stated: the wiring space is removed`).

### Task 3: The wiring's parameters and old checkpoints

**Files:**
- Modify: `data/model.xml:333-336`, `data/model.xsd`, `doc/Params.md`, `bin/Layers.py` (`ConceptStore.load_orders_state`, `SelectedSigma._load_from_state_dict`)
- Test: `test/test_item135_admission.py`

- [ ] **Step 1: Write the failing test:** a state dict holding a key that ends `wiring.symbols` raises `ValueError` whose message contains `predates item 1.35` when loaded.
- [ ] **Step 2: Run.** Expected: FAIL (the key is ignored or reported as unexpected).
- [ ] **Step 3: Remove** `wiringDim`, `wiringPeriod`, `wiringNegatives` and `sigmaSelector` from the three files, and raise the named error on such a key.
- [ ] **Step 4: Run** the test and `test/test_item12_optimization.py`. Expected: PASS apart from the test already listed under "Open issues" in `todo.md`.
- [ ] **Step 5: Commit.**

### Task 4: Trust bounds a weight

**Files:**
- Modify: `bin/Layers.py` (`SelectedSigma`: a buffer beside `value`, `_factors`, `select`, `_carry_state`, `remove`)
- Test: `test/test_item135_admission.py`

**Interfaces:**
- Produces: `SelectedSigma.bound`, a buffer `[capacity]` of floats in 0 to 1, one for each place, moved with its read wherever `select` moves the read's weight; one at a place made by direct experience (order zero's own percept, a statement made outside the pass until Task 5 moves it). `SelectedSigma.set_bound(row: int, read: int, trust: float) -> None` writes it and clamps the stored weight's magnitude to it. `_factors` reads each weight with its magnitude at most its bound.

- [ ] **Step 1: Write the failing tests:**

```python
def test_learning_cannot_raise_a_weight_above_its_trust():
    # one concept x reading percept p; set_bound(x, p, .3); teach target .9 with p present,
    # Adam lr 2**-5 on [sigma.value, sigma.common], 1024 steps
    assert float(sigma.w().detach().abs().view(-1)[place]) <= .3 + 1e-6
    assert read() == pytest.approx(math.tanh(.3), abs=1e-5)

def test_a_bound_that_falls_clamps_the_weight_it_held():
    # weight learned to .6 under bound 1; set_bound(x, p, .2); w is .2

def test_a_bound_follows_its_read_when_the_list_is_written_again():
    # admit q after p with bound .3 on p; select() again in another order; bound of p is still .3
```

- [ ] **Step 2: Run.** Expected: FAIL with `AttributeError: set_bound`.
- [ ] **Step 3: Implement.** The clamp is in the forward read as `weight_read` clamps the floor, so the gradient of a weight at its bound is not zeroed toward the inside.
- [ ] **Step 4: Run** the tests and `test_a_brought_concept_begun_small_and_one_begun_near_one_come_to_the_same_weight` (its target, atanh(.6), is under a bound of one). Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 5: A sentence stores a relation and does not teach it

**Files:**
- Modify: `bin/Spaces.py` (`ConceptualSpace.implies`, about 15473; the callers of `implies` and `mutual` at a sentence's close), `bin/Interpret.py` (`define`, 698)
- Test: `test/test_item135_consolidation.py` (new)

**Interfaces:**
- Produces: `ConceptualSpace.pending_relations() -> list[tuple[int, int, int]]`, the LTM1 rows written since the last pass as `(antecedent concept, consequent concept, LTM1 row handle)`, emptied by the pass. A sentence's close writes the relation to LTM1 as it does now and appends here; it no longer calls `implies`.
- Unchanged: `bring_concept` (a concept reads its own percept: direct experience, bound one) and the sentence's loss on that weight.

- [ ] **Step 1: Write the failing tests:**

```python
def test_a_sentence_that_states_a_relation_stores_it_and_admits_nothing(taught_model):
    # read "an apple is a fruit" (fixture words seated); before any pass:
    assert not store_reads(model, 'fruit', 'apple')
    assert [(a, c) for a, c, _ in cs.pending_relations()] == [(apple, fruit)]

def test_a_word_read_alone_still_teaches_its_own_weight(taught_model):
    # read one word 8 times with train=True; the concept's weight on its own percept moved from its start
```

- [ ] **Step 2: Run.** Expected: the first FAILS (`fruit` already reads `apple`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** both and `test/test_item18_expect.py`, `test/test_item17_reading_memory.py`. Expected: PASS apart from tests already under "Open issues"; a test that asserted a relation's entry directly after its sentence now runs the pass first (Task 6's `Consolidation.run`).
- [ ] **Step 5: Commit.**

### Task 6: The consolidation pass

**Files:**
- Create: `bin/Consolidation.py`
- Modify: `bin/Spaces.py` (`admit_pending`, 16037: the pass runs after the pending drops), `data/model.xml`, `data/model.xsd`, `doc/Params.md` (`architecture.consolidationRepeats`, default 1)
- Test: `test/test_item135_consolidation.py`

**Interfaces:**
- Consumes: `ConceptualSpace.pending_relations()` (Task 5), `SelectedSigma.set_bound` (Task 4), `ConceptualSpace.implies` (now called only here), `LTM1.evidence(row)` (`bin/Memory.py:2057`), which gives the relation's effective pair, its authority.
- Produces: `class Consolidation` with `verified(self, row) -> bool` and `run(self, optimizer, *, repeats: int | None = None) -> dict` returning `{'replayed': int, 'rejected': int, 'admitted': int}`; `ConceptualSpace.consolidation`.

The algorithm, which the tests do not determine:

```text
for each pending (antecedent, consequent, row):
    plus, minus = LTM1.evidence(row); trust = max(plus, minus)
    if trust == 0 or not verified(row): rejected += 1; continue
    if consequent's list does not hold antecedent: implies(antecedent, consequent); admitted += 1
        (a full list goes to the tied concept, as a statement does now)
    set_bound(consequent's row, antecedent's read, trust)
    repeat `repeats` times:
        present the antecedent alone at one, read the consequent, loss = (read - (plus - minus)) ** 2,
        one optimizer step on that entry's weight alone
    replayed += 1
```

- [ ] **Step 1: Write the failing tests:**

```python
def test_the_pass_admits_a_stored_relation_and_bounds_it_by_its_authority(taught_model):
    # after the sentence of Task 5 and cs.consolidation.run(optimizer):
    assert store_reads(model, 'fruit', 'apple')
    assert abs(weight(model, 'fruit', 'apple')) <= authority + 1e-6

def test_repeating_the_pass_admits_once_and_stays_under_the_bound(taught_model):
    # run 16 times with the relation pended again each time: one entry, |w| <= authority

def test_a_relation_that_is_not_verified_is_not_replayed(taught_model, monkeypatch):
    monkeypatch.setattr(Consolidation, 'verified', lambda self, row: False)
    assert cs.consolidation.run(optimizer) == {'replayed': 0, 'rejected': 1, 'admitted': 0}
    assert not store_reads(model, 'fruit', 'apple')

def test_a_ninth_member_goes_to_the_tied_concept(taught_model):
    # eight relations into one kind, then a ninth: the first eight weights are unchanged and
    # store.tied_for(kind's row) reads the ninth

def test_a_pass_with_nothing_pending_changes_no_parameter(taught_model):
```

- [ ] **Step 2: Run.** Expected: FAIL with `ModuleNotFoundError: Consolidation`.
- [ ] **Step 3: Implement.** `verified` returns `True`, with a comment naming `doc/FutureWork.md`, "The luminosity check of memory consolidation": the check is that section's.
- [ ] **Step 4: Run** `test/test_item135_consolidation.py`, `test/test_ltm_consolidation.py`, `test/test_item18_trust.py`. Expected: PASS apart from tests already under "Open issues".
- [ ] **Step 5: Commit.**

### Task 7: The echo lesson and the documents

**Files:**
- Modify: `doc/Architecture.md` (the section's "Not built" line becomes what is built; "chosen through the wiring space" at the lines that say it; the "Room" and "Sigma" paragraphs), `doc/Params.md`, `doc/Orders.md`, `doc/Spaces.md`, `doc/Training.md`, `doc/GradientFlow.md`, `doc/Reasoning.md`, `doc/BasicModel.md` (each names the wiring space), `todo.md` (the open issue on order zero's periodic selection leaves; item 1.35's entry)
- Test: `test/test_item17_echo.py` (unchanged)

- [ ] **Step 1: Run** `ROUNDS=64 ... -s test/test_item17_echo.py -k read_whole` and read the curve. Expected: no fall of the words echoed at optimizer step 1024 (round 54). Record the curve in `doc/Testing.md`. If the cells still do not reach 19 of 19, that is the open issue "The grammar-free echo cells do not converge", which stays in `todo.md` with the new curve.
- [ ] **Step 2: Rewrite the documents** for what is built, each citation checked against the code.
- [ ] **Step 3: Run** the 48-file set of `doc/plans/handoff/2026-12-04-item1-4-handoff.md`, "Picking this up". Expected: no new failure against the counts recorded before Task 1.
- [ ] **Step 4: Commit.**

---

## Claude's calls, for Alec to overrule

- **The class is renamed** `OrderZeroAdmission`; a name with "wiring" in it would describe what is gone.
- **Floating symbols stay** as the way a concept reads a column, each pointed once by a statement. Removing that indirection is not this item.
- **Replay is one antecedent presented alone**, taught toward the relation's signed stored value. The spec says replay trains the weights and does not say what is presented.
- **An old checkpoint is refused**, not converted.
- **Until stage 2, the Pis are admitted as they are now.**

## For Alec

1. **A bound of one caps a direct reading at tanh(1), about 0.76.** A concept reads its percept as `tanh(w × value)`. If no weight may exceed its trust and trust is at most one, a fully present percept can never light its concept above 0.76. Is the bound on the weight, as written, or on what the weight can make the concept read?
2. **Item 1.35 already holds "the embedding"** (`trainEmbedding`: concepts' vectors trained so that "concepts that fire together, collocate"). The wiring space did the same for lists. Does the embedding stay, as a topography that selects nothing?
3. **Stage 2 needs this:** with no nomination, what makes a percept's row the first time, before any pass has replayed it: its first direct reading?
4. **Item 1.2's scouts** (`SparsePi4.enable_scouts`, `SparseSigma4.enable_scouts`, landed 2026-12-07, called by nothing yet) are dense rows over every input whose concentrated weights are promoted to sparse entries. That is an all-connected admission set of another kind, taught by the sentence's loss and not by replay. Are they the admission neurons you meant, to be taught by the pass, or do they go?

## Revised by Alec's answers (2026-12-07); the tasks above are rewritten before they are built

The spec's later paragraphs ("Candidate nodes", "Replay teaches over the concept and its symbol", "The bound is on the trust", "The embedding is what the Sigma and the Pi teach") change this plan:

- **Tasks 1 and 2.** There is no `OrderZeroAdmission` and no pointed floating symbol. A row is its sparse Sigma and its candidate nodes; the table of stated inputs and the wait for the sentence's end move into the Sigma. The floating symbols, their owners and `floatingSymbolsPerColumn` go with the wiring.
- **Task 6.** The pass does not call `implies`. It replays a relation over the concept and its pass-through symbol, which teaches the candidate nodes of the row concerned, and a candidate whose weight has gathered on a member is admitted as a sparse entry (item 1.2's `check_promote`, repaired first: scouts drawn alike, a negative weight promoted as positive, optimizer state not carried).
- **Stage 2 is the same mechanism** on the Pis' candidate nodes, so the two stages may be one.
- **Task 4** waits on the rule for reading a weight as a degree (the spec's "Not decided").
- **Question 2 is answered:** the embedding trained from activation is not built. **Question 3 is answered:** candidate nodes nominate. **Question 4:** that the scouts are the candidate nodes is Claude's reading, to confirm.
- **Task 4 is withdrawn** (Alec, 2026-12-07): no weight carries a bound. The pass replays a relation until the model's answer to "do you believe part(a, b)" reaches the relation's trust, and stops. Task 6's loop ends on that query (`Queries.evidence`, `bin/Queries.py`), not on a count of repeats, and `consolidationRepeats` is the most replays one relation may take in a pass.
- **The pool** is eight candidate nodes for each Sigma and each Pi (`architecture.candidateNodes`), competing: at a replay the candidate that answers most takes the step.
- **Standing order:** new code of this item reaches a concept by its symbol or percept; `test/test_item135_symbol_access.py` counts what remains.
- **One matrix** (Alec, 2026-12-07): the Sigma loses `common` and its pivots and is "a regular LDU"; the Pi's matrix is the same, positive, with the same candidate pool and the same forgetting; what they share goes on `Layer`. This is a task before Task 1: one class for the positive LDU with its candidates and its forgetting, used by order zero's Sigma, the Sigmas above, the symbols' Pi and the percepts' Pi. `SelectedSigma.pivotless`, `common`, `SparsePiLayer3` and the separate Pi classes go.
- **The replay's stop** is the measure `||part(a,b)|| / ||a||` reaching the relation's trust, not a query answered by the network.
- **Later answers (Alec, 2026-12-07), in the spec under "Decided after the list of open points":**
  the one matrix is an SVD, not an `L D U` ("Convert to SVD ... we need sparse, positive, and
  candidate entries. this should be 1.35 work"), so the task before Task 1 begins with a toy
  that settles how a sparse positive matrix with candidate entries is held in orthogonal
  factors; the ratio is the sum of activity; the candidate nodes are item 1.2's scouts, renamed
  candidates and repaired; a zeroed entry leaves at the pass and a full row ties to extend; a
  short word inside a longer one gives two activations and nothing at the look chooses, so
  `test_32a` and `test_32b` of `test/test_item17_looks.py` are rewritten to expect both; item
  1.35 owns the pass. No question of this plan is left open with Alec.
