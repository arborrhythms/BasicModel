# Item 1.4 hand-off: the one sentence loop

**Reconciled on 2026-12-08 against `main` at `0587300e6d`.** Every "left", "not built" and
"to decide" statement of the earlier version of this file (2026-12-04, with notes to
2026-12-06) was checked against the code and the git history at that commit. What is done
or superseded is listed once below with its evidence; what is open follows, in the order
recommended. The earlier narrative is in git (`git log -- doc/plans/handoff/2026-12-04-item1-4-handoff.md`).
Everything here was verified by reading the code, the tests and `git log`; no test was run
for this reconciliation.

## 0. Hand-off of 2026-12-08: read this first

Alec, 2026-12-08: "Whats most important to me is to hand off remaining work from 1.4 to
another agent/thread, who can also do 1.3, and you can do code reviews for both." From here
the remaining item 1.4 work and item 1.3 have one builder; Claude (the session that wrote
this) reviews the code of both and no longer builds. Sections 1 to 6 below were written
against `0587300e6d` and are still right except where this section says otherwise: the loop's
operators changed on 2026-12-08, so read §0.2 before the operator list in §1.

### 0.1 Where to read Alec's rulings

All of them are quoted verbatim in `todo.md`, "## Open issues", in these bullets (newest
first). His words are the specification; the lines marked "Claude's reading" are not.

- "`act`, `think`, `dequeue` rebuilt as ruled; what is left of the answer path", with its
  sub-bullets: the three things named `act`, one loop for reading, thinking and writing,
  his answers on the grammar files, on the split, on `compose()` and `generate()`.
- "Alec's answers to the audit's four questions" (`raiseCount`, FragmentRead's self-made
  target, `rulesAvailable`, `allowContradiction`). None is built.
- "Fix pass on the known failures", for his earlier rulings of 2026-12-07 and 2026-12-08.
- The map of the code and the staged plan: `doc/plans/2026-12-08-single-loop-read-think-write.md`.
  Its §8 questions are answered in the todo bullet above; where the plan's stages disagree
  with those answers, the answers win (a forward rule uses the two *newest* entries; a
  reverse rule gives the learned inverse; the walk does not stay for reconstruction).
- The audit of built-in logic: `doc/plans/2026-12-08-intrusive-logic-audit.md`.

### 0.2 What changed on 2026-12-08 (on `main`)

- `act` speaks the oldest STM entry through the motor cortex (`Understanding.MotorField`) and
  removes it; `think` presents the oldest entry to cognition and removes it; `dequeue` drops
  it and makes nothing. The attended buffer has no separate output buffer; the loop context
  is 6 wide (`f105a61690`; `test_item14_tree_operators.py`).
- A silent answer costs the maximum on an integer byte surface (`test_item14_silence_cost.py`).
- Grammar files: a rule does not write `.forward`, `.thought` or `.reverse`; `<compose>` runs
  forward, `<thought>` runs thought, `<generate>` runs reverse; formals are `I1..In`, `O1..On`;
  the lists are siblings under `<Symbolic>`; `data/grammar.xsd` is enforced on load; `stop`
  and `uniform` are gone (`doc/Language.md`, "Grammar files"; `test_grammar_schema.py`).
- `STMChunks.split` and `split_entry` (`bin/Memory.py`, `bin/SentenceAttends.py`): a reverse
  rule's replacement of the oldest entry by its parts, first part oldest. `act` speaks a leaf
  that holds only a value as its nearest known word. Nothing in `bin/` calls `split_entry`
  yet (`test_item14_split_entry.py`).

### 0.3 What the last day's work found

- **The split works for six of the eighteen generate rules.** `split_entry`
  (`bin/SentenceAttends.py`) calls only `.reverse()` of the module that composes, as Alec asked
  ("We might be able to do inversion by relying only on reverse() within the network"; "we
  need to call .reverse() on the graph"). It gives parts for `surface` (the only learned
  reverse with weights of its own), `implies` (two equal halves that compose back, not the
  operands), `ask`, `not`, `lift`, `lower_unary`. It leaves the row unchanged for `part`,
  `whole`, `intersection`, `union`, `add`, `subtract`, `multiply`, `divide`, `compound`,
  `non`, `symbolize`, `interpret`. The reason is in `doc/STM.md` (table and math): those
  operators are fixed element-wise maps with no weights, not sigma/pi modules, and their
  result does not hold both operands (`part(A, B)` is `B`, `whole(A, B)` is `A`). Alec's
  "all of those operators are just sigmas/pis and their inverses within the tree" is
  therefore not true of the code. Alec, asked whether they are to be rebuilt as learned sigma/pi modules: "We
  need to take a pass over operators, but the 1.3 and 1.25 specs change how that will be
  done." Until that pass, item 1 of §0.4 can put only the six on the menu usefully.
- `symbolize` would split with one line, `reverse = generate` on `SymbolReference`
  (`bin/Language.py`); `interpret`'s reverse needs the word bank.
- `Extension.apply` (`bin/Extension.py`) is not on the composing path of the rounds; it works
  on concept sets for thought and recall, and its inverse `Extension.generate` needs the
  operands as well as the result.
- `act`'s word lookup for a value-only leaf (`Looks._say`) imports
  `Generative.lexical_candidates`; it needs a new home before the walk is removed (§0.4
  item 3).
- Every grammar now goes through one compiler (`compile_grammar`), whether in a grammar file,
  inside a model XML or built as a dict; the old spellings are refused everywhere and
  `data/model.xsd` includes `data/grammar.xsd`. Left: the deprecated `<useGrammar>` fallback
  in `_ensure_configured`; grammars inside model XMLs are not given the identity rule,
  compact order sets or layer-class space roles that file loading adds.
- `act` paints an entry's words in tree order, value-only leaves between percept leaves
  (this closes the line item 1.4 added to item 1.3 on 2026-12-08).

### 0.4 What is left, in order

1. **Reverse rules on the round menu.** Every rule of `<compose>`, `<thought>` and
   `<generate>` offered at every round; nothing in `bin/` closes a family by phase (Alec:
   the order "is something taught"). A chosen reverse rule calls `split_entry`. Plan §1 and
   §7 stage 4. One running flag opens all faces of a name; Alec: "all generate are reverse()
   , all compose are forward() , so we need not list those."
2. **One `act`.** Remove the thought-level `act` (`act.thought` in the grammar, its executor,
   `Output.emitted_meanings` limiting the answer) and the generate-walk terminal `act`
   (`bin/Generative.py`); every `act` writes the motor cortex; the final output step
   (the motor branch of `Models.reverseOutput`), not an operator and not chosen, expresses it.
3. **Remove the separate answer walk and its charge** (`answer_pyramid_cost`,
   `generate_operators`, the walk's rows on the chooser). It also makes the
   input-reconstruction cost today (plan §3): Alec, "input reconstruction is done at the
   OpenAttention loop, without any grammar. however, attention() also conditions its
   expectation over input." Recall and claim description also call the walk; those callers
   move to `generate()` (item 7).
4. **Remove the remaining phase gates**: `answers_once`, `motor_output_enabled` (false under
   compile), `rulesAvailable` with its `rule_available` mask (Alec: "the chooser can choose any
   rule, and the reward/punishment will teach it"). *Done (2026-12-08):* dead `outputInLoop`
   removed from `bin/Models.py`, `data/*.xml`, `data/model.xsd`, `doc/Params.md`, and tests.
5. **The STM tree lives until `done`.** Alec: "done() is the end of turn. It need not write
   before finishing the read". Today the tree is cleared at sentence end.
6. **`act` under compile.** The word lookup for a value-only leaf reads the vocabulary
   eagerly, so under torch.compile capture `act` speaks only kept percepts. Stage the
   vocabulary before the loop.
7. **`compose()` and `generate()`**, not in the grammar and not chosen: `compose()` is called
   on what the turn leaves in the STM tree before it is stored; `generate()` when a stored
   experience has to be put into words. Built against the refactored memory stack.
8. **Thought rules on STM entries.** They take LTM descriptions or MTM occurrences today and a
   boundary check stops them inside a sentence (plan §2). After the memory refactor.
9. **`boundary`**: Alec, "boundary is a mereological operation, and belongs in thought". It
   has no executor; listing it under `<thought>` needs a thought operation written. What it
   computes is not ruled: ask.
10. **Silence, uninitialized motor cortex, and `test_output_percept_pyramid.py` — Done (2026-12-08).**
    `SentenceField.answer_charge` uses symmetric pyramid error including unseen byte channels
    and a non-zero baseline when `""` is wanted; `Models._output_target_cost` scores an
    untouched `MotorField` as uniform random noise (`right answer < emitted spaces < untouched
    motor cortex` pinned in `test_item14_silence_cost.py`); `test_output_percept_pyramid.py`
    is restated to vary the answer at fixed wanted text.
11. **The rename.** Alec: "please stop saying "look", use "attend"." `Looks`, `AttendBuffer`,
    `SentenceAttends.py`, `ATTEND_OPERATORS`, `STMAttendHistory`, `test_open_attend.py` and the docs.
    Its own commit, after the joint 1.3 + 1.25 operator/memory work, since it touches every file.
12. **The audit's findings** (`doc/plans/2026-12-08-intrusive-logic-audit.md`): `allowContradiction=1`
    default is done (2026-12-08); the remaining three answered questions (`raiseCount`,
    `FragmentRead` self-targets, `rulesAvailable`) and the "ten to remove first" are folded into
    the joint Item 1.3 + 1.25 pass.
13. Everything still open in §4 below (the spec's 3.6 lessons and 3.7 measures, the loop for
    non-sentence input, the remaining §4.1 legacy items). Note that §0.4 items 1–9 are
    sequenced with the joint Item 1.3 + 1.25 operator/memory pass.

Item 1.3's own list is in `todo.md` under "1.3."; item 1.4 added one line there on
2026-12-08.

### 0.5 State of the tests

No whole-suite run has been made on the current `main`. The last one, of `1c9f4dffc9`
(before §0.2), had 171 failed and 53 errors; its per-file list is the first bullet of Open
issues. 52 of those failures are artefacts of running from an exported tree. Known and still
failing in the files this work touches: `test_item14_text_and_intensity::test_output_intensity`
(zero intensity), two in `test_output_percept_pyramid.py`, three `test_doc_links` cases.

### 0.6 How review works

Push to a branch named for the item (`item1-3`, `item1-4`) or to `main` as Alec directs, and
say which commits are for review. A review reads the diff against Alec's quoted words, runs
the tests the change names plus the neighbouring files, and reports findings ranked by
severity with file and line. House rules a review holds to: no code in `bin/` forces an
operator (only test fixtures do); a removed design leaves no code, setting, alias or test
behind; no skip or xfail added, no fixed seed, no loosened tolerance; every citation in a doc
checked against its source; Alec's words quoted verbatim and readings labelled as readings.

## 1. What item 1.4 is, and where it lives

Item 1.4 is the single-stage grammar: one loop of rounds for a sentence, one menu of every
operator scored by one chooser, held back only by what each operator needs, ending only by
`done`. The spec is `doc/plans/2026-12-03-item1-4-single-stage-grammar.md` (its 3.6 lists the
lessons, 3.7 the measures). The operators and their tests are tabled in `doc/ModelLoop.md`
("Grammar and runtime names", "Preorder execution contract", "System1 Operations").

The work is in the BasicModel checkout `/Users/arogers/github/claude/basicmodel` (a submodule of
WikiOracle), on `main` directly. Significant item 1.4 fixes are committed and pushed to `main`;
there is no item 1.4 branch any more. Items 1.2, 1.3 and 1.35 have been merged into `main`
several times (`git log --oneline --merges -20`); each tests its own integration.

To run one test file (from `todo.md`, "Open issues"):
`OMP_NUM_THREADS=2 BASICMODEL_DEVICE=cpu PYTHONPATH=bin:test:.. .venv/bin/python -m pytest -q --tb=short test/<file>.py`.
Whole-suite runs go to ArborStudio on an exported tree. The taught cut is shared across
workers by content hash (`67bea2641b`).

The loop as it stands at `0587300e6d`:

- Operators of the loop (`bin/Language.py`, `LanguageSpace`): `ATTEND_OPERATORS` = `attend`,
  `done`; `TREE_OPERATORS` = `next`, `act`, `dequeue`, `imagine` and the field operators
  `think`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`; `ENQUEUE_OPERATOR` =
  `enqueue`; the compose rules of the grammar (among them `symbolize` and `interpret`, which
  stay uncompiled until `done`); the sixteen delimiters. `attend` fills the attended buffer,
  `enqueue` puts what it holds on the STM tree, `dequeue` takes the oldest entry into the output
  buffer, `act` emits that buffer, `imagine` lights the attended buffer from the root and leaves
  the tree as it was. There is no `retain`, `drop`, `push`, `pop` or motor queue
  (`572b84e38b`; `test_item14_tree_operators::test_the_loop_holds_no_retain_drop_or_push`).
- STM: a vine of eight entries (`stmCapacity` 8, `data/model.xml`), held in a pool of places
  that is never smaller than `2 * stmCapacity` (`STMChunks.nodes`; `data/model.xml` sets
  `stmNodes` 512).
- Costs: C(O) is charged on the answer's length (`Language.answer_length_cost`, `minimalWFF` a
  number k, 0 by default); no operator pays a flat charge (`f08eb04354`); an illegal operator
  always pays a quarter of `operatorCost` (`Language.illegal_operator_cost`, `875769e925`,
  `test_learned_legality::test_an_illegal_operator_is_charged_whatever_minimal_wff_is`); a path
  that takes no operator pays MAX_N (`WholePaths.not_trying`). `learnedLegality` is true and
  `attentionBudget` 64 by default.

## 2. What is built (key commits and tests)

| What | Commits | Tests |
|---|---|---|
| STM is one rooted tree; the vine of eight | `2f21fdef62` | `test_item14_stm_tree` |
| One menu, one chooser, the needs | `e346a40367` | `test_item14_one_menu` |
| The tree computed at once; prefix (preorder) read | `87ecec44ae`, `a5f47b11e0` | `test_item14_tree_evaluation`, `test_item14_tree_read` |
| `Looks.step` gone; the loop is the only path of a sentence | `93748fe129` | `test_item14_loop_takes_rules::test_a_model_without_native_support_reads_through_the_one_loop` |
| The loop takes the compose rules | `5804466df9` | `test_item14_loop_takes_rules` |
| `attentionBudget` 0 chooses no operation; no arrival outside the loop | `dfac023728` | `test_math_chain::test_the_ordinary_vp_composes_by_supplied_looks_that_are_charged` |
| No composition outside the loop | `325ed0c971` | `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken` |
| Program by column position removed | `c882d847f2` | `test_stm_parse` |
| Trace columns are the loop's rounds; the three rounds a word and the closing slots gone; `rounds_left` is the row's turns left | `83c0b850c2` | `test_item14_loop_takes_rules`, `test_item14_one_step`, `test_sentence_journal` |
| `done` forced at a row's last action | `a23c0c60aa` | `test_item14_loop_takes_rules::test_done_is_the_one_end_of_a_rows_rounds` |
| The unscheduled look round removed | `0fdd102b7c` | `test_item14_unit_delay` |
| A look writes nothing to STM; the unit reaches the tree only by a chosen operator (then `push`, now `enqueue`) | `34cc7be4af`, `572b84e38b` | `test_item14_single_output::test_i_…`, `test_j_…`, `test_k_…` |
| `act`, `next` taken by a round; `interpret` uncompiled until `done` | `d45277f9f7` | `test_item14_interpret_uncompiled`, `test_item14_tree_operators` |
| `interpret(symbolize(X))`; no `name` | `f6afb29dac` | `test_item14_symbolize` |
| Tree operators run where named or opened by age | `b8bbee87f8` | `test_item14_tree_operators` |
| `enqueue`, `dequeue`; no motor queue | `572b84e38b` | `test_item14_tree_operators` |
| `imagine` | `c5ee97f51a` | `test_item14_tree_operators::test_imagine_is_the_way_back_from_the_root_to_every_basic_percept` |
| Speech requires an `act` emission | `a6802ab33b` | `test_item14_tree_operators::test_reading_a_known_word_cannot_speak_without_act` |
| Learned legality; illegal operators pay | `166021c0db`, `875769e925` | `test_learned_legality` |
| The answer's error times MAX_N in a path's cost; C(O) on the answer's length | `eab9cfa80b`, `f08eb04354` | `test_item14_not_trying`, `test_item18_operator_cost` |
| One percept bank for text and image occurrences; fixation in the common table; numeric opening on the same space | `432276c9fa`, `0ef5694acf`, `c7eea0514e` | `test_item12_optimization::test_step5_unified_percept_bank_holds_text_and_scene`, `test_item18_places::test_numeric_opening_is_available_to_the_ordinary_fixation_reader` |

## 3. Closed since the earlier version (done or superseded)

| Earlier "left" item | Status | Evidence |
|---|---|---|
| The `attentionBudget` 0 control under the one loop (and question 7 for Alec) | Done | Alec ruled every operation counts against the budget (§5); `ModelAttention.stage_input` opens no walk at 0 (`dfac023728`); the zero-budget test became `test_math_chain::test_the_ordinary_vp_composes_by_supplied_looks_that_are_charged`. |
| The three rounds inside an arrival and the per-word slots | Done | `83c0b850c2`, `325ed0c971`; `word_rounds`, `closing_rounds`, `_stm_word_rounds`, `closing_budget`, `closing_width` no longer occur under `bin/`. One reader is left: see 4.1. |
| `rounds_left` as turns left | Done | `budget_code(…, rounds_left, …)` in `bin/Language.py`; `packed_round(…, turns_left, …)` in `bin/Models.py` (`83c0b850c2`). The deadline and `stranded` compare turns left with 1, a decision without a ruling (see 4.8). |
| Unused branches of `Looks._read_round` / `_step_round` (`scheduled is None`) | Done | `0fdd102b7c`; `scheduled is None` no longer occurs in `bin/SentenceAttends.py`. |
| `arrival()`'s branch by word number | Done | Removed with the `loop` flag of `word_step` and `packed_arrival` (`dfac023728`); `word_step` takes `taken`/`legal` and no word number path. |
| Python `step()` path, `Looks._advance_round`, `_arrive` | Done | `93748fe129`; none of the three occurs under `bin/`. |
| The pipeline outside sentence transactions takes no round | Done | `325ed0c971`; `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken`. Not the end state: see 4.4. |
| Spec step 4 (iii) decisions 1 to 3 (offer narrower; `done` at the close; slots at the close) | Done; 3 superseded | 1 and 2 ruled (§5). 3 is moot: the slots went with `83c0b850c2`. |
| A path pays one `operatorCost` a round; `done` charged as an operator; the forced `done` of a row out of turns charged like a chosen one | Superseded | `f08eb04354` removed every flat charge on an operator; C(O) is on the answer's length. |
| The forced `output` with an extra cost; `output` as a pop; `drop()` | Superseded | `output` is `act`, which emits only what `dequeue` put in the output buffer, and nothing is said unless `act` is chosen (`a6802ab33b`, `572b84e38b`; ruling in §5). `drop` was removed by `572b84e38b`. |
| `push()` / `interpret()` plan, steps 1 to 6 | Done or superseded | Steps 1, 2, 3, 6 built (`e1d3a135f2`, `34cc7be4af`); `push` renamed `enqueue` (`572b84e38b`). Step 4 (an open seat; `interpret` before its `push`) was withdrawn by Alec (plan section 5b). Step 5 became `interpret` uncompiled until `done` (`d45277f9f7`) and `interpret(symbolize(X))` (`f6afb29dac`). Steps 7 and 8 are open (4.6). |
| `LOOK` chunk, `interpretBias`, `choose_interpret`, the fork's interpret departure | Done (removed) | `34cc7be4af`; none occurs under `bin/`. `test_loop_of_looks::test_10_…` went with it. |
| The trial-store `OverflowError: all constructed sentence trials are still retained` | Done | `7b67a5ee99` releases the trials of a row that closes with no clause or location (`test_item20_round5_memory`). |
| The compiled sentence regions lost to the one loop | Moved to item 1.2 | `todo.md`, item 1.2 step 2; `doc/plans/handoff/2026-12-04-item1-2-from-item1-4.md`. |
| Host reads after the loop (`.tolist()` in `Looks.run`, the thought episode) | Moved to item 1.2 | Item 1.2 step 2 (a sentence graph with no host read). One `.tolist()` after the loop remains in `bin/SentenceAttends.py` (`Looks.run`). |

## 4. What is left, in the recommended order

Defects in the STM, MTM and LTM code are catalogued and deferred, not fixed now: a refactoring
of the memories and MTM is underway in another session (see §6). The failing tests are
catalogued in `todo.md`, "Open issues"; they are not copied here.

**4.1 Small legacy left by the removals.** Open.
- **Closed in the 2026-12-08 cleanup pass:** deleted unused `OccurrenceCredit.observe`
  (`bin/LookForecast.py`), renamed `test_j`/`test_k` in `test_item14_single_output.py` from
  `push` to `enqueue`, fixed `test_doc_links.py` + benchmark links (101/101 clean), fixed
  `compose.silence` and `word_activity` zero-evidence fallback (`test_item14_text_and_intensity.py`
  5/5 passing), and updated `doc/ModelLoop.md` for `think()` removing its STM entry.
- Still open: `_peer_stage_c` (`bin/Models.py`) still reads a word's rounds as trace columns
  `3 * p + 0..2`, the layout `83c0b850c2` removed. It belongs to `_run_peer_word_pipeline`,
  one of the word carriers that take no loop. Whether those carriers go is question 2 of
  `doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md`; until then the code reads
  columns that no longer mean a word's rounds.
- Still open: the docstring of `test_item14_loop_takes_rules::test_outside_a_sentence_no_compose_rule_is_taken`
  says the closing sweep that once ran outside a sentence is gone; `_stm_reduce_to_single_S`
  still exists (`bin/Models.py`) but takes no rule. Correct it when step 1 of the non-sentence
  plan changes that test.

**4.2 The lessons of spec 3.6, starting with single-word echo.** Open. This is the measure of
the trial and answers the earlier question "what teaches `done` to an untaught model". On a
fresh `data/Basic.xml`, single-word echo scored 0/19 before and after practice, every answer
empty (`todo.md`, item 0.5, "Procedural Teacher and Assessment"; resume there: trace whether
the student selects `dequeue` and `act` on the practiced forms). The grammar-free echo cells do
not converge either (`todo.md`, Open issues). Untaught choosers under learned legality take no
look or never close (`todo.md`, Open issues, "An untaught chooser under learned legality").
Then lessons 2 to 5 of spec 3.6 and the measures of 3.7, written to `doc/benchmarks/`
(ignored by `.gitignore`, so the benchmark files stay local).

**4.3 The operator write test for the loop's own operators.** Open (partial).
`test/test_item14_operator_writes.py` runs every compose rule's kernel and its application and
checks each operator against its declaration (`Language.STORES`, `LanguageSpace.writes`). Not
run one by one against a snapshot of every store: `attend`, `enqueue`, `dequeue`, `act`,
`next`, `imagine`, the field operators, `done` and the thought operators. The snapshot covers
STM, LTM and the discourse, so build it after the memories refactor is integrated (§6).

**4.4 The one loop for an input that is not a sentence of words.** Open; approved to build by
Alec (§5), plan written, its questions unanswered. Plan:
`doc/plans/2026-12-05-item1-4-loop-for-non-sentence-input.md` (steps in section 4, eleven
questions in section 5). As built: a sentence run exists only where the grammar is per-word
and the language space has an operation layer (`_sentence_run`, `bin/Models.py`); the
grammar-free reader still takes its own looks (`ReadingMemory._memory_looks`); the numeric stem
opens outside the loop. `data/Animus.xml` exists (`ee3cee7bc9`, order zero only,
`test_item13_personalities`) but reads with `complete.grammar`, so it is not the menu of
`attend`, `act` and `done` with no reducing operator that Alec's line asks for. The earlier
question "a model with no operation layer has no chooser" is the plan's question 3. The plan
predates `enqueue`/`dequeue`/`act` and the removal of the `LOOK` chunk; reread its sections 3
and 4 against §1 above before building.

**4.5 A look that lands on what is not text.** Open (partial); plan written, questions
unanswered. Plan: `doc/plans/2026-12-05-item1-4-look-on-non-text.md`. Built since: one bank of
every occurrence, text and image (`PerceptBank`, `image_offset`, `432276c9fa`), a fixation in
the common occurrence table (`fixation_aperture`, `0ef5694acf`), the numeric opening on the
same space (`c7eea0514e`). Not built: a window that is a region of the three axes (a bank
span is still one interval `[lo, hi)`, `extent_members` in `bin/BasicPercepts.py`); a look
that takes a non-text unit (a focused look's choices are restricted to eligible words,
`todo.md` item 1.3 "One path of attention"); what `enqueue` puts on the tree for such a unit.
The plan's steps 4 and 7 name the `LOOK` chunk and `push()`, both gone; restate them first.
Alec's prerequisite on `.where` (§5) governs the order.

**4.6 The compose round's bookkeeping, and operators that take no operands.** Open; meets item
1.3. Earlier items 3 and 4, and steps 7 and 8 of the push/interpret plan.
- The operand-free call (`GrammarLayer.in_place`, `bin/OperatorStores.py`) exists and is tested
  (`test_item14_operator_writes::test_an_operator_with_no_operands_…`), but nothing under `bin/`
  opens `OperatorStores`, so no production round uses it.
- Still written by a compose round: the clause scope (`bin/ClauseScope.py`), the chunk journal
  (`bin/ChunkJournal.py`), the parse pairs (`bin/STMParse.py`), the occupation
  (`bin/GenerateOccupation.py`), the provenance of wholes, the reading trace
  (`_choice_rule_ids`). Each is to go with a test that its purpose is met from STM, MTM, LTM
  or a space. Those that move into STM or MTM (the chunk journal's identities to MTM, the
  unary history read from the tree) wait for the memories refactor (§6).
- Operator-first placement of the derivation rules (plan step 7) and nothing computed in the
  loop (step 8): undetermined. Item 1.3 built pending applications (`8b7e45079c`,
  `297336ca20`: a pending operator is applied to its addressed operand on the next round);
  whether that already meets Alec's in-order rulings for binary rules cannot be settled by
  reading. It would be settled by reading the `complete.grammar` pending rules against
  `STMChunks.prefix` on a supplied subject-verb-object reading.

**4.7 Generate's choices and the thought episode as rounds of the loop.** Open. Earlier items
5 to 7.
- `dequeue` and `act` now emit from inside the loop, but where `answer_synthesis` is on,
  `WholePaths.output` still makes an answer after the loop through `reverseOutput`, and the
  generate walk (`Models._output_generate_walk`, `_reconstruction_while_loop`) is still called
  (`_decode_conceptual_sentence`, `_compiled_output_walk`). Decide with Alec whether that
  after-the-loop answer goes now that speech requires `act`.
- The thought episode is still on the host: `QueryWorkBudget` (`bin/QueryWork.py`) counts
  `_spent` as a Python int; `Thoughts._what_slots` are `collections.deque`; `ThoughtClosing.close`
  runs at the sentence's end. Not started.

**4.8 Decisions made without a ruling, still to confirm with Alec.** Open.
- `stranded` and the closing's deadline compare the row's turns left with 1
  (`OperationSelectionLayer.forward` and `rule_legality`, `bin/Language.py`).
- `LanguageSpace.decoder_eligibility` counts no progress where the parent is one terminal code
  and both children are the same stored code (the earlier question 1).
- `reverseReconstruct` (`bin/Models.py`) decodes nothing under aligned binding with no
  conceptual field open, and so scores no reverse loss there (the earlier question 2; the skip
  is still in the code).
- `bind` reads the concepts the words resolve to, not the symbols lit at the moment (the
  earlier question 3).
- Certificate (c): whether a write counts inside the signature only on the `_argout` concepts
  or also on their members (the earlier question 4). `todo.md`, Open issues, "Item 1.7 symbol
  certificates", still lists `test_cert_c_…` as failing.
- The operator ages in `data/lessons/age-chart.json` that the earlier session drafted. Not
  determined whether they were reviewed; Alec's word on ages is in §5.

**4.9 Not determined by reading.**
- About 7.8 MiB a look kept in `SparsePiLDU.w` index rebuilds (the earlier question 6):
  `SparsePiLDU` still exists (`bin/Layers.py`) and item 1.35 replaced the first Pi with
  `SparsePositivePi` (`e10ce762c3`). Settled by measuring the allocation of one look on
  `data/BasicModel.xml`; it may be item 1.2's (memory) or 1.35's (the matrix).

**4.10 Known failures not yet under `todo.md` "Open issues".** By Alec's rule (2026-12-07)
these belong there; listed here only until they are moved.
- `test_item12_optimization::test_step4_cross_brick_memory_carries_across_successive_bricks`
  passes or fails from run to run (one situation reference where two are expected).
- `test_item14_not_trying::test_e_the_gradient_reaches_the_compose_chooser_and_lowers_done`
  fails about three runs in eight (margin about 6e-6).
- Training `data/BasicModel.xml` on the math corpus stopped at the fourth brick with "more
  things present at a look than architecture.candidateThings" (`bin/CandidateGrowth.py`).
  Not rechecked since 2026-12-05.
- `RuntimeError: identity map requires finite coordinates in [0, 1]` (`bin/Layers.py`, from
  `Language._stacked_reduced`), seen once in a probe on 2026-12-05. Not traced.

## 5. Alec's decisions that govern the remaining work

Quoted as they stand in the earlier version of this file or in `todo.md`.

- On the offer: "Restricting the grammar to only possible choices is fine."
- On `done`: "When the thinking process is through, it should call done(). Forcing that should
  happen at the last action of a sentence, since otherwise it would be cheaper not to call it
  (with the operation penalty)."
- On turns left: "Turns left sounds useful in its decision"
- On legacy and tests: "The three-rounds stuff is removed, dont preserve its legacy." and "we
  are test-heavy at this point."
- On one flat menu: "The mental operations are basically flat in the sense that any can be
  chose, but based on the needs/offers that rule some possibilities out explicitly, only some
  can be chosen."
- On unsuccessful operations: "if the chooser can choose an unsuccessful operation, it needs to
  see the penalty for doing so, otherwise it won't learn."
- On illegal operators (`todo.md`): "Illegal operator cost has to be turned on, becuase we allow
  illegal operators" and "we allow breaking the law, and charge it in proportion to its cost on
  society".
- On C(O) (`todo.md`): "It should probably be an increasing cost, so a dozen words for an answer
  costs nothing, but longer answers are increasingly penalized"; "a little air time is OK."; "I
  think there can be a slight penalty for act(), but it obviously has to be small compared to an
  output error."
- On `act` (`todo.md`): "Yes, if act() is not voluntary chosen, no action happens."
- On the attended buffer: "Let's be clear; attend() brings in about 100 percepts, that are
  available as input to the chooser (and push() also). So that's a buffer that gets replaced
  with every look, and it's a subset of the input (for most inputs when part/whole space is
  large)."
- On repeated unaries and the order of learning: "Babies babble. Repeated unaries are part of
  the learning process. We expect longer training, and gradual introduction of the grammar (
  negation and ask are not important until we have a basic understanding). Please store the
  order in which operations are learned with the Assessment tool. Tests are allowed to bypass
  that order if they wish to test specified operators as a unit test instead of child
  development."
- On ages: "As to what age something happens at, that is not my decision, that comes from
  studies of infant behavior."
- On Animus and the loop outside a sentence: "So animus in particular? I've watched animus, he
  looks all around even if he isn't thinking, so he must have an attention loop also (even if he
  doesn't use language)." and "it has an opportunity to think and act, even if that is
  nonverbal. But 'words arriving' doesn't happen; attention is directed via some conceptual
  activation, and the attention dictates what animus sees (please remember animus is just a name
  for animal cognition, it's ok if we don't have that model fully written yet)." The order of
  4.4 and 4.5 was approved with "Sounds great, please code it up."
- On the line between Animus and Basic: "Lets make that the case. The real line is symbols, not
  recursion, and those are necessary for language."
- On output and `.where`: "One is that multiple actions on the intensity output paint one stroke
  at a time, over the existing surface. So the error function grades all of them together." and
  "The other is that Attend can look over both text and intensity (they have a .where in 3-space
  on the x or z axes). As a result of that comprehension, both reconstruction and output should
  use the .where to determine where the reconstruction or output is going. This is a
  prerequisite for the first."
- On the inner stores (`todo.md`): "Percepts and symbols placed on Z axis, input text on X. STM
  is illumination of that space, so does not need a seperate representation. Memories are
  content addressible (MTM is a cache for LTM) and LTM is .when addressible also, so I think
  neither need an explicit .where , let me know if that breaks any queries."
- On `imagine` and parthood (`todo.md`): "Imagine should not need to know, it should only
  project" and "what we need is to enable the infrastructure to answer parthood questions.
  Imagination, intersection, and union, should produce a field that will enable the model to
  read those answers as presences on input".
- On operators item 1.3 owes (`todo.md`): "they stay with item 1.3" and "Please make sure
  visualize is built, along with all other operators, and that testpoints are added for each.
  that is 1.3 work."

## 6. Work that is not item 1.4's

- **The memories and MTM.** Alec, 2026-12-08, as relayed to this session (not yet in
  `todo.md`): "a refactoring of the memories and MTM is underway, and schedule defects in that
  stack to be spot checked after integration with that large refactor". So defects in the STM,
  MTM and LTM code (for example `todo.md` Open issues, cause C "STM size", and
  `test_event_storage.py`) are catalogued and deferred, then spot checked after that refactor
  is integrated. `todo.md` item 1.2, "Stage 2 architectural simplification", plans STM as a
  flat tensor of M0s and M1s.
- **The `isPart` replacement** (reading a parthood judgment from the attended buffer after
  `imagine`): Gemini's to build, as recorded in `todo.md` by `91b01a85b0`. The entry was
  rewritten by `0059652b0b`, which drops the attribution and records that an unscripted chooser
  spent every round on `think` (`test/test_item135_parthood_loop.py`) and that whether to guide
  the chooser or reintroduce `isPart()` is Alec's decision. See `todo.md`, Open issues, cause A.
- **Undeclared operators** such as `visualize` and every operator of `doc/ModelLoop.md` with
  its testpoint stay with item 1.3 (`todo.md`, item 1.3).
- **Speed, compiled regions and host reads** are item 1.2's (`todo.md`, item 1.2).
- **The failing-test catalogue** is `todo.md`, "Open issues" (the tables by cause A to Z, the
  tests that vary between runs, and the entries after them).
