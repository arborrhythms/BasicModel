# One loop for reading, thinking and writing: map and staged plan (2026-12-08)

The spec is in `todo.md` under "## Open issues", in the entry "`act`, `think`, `dequeue` rebuilt as ruled; what is left of the answer path". It quotes Alec's rulings. A later ruling (2026-12-08) is folded in here: "for simplicity, we might list the operators allowed in compose/think/generate, but they should not be run in separate loops, and they should exist as children of the same XML parent." The three lists are therefore kept as lists. Where an operator has both a `.forward` and a `.thought` rule, the two stay separate rules unless the code shows they are identical, and part 2 shows that for most such operators they are not.

Every file:line below was opened at `main` `761bce1e74` (working tree). "Inferred" marks a claim that was reasoned from the code and not read directly. No test suite was run.

## 0. Rule counts, corrected

The counts in the todo entry (51 `.forward`, 23 `.thought`, 41 `.reverse`) are raw text matches in `data/complete.grammar`. They include rules that are commented out (`§27.1`, "Retired"). The rules that load are these:

| Family | Under `<Symbolic>` | Under `<PartSpace>` | Total |
|---|---|---|---|
| `.forward` | 30 (`<compose>`, :95-224; `intersection` and `union` appear twice, once as a field-operand form and once as an `stm="field"` form) | 4 (`<Synthesize>`, :67-75) | 34 |
| `.thought` | 17 (`<thought>`, :229-254) | 0 | 17 |
| `.reverse` | 20 (`<generate>`, :256-305) | 3, plus `synthesize.analyze` (`<Analyze>`, :76-81) | 23 + 1 |

`<PartSpace>` rules go to the separate `ps_rules_*` tables (`bin/Language.py:907-913`) and never reach the round menu. This plan leaves them alone; see question Q6.

## 1. The round menu today

**Names and flags.** `LanguageSpace._configure_rule_availability` (`bin/Language.py:12155-12253`) builds `rule_names`, one name per operator (:12193-12199). The list is built in this order:
1. the method names of the compose binary, compose unary, generate binary and generate unary rules;
2. `attend`, `done`, `interpret`;
3. each thought `semantic_id`;
4. `TREE_OPERATORS`, `enqueue`, the delimiters, `generate_operators`, and the fragments.

`dict.fromkeys` merges duplicate names, so `part.forward`, `part.thought` and `part.reverse` share one running flag, `rule_available[i]` (:12215-12216). `runs(name)` (:12576-12579) is a view of that flag. `available_rules(label)` (:12610-12614) selects the flags of one of the four rule lists.

The starting flags come from `SymbolSpace.language.rulesAvailable`, which is `* -done` in `data/model.xml:640`. `make_available` (:12539-12545) raises a flag later, and the age chart does this (`bin/Assessment.py:648-655`, `data/lessons/age-chart.json`). Because the flag is shared, opening `part` at age 2.5 (age-chart.json:12) opens all three of its faces.

**Operator tuples** (`bin/Language.py:12133-12153`):
- `ATTEND_OPERATORS = ('attend','done')`
- `FIELD_OPERATORS` (`think`, `conceptualize`, `visualize`, `parts`, `wholes`, `cognize`)
- `TREE_OPERATORS = ('next','act','dequeue','imagine',*FIELD)`
- `ENQUEUE_OPERATOR = 'enqueue'`

The code has no `LOOP_*` tuple. The only `LOOP_` name is `OperationSelectionLayer.LOOP_CONTEXT_DIM = 6` (:6852). `tree_available` (:12222-12223) is a second flag vector for the tree operators.

**The chooser.** There is one `OperationSelectionLayer` (:6851). Its `chooser` table has `r_reduce + r_apply + 6 + K` rows (:6919-6922). `_configure_menu` (:12255-12380) maps every name to a table row (:12360-12375):
- compose rules keep their own rows;
- a name that only the generate walk has takes the row of its first walk choice (:12372-12373);
- every other name gets a row of its own.

It then calls `configure_menu` (:6953-6978) with these column groups: look columns, `rule_columns` (compose binary, then compose unary, :12378), `push_column`, `tree_columns`, and `generate_rows`. Reverse rules have rows (`_generate_rows`), but those rows are scored only by `generate_logits` (:7022-7030), never by the round.

**A round's choice.** `choose_look` (:7303-7441) scores the whole menu on one read, `key`. That read is the tree read (`tree_read`/`_read_tree`, :6980-7009: the value at the end of the vine plus the mean of the held nodes), plus `delimiter_context`, plus `loop_context_proj(loop_context)` (:7375-7378). It then concatenates these blocks in order:

`[attend, done, fragments] [compose rules] [enqueue] [tree operators]`

It masks illegal actions, falls back to `done` when nothing is legal (:7418-7422), and draws through `select_logits` (:7427). Decoding (:7431-7441) treats any action between `looks` and `pushes` as a rule, with `rule < r_reduce` binary and the rest unary.

The six features of `loop_context` are built in `bin/SentenceAttends.py:1589-1596`: words left, unit pending, room, normalised depth, depth ≥ 2, rooted. Legality is computed in `_choose_round` (:1529-1622):
- `push_open` (:1567);
- `tree_open`: every tree operator needs a root, and `conceptualize` needs percepts (:1572-1577);
- rules: with learned legality, from `_static_rule_availability` plus `rule_exec` (needs a pair, or one entry) (:1579-1612); otherwise from `_offered_rules` (:1613-1615).

**The round body.** `_body_step` (`bin/SentenceAttends.py:964-1149`) runs, in order:
1. `enqueue`.
2. The look.
3. The tree operators (:1037-1080): `act` reads the root (`STMChunks.act`), `_generate` paints it (:1049-1057); `imagine` (:1058-1067); the field operators (:1068-1073); `dequeue` of the root for `act`, `think` or `dequeue` (:1077); `next` (:1079).
4. The chosen rule, through `take_round` (:1081-1115). This ends in `STMChunks.apply_choice` (`bin/Memory.py:823-921`).

When the loop is captured, tree operators that are not in `enabled_tree` are skipped (:1049, :1058, :1069, :1076).

**A finding that contradicts the spec.** A forward binary rule reads the two **newest** entries, not the two oldest. `apply_choice` sets `newest, older = STMChunks.at(state), STMChunks.at(state, 1)` (`bin/Memory.py:840`), and `at` counts from the end of the vine (`Memory.py:86-87`). The new node takes the older entry's place (:870-874). The root, the oldest entry, is removed only by `act`, `think` and `dequeue`. See question Q1.

**What it takes to add a family to the round.**
1. Give it menu columns. The reverse rules already have table rows (`_generate_rows`); they need a column block in `configure_menu` and in `choose_look`.
2. Give it legality in `_choose_round`.
3. Give it an action decode in `choose_look`. Today a rule index is split only into binary and unary by `r_reduce`, so a reverse rule needs its own block, or a new `rule_kind`.
4. Give it an executor in `_body_step`.
5. Give it `_operator_needs` and `_operator_writes` entries (:12267-12322). The generate names already carry `NEED_TREE` and `GENERATE_WRITES` (:12282-12283, :12318-12319).
6. Record it in the round history (`STMAttendHistory`, `SentenceAttends.py:1024`).
7. Change optimizer ownership. Today the walk's rows belong to the `output`/`generate_policy` groups (`bin/Models.py:2638-2663`), and that code raises an error unless `compose_policy <= reconstruction` and `generate <= output` (:2657-2658).

## 2. `.thought` rules: where they run and what they touch

**Loading.** `_fill_thought_section` (`bin/Language.py:1274-1289`) puts the thought rules in `thought_rules` only. Its docstring says they "cannot fire during compose/generate".

`_derive_thought_operations` (:1062) joins them to their role-labelled faces and produces `ThoughtOperationSpec`s. `Queries.THOUGHT_EXECUTORS` maps each `semantic_id` to an executor in `bin/ThoughtFaces.py`; for example, `act` is mapped at `bin/Queries.py:1777`. `GrammaticalThoughtRegistry` (`Queries.py:2108`) binds the specs to their executors. It is installed at `bin/Models.py:17889`.

**Execution.** `GrammaticalThoughtRegistry.execute` (`Queries.py:2818`) first calls `context.require_boundary()` (:2827). The operand is a `ConceptualMeaning` of three role rows `[argin1, VP, argin2]` at concept width. Depending on the argument kind, an argument can instead be:
- an LTM description;
- a `('sym', id)` reference;
- a value read again from thought STM (`ThoughtChunks`).

None of these is an entry of the sentence-round STM tree.

The choice of thought is made by `_choose_selected_thought_action` (`Models.py:6115`), which scores with `thought_logits` (`Language.py:7443`), the same chooser table. The episode loop is `run_selected_thought` (`Models.py:6188`). Results go to the following places (inferred from the agent's trace; spot-checked at `AccessibleMind.py:145`):
- `memory.commit_thought`;
- `ThoughtChunks.stage` (thought STM);
- `ThoughtStream.commit`, which writes an LTM idea row;
- `ThoughtClosing`, which replaces the field's meaning.

**Callers that need the thoughts to run after the rounds:**
- `ThoughtClosing.close` (`bin/ThoughtClosing.py:143-170`) runs under `_committed_thought_scope`, from `WholePaths.finish` (`bin/WholePaths.py:381`) and from `think_kept` (:559), which `Models.py:22842` calls after the paths are kept.
- For `act`, `close` takes its operands from MTM occurrences (`ThoughtClosing.py:157-164`).
- `resolveAnswer` (`Models.py:9286`) uses `explicit_output = 'act' in executable_operation_ids` (:9396). When it is true, the answer is `Output.emitted_meanings` (:9436-9441; `bin/Output.py:181-185`).
- `Output.no_thought_rules` (`Output.py:21-27`) switches answers to the echo.

**Operators with both faces.** These eight have both a `.forward` and a `.thought` rule. The forward executor is the compose layer, which acts on an STM entry value. The thought executor is in `ThoughtFaces.py` and acts on a role triple or an LTM handle. The rows below come from the survey agent's trace; the `part` and `act` thought executors were opened (`ThoughtFaces.py:10-18`, :37-43).

| Op | Forward | Thought | Same? |
|---|---|---|---|
| ask | identity pass-through (`AskLayer`) | open slots become a continuation, else an LTM query | no |
| part | returns `right` / `compose_blocks` | `Ops.part(left,right)` residual plus scalar support | no |
| whole | returns `left` | the part executor, arguments swapped | no |
| not | identity, or pole flip on field poles | `negate` on every role, poles swapped, extension node | related, not the same: different operand |
| non | identity, or poles zeroed | all roles zeroed, poles (0,0) | related, not the same |
| bind | binary `torch.where(dummy,left,right)` | unary `ltm.bind_reference` | no: arity differs |
| implies | mean of the two operands | the part executor | no |
| measure | `FieldLogic.reduce(...,'measure')` on poles | `measured_difference` of the evidence pair | same intent; identity of the maths not verified |

None of the eight is the same computation on the same kind of operand. They stay separate rules, as the new ruling allows.

**Thought-only operators:** `query`, `exist`, `is-a`, `has-a`, `define`, `infer`, `inferBackward`, `intuit`, `act`.

## 3. `.reverse` rules in the generate walk

**Entry points.** `Models.generate` (`Models.py:10199`) runs `_compiled_output_walk` → `_output_generate_walk` (:13837). `generate` is called by:
- `reverseOutput` (:10449);
- `_describe_claim` (:7284);
- `SentenceField.sentence_generated` (`bin/SentenceField.py:127`);
- `ExtendedRecall.forest` (`bin/ExtendedRecall.py:67`).

`_decode_conceptual_sentence` (:12921-12933) also calls the walk directly, for **input reconstruction** (`_reconstruct_sentences`, :12943). `MemoryIndex.unfold_idea` (`bin/MemoryIndex.py:69`) calls `inverse_menu` without the walk.

**Operand.** The walk's state is a stack `[B, cap, D]`, padded to STM capacity (`_walk_operand`, :13441-13467). The parent is the top, `stack[ar, depth-1]` (:13949-13950). `D` is the conceptual width, form lanes plus two meaning lanes (`Generative.absolute_residual`, `bin/Generative.py:179-190`). It is inferred, not checked, that this equals the STM `BUFFER` width, `concept_dim` (`Memory.py:2686`).

**How a meaning is split.** There is no separate inverse network. The reverse face resolves to the same host operator as the compose face; the code says "non-owning views: no copied weights" (`Language.py:12086-12087`). `inverse_menu` (`Generative.py:741-813`) calls `reverse_binary_step` for each binary rule (`Language.py:13653`). For an operator with a form/meaning layout, that call is `_bounded_binary_reconstruction` (:13771), which works in four steps:
1. Search the top-K bank codes on each side, giving K² candidate pairs.
2. Recompose each pair with the forward `compose_blocks`.
3. Rank the pairs by residual.
4. Finish the meaning lanes with `op.reverse_blocks` (`bin/Layers.py:3066`).

Unary rules use `generate_unary_step` (`Language.py:14238`). The menu is built under `no_grad` (`Models.py:13972`). Only the chosen inverse is replayed with gradient, by `selected_inverse` (`Generative.py:658`, called at `Models.py:14083`), and its cost comes from `selected_residual` (`Generative.py:290`). The split needs a **bank** of candidate codes (`basis`); `walk_bank` (`Generative.py:406`) builds one for a single root.

**The walk's chooser.** It is not a separate network. It is the same chooser table, read through other rows (`_generate_rows`) and on another read: the walk's node, plus eight features per choice (`generate_logits`, `Language.py:7022-7030`; `generate_policy_logits`, :12691-12700). The pick is `choose_generate` → `structural_argmax` (:12702-12710), which sampling or replay can override (`Models.py:14047-14071`).

Walk-only legality:
- a binary choice needs `depth < N`;
- a unary run is capped at R1 (:14037-14040).

**Terminal.** STOP is the last menu column (`Generative.py:775`). It is gated by `runs('act')` when the grammar declares `<generate><operator>act` (:777-784; `complete.grammar:257`) and by `Models.py:13992-13993`. A binary split writes `left` in the parent's place and `right` above it; `right` becomes the new top (:14124-14128). STOP writes into `emitted` from the end of the slab (:14136-14139), so the words come out in order.

**Text.** `OutputOccurrences.generated` (`bin/OutputOccurrences.py:104`) snaps each emitted vector to a bank row, and `realize` runs `model.reverse`. The walk never writes the motor field. `MotorField` is built only in `SentenceAttends.py` (`_held_field`, :1826-1829) and by `MotorField.silent`.

**Charge.** `answer_pyramid_cost` (`bin/FieldReverse.py:410`) is used only in `_output_target_cost` (`Models.py:10558-10561`), for a text answer that did not come from the single output. Its callers are `score_answer`, the `output` loss at `Models.py:15614`, and `WholePaths.answer_cost`. The single output, which the motor field takes, is charged by `SentenceField.answer_charge` (`Models.py:10552-10557`).

**What can be reused as a round operator on one STM entry:**
- `selected_inverse(language, parent, choice, live, *, basis, basis_valid, ...)` gives a differentiable `(left, right)` for a chosen rule;
- `inverse_menu` gives the residual features of every rule;
- `walk_bank` gives the bank.

**What the STM tree needs: a new `STMChunks.split(state, gate, left, right)`.** This was designed from `Memory.py`; nothing like it exists today. In each gated row it would:
1. Allocate two nodes (`allocate_chunk` returns one node per call, :582-594). The first must be marked held before the second call, or the same node comes back twice.
2. Shift every vine place by +1, as `next` does (:333-334).
3. Write `left` at place 0 and `right` at place 1.
4. Clear the old root, or hang it under the new nodes (`clear`, :550-578).
5. Add 1 to `DEPTH`.

The rows that need room: `DEPTH < cap` (`room`, :171-174). Every field has a fixed shape and every step is a `where` or a scatter, so `torch.while_loop` capture still holds (`SentenceAttends.py:1155`).

**The tree is not reduced** (`Memory.py:73-75`): a node made by a forward rule keeps its two children. So a reverse rule taken on such a node has a second possible answer: expose the stored children, with no search at all. See question Q3.

**Finding: `act` cannot say a split part.** The round's `act` speaks the root's **percepts**. `STMChunks.act` reads `held_percepts`, which are the first-Pi rows that `enqueue` kept (`Memory.py:338-345`, :671-695). `_way_back` reads those rows up to concepts and then takes the concepts down again (`SentenceAttends.py:736-755`). A part made by a reverse rule holds a value but no percepts, so `act` on it paints nothing. Stage 3 makes `act` speak an entry from its value. See question Q4.

## 4. Phase gates in `bin/`

| Gate | Site | What it closes |
|---|---|---|
| Thought rules have no rule id | `Language.py:1274-1289` | thought never on the round's rule columns |
| Round rule columns are compose only | `Language.py:12378`; `choose_look` :7384-7393 | reverse rules never on the round |
| `_assert_query_boundary` / `_assert_queries_outside_sentence` | `Models.py:5751-5758` | thought raises inside a sentence path |
| `_query_sentence_depth` wrapper | `Models.py:185-194` | marks the sentence path |
| `_committed_thought_scope` | `Models.py:5776-5789` | thought only after a completed closing; refuses under compile |
| `ThoughtClosing.close` after `WholePaths.finish`/`think_kept` | `WholePaths.py:381`, :559 | thought runs once, after the rounds |
| `answers_once` | `Language.py:12587-12608`; used at `Models.py:9416`, :10395, :10495 | picks the single output or the walk; false under compile |
| `_answer_operators` | `Language.py:12230-12234` | generate rules and thoughts count as "several outputs" |
| `motor_output_enabled` | `Language.py:12581-12585`; `SentenceAttends.py:1211`, :1826; `Models.py:8836`, :10494, :10499 | motor field only where `act` is open; **false under compile** |
| `emitting_rows` | `Models.py:10365-10382`, :10439-10440 | a thought-level `act` narrows the walk; overrides a silent motor field |
| `generate_operators` / `runs('act')` | `Generative.py:780`; `Models.py:13992`; read at `Language.py:1266-1272` | the walk's terminal |
| walk-only legality | `Models.py:14037-14040` | depth and unary-run caps |
| `rule_available` / `tree_available`, `rulesAvailable`, age-chart `opens` | `Language.py:12215-12223`, :12539; `model.xml:640`; `Assessment.py:648-655` | curriculum flags, one per name, so all faces open together |
| `_pre/_post_delimiter_rules` | `Language.py:12197-12198`, :12466-12474 | old checkpoints' positional order only; not a runtime gate |
| no words left → `done_open`, closing rounds capped by `syntacticOrder` | `SentenceAttends.py:1599-1604`, :849-851 | caps the rounds after the last word |
| the tree is cleared at sentence end | `Models.py:22951-22952`, :24334; `Memory.py:708-710`, :2974 | nothing in STM survives `done` |
| captured loop skips tree operators that are not enabled | `SentenceAttends.py:1049`, :1069, :1076 | compile specialisation |
| `outputInLoop` | `Models.py:2498-2499`; 14 files in `data/` | set and never read in `bin/`; a dead setting |

## 5. What depends on the things to be removed

**`bin/`.** Built from the survey agent's grep; the key lines were re-opened.
- `answer_pyramid_cost`: `FieldReverse.py:410`, `Models.py:10559-10560`.
- `emitted_meanings`: `Output.py:181`, `Models.py:9438-9439`, :10367-10369.
- `act.thought` chain:
  - `complete.grammar:252`
  - `ThoughtFaces.act` (`ThoughtFaces.py:10-18`)
  - `Queries.py:1777`
  - `ThoughtStream.py:123-129`
  - `ThoughtClosing.py:157-164`
  - `AccessibleMind.py:145-148`
- `generate_operators`: `Language.py:653`, :888, :917, :949, :1266-1272, :12183, :12194, :12198, :12233, :12282, :12318; `Generative.py:780`; `Models.py:13992`.
- Callers of the walk: listed in part 3.

**Docs:**
- `doc/ModelLoop.md:124` (`act.thought`)
- `doc/Params.md:88`, :188, :190, :574
- `doc/Language.md:762`, :844, :1309
- `doc/Architecture.md:1039`, :1060, :2793, :3109, :3277, :3412
- `doc/GradientFlow.md:319`, :856
- `doc/AccessibleMind.md:63`

Plans and `doc/DevelopmentHistory.md` are history and are left as they are.

**Tests.** The counts are `def test_` lines in each file, counted here. The judgements were made from the names and from grep, not by reading every test (inferred). "Walk" means the judgement depends on Q2 (does the walk stay for reconstruction and recall?).

| File | Tests | Judgement |
|---|---|---|
| test_output_walk | 27 | the answer-path tests (`answer_materialises…`, `reverseoutput_evaluation…`, `no_declared_rules_only_emits`): delete; the walk mechanics: walk |
| test_item14_silence_cost | 3 | restate on the single output (`answer_charge`); the docstring names `answer_pyramid_cost` |
| test_output_percept_pyramid | 2 | restate by varying the answer (todo) |
| test_item17_word_said_back | 3 | 1 test reads `emitted_meanings`: restate on the motor field |
| test_item14_single_output | 11 | `test_a_generate_rule_alone_cannot_produce_a_spoken_answer`: restate; the other 10 unaffected |
| test_item14_tree_operators | 24 | 2 tests (`full_grammar_returns_the_motor_emission…`, `known_word_cannot_speak_without_act`): restate |
| test_item14_symbolize | 4 | 1 (`there_is_no_name_operator`, reads `generate_operators`): restate |
| test_item135_generate_output | 2 | answer through the walk: delete |
| test_thought_answer_adapters | 5 | answer from thought results: restate or delete in stage 5 |
| test_prepared_answer_boundary | 6 | answer idea prepared for the walk: delete if Q2 removes the answer idea; else walk |
| test_whole_paths | 20 | 3 touch the answer cost: restate |
| test_query_phase_permissions | 15 | asserts thought is masked inside sentence paths: delete the masking tests when stage 7 lands (design removed), restate the rest |
| test_normal_thought_controller | 19 | restate in stage 7 (thought on STM entries) |
| test_grammar_sections | 7 | add the sibling-list test (stage 1); the rest unaffected |
| test_stored_idea_generation 20, test_inverse_work 6, test_final_generation 10, test_review11_contracts 8, test_item20_round2_generation 5, test_generation_selection_backward 7, test_generate_repair 4, test_generation_budget 5, test_decoder_exploration 2, test_echoic_decoder 6, test_generation_catalog 6, test_meaning_kernels 21 (2 tests), test_compile_guard 18 (2 tests), test_output_path_supervised 11 | — | walk |
| about 30 files with one reference each (the agent's list: test_item17_rules_available, test_item18_*, test_item20_round5/6_*, test_joint_objectives, test_operators_round1, test_what_training, test_whole_presence, …) | — | to check in stage 5; most reference `reverseOutput` as the answer path, which stays as the final output step: likely unaffected |

## 6. Interaction with the memories/MTM refactor

These steps touch the memory stack and should be sequenced or coordinated with the refactor:
- **Stage 2** (`STMChunks.split`) and **stage 3** (`STMChunks.act`/`held_percepts`) change `STMChunks` in `bin/Memory.py`.
- **Stage 4** records a new action kind in `STMAttendHistory` (`Memory.py:986`; written at `SentenceAttends.py:1024`). This is a `Memory.py` class outside STMChunks/MTM/LTM.
- **Stage 4** reads `ShortTermMemory` capacity for the bank and room (`Models.py:13448`; `Memory.py:2613`). It reads only; it does not change it.
- **Stage 7** (thought rules on STM entries):
  - the executors read LTM (`ltm.query`, `bind_reference`, `ThoughtFaces.py:21-27`) and MTM occurrences (`ThoughtClosing.py:160-162`);
  - results go to `ThoughtChunks`, and LTM through `ThoughtStream.commit`.
  - It must come **after** the refactor.
- **Q5**, if answered "the tree persists across `done`", would change `ShortTermMemory.soft_reset_rows` (`Memory.py:2974`, :3376). That is outside the four named classes.

Stages 1, 5, 6 and 8 do not touch `bin/Memory.py`.

## 7. Staged plan

Each stage below is meant to be committed on its own, with its tests passing. No stage forces an operator in `bin/`. Fixtures supply forced readings. No stage uses fixed seeds, skip or xfail. Every removal deletes its code, settings and tests; nothing is left as an alias.

**Stage 1: The grammar's three lists under one parent.** Today `<compose>`, `<thought>` and `<generate>` are already siblings under `<Symbolic>` in six of the seven grammar files under `data/`:
- `complete`
- `default`
- `ladder`
- `shamatha`
- `tied_reconstruction_output_benchmark`
- `xor` (which has no `<thought>`)

`data/field.grammar` has a top-level `<compose>` alone (:2-7). The parser reads the lists at `Language.py:904-921` (wrapped) and :938-948 (top-level). The test fixtures `test/fixtures/transitional_pos.grammar` and `test/fixtures/2026-10-25-stm-repair/original-complete.grammar` also hold grammars.

- Change `field.grammar` to put its `<compose>` under `<Symbolic>`. Delete the top-level named-section branch (`Language.py:938-948`).
- Rewrite the docstring of `_fill_thought_section` (:1274-1281) and the comment at `complete.grammar:226-228` as list declarations, not as loops. The comment at :131-137 says thought rules "execute only at a completed boundary"; it is rewritten when stage 7 lands.
- New test `test_grammar_sections.py::test_every_shipped_grammar_lists_its_families_under_one_parent`: for every `data/*.grammar`, the families present are direct children of one element.
- New test `::test_a_family_outside_that_parent_is_refused`: a temporary grammar with `<thought>` nested in `<compose>` fails to load with a named error.
- The legacy flat form (`Language.py:949-951`, `test_legacy_flat_form_still_works`) is a separate decision; this stage does not touch it.

**Stage 2: `STMChunks.split`.** Add `STMChunks.split(state, gate, left, right) -> state` (`bin/Memory.py`), as described in part 3. Memory refactor: see part 6.

New tests in `test/test_stm_split.py`:
- `test_split_leaves_two_entries_in_the_roots_place_first_part_oldest`: `root` then holds `left` and `at(state, DEPTH-2)` holds `right`.
- `test_split_keeps_every_later_entry_in_order`
- `test_split_on_a_full_vine_changes_nothing`
- `test_split_then_dequeue_leaves_the_second_part_as_root`
- `test_split_compiles_in_the_captured_loop`: run under `torch.compile(fullgraph=True)` on random shapes.

**Stage 3: `act` speaks an entry's value.** When the root holds no percepts, `act` takes its value (or `ROWS`/`ACTIVATIONS`, per Q4) down the way back. This touches `SentenceAttends._generate`/`_way_back` (:715-755) and `STMChunks.act` (:338-345).

New tests:
- `test_act_on_an_entry_with_no_percepts_paints_the_motor_field`
- `test_act_on_a_read_leaf_paints_as_before`: the same percepts as the current path on a forced reading.
- `test_act_paints_in_the_order_taken`: two `act`s fill columns 0 and then 1.

**Stage 4: Reverse rules on the round menu.**

Menu and choice:
- Add a `reverse` column block to `configure_menu` and `choose_look` (`Language.py:6953-6978`, :7303-7441). It reuses the `_generate_rows`, scored on the round key; the walk's eight features are not read.
- Add legality in `_choose_round`: rooted, room, and `available_rules('generate_*')`.

Execution in `_body_step`:
- take the bank from `walk_bank`;
- split the root with `selected_inverse` for the chosen rule;
- then `STMChunks.split` for a binary rule, or write the value in place for a unary rule.

Other changes:
- Move the reverse rows from the `output`/`generate_policy` groups to `compose_policy` (`Models.py:2638-2663`).
- Record the action in `STMAttendHistory`.

New tests:
- `test_every_reverse_rule_is_on_the_round_menu`: each live `.reverse` name has a legal column on a rooted row, with learned legality.
- `test_reverse_then_act_twice_speaks_two_parts_in_order`: a forced reading puts a composed entry at the root; the fixture forces `part.reverse` and two `act`s; the motor field's columns are the two parts' readings, first part first.
- `test_reverse_is_taught_by_outcome`: one optimiser step on an answer cost changes the reverse columns' scores, so a gradient reaches the round rows.
- `test_no_reverse_rule_closes_by_phase`: the reverse columns are legal mid-sentence and after the last word alike.

**Stage 5: Remove the answer walk and the thought-level `act`.** This assumes Q2 is answered.

Delete:
- `act.thought` (`complete.grammar:252`), `ThoughtFaces.act`, its descriptor (`Queries.py:1777`), `ThoughtStream.py:123-129` and `ThoughtClosing.py:157-164`;
- `Output.emitted_meanings` and `emitting_rows` (`Models.py:10365-10382`, :10439-10440);
- `explicit_output` (:9396-9445);
- `<generate><operator>act` (`complete.grammar:257`), `_read_generate_operators` and `generate_operators` (every site in part 5), and the STOP gate at `Generative.py:780`;
- `FieldReverse.answer_pyramid_cost` and its branch (`Models.py:10558-10561`);
- the walk branch of `reverseOutput` (:10405-10486), so that the motor branch (:10393-10404) is the one final output step.

Tests: restate and delete per part 5. New tests:
- `test_the_answer_is_what_the_motor_field_holds`
- `test_no_act_means_silence` (Alec: "if act() is not voluntary chosen, no action happens").

**Stage 6: Remove the output phase switches.**
- Delete `answers_once`, `_answer_operators`, and the `outputInLoop` setting (bin, the 14 files in `data/`, `doc/Params.md:190`).
- Make the motor field the answer unconditionally. `motor_output_enabled` goes; `act` closed by its flag simply paints nothing.
- Its `False` under compile (`Language.py:12583-12584`) is a gate, removed with it.

New test: `test_a_compiled_reading_paints_the_motor_field`.

**Stage 7: Thought rules on the round menu, after the memory refactor.**
- Add thought columns (their table rows already exist, `Language.py:12375`).
- Change each executor's operand from a role triple or LTM handle to STM entries: an arity-1 thought uses the oldest entry and leaves its result in place; an arity-2 thought follows Q1.
- Delete the boundary machinery: `_assert_query_boundary`, `_query_sentence_depth`, `_committed_thought_scope`, `_query_boundary_scope`, and `require_boundary` (`Queries.py:156-158`, :2827).
- Delete `ThoughtClosing.close` as a pass after the rounds.
- Split this stage by operator group. Start with `not`, `non` and `measure`, which read nothing from LTM. Then the LTM readers: `ask`, `query`, `exist`, `is-a`, `has-a`, `define`, `bind`, `infer`, `inferBackward`, `intuit`, `implies`, `part`, `whole`.

New tests, for each group:
- `test_<op>_thought_runs_mid_sentence`
- `test_<op>_thought_result_is_an_stm_entry`

Restate or delete in `test_query_phase_permissions.py` and `test_normal_thought_controller.py`.

**Stage 8: Docs.** Update the docs listed in part 5, `doc/ModelLoop.md:30` (`think`), and `data/lessons/age-chart.json:13` (`dequeue` opened without `act`). Use "attend" and "the attended buffer" throughout.

Dependency order: 1 → 2 → 3 → 4 → 5 → 6, then 7 after the refactor, then 8. Stage 1 is independent and can land first.

## 8. Questions only the owner can answer

Each answer changes what gets built.

**Q1. Which entries does a forward rule use?** The code composes the two **newest** entries (`Memory.py:840`). The reading in the todo says the two **oldest**.

Example: after reading "red ball rolls", the vine holds [red, ball, rolls]. Today a binary rule makes (ball rolls); under the reading it would make (red ball). Answering "oldest" changes every forward rule and the reading fixtures.

**Q2. Does the generate walk stay for anything other than answers?** It also makes the input-reconstruction cost (`_decode_conceptual_sentence`, `Models.py:12921-12933`, through `_reconstruct_sentences`), plus recall text (`ExtendedRecall`), claim description (`_describe_claim`) and `SentenceField.sentence_generated`.

Example: the cost "reconstruct the sentence just read" comes from the walk unfolding the read idea. If the walk goes entirely, that objective needs a replacement, such as the reading being reversed by reverse rules and `act` in the loop. If it stays, only its answer use goes, and it keeps its own chooser rows and STOP terminal for reconstruction.

**Q3. On a node the tree built itself, does a reverse rule run the network or give back the children?** The tree is not reduced (`Memory.py:73-75`), so a node made by `part.forward` still has its two children.

Example: after reading "red ball" and composing it, a `part.reverse` on that node could return the two stored entries exactly, with no search. Or it could run the learned inverse search, which may give other parts but is the only route for a value not built in this tree, such as a recalled idea.

**Q4. How is a part made by a reverse rule spoken?** `act` today speaks only percepts kept by `enqueue`.

Example: `part.reverse` splits an answer idea into two values. `act` on the first could:
- snap it to the nearest known word and speak that word's percepts, as the walk's terminal does today (`OutputOccurrences.generated`); or
- take the raw value down the way back unsnapped, which can say a blend no word holds.

**Q5. Does `done` end the reading or the turn?** STM is cleared at sentence end (`Models.py:22951-22952`), and rounds after the last word are capped by `syntacticOrder`.

Example: for "What is this?", a response "Felix." has to be written in the closing rounds of the question, before `done`. The alternative is that the tree survives `done` and the answer is written as a following "sentence" of the same turn, which changes `soft_reset_rows`.

**Q6. Does `<PartSpace>` (`Synthesize`/`Analyze`) join the one parent and the one loop?** Its rules are a separate subsymbolic table that is never on the round menu (`Language.py:907-913`).

Example: `boundary.forward`/`boundary.reverse` chunk bytes into tokens. Under the ruling, should they also be listed under `<Symbolic>`'s parent and offered at every round?

**Q7. Should one flag keep opening all three faces of a name?** Today opening `part` (age 2.5) puts `part.forward`, `part.thought` and `part.reverse` on the menu together.

Example: should a child at 2.5 be able to unfold "red ball" for speech as soon as it can compose it, or should `part.reverse` open later under its own name (which needs one flag per face)?
