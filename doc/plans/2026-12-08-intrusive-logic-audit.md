# Intrusive model logic audit: BasicModel `main` at `3bcf307f35` (2026-12-08)

This audit was read-only. Nothing in the repository was edited, no tests were run, and no state-changing git command was used.

**Method.** I read `doc/ModelLoop.md`, the relevant sections of `doc/Language.md` (127-456) and `doc/Orders.md` §10, `todo.md` (Open issues, Countdown standing rules), `doc/Architecture.md` §"members are admitted by consolidation", `data/model.xml` and `data/complete.grammar`. I then swept `bin/` with grep for the names that usually mark this kind of logic.

- **What I read myself:** `ConceptHierarchy.py` (all), `PartsOfSpeech.py` (all), `TreeRead.py` (100-213), `ReferenceContext.denoted_order`, `Language.py` (6685-6760, 6880-7130, 7300-7440, 7511-7587, 11058-11170, 11960-12000, 12910-12930), `SentenceAttends.py` (1300-1325, 1440-1620), `Spaces.py` (12725-12740, 14760-14790, 16719-16770, 17150-17232), `Interpret.py` (240-250, 586-642), `Places.py` (295-320), `OrderZero.py` (header, read_word), `Consolidation.py` (82-89, 255-300) and `GrammarLessons.py` (1-60). In `Models.py` I read the truth loss at 15850-15880, `_grammar_lesson_objectives`, `_stm_reduce_to_single_S`, the forced-interpretation sites and the sentence-close objectives.
- **What three read-only sub-audits read:** the memory stack and admission paths, the thought/reference/clause logic, and the lexical front end with its supervision paths. I re-read about 35 of their citations against the code. All matched within a line or two, and the line numbers below are the corrected ones.
- **How reachability was judged:** "default" means `data/model.xml` plus `data/complete.grammar`. "Read" means I or a sub-audit followed the call chain. "Inferred" means the call chain was found by grep and not traced from `forward`. The default dataset is `xor` (numeric), so text-only paths are marked "text runs".
- **Which tree the line numbers belong to:** the line numbers are those of the working tree as I read it. Other agents had uncommitted edits in `bin/Language.py`, `bin/Memory.py`, `bin/Models.py` and `bin/SentenceAttends.py` (85 lines added, 78 removed). In those four files, lines can therefore differ from `3bcf307f35` by up to about 10. Every other file matches HEAD.
- **Memory stack:** items in the memory stack being refactored (Memory, MTM, LTM, Consolidation, Episodic, FamiliarTier, PartClosing) are tagged **[memory stack]**.

---

## 1. Ranked findings by category (most intrusive and most reachable first)

### Category 2: Words, concepts, classes and individuals introduced by logic

**2.1 A word is admitted by counting readings, and the code gives it a row, a type and an exemption.** [memory stack: MTM sightings]
- Where:
  - `bin/Spaces.py:17178-17182` (`nominates`): `count = self.mtm.sight(key, reading)` / `if count < self.concept_mint_count: return False`.
  - `bin/Interpret.py:588`: `if not cs.nominates(('form', form) ...): return None`.
  - `bin/Interpret.py:634-640` (`_install_word`): `word = alloc.new_concept()`, `symbol_types...add('word')`, `alloc.singletons.add(word)`, `_declare_concept_row(0, word, ...)`.
  - The device path is `bin/WordConceptPool.py:110-111` (`counts ... >= self.threshold`, where the threshold is `mtm.mint_count`).
- What it decides: on its third distinct reading, a form IS a word. The word gets an order-0 row, the tag `'word'`, and membership of `singletons`, which exempts it from the min-support rule (`Spaces.py:16919`).
- Switch: `conceptMintCount=3` tunes the count. Nothing turns the rule off.
- Default: reachable in text runs (inferred, through `stage_word_pool` when `word_brackets`).
- Confidence **high**. This is literally "artificially introduced by logic". It also contradicts Alec's 2026-12-07 ruling (`doc/Architecture.md:1833`): "MTM is not doing nominations, or either PI or SIGMA".

**2.2 Basic percepts, places, values and things are nominated by count, and each one "brings" its own order-0 concept.** [memory stack: MTM sightings]
- Where:
  - `bin/Places.py:295-302` (`nominate`): `if owner.nominates((kind, percept), owner.reading(b)): bring(owner, percept, kind)`.
  - `bin/Places.py:306-320` (`bring`): `concept = owner.new_concept(order=0)`.
  - `bin/NumericPercepts.py:68`: `nominate(owner, percepts, 'value')`.
  - `bin/NumericPercepts.py:75`: `nominate(owner, things, 'thing')`.
  - `bin/OrderZero.py:6-7`: "A row is admitted only when MTM nominates it, and it brings a concept".
  - `bin/Spaces.py:15370-15389` (`bring_concept`).
- What it decides:
  - Every percept that recurs gets exactly one concept of its own.
  - A "thing" is a run of touching places. That is objecthood by contiguity, a hand-coded rule.
- Switch: none.
- Default: **reachable in the default numeric/xor model** (read: `NumericPercepts` is the numeric stem).
- Confidence **high**. It is the same nomination the 2026-12-07 ruling removes. The 1.4a plan also said "the rule that gives each percept a concept of its own goes".

**2.3 Code creates parts of speech: one class concept per formal argument of every grammar operator, one per operator, and one per thought operation.**
- Where:
  - `bin/Language.py:11977`: `self.parts_of_speech = PartsOfSpeech(formal_arguments(TheGrammar.rules_upward))`.
  - `bin/PartsOfSpeech.py:23-32` (`formal_arguments`, which builds the names `pending_argin1`, `part_argout1` and the rest).
  - `bin/PartsOfSpeech.py:35-41` (`order_reservations`: thought operations at order 0, arguments at 1, operators at 2).
  - `bin/Spaces.py:17160-17226` (`prebuild_formal_arguments`, `prebuild_operator_concepts`, `_prebuild_declared`): `identity = self.new_concept(order=order)` / `symbol_types...update(('concept', 'class', kind))` / `trust.known[row] = True`.
  - `bin/Models.py:17359-17360` reserves the rows.
- What it decides: before any input, the model has a class concept for each argument slot. Members join those classes by kept participation (`PartsOfSpeech.observe_kept` → `ConceptHierarchy.observe_member`).
- Switch: none.
- Default: reachable (read, construction path).
- Confidence **high**. This answers "why are WE creating parts of speech?" directly. The membership is learned, but the categories and their order are created by code.

**2.4 Membership of a class is fixed at exactly one order above its member.**
- Where: `bin/ConceptHierarchy.py:61-62`: `if alloc.order_of(parent) != alloc.order_of(member) + 1: raise ValueError('a class must be one order above its member')`.
- It also tags the parent `'class'` (line 68) and writes a Part constituent plus Sigma weights (lines 70-71).
- What it decides: a structural law about class and member orders. It is the cause of todo decision 2 (a one-layer model cannot keep a clause).
- Switch: none.
- Default: reachable (inferred: every kept close calls `observe_kept`, `Models.py:21303`).
- Confidence **high**. The owner's position is that Sigma and Pi carry order; this is a hand-written order law.

**2.5 An individual is minted after N recurrent mentions, or at once when an identity statement is read.** [memory stack: MTM / FamiliarTier]
- Where:
  - `bin/FamiliarTier.py:976`: `if count < owner.concept_mint_count: continue`.
  - `promote_identity` at 794-806: `cid = alloc.new_concept()` / `alloc.individuals.add(cid)` / `update(('concept', 'object'))`.
  - `define_pending` (around line 868) mints with no count.
  - `bin/PerceptCollections.py:135-143`: `if entry.count < owner.concept_mint_count: return None` ... `new_concept(order=0)` ... `'percept_collection'`.
- What it decides: "is an individual / object", by count or by statement form.
- Switch: none. `attentionPromotion=false` disables only the class-from-field branch (`FamiliarTier.py:995`).
- Default: reachable (inferred).
- Confidence **high**.

**2.6 A class is raised after `raiseCount` distinct equality witnesses. "Distinct" means exactly unequal where/when wires.** [memory stack: PartClosing]
- Where:
  - `bin/PartClosing.py:319`: `for i in range(self.alloc.raise_count - 1):`.
  - `bin/ConceptIndex.py:66-74`: `parent = cs.new_concept()` / `alloc.singletons.add(parent)` / `alloc.raised.add(parent)`.
  - The trigger is chosen by operation name at `bin/PartClosing.py:640-641`: `if ... term.operation in ('equal', 'define'): self.alloc.singletons.add(...)`.
  - Distinctness is decided at `bin/PartClosing.py:256-265` (`_distinct_member`): `return not torch.equal(value[start-WHERE_WIRES:start+4]..., previous[...])`.
- What it decides: Frege abstraction by rule.
- Switch: `raiseCount=3` and `raiseEvidence=0` tune it. Nothing turns it off.
- Default: reachable whenever `define` or equality is concluded (inferred).
- Confidence **medium-high**. This is the documented design of `doc/Orders.md` §10, so the owner wrote it. But it is a class created by a count rule, which his 2026-12-08 remarks now question. **Owner to decide.**

**2.7 Forms become forms by a recurrence count, and phrases are admitted by a count plus a gain greater than zero.**
- Where:
  - `chunkPromotionThreshold=3` → `bin/Spaces.py:10586-10587`, then `FormLinks` and `RadixLayer` promotion (`Spaces.py:10633`, `10673`). `WholeSpace.boundary_recurrence` reuses it (`Spaces.py:20120`).
  - `bin/Spaces.py:13904`: `need = int(getattr(self, "admission_count", 2) or 2)` → `_new_concepts` when `hits >= need` and gain > 0. `admissionCount=2`.
- Switch: the counts tune it. Nothing turns it off.
- Default: text runs (inferred).
- Confidence **medium**. These are evidence statistics, but the fixed count decides that a thing exists.

**2.8 Named concepts are minted frozen, for thought predicates and for "reading".**
- Where:
  - `bin/Spaces.py:17231` (`mint_frozen_concept`: "Mint a HARD-CODED named concept").
  - `bin/Queries.py:2199`: `space.mint_frozen_concept(registry._name(identity))`, one for each thought-operation identity.
  - `bin/Models.py:7094`: `"reading"`, only when the reading desire is set.
- Switch: none.
- Default: the Queries path is reachable (inferred). "reading" is conditional.
- Confidence **medium**. They are operator seats, a near relative of 2.3.

**2.9 Active ideas are promoted to concepts tagged `'object'` above an activity threshold.** [memory stack]
- Where: `bin/MemoryConsolidation.py:102-104`: `symbol = owner.new_concept(order=order)` / `update(('concept','object'))`.
- The threshold is `activityPromotion=0.9`, a code default that is not in model.xml.
- Default: reachable (inferred).
- Confidence **low-medium**. Storing an observation is mechanism; the `'object'` label is imposed.

**2.10 A word's meaning is assigned by co-occurrence count.** [memory stack, adjacent]
- Where: `bin/GroundedSequence.py:67`: `threshold = max(2, owner.concept_mint_count)`, then `owner.interpret.define(word, obj)` when support passes the threshold.
- Default: inferred, through naming lessons.
- Confidence **medium**.

**2.11 The type tags `'word'`, `'object'`, `'class'` and `'percept_collection'` are set at every mint site, and downstream code branches on them.**
- Examples: `FamiliarTier.py:735`, `PartClosing.py:347`, `MereologicalCodes.py:270`.
- Confidence **medium**. They are an imposed ontology.

### Category 3: Forced or scripted choices, and supervision reaching inside

**3.1 Interpretation is forced: every leaf is read to its object, and `symbolize` and `interpret` are never offered to the chooser.**
- Where:
  - `bin/Interpret.py:245`: `mandatory = True` on `InterpretLayer`, which is the class built at `Spaces.py:17528`.
  - `bin/ReferenceContext.py:266-269`: `return self.close_references and getattr(self.interpreter, 'mandatory', True)`.
  - `bin/Language.py:12918-12927`: `symbolizable = (leaf & (not forced) ...)` and `interpretable = ... & (not forced)`.
  - `bin/Models.py:13736`: `interpret_forced = bool(getattr(interpreter, 'mandatory', True))`.
  - Downstream: `Extension.py:449-462` and `Comprehension.py:246` read stored objects for every leaf.
- The trigger: `close_references` is `_component_reading` (`Models.py:8641-8645`), which is true when any rule declares `reference_roles`. `lower_unary` does (`Language.py:3888`, `reference_modes=(('argin1','particular'),)`).
- Switch: none. `mandatory` is a class constant.
- Default: reachable (read through to the trigger).
- Confidence **high**. Two operators of `complete.grammar` are replaced by an unconditional reading. A learnable prior ("instinct") on `symbolize` and `interpret` would fit the owner's ruling.

**3.2 A `not` belief is written automatically when expectation omission exceeds 0.5.**
- Where: `bin/ThoughtClosing.py:125`: `if not bool(confidence > getattr(model, 'expectation_omission_threshold', .5)): return None`. Otherwise `absence()` writes `_producing_operation='not'`.
- It is called from `ThoughtClosing.py:153` on every closed field with no open slots.
- Switch: `expectationOmissionThreshold=0.5`. Nothing turns it off.
- Default: reachable (inferred, through `WholePaths`).
- Confidence **high**. It is a thought the chooser never chose.

**3.3 `infer` with one argument runs `Intuition.pervasion` first, unasked, and pervasion walks Part edges with a yes/no `partOf`.**
- Where:
  - `bin/Intuition.py:251`: `implicit = pervasion(...)`.
  - `bin/Intuition.py:425-428` gates on the predicate being the `part` identity, or a frozen `isPart` taxonomy.
  - `bin/Intuition.py:453`: `if bool(Ops.partOf(whole.amax(-1), value.amax(-1))):`.
- Switch: none.
- Default: reachable (read: `infer` is a live thought).
- Confidence **high**. It breaks two rulings: no operation walks Part edges, and no boolean is handed to the network. Also category 4.

**3.4 An open subject slot is invented, forcing a question at role 0.**
- Where: `bin/ThoughtClosing.py:86-88`: `slots.append(('referent', 0))`.
- Confidence **medium**. Inferred.

**3.5 The grammar lessons put cross-entropy targets on the chooser's compose and generate actions.**
- Where: `bin/GrammarLessons.py:349` (and 329, 357, 362): `errors.error('compose.choice', -probabilities[0, target].clamp_min(1e-30).log(), ...)`. Called from `Models.py:14939`.
- Switch: `grammarLessonWeight=1.0` (on), and `grammarLessons=grammar_wording.json` is set in the default config. The lessons load only for `dataset=="grammar"` (`data.py:757`).
- Default: off (the dataset is xor). On for grammar-lesson configs.
- Confidence **high**. "Supervision cannot reach inside the model." The gold trees also name the retired `preposition`.

**3.6 FragmentRead teaches the fragment chooser and the idea read from the model's own composed path.**
- Where: `bin/FragmentRead.py:307-308`: `kind_error[b].append(-torch.log_softmax(scores, -1)[k])`. Also an MSE at 300-301. Called at every kept close (`Models.py:22861`).
- Switch: none. `rulesAvailable` gates whether fragments run, not whether they are taught.
- Default: reachable (read).
- Confidence **medium**. The target is self-generated (System 2 teaching System 1), not given by a teacher, but it is still a target on an internal choice.

**3.7 Told is-a and has-a statements are written into Sigma and Pi by a hand-written loop, and the trust check is a stub.** [memory stack: Consolidation]
- Where:
  - `bin/Consolidation.py:82-89`: `verified()` → `return True` ("Stub").
  - `bin/Consolidation.py:263-300`: `admitted = cs.implies(...)`, then `loss = F.relu(trust - ratio)` with a manual `sigma.value.data[place].sub_(self._SIGMA_LR * grad_val[place])`, and for is-a `table.admit(cons_row, rel.antecedent, weight=1.0)`.
- Switch: none (`consolidationRepeats=16` bounds the steps).
- Default: reachable (inferred).
- Confidence **medium**. Replay consolidation is **ruled in** by Alec (2026-12-07, `doc/Architecture.md:1823`). The intrusive parts are that the verification is a stub and that the weights are written by a direct parameter edit rather than by training "the all-connected set of admission neurons".

**3.8 DefinitionFold regresses internal rung presence toward witnessed naming evidence.**
- Where: `bin/DefinitionFold.py:183-186`: `teacher[j] = torch.maximum(teacher[j].clone(), value)`.
- Default: inferred.
- Confidence **medium**.

**3.9 Assessment opens operators by age.**
- Where: `bin/Assessment.py:640-656` (`open_assessed_operators` → `language.make_available`), with the `opens` lists in `data/lessons/age-chart.json`.
- Default: with `rulesAvailable="* -done"` it mainly affects `done`, which is closed until the curriculum raises it.
- Confidence **low-medium**. It is a menu mask (curriculum), not a target. Whether `done` should be closed at birth is for the owner.

**3.10 Hooks for a supplied reading order and supplied part targets exist in `bin/`.**
- Where: `bin/AttentionLesson.py:129-139` (`supplied_reading`) and its consumer `SentenceAttends.py:408` / `1644`; `PartLesson.cost` (`AttentionLesson.py:40`).
- Default: no caller in `bin/`; only tests use them.
- Confidence **low**, because unreachable. This matches the standing rule: fixtures may force.

**3.11 Chooser masks still applied when learned legality is on.**
- Where: `bin/Language.py:7389-7423` and `SentenceAttends.py:1571-1606`.
- With `learnedLegality=true`:
  - Rules are offered from the static `rule_available` flags.
  - Closed rows (turn limit) get `done` only: `legal = torch.where(row_open[:, None], legal, done_only)`.
  - Where nothing is legal, `done` is taken (7422).
- The structural `deadline` and `stranded` masks (`rule_legality`, 7534-7583) are used only on the non-learned path (`_rules_open`).
- Confidence **low**. These are compute budgets and flags, not semantic forcing.

### Category 1: Language-specific knowledge in code (English, script, retired named rules)

**1.1 All text input is forced to ASCII.**
- Where: `bin/data.py:2043`: `ascii_values = list(string.encode('ascii', errors='replace'))`. The same encoding appears in `Corpus.py:37`, `Corpus.py:43`, `Spaces.py:9388` and `Models.py:9634`.
- Switch: none.
- Default: every text run (read, through `prepInput` at `Spaces.py:9315`).
- Confidence **high**. No other script can be learned.

**1.2 ASCII letter, digit, space and punctuation classes cut words, and the class names are wired in.**
- Where:
  - `bin/Meronomy.py:44-50`: `_CLASS_NAME = {LETTER: "is-a-letter", ...}` / `_CUT_CLASSES = (WHITESPACE, PUNCT, DIGIT)`.
  - `bin/Meronomy.py:285-286`: `_letter(byte): 65 <= byte <= 90 or 97 <= byte <= 122`.
  - Called unconditionally in `_embed_radix` (`Spaces.py:11368-11373`; `_meronomy_words = True` at 10584).
- Default: text runs that do not use word-major reading (`Spaces.py:11097-11102`). Inferred which branch the default text path takes.
- Confidence **medium-high**.

**1.3 `<Anchors>` in `data/complete.grammar` hard-code the spellings `partOf`, `part-of`, `wholeOf` and similar to choose the part/whole operation and its operand direction.**
- Where:
  - `data/complete.grammar:311-315`.
  - Parsed at `bin/Language.py:930-939` (`surface_anchors[_s.casefold()]`).
  - Applied at `bin/Models.py:12341` (`anchors.get(label.casefold())`) and at `Language.py:13521`.
- Switch: none (delete the block).
- Default: loaded; it acts only when those spellings occur.
- Confidence **high**. Word meaning is assigned by spelling. `casefold` also assumes Latin case.

**1.4 An English sentence splitter with an abbreviation list and capitalisation rules.**
- Where: `bin/util.py:331-341`: `_PARSE_SENTENCE_END_RE = re.compile(r'[.!?]+|\r?\n+')`, `_SENTENCE_ABBREVIATIONS = frozenset({"co", "corp", "dr", ...})`, with case rules at 399-413.
- Default: `loadShards` (text dataset) and `prepare_corpus.py`.
- Confidence **medium**. It is presentation chunking (data preparation), arguably teaching.

**1.5 An ASCII word regex.**
- Where: `bin/util.py:330`: `_PARSE_WORD_RE = re.compile(r'[a-zA-Z]+|[0-9]|[^a-zA-Z0-9\s]|\s')`.
- Used by `lex='words'` (`Spaces.py:4821`) and by the assessors (`Assessment.py:390`, `Assessment.py:398`; `pretrain_reading.py:44`).
- Confidence **low** for the model (the default uses the learned cut) and **medium** for how assessments judge it.

**1.6 English constituent order is hard-coded in answer reading.**
- Where: `bin/ThoughtAnswer.py:24-26`: `# Sentence physical order is NP2, NP1, VP for a ternary row.` / `slots = slots[[2,0,1]]`.
- Default: reachable (read: `bound_view` is called from `Models.py:21523`).
- Confidence **high**. It is also category 4 (an explicit reorder).

**1.7 Retired `change` / `S`-clause semantics still run in production through rule names.**
- Where: `bin/Spaces.py:16757-16759` (inside `_concept_source_order`): `name = ('equal' if right in alloc.singletons and right not in alloc.raised else 'part' if all(tag == SYMBOL ...) else 'change')`, then `return denoted_order(SimpleNamespace(method_name=name), ...)`.
- What it does: any stored relation with a non-symbol reference is classed `change`, and its order is **lowered** by `ReferenceContext.py:124-128`.
- Default: reachable whenever a relation over occurrences is stored (inferred).
- Confidence **high** as residue. Note that Alec's 2026-12-08 answer keeps the S lowering "until M0 includes all orders" (todo Open issue). He should know that it runs here, unnamed by any grammar.

**1.8 `compound(pending, x)` is treated as the retired `change`: a subject-verb event with role 0 as subject.**
- Where: `bin/ClauseRow.py:89-92` (`applied`). Used at:
  - `ReferenceClose.py:2128`: `is_action = role == 0 and (record.get('applied') or record.get('operation') == 'change')`. This writes MTM events. [memory stack]
  - `TimelineRead.py:13`.
  - `ReferenceParticipants.py:50`.
  - `ClauseJournal.py:288-290`.
- Default: reachable (inferred).
- Confidence **medium-high**. It rebuilds a subject/verb event model from rule names.

**1.9 Operators are hard-coded into semantic classes by name.**
- Where: `bin/Extension.py:46-54`: `NARROW = frozenset(('intersection', 'compound', 'marker', 'modifier', 'verb', ...))`, `DETERMINERS`, `CONTENT` (`'change'`, `'isPart'`, `'isEqual'` among them). These decide extension semantics (291-371). `lower` is hand-coded as uniform `1/count` (333-335).
- Default: the live members are reachable (inferred).
- Confidence **medium-high**.

**1.10 Operators are named in the POS flow table, including retired names.**
- Where: `bin/PartsOfSpeech.py:51-61` (`flow_mask`): `if (name in ('change', 'equal', 'part', 'whole', 'implies', 'generic', 'ask', 'assertPart', 'isEqual', 'isPart') or ... clause_form in ('S', 'implies')): return 0`.
- Also `FIXED_OPERATIONS` (10-11) and `CLASS_CONTIGUITY_COSINE = cos(15°)` (12).
- Default: reachable for the live names.
- Confidence **medium**.

**1.11 Named-class tables over grammar rules.**
- Where:
  - `bin/ReferenceParticipants.py:15-60` and `105-115`: `clause = (name in ('change','equal','part','whole') ...)`, with lower and determiners as a "noun phrase".
  - `bin/ChunkJournal.py:262-275`: flags for `clause_form == 'VP'`, `'S'` and `method_name == 'modifier'`.
  - `bin/ClauseScope.py:28-31`.
- Default: the `part`, `whole` and `lower` branches are reachable; the S, VP and modifier columns are always 0.
- Confidence **medium**.

**1.12 Equality, definition and `whole` are folded into `part` by name.**
- Where: `bin/ClauseRow.py:34`: `name = 'part' if name in ('whole', 'equal', 'define', 'generic') else str(name)`. The same at `Queries.py:2208`.
- Confidence **medium**.

**1.13 Dead residue of retired rules: unreachable with `complete.grammar`.** The owner's rule is that removed designs leave no legacy code.
- `bin/TreeRead.py:153-159` (the `change` branch of `prediction_operands`).
- `bin/ReferenceContext.py:116-130` (the `isEqual`, `isPart`, `change` and `verb` branches of `denoted_order`).
- `bin/ClauseJournal.py`: 510-531, 372, 626-634, 685-688, 743, 881-899.
- `bin/PartClosing.py`: 77, 107, 370-371, 429-430, 532, 575 (`'change'`, `'verb'`).
- `bin/ClauseRow.py:585`.
- `bin/TimelineRead.py:13` (the `'change'` arm).
- `bin/Generative.py`: 74, 93, 104.
- `bin/DerivationReconstruction.py:89`.
- `bin/CaseFlow.py:73`.
- `bin/Comprehension.py:347`.
- `bin/ActionLearning.py:22-25`.
- `bin/VerbLearning.py` and `bin/ModalLearning.py`, whole files. They need `verb_action()` / `modifier_action()`, which exist only for `change` and `modifier`. [memory stack: they touch MTM]
- `bin/EqualityLearning.py:12`.
- `bin/Queries.py`: 1808-1838 (the `isPart`, `isEqual` and `isTrue` executors), 2008-2026 (`BUILTIN_QUERIES`, including the `_part` taxonomy walk), 2743.
- `bin/ThoughtStream.py`: 58, 282.
- `bin/ThoughtFaces.py:46-92` (`is_part`, `is_true`).
- `bin/reasoning.py:19-33`.
- `bin/ThoughtAnswer.py:6-11` (`'isTrue'`).
- The `Language.py` layer registry entries for `change`, `verb`, `modifier` and `preposition`, with `force_verb_spectrum` and `force_modifier_eig_edit` (3076-3182, 3541, 3597).
- The `verbGroups`, `verbBasisReflections` and `verbGroupFit` keys in `model.xml`.
- Confidence **high** that each is residue. **Low** harm while unreachable.

### Category 4: Explicit structure manipulation that Sigma and Pi should do

**4.1 Orders are computed by a rule for each operator name, not read from the result.**
- Where: `bin/ReferenceContext.py:75-136` (`denoted_order`):
  - `sign` → 0.
  - `part` / `whole` → an operand's order.
  - `lower` → `(order-1).clamp_min(0)` for orders ≥ 2.
  - joins → max.
  - `order_delta` arithmetic (91-96).
- Default: reachable (`composition_orders` stages the menu from it).
- Confidence **medium-high**. Ruled: "We should not need to explicitly change the order of anything" (2026-12-07). The `lower` and `lift` operators themselves are grammar operators. What intrudes is the bookkeeping that overrides the vector.

**4.2 Membership is computed by a hand-written walk over Part edges.**
- Where:
  - `bin/ThoughtInference.py:95-98`: `proof = context.taxonomy.evidence(left, right, ...)` / `matches.append(proof.get('support_true', 0.) > 0)`.
  - `bin/Taxonomy.py:85-88` gives reflexive inclusion `support_true = 1.0`, and the breadth-first search runs at 90-124.
  - It assumes slot 0 is the subject and slot 2 the object.
- Default: reachable (`infer` and `inferBackward` are live).
- Confidence **high**.

**4.3 Extension reads "declared members" through recorded Part edges.**
- Where: `bin/Extension.py:203-241` (`_stored_values`, using `symbolic_part_edges`). Under forced interpretation (3.1) it runs for every leaf (449-462).
- Default: reachable (inferred).
- Confidence **high**.

**4.4 Hand-coded order swap for `whole`, repeating the grammar's `permutation="argin2,argin1"`.**
- Where: `bin/ClauseJournal.py:1207-1209`: `if operation == 'whole': operation = 'part'; references = references[2], references[1], references[0]`.
- Confidence **medium-high**.

**4.5 Transitive equality walk, and exact relation lookup with `left == right → 1`.** [memory stack: LTM]
- Where:
  - `bin/ThoughtBinding.py:15-60` (`equivalent`).
  - `bin/Queries.py:1309-1412` (`relation_evidence`; `positive = 1.` at 1407-1408).
- Confidence **medium**.

**4.6 Verdicts from thresholds where graded readings are intended.**
- `bin/Queries.py:1184`, `1199`, `1423-1424`: recall is kept if `record['match'] >= tau`, with `tau_id` 0.7 or 0.6, not in model.xml. [memory stack: LTM]
- `bin/reasoning.py:373-388`: `_posture` returns TRUE, FALSE, BOTH or UNKNOWN by `st >= tau` (0.7).
- Confidence **medium**.

### Category 5: Priors that cannot be unlearned

**5.1 A truth-modulated loss multiplies every training loss, and a classical non-contradiction penalty is added.**
- Where:
  - `bin/Language.py:11127-11128`: `multiplier = (1 + luminosity_weight * (1 - lum_norm) + universality_weight * (1 - u_norm))`.
  - `bin/Language.py:11158-11170`: with `allowContradiction=0`, the BOTH corner is penalised.
  - Called from `Models.py:15868` in training.
- Switch: `LuminosityWeight=0.1`, `UniversalityWeight=0.1`, `allowContradiction=0`, `allowExcludedMiddle=1`. Set them to 0, 0 and 1 to disable.
- Default: active once the TruthLayer holds a truth (guard at 11105). Whether that happens in the default run is inferred.
- Confidence **medium**. A logical stance is imposed on all learning. Note that the paired-evidence design deliberately keeps BOTH.

**5.2 Fixed thresholds that decide existence.** These overlap with category 2 and are listed so each can be named:
- `conceptMintCount=3`, `raiseCount=3`, `admissionCount=2`, `chunkPromotionThreshold=3`.
- `MTM1.hold=3` (`bin/Memory.py:6245`, `6457`, `6487`, `6631`; hard-coded, not in config). [memory stack]
- `conceptUseFloor=0.5`, which gates `FamiliarTier` refinements (389, 422) and `DefinitionFold` "both" (191).
- `activityPromotion=0.9`.
- The `expectationOmissionThreshold=0.5` of 3.2.
- Confidence **medium** as a group. Each is a hard gate with no learnable path.

**5.3 Fixed linear intensity alphabet.**
- Where: `intensityLevelsFixed=true`, `intensityPartCardinality=256`, applied in `BasicPercepts.py:661-668`.
- Confidence **low-medium**. It is chosen for value stability, but it pins perception. A switch exists.

**5.4 Fixed delimiter inventory.**
- Where: `Delimiter1`-`Delimiter16`, with `delimiterRun=4`.
- Confidence **low**. The effects are learned; only the count is fixed.

**5.5 `CLASS_CONTIGUITY_COSINE = cos(15°)`** in `PartsOfSpeech.py:12` decides which argument classes compete. Confidence **low**.

---

## 2. The ten to remove or make learnable first

1. **Forced interpretation (3.1).** Set `InterpretLayer.mandatory` false, let the chooser take `symbolize` and `interpret`, and give the chooser a learnable bias toward them if an "instinct" is wanted.
   - Likely breaks: comprehension and extension tests that read objects at leaves (`test_item14_*`, `test_item18_extend.py`, `test_reference_*`, the binding tests), and any learning certificate that relies on objects being present. Untaught readers will compose words, not objects.
2. **Count-based nomination of words and percepts (2.1, 2.2, 2.7).** Already ruled out in direction on 2026-12-07 ("MTM is not doing nominations"). Replace it with admission through consolidation and trained admission neurons.
   - Likely breaks: nearly every text test that needs a known word (`test_word_admission.py`, `test_item135_admission.py`, echo and reading certificates, `test_word_store.py`), numeric percept tests, and checkpoints that store `brought`.
3. **Grammar-created part-of-speech seats and the class-order law (2.3, 2.4).** Let operator argument preferences live in the chooser's learned weights, or let argument classes form from use with no pre-reserved rows or fixed order.
   - Likely breaks: `TreeRead.node_rows` fits, `GenerateOccupation`, `FragmentRead`'s class read, `MereologicalCodes.observe_close` masking, `Assessment.py:440`, the PartsOfSpeech checkpoint schema (VERSION 4), and tests of formal arguments and occupations (`test_*occupation*`, `test_parts_of_speech*`). It fixes `test_math_chain.py` (todo decision 2).
4. **Rule-minted individuals, percept collections and raised classes (2.5, 2.6).** [memory stack, which is being refactored anyway]
   - Likely breaks: `test_orders_learned.py`, identity, raise and Felix tests, `test_item18_trust.py`, and `doc/Orders.md` §10 as written.
5. **The Part-edge walks and boolean verdicts in thought (3.3, 4.2, 4.3, 4.5).** Read graded projected fields, as `part` and `imagine` now do.
   - Likely breaks: `test_thought_infer.py`, the intuition tests, `test_replacement_kernel_contracts.py`, and taxonomy and chain tests already failing in group A.
6. **The automatic `not` from omission, and the invented open subject slot (3.2, 3.4).**
   - Likely breaks: `test_negative_expectation.py` and absence/closing tests.
7. **The retired `change` and subject/verb model in live paths (1.7, 1.8, 1.6, 4.4).** This includes `Spaces.py:16757` and `ThoughtAnswer`'s `[2,0,1]`.
   - Likely breaks the seven tests named in todo decision 1 (`test_modal_timelines.py`, `test_item20_round5_memory.py`, `test_orders_learned.py::test_denoted_lookup[change]`) and `test_reference_description.py`. MTM event writing changes. This needs Alec's "M0 includes all orders" first, or an explicit decision to keep the lowering for now.
8. **Script and language front end (1.1, 1.2, 1.3).** Pass raw UTF-8 bytes, drop the `<Anchors>` block and replace the ASCII class tables with learned cuts.
   - Likely breaks: anchor tests (`partOf` spellings), Meronomy and percept-span tests (`test_meronomy_ladder.py`), and any fixture that expects `?` for non-ASCII.
9. **Supervision on internal choices (3.5, 3.6, 3.8).** Replace the gold-bracket chooser targets with reward on output.
   - Likely breaks: grammar-lesson benchmarks and tests (`grammar_wording.json` protocol), and fragment-teaching tests. FragmentRead is the System-2 → System-1 design in `doc/Language.md:425-435`, so the owner must decide whether a self-generated target counts as "supervision".
10. **Operator name taxonomies (1.9, 1.10, 1.11, 1.13).** Delete the dead residue outright and derive the live semantics from operator declarations.
    - Likely breaks: few behaviour tests, but many source-guard and fixture tests that name the retired operators, plus the `test_item6_2_thinking.py` group still failing on `isPart`.

---

## 3. Examined and judged NOT intrusive (where the boundary was drawn)

- **The loop's operators and their mechanics:** `attend`, `enqueue`, `dequeue`, `act`, `think`, `imagine`, `next` and `done`; the STM tree and vine; the field operators `union`, `intersection`, `not`, `non` and `measure` (`FieldLogic`, two-lane graded); and binary composition. These are universal mechanism.
- **The chooser and its costs:** the single menu scorer (`menu_scores`), `TreeRead` structural flags (is operator, arguments taken/had/open, on vine, nearness, read through a projection that starts at zero) and the `loop_context` features. The operator costs follow Alec's rulings: an illegal operator pays ¼ C(O), `answer_length_cost` and MAX_N for not trying (`Language.py:6685-6760`). Exploration by departure with a uniform floor (`select_logits`; `explorationUniformFraction`) is close to the owner's "the explore round ought to randomly take an action".
- **Budgets and capacities:** `attentionBudget`, the round limit that closes a row, `stmCapacity`, `mtmCapacity`, `candidateThings`, `occurrenceCapacity`, Forgetting's high and low water marks. These are finite compute, not decisions about content.
- **Learnable initialisations:** `requestReadStart=-4`, `sigmaStartScale`, and the zero-initialised `loop_context_proj` and tree-read projection.
- **Lattice and perception mechanism:** the `EVERYTHING` / `NOTHING` lattice poles (`Layers.py:4249-4250`; top and bottom of the presence lattice); the where/when coordinate frame (`WhereRegistry.TEXT_ORIGIN`, `AXIS_WIRES`); UTF-8 multibyte grouping (`BasicPercepts.utf8_boundaries`); `WordIdentity` forms and parts admitted from observed bytes, with no word lists.
- **Self-supervised objectives:** expectation, omission, `ConceptSpread`, intuition and the opening-symbol objectives at sentence close. These are predictions against the model's own input.
- **Outside teaching:** curriculum and lesson modules that supply input text and answer targets (`educate`, `pretrain_to_age`, `age_practice`, `lesson_stages`, `corpus_lessons`, `cut_lesson`). This is teaching from outside, which the owner allows.
- **Storage and allocation primitives:** `Spaces.new_concept`, `MTM.sight` (a counter; the intrusion is the thresholds its callers apply), `ConceptPlacement.seed` (random initial places), `Taxonomy` as a data structure, and the ThoughtStream writer that persists concluded assertions.
- **Owner rulings, not listed as findings:** consolidation replay of stored is-a/has-a (only the stub and the direct parameter edit are flagged, in 3.7); `act` required for speech; the S-clause lowering kept until M0 holds all orders (flagged only because it also runs unnamed, in 1.7).

## 4. Questions for the owner

- **2.6, raising by `raiseCount` (`doc/Orders.md` §10).** Is Frege abstraction by count still the design, or should classes also be learned?
- **3.6, FragmentRead's self-generated chooser target.** Does a target taken from the model's own System 2 count as supervision from inside?
- **3.9, `done` at birth.** Should `done` be closed until the curriculum raises it (`rulesAvailable="* -done"`)?
- **5.1, the non-contradiction penalty.** Should `allowContradiction=0` stay as the default, given the paired-evidence design?
