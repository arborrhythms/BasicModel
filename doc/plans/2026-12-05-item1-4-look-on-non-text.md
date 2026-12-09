# Item 1.4: a look that lands on what is not text (plan, 2026-12-05)

A plan only. No code is changed by it. It is step (3) of the order Alec approved on
2026-12-05 (`doc/plans/handoff/2026-12-04-item1-4-handoff.md`, lines 401 to 413), which says
that steps (2) and (3) "each get a plan here before code".

File and line references are to the tree at commit `83c0b850c2` on `item1-4-single-stage`,
read on 2026-12-05. Another session is editing `bin/` and `test/`, so the numbers may move.
Nothing here was run: no test, and no Python that imports the model. Every statement about
what the code does comes from reading it, and where I could not follow a path to its end I
say so. Alec's words are in quotation marks. What is not in quotation marks is the record of
the hand-off or my own reading, and my own readings and proposals are marked as mine.

## 1. What a look does today, and where it assumes text

### 1.1 Before the loop: the walk is built from text units

1. `ModelAttention.stage_input` (`bin/ModelAttention.py:218`) builds the walk. It returns at
   once where there is no word slab (`:242`), no word column (`:254`), or no text, scalar or
   scene (`:258-261`). With `attentionBudget` 0 it opens no walk (`:353`).
2. The units are spans of bytes. `reading_forms(byte_surface, units, active)` gives each
   unit's span and form identity from `sentence_bytes` and `unit_spans` (`:270-274`); the
   older path takes them from `word_intervals` (`:284`, `:323-324`). A unit is live where its
   span is not empty (`:347`).
3. A delimiter the learned cut stands alone is a unit that names no word: `unit_delimiters`
   (`:314-315`, `:330-331`, `:349-351`).
4. The word-to-concept link is made here. `concepts` `[B, W]` is each unit's word concept
   (`pool_word_ids`, `:278-279`, or `owner.interpret.word_for_form(form)`, `:291`), and
   `known` is where it has one. It is kept as `model._attention_word_concepts` (`:368`).
5. `native_word_poles` (`:167`) reads each word's evidence, and its object concepts through
   `owner.definitions.word_objects` (`:200-201`, `word_object_poles` `:154`).
6. The chooser's keys are the word slab `_ar_embedded_N` padded to the chooser's width
   (`:226`, `:359`).
7. `opening()` (`:372-383`) makes a `SentenceReading` of the keys, spans, `known`, poles, the
   turn limit and the delimiters. Every array of `SentenceReading` is `[B, W]` over text
   units: `accepted`, `descended`, `values` (`bin/Attention.py:115-132`).
8. The turn limit is what each row's meter has left, bounded by `attentionBudget`
   (`bin/ModelAttention.py:377-381`; the meters are sized at `:246-251`).

### 1.2 The opening and look zero

9. `FamiliarTier.open_sentence` makes the sentence's one bank by `owner.cs_lookup` over the
   word brackets (`bin/FamiliarTier.py:504-506`), then `ImagePercepts.attach` adds a row's
   image to the same bank (`:508-509`; section 2.2), and the bank is held for the looks
   (`:511`).
10. `Looks.begin` (`bin/SentenceAttends.py:814`) takes that bank (`:824`), the word concepts
    (`:825`) and the live units (`:827`, from `state.spans`), prepares the place axes
    (`:847-848`), and makes look zero, the open look: `mapped_look(..., open=True)` reads
    every occurrence at its own activity (`:904-909`, `:109-111`), and `_keep_look(...,
    opening=True)` keeps it in an STM slot (`:915-916`). Look zero interprets nothing and
    takes no round (`:896-898`).

### 1.3 One round that looks

`Looks._run_compose_loop` (`:609`) runs `body` (`:655`) once a round; `_step_round` (`:918`)
calls `_read_round` (`:993`). In order:

11. **The choice of the round** (`_choose_round`, `:966`). `words_left` is whether a live
    text unit is not yet accepted (`:973`), and `attend` can be taken only where one is
    (`left`, `:974`; `choose_look`, `bin/Language.py:7039`). *Text assumed:* a row with every
    word read cannot look again, whatever else its bank holds.
12. **The request.** `RequestRead` reads the opening's field, the last look's trace, the last
    look's place and the STM stack (`bin/SentenceAttends.py:1009-1010`,
    `bin/RequestRead.py:54-75`) and gives a concept half `[V, B, 2]` and a place half of two
    codes of `WHERE_WIRES` (`:72-75`). A supplied reading asks for the word's concept instead
    (`word_request`, `bin/SentenceAttends.py:276`, called at `:1030-1032`). *Text assumed:*
    `word_request` reads `concepts` and `pool_concept_rows`, both by word.
13. **The map.** `narrow` (`:162`) calls `mapped_look` (`:94`): `Salience.salience` carries
    the request down over every occurrence of the bank (`bin/Salience.py:314-331`), the
    look's activity is that share bounded by each occurrence's own activity (`bounded`,
    `bin/SentenceAttends.py:79`, `:113`), and the bank is read once under it (`read_look`,
    `:35`, through `BasicPercepts.read_bank`). *Not text-bound in itself:* the map is over
    occurrences. With an image in the bank `read_bank` splits it by `image_offset`
    (`bin/BasicPercepts.py:2329-2422`) and hands the look's activity to the image's half
    (`:2379`), which `value_events` reads (`:1364`). So, as I read it, a look's map already
    weighs the image's occurrences in what the look's field holds. I did not run it to see.
14. **The place half of the request.** `RequestRead.spatial_match`
    (`bin/RequestRead.py:161`) scores it against `place_axes` (`:101`). *Text assumed:* with
    an image in the bank `place_axes` keeps the text's occurrences and readings alone
    (`:105-119`) and pads the image's with zeros (`:146-151`); the endpoints are encoded
    through the range named `'text'` (`:123`), and the count by start is sized by the text
    range (`:136`).
15. **What the look can land on.** `narrow` scores `[B, W]`: `word_activity` (`:136`) gives a
    word with a concept that concept's value at its reading (`:146-154`), and a word with
    none its own presence (`:155`); `eligible` is the unread live words (`unread`, `:1040`).
    One is drawn by `select_occurrence` (`:1087-1090`). *Text assumed:* the axis is the
    words. A reading of the bank past the words can never be the one a look takes.
16. **What the look has seen** (`_seen`, `:1153`). `returned` (`:1342`) keeps the
    `attendedPercepts` rows of the first Pi the map lit most, from `bank.rows`. The extent
    observed is the least start and the greatest end of the spans passed (`:1162-1171`).
    `look_place` (`:1362`) encodes the least start through `'text'` (`:1378`). *Text
    assumed:* the window is one interval of addresses, and the place is encoded by the text
    range by name. *Not text-bound:* `returned` reads every row of the bank, an image's
    among them.
17. **Forecast, credit and growth.** `forecasts.forecast` and `after_look` (`:1053-1067`),
    `look_credit` (`:1038-1039`, `:1105-1109`) and `CandidateGrowth.at_look` (`:1073`,
    and after the loop `:743-747`). *Text assumed in two places I found:* `LookForecast` is
    built from `state.spans` (`:831-832`), and the occurrence credit measures on a grid of
    `bank.surface_width` bytes (`bin/LookForecast.py:254-258`; `bin/SentenceAttends.py:593`).
18. **Delimiter, then `interpret`** (`_look_interpret_and_spread_core`, `:472`). A unit that
    is a delimiter is read and not offered to `interpret` (`stands`, `:478-479`). Otherwise
    `interpret` is allowed where the word is known or its score is finite (`:480-481`), and
    `chooser.interpret_at_look(state.keys[stream, word], allowed, ...)` chooses
    (`:491`; `bin/Language.py:7139`). *Text assumed:* the key is the word's column of the
    word slab; `state.record(word, interpreted, stands)` marks the word taken (`:498`;
    `bin/Attention.py:134-141`); `lower` zeroes the word's occurrences in the bank's own
    activity by `bank.token == index` (`:207-211`, `:499`); a fragment takes a run of words
    (`:494-514`).
19. **The trace for the next request.** The field at the reading taken, spread once or
    primed (`:516-526`, `at_rows` `bin/RequestRead.py:205`). Not text-bound.
20. **The delimiter's context** reads the byte at the unit's start
    (`bin/SentenceAttends.py:1138-1144`). Text.
21. **The arrival** (in `body`, `:679`). Where `interpret` was taken the word arrives:
    `packed_arrival` perceives and symbolizes `words[ar, safe]`, the word's column of the
    slab, and deposits it (`bin/Models.py:21924-21946`). *Text assumed:* what arrives on the
    tree is a word of the slab. A look that was not interpreted has no arrival (`:680-684`).
22. **The STM slot.** Every look is kept by `STMChunks.hold` (`:687-689`): in its word's
    chunk where the word was interpreted (`_held_slot`, `:1204`, found by the word's
    `symbol_where` band), else in a chunk of its own of kind `LOOK`, with the look's
    `.where` band and the present's `.when` (`bin/Memory.py:549-599`). Not text-bound but for
    `_held_slot`.
23. **The field at `done`.** `_held_field` (`:1227`) makes one reading from each slot STM
    holds (`slot_readings`, `:1393`) and sets the opening's image readings after them:
    "An image's readings, which no look reads, stand after them as the opening read them"
    (the docstring, `:1231-1232`; `beside`, `:1241-1242`, `:1427`).

### 1.4 The charge

24. A round that looks is one turn of the row's limit (`:972`). The path's cost counts each
    look (`Looks.operators`, `:771-785`; `WholePaths.operator_count`,
    `bin/WholePaths.py:185-208`) at `operatorCost` (`:372`), and the meters are charged the
    winning path's looks (`bin/Models.py:22359-22372`). `interpret` is chosen inside the
    look's round; in what I read it is not counted as an operator of its own. Whether the
    step "every operation charged to the budget" has changed that since, I could not tell.

### 1.5 Summary of the assumptions

| Where | What is assumed to be text |
|---|---|
| The walk's units | spans of bytes, forms, the learned cut, delimiters (`ModelAttention.py:270-351`) |
| The unit-to-concept link | a word's concept and its objects (`:278-291`, `:154-215`) |
| `can attend` | a word is left (`SentenceAttends.py:973-974`) |
| What a look lands on | one of `W` words (`:136-159`, `:1040-1093`) |
| The place asked | text occurrences only (`RequestRead.py:105-151`) |
| The place of a look, its window | `'text'` range by name; one interval of addresses (`SentenceAttends.py:1162-1171`, `:1378`) |
| `interpret` | the word's key, the word marked, the word lowered (`:472-514`) |
| What arrives on the tree | the word's column of the slab (`Models.py:21924-21946`) |
| The field at `done` | an image is "which no look reads" (`SentenceAttends.py:1231-1242`) |
| Forecast and credit | word spans; a grid of bytes (`:831-832`; `LookForecast.py:254-258`) |

## 2. Inputs that are not text, and how they are staged today

### 2.1 The numeric stem

A model of type `numeric` reads its input as an image: `NumericPercepts.read`
(`bin/NumericPercepts.py:41`) makes a bank of values at the places of the range `numeric`
(`:65-70`), perceives things (`:73`), and reads the promoted rows by the Pi over values
(`:77`). It has no sentence, no walk and no loop (hand-off line 586: "A numeric stem never
enters word staging"). Its box is declared in `install_where_registry`
(`bin/WhereRegistry.py:209-216`, `:233-236`).

### 2.2 A scene beside a sentence

A row may be a dict of `text`, `scalar` and `scene` (`bin/Spaces.py:9226-9236`); the scenes
are kept as `InputSpace._scenes`. At the opening of the batch's first sentence
(`ImagePercepts.imaged`, `bin/ImagePercepts.py:31-35`) `attach` (`:80`) makes the image's
bank (`value_bank`, `:114`), perceives its values, meets its places and perceives its things
(`perceive`, `:38-56`), and joins it to the sentence's bank: the image's occurrences after
the text's, its readings after the text's, with `image_offset = (O_text, K_text, R_text)`
(`:125-159`). The image's readings are each pixel's place, each thing, and the bracket over
the box (`:16-20`, `:117-118`; `BasicPercepts.with_things`, `bin/BasicPercepts.py:2566`).
The bank is one `PerceptBank` (`bin/BasicPercepts.py:57-94`), and
`test_item12_optimization.py:1596-1606` asserts the joined layout.

So "one bank of every occurrence" is, as I read it, partly built already for a scene beside
a sentence: one object holds both. What is not one: `read_bank` splits it and reads each
half by its own Pi (section 1.3, 13), the place axes are the text's alone (14), and no look
can take an image's reading (15). `todo.md:463-464` and the item 1.4 plan (below, 3.1) say
"only the sentence's words are in the bank a look reads"; that text is older than `attach`
as it stands.

A scene's box is declared by `sceneShape` (`data/model.xml:352-355`, empty by default;
`bin/WhereRegistry.py:238-242`). The image is put back and charged at the opening's
reconstruction (`ImagePercepts.put_back`, `charge`, `:200`, `:294`).

### 2.3 A scalar beside a sentence

`ScalarPercepts.join` (`bin/ScalarPercepts.py:155`, called from `bin/SentenceField.py:87`)
perceives the value and sets one more reading beside the opening's field. As I read it the
scalar is not an occurrence of the bank, so no look's map reaches it. I did not trace where
its place in the range `scalar` is used.

### 2.4 Things in the bank, and `candidateThings`

Two senses of "thing" are in the code.

- A thing of an image: a run of touching places, an occurrence with a reading of its own
  (`BasicPercepts.with_things`, `bin/BasicPercepts.py:2566-2580`; `PerceptBank.things`,
  `:81-85`). `ImagePercepts.relations` (`bin/ImagePercepts.py:220`) reads before and
  touching among them, by loops on the host.
- A thing present at a look, for the Sigma's candidates: a symbol all of whose members are
  present (`CandidateGrowth.present_things`, `bin/CandidateGrowth.py:433-449`). At most
  `architecture.candidateThings` are read at a look; more raises "more things present at a
  look than architecture.candidateThings" (`:445`). The default is 128 in
  `data/model.xml:39`; `doc/Params.md:430` still says 64.

### 2.5 The space of the `.where`

One registry of three axes (`bin/WhereRegistry.py:17-27`). Text is the first range, from
address 0, at places `(1 + i, 0, 0)` (`TEXT_ORIGIN`, `:14`, `:237`); the model's own rows
are on z (`:223-232`); the numeric box, the scalar and a scene's box are at x, y and z of one
or more (`:233-242`). "No two boxes share a place" (`:26`, `:49-53`). A span in the bank is
an interval of addresses, and a box's addresses run along x, then y, then z (`:21-23`), so
an interval of addresses inside an image is not a box of the three axes: a thing's `.where`
runs "from the address of its least corner to past that of its greatest"
(`bin/BasicPercepts.py:2576-2577`) and so, as I read it, covers the places between them in
address order.

## 3. What is already said

### 3.1 Alec's rulings

On attention over space (2026-12-03, `doc/plans/2026-11-23-item1-4-verbs-in-the-field.md`
line 4898, §9.17.5.18): "Please verify that intensity and letter modalities have a shared 3D
.where. If they further share the PI that projects over that .where, then attend() is
spatial and not per-modality (which is how it is, I think: we attend to space, and whatever
the different modalities offer us within that attended space (possibly nothing, as the case
for sound from behind us which has no visual component))."

On one path (2026-12-03, `todo.md:448-451`): "please do include attention to the image: It
should work identically all the way down to percepts, so I have concerns that it does not
fall out automatically. why are there two codepaths for this?"

On where things lie (2026-12-03, `todo.md:467-479`): "Lets put the image in the positive
orthant of space. therefore, text will appear as a subtitle at y=-1, z=0, varying over x".
Then, superseding the subtitle: "The location of percepts, concepts, symbols, STM, MTM, and
LTM in a common 3D .where space is currently underspecified." and "In a human there is a
body at the origin, percepts on the outside, everything else on the inside. Lets arbitrarily
define the body as the signed unit cube. Intensities can occur anywhere; best if they are
kept outside the body, because otherwise we will confuse our will with the will of others.
Letters... for our purposes we are always looking at images in a book at Y=2".

On the loop for what does not use words (2026-12-05, hand-off lines 386-397): "So animus in
particular? I've watched animus, he looks all around even if he isn't thinking, so he must
have an attention loop also (even if he doesn't use language)." and "it has an opportunity
to think and act, even if that is nonverbal. But 'words arriving' doesn't happen; attention
is directed via some conceptual activation, and the attention dictates what animus sees".

On the budget and the menu (2026-12-05, hand-off lines 625-635): "The mental operations are
basically flat in the sense that any can be chose, but based on the needs/offers that rule
some possibilities out explicitly, only some can be chosen. attend() can be chose by animus
or basic. output() can be chosen even without attending, since there will always be a round
of open attention, per Chapa Chokyi Sengye. So all mental operations count against the
budget, attend() as well as interpret() (the latter being what puts a word in the tree)."

On `push()` and `interpret()` (2026-12-05, hand-off lines 667-675 and 703-713): "push() will
push a word on the stack, and interpret() is a unary that sits above it and selects
object-concept replacement. So animus and basic both get push(), basic gets interpret()";
"push() and interpret() vary primarily in that interpret follows the word→object link";
"Interpret need to be on the tree. This highlights an interesting point: we are not doing
any reductions until a compilation stage, we are just building a WFF."; "the interpretation
should not happen immediately, otherwise we lose the linguistic context that the chooser
will need for WFF assembly."

The approval of this step (2026-12-05, hand-off lines 401-413): "Sounds great, please code it
up." What he approved is the relaying session's wording, not his own: "(3) a look can land
on what is not text: one bank of every occurrence, a window that is a region of the three
axes, a look's place encoded through the occurrence's own range, so that what a row sees of
an image is what its looks took in."

On the merge (2026-12-05, hand-off lines 778-789): "Merge after step 3 so 1.3 is unblocked,
if the remaining steps do not have substantial architecture changes." and "dont bother
merging until after loops round and the grammars stage, then." The hand-off reads this as:
the merge does not wait for this plan's work.

On tests (2026-12-05, hand-off lines 774-777): "we are test-heavy at this point."

### 3.2 Recorded in the hand-off and the plans, not as his words

- "a look may land on a fixation no word names, and its leaf is kept unnamed (attention
  without interpret)" (hand-off lines 106-107, in the list "Decided by Alec on 2026-12-04").
- The check of the code that goes with his words of 2026-12-03: "So attention as built is
  over text, not over space. For it to be over space: one bank of every occurrence, a window
  that is a region of the three axes, a look's place encoded through the occurrence's own
  range, and words and pixels laid where they can be at or near one place"
  (`2026-11-23-item1-4-verbs-in-the-field.md` line 4898).
- `todo.md:464-466`: "To build: one bank of every occurrence, of words and of pixels; a
  look's place encoded through the occurrence's own range; the same look, Pi and way back
  down to the percepts for both."
- What the loop lacks for an input with no text (hand-off lines 582-598): a walk whose units
  are not text, a chooser where there is no operation layer, a decision on the transaction,
  the request read, a turn limit. That is step (2), another plan.
- `doc/Philosophy.md:3381-3384`: "Not built as of this date: a look that lands on what is
  not text (a look reads the sentence's text bank, and an image is read once at the
  opening)".
- Intensity "is perceived on one, two or three axes. An image is intensity, generally on two
  axes with zeros on the third" (`doc/plans/2026-11-14-sigma-pi-layers.md` line 9978,
  recorded as decided).
- Training `data/BasicModel.xml` on the math corpus stops with "more things present at a
  look than architecture.candidateThings" (hand-off lines 965-967). It is an open failure,
  and looks that take in an image's things will meet the same bound.

### 3.3 Not said anywhere I found

What the unit of an image is for a look (a pixel's place, a thing, a region); what arrives
on the tree for it; what `interpret` means over it; whether an unread thing holds the close
open; whether a thing can be looked at twice. These are section 6.

## 4. Proposed design (mine, for Alec's review)

The rule I hold to: one loop, one round, one look. There is no test of "is this an image"
that chooses a second body of code. A look is the same acts in the same order on a longer
axis of units, and a model with no scene has an axis of the words alone, so its results do
not change.

### 4.1 The units a look can land on

Today the unit axis is `[B, W]`, the words. Proposed: the unit axis is `[B, U]`, the
readings of the sentence's bank a look may take: the `W` text units first, at the indexes
they have now, then the bank's readings that are not text. For a scene these are each
pixel's place and each thing (the readings `ImagePercepts.attach` already makes), and not
the bracket over the box, which is the whole image and is what the open look reads. Which of
these are units is question 1.

The arrays of `SentenceReading` grow to `U`: `spans` (already addresses, section 2.5),
`known`, `accepted`, `descended`, `delimiters`, `keys`, `values`, poles. For a unit that is
not text: its span is its reading's bracket from `bank.where`; `delimiters` is false; `keys`
and poles are zero (it has no column of the word slab).

The unit-to-concept link is the generalization of the word-to-concept link. For a word it is
the word's concept, as now. For a thing or a pixel's place it is the concept of order zero
its row of the first Pi brought (`bin/Places.py:13-16`: a row "brings a concept of order
zero, as any row does (rule 21)"). `known` is where the unit has one. `word_activity`
(`bin/SentenceAttends.py:136`) then needs no second case: a unit with a concept is scored by
that concept's value at its reading, and a unit with none by its own presence, exactly as a
word with no word concept is today (`:155`). This table is staged at `Looks.begin`, with the
bank, so nothing is read on the host inside the loop. How a thing's row is mapped to its
concept as a tensor I have not traced; it is the first thing to settle in step 3.

### 4.2 What a look returns when it lands on a non-text unit

The same things it returns for a word, by the same lines:

- The field of the look (`narrow`), from the one map over every occurrence. Nothing new.
- The index taken, now in `0..U`. One draw over one score row (`select_occurrence`).
- The rows of the first Pi the map lit most (`returned`), which already include an image's
  rows.
- The place. `look_place` encodes the least place passed through the registry's own wires at
  that address (`registry.band`) in place of `registry.encode('text', ...)`. Text is the
  first range from address 0 (`bin/WhereRegistry.py:237`, `:44-46`), so, as I read it,
  `encode('text', i)` is `band(i)` and the text's result is the same number for number. This
  is "a look's place encoded through the occurrence's own range".
- The window observed. `_seen` records the least and the greatest corner of the places
  passed on each of the three axes, in place of the least start and the greatest end of one
  interval of addresses. For text, which lies on x alone, the two corners are the two ends
  it records now. `request_state` (`bin/Memory.py:1082-1087`) already reads two place codes;
  it would read the two corners. This is "a window that is a region of the three axes".
- The place half of the request. `place_axes` is made over every occurrence and reading of
  the bank, each encoded through its own address, with the count by start sized by the
  registry and not by the text range. With no image the result is today's. With an image
  the text's normalized coordinates move, because the centre and the scale are now taken
  over more occurrences: results for a model with a scene change by design.

### 4.3 What arrives on the tree

Two stages, because `push()` is not built and its plan waits on Alec's review.

*Before `push()` exists.* A look that lands on a non-text unit is kept as every
uninterpreted look is kept today: in a chunk of its own of kind `LOOK`, with its rows, its
activity, its `.where` band and the present's `.when` (`STMChunks.hold`,
`bin/Memory.py:549-599`). No word arrives and nothing is put on the vine. This is the
recorded decision "its leaf is kept unnamed (attention without interpret)". The unit is
marked taken as a delimiter is (`state.record(word, interpreted, stands)`,
`bin/SentenceAttends.py:498`): looked at and read, and not offered again. The bank's own
activity over it is not lowered, as a delimiter's is not. Whether it may be looked at again
is question 5.

*When `push()` exists.* `push()` after such a look puts what the look found on the vine as
a leaf, whose value is the unit's concept (4.1), by the same operator that pushes a word.
Alec's words give `push()` to Animus and Basic alike, and say that for Animus "'words
arriving' doesn't happen", so a leaf that is not a word is what `push()` is for there. This
plan does not build `push()`; it leaves the look in the state `push()` will read: the `LOOK`
chunk and the index of the unit taken.

### 4.4 What `interpret` means there

Alec: "interpret follows the word→object link". A thing seen is not a word, and it has no
such link to follow: it is the object. Proposed:

- In today's code, where `interpret` is a choice inside the look's round, it is not offered
  for a non-text unit (`allowed` false, as for a delimiter, `:479-481`). No key is read for
  it, no draw is made, and no credit or departure is recorded for it.
- When `interpret()` is a unary on the tree, placed before its `push()`, it cannot know
  what the `push()` will fill it with. Over a leaf that is not a word it selects nothing in
  its place: the leaf stands as itself when the tree is computed. This follows the hand-off's
  reading for "a word with no tie", which that plan must state too; it is question 3.

### 4.5 The charge

No new charge and no new account. A look that lands on a non-text unit is one `attend` at
one round: one turn of the row's limit, one operator at `operatorCost` in
`WholePaths.operator_count`, one unit on the meter, as any look. A look that finds nothing
is already charged (`Looks.operators`, `bin/SentenceAttends.py:774-775`). The open look is not
chosen and, on the hand-off's reading of Alec's ruling, is not charged; it already reads the
image. When `push()` and `interpret()` are operators of the menu each is charged as Alec
ruled ("all mental operations count against the budget"); that is their plan's to build.

### 4.6 `can attend`, and the close

`attend` can be taken where any unit is left (`units_left`), not only a word. The grammar's
close keeps reading the words: a rule is the closing's, and `done` can be taken beside the
rules, where no *word* is left (`_offered_rules`, `:954-964`; `closing`, `:699`). So an image
does not hold a sentence open, and a row may still look at the image after its last word.
This is my choice and is question 4.

### 4.7 The field at `done`

"so that what a row sees of an image is what its looks took in" means `_held_field` stops
setting the opening's image readings after the slots (`beside`, `:1241-1242`). The overview
is still there: look zero is kept in a slot with the rows it lit, the image's among them
(`:915-916`). This is the one step that removes something a test may rest on. A slot's
reading carries wires but no interval (`slot_readings` gives `where` of -1, `:1416`), and
`ImagePercepts._given_back` places a pixel by a reading's interval inside the box
(`bin/ImagePercepts.py:174-177`). So putting an image back, or answering an intensity, from
the slots alone needs the way back to place by the wires. I did not trace whether
`FieldReverse.where_match` already does that for a slot's reading. It is the last step and
it carries question 6.

### 4.8 What this design does not do

- It does not give a walk to an input with no text (the numeric stem, a scene alone). That
  is step (2), "the loop for an input that is not a sentence", whose plan is not written.
  This plan's steps are built on a scene beside a sentence, which already has a walk and a
  loop; the numeric stem joins when step (2) gives it one, by the same unit axis.
- It does not move the boxes of the registry, so words and pixels are still never "at or
  near one place" (question 7).
- It does not make the Pi over forms and the Pi over values one Pi. `read_bank` keeps its
  two reads under one map. Alec's "It should work identically all the way down to percepts"
  asks for more than this; item 1.3's Pi work is another's (question 8).
- It adds no constant. `U` is the bank's width. If the compiled loop needs a fixed bound on
  the units of an image, it is a default in `data/model.xml` and `data/model.xsd`, a power
  of two, and is asked before it is added.

## 5. Order of steps

Each step is one commit, leaves the hand-off's set passing ("Picking this up", plus the
scene files: `test_item16_scene`, `test_item16_scene_field`, `test_item16_things`,
`test_item16_relations`, `test_item16_naming`, `test_item16_out`,
`test_item14_text_and_intensity`, `test_item135_binary_image`, `test_item135_image_degrees`,
and `test_item12_optimization`), and adds at most one or two tests in a new
`test/test_item14_look_on_non_text.py`. No test is skipped or marked to fail, no seed is
fixed, no tolerance is loosened. Steps 1 to 3 are checked equal to the commit before on
models with no scene, by the hand-off's equality check (the canonical lesson and the ladder,
every tensor saved and compared, `member_cut` aside). Which assertions of the scene files
move at steps 2, 4 and 6 I could not tell from reading; each is to be found by running that
file after its step, and listed in the hand-off with its reason.

1. **A look's place through the occurrence's own range.** `look_place`
   (`bin/SentenceAttends.py:1378`) and the endpoints of `place_axes`
   (`bin/RequestRead.py:123`) read `registry.band` at the address. Equal for every model
   with no scene. New test: for a text bank, the wires of a look's place are those of the
   address; for a bank with a scene, the place of a map that passes only the image's
   occurrences is a place of the scene's box. Tests that change: none expected.
2. **The place axes over the whole bank; the window as two corners.** `place_axes` loses its
   text-only slice and its padding (`:105-119`, `:146-151`) and its text-range size
   (`:136`); `_seen` records the least and greatest corner. Equal for a model with no scene.
   For a model with a scene the request's place scores change. New test: the place half of
   a request scores an image's occurrence above zero where it asks for its place. Tests that
   may change: the scene files that read a look's field or place after the opening.
3. **The unit axis.** The walk's arrays are `[B, U]`; the non-text units are staged at
   `Looks.begin` from the bank (`image_offset`, `bank.where`) with their concepts; `narrow`,
   `word_activity`, `extent_of`, `_reserve_look_history` (`scores`, `extent`), `lower`,
   `_supplied_order` and `LookForecast` read the longer axis. Non-text units are staged but
   not yet eligible, so every result is equal to the commit before, with a scene or without.
   New test: the staged table (the units of a scene, their spans, their concepts) against
   the bank. Tests that change: those that state the width of a look's `scores` or `extent`
   for a model with a scene, if any does.
4. **A look can take a non-text unit.** The units are eligible; `attend` can be taken where
   a unit is left; `interpret` is not offered for one; the unit is marked taken; the look is
   held in its `LOOK` chunk; no arrival is made. The close reads the words (4.6). Results
   for a model with a scene change by design. New tests: (a) with a supplied reading that
   names a thing's concept, the look takes that unit, no word arrives, the tree's vine is
   unchanged, and one more `LOOK` chunk holds the image's rows at the thing's place; (b)
   that look is one turn, one operator in `operator_count` and one unit on the meter, the
   same as a look that takes a word. Tests that may change: `test_item14_text_and_intensity`
   and `test_item16_*` where a row's looks are counted or its budget is asserted spent on
   words; the look-count tests on text-only models should not move.
5. **Credit, forecast and growth over the units.** The occurrence credit's grid
   (`bin/LookForecast.py:254-258`) and the surprise of a look read places of the registry,
   not bytes of the surface; `CandidateGrowth.at_look` is given the look's units. This is
   where `candidateThings` may be met (hand-off lines 965-967); the bound is not raised here
   without Alec's word. New test: a departure at a look that took a thing is credited as one
   at a look that took a word is.
6. **What a row sees of an image is what its looks took in.** `_held_field` no longer sets
   the opening's image readings after the slots. Waits on question 6. Tests that change:
   those that answer or put back an intensity from the field at `done`
   (`test_item14_text_and_intensity`, `test_item16_out`, `test_item16_scene_field`
   `test_c4`, `test_c5`), each to be restated as: the image is given back to the degree the
   looks took it in.
7. **After their own plans:** `push()` over a non-text leaf (the `push()` and `interpret()`
   plan); the numeric stem and a scene alone through the same units (step (2)'s plan); the
   scalar as an occurrence of the bank (question 9).

Docs with the code, at the step that makes each untrue: `doc/Philosophy.md:3381`,
`todo.md:448-482`, `doc/Params.md:430` (64 against 128 today), the docstrings at
`bin/SentenceAttends.py:1231` and `bin/ModelAttention.py:219`.

## 6. Open questions for Alec

1. What is the unit of an image for a look: each pixel's place, each thing, both (as the
   bank's readings are now), or a region of space that is none of these? Is the bracket over
   the whole box a unit, or is that only the open look?
2. Before `push()` is built, is it right that a look on a thing leaves only its unnamed
   `LOOK` chunk, with nothing on the vine?
3. When `interpret()` stands over a pushed leaf that is not a word, what should it give: the
   leaf itself, nothing, or should the error teach the chooser not to place it there?
4. Does something unseen in the image hold the sentence open? Proposed: no; the close reads
   the words, and `attend` stays possible while any unit is left.
5. May a row look at the same thing twice? Today a word interpreted, or a delimiter read, is
   not offered again. Animals look again.
6. Should the field at `done`, and so the answer and the image put back, hold of an image
   only what the looks took in (with look zero's overview)? If so the single output must
   place what a slot holds by its wires, and the tests that answer an intensity will change
   what they assert.
7. Where should text lie against an image? Your words give two layouts ("a subtitle at
   y=-1", then "a book at Y=2" with the body as the signed unit cube). The registry today
   has text on x at y = 0 and every intensity at x, y, z of one or more, and takes no origin
   below zero. Is moving the boxes part of this work, or its own item?
8. "It should work identically all the way down to percepts": does this step need one Pi for
   forms and values, or is one map over one bank with two Pi reads under it enough for now?
9. Should a scalar beside a sentence become an occurrence of the bank (an image of one
   place), so that a look can land on it?
10. `candidateThings`: a look that takes in an image will have more things present. Is the
    bound to grow (128 now, the next power of two 256), or is the look to read fewer?
11. The order against step (2): this plan can be built on a scene beside a sentence before
    the loop runs for an input with no text. Is that order acceptable, or should step (2)
    come first as the hand-off lists it?

## 7. What I could not determine from reading

- Whether a look's field today already changes with an image in the bank (section 1.3, 13).
  The code passes the look's activity to the image's half; I did not run it.
- Whether `_seen` and `look_place` already misplace a look whose map passes only image
  occurrences (the least start would be an address beyond the text range, which
  `WhereRegistry.intervals` asserts against, `bin/WhereRegistry.py:172-178`).
- How a thing's row of the first Pi is mapped to its concept of order zero as a tensor.
- Whether `FieldReverse.where_match` places a slot's reading inside a scene's box by its
  wires alone.
- Whether `interpret` is now charged as an operator of its own.
- Which assertions of the scene tests move at each step.
- What the compiled sentence regions (`regions['narrow']`,
  `regions['look_interpret_and_spread']`, `bin/SentenceAttends.py:879-892`) need for a unit
  axis whose width follows the bank.
