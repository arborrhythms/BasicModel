"""Item 1.4, a word and its object without a meta-concept (plan §15.1 and
§15.2; Alec, 2026-11-30 and 2026-12-01).

A word and its object are concepts of two classes: here the word ``two``,
read as text, and the intensity 2, a pixel of 50 steps (the band of 2).
They are associated when each reads the other, through its column: the
reader is raised one order above what it reads
(``ConceptStore.state``), so that the word's row one order up reads the
intensity's pass-through and the intensity's row one order up reads the
word's. No concept is made over the two, and both keep order zero.
``interpret`` of the word is then the intensity; before, it is no object.

The model is the naming model of item 1.6 (``test_item16_naming``). The
stages are lettered, since M0 and M1 name the tiers of memory (M0 the
ideas: ``STM0``, ``MTM0``, ``LTM0``; M1 the relations: ``STM1``, ``MTM1``,
``LTM1``), and each prints what it measured:

- A: the two concepts, of the two classes, each known alone, and neither
  reads the other;
- B: conditioning in both directions, each with its output error (the word
  the answer to the intensity, the intensity the answer to the word): the
  alternation of plan §9.17, whether the two come to read each other;
- C: stated, the word and the intensity read each other through their
  columns, keep their orders, and interpret finds the one from the other.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import pytest
import torch

#: The word, and its object: a pixel whose intensity is 2 (50 steps of 255).
WORD, PIXEL = 'two', [3, 2, 0, 50]
#: The object as an answer: the intensity in the output's range, 0 to 1.
LEVEL = PIXEL[3] / 255.
#: Rounds of serial presentation in each direction.
ROUNDS = 6


def concepts(model):
    """The word's concept and the intensity's."""
    from test_item16_naming import word_of, value_of
    return word_of(model, WORD), value_of(model, PIXEL[3])


def tiers(model, word, intensity):
    """What each tier of memory holds of the two concepts.

    M0, the ideas: the rows of ``LTM0``, how many name the word's concept in
    a slot, how many the intensity's, how many both, and the ideas MTM has
    staged. M1, the relations: ``word < intensity`` and ``intensity < word``
    in ``LTM1`` (each relation's row, or ``None``), and the rows on trial in
    MTM (``MTM1`` beside the Sigma, the pair rows beside the Pi) that hold
    both. ``STM0`` and ``STM1`` are a sentence's, and are not kept between
    readings.
    """
    from Spaces import _concept_alloc_of
    owner = model._concept_owner()
    alloc = _concept_alloc_of(owner)
    ideas = model.symbolSpace.ltm_store
    slots = ideas.episodic_concepts[:len(ideas)].tolist()
    staged = owner.mtm.__dict__.get('_staged_ideas')

    def on_trial(pool):
        if pool is None or not len(pool):
            return 0
        return sum(1 for pair in pool.refs[:len(pool)].tolist() if word in pair and intensity in pair)
    return dict(
        M0=dict(LTM0=len(ideas), naming_word=sum(word in row for row in slots),
                naming_intensity=sum(intensity in row for row in slots),
                naming_both=sum(word in row and intensity in row for row in slots),
                MTM0=0 if staged is None else len(staged)),
        M1=dict(LTM1=dict(word_in_intensity=alloc.parts.find(word, intensity),
                          intensity_in_word=alloc.parts.find(intensity, word)),
                MTM1=on_trial(getattr(owner.mtm, '_candidate_relations', None)),
                MTM_pairs=on_trial(getattr(owner.mtm, '_candidate_pairs', None))))


def mutual(model, word, intensity):
    """Whether the word's column and the intensity's read each other, and
    what interpret gives of the word."""
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    rows = owner._concept_row_of(word), owner._concept_row_of(intensity)
    return dict(each_reads_the_other=rows[1] in store.mutual(rows[0]) and rows[0] in store.mutual(rows[1]),
                objects=owner.definitions.objects(word), interpreted=owner.interpret.referent(word))


def classes_over(model, word, intensity):
    """The concepts that hold both as parts in ``LTM1``, with their orders."""
    from Spaces import _concept_alloc_of
    alloc = _concept_alloc_of(model._concept_owner())
    over = set(alloc.parts.wholes(word)) & set(alloc.parts.wholes(intensity))
    return {int(c): alloc.order_of(int(c)) for c in over - {word, intensity} if c in alloc.concepts}


def state(model, word, intensity):
    from Spaces import _concept_alloc_of
    alloc = _concept_alloc_of(model._concept_owner())
    return dict(tiers=tiers(model, word, intensity), classes=classes_over(model, word, intensity),
                orders=(alloc.order_of(word), alloc.order_of(intensity)),
                mutual=mutual(model, word, intensity))


def answered(model, monkeypatch, row, answer, *, train=True, optimizer=None):
    """``row`` read with ``answer`` as its supervised answer (the output
    error is the penalty); what the model answered."""
    from test_item17_echo import echo
    data = model.inputSpace.data
    monkeypatch.setattr(data, 'has_supervised_outputs', True)
    monkeypatch.setattr(data, 'text_answers', {'train': [answer], 'validation': []})
    try:
        batch = echo(model, 0, row, train=train, optimizer=optimizer or model.getOptimizer())
        return None if batch is None else batch.outputPred
    finally:
        model.End()
        monkeypatch.setattr(data, 'has_supervised_outputs', False)


@pytest.fixture(scope="module")
def taught(tmp_path_factory):
    """One model: the word and the intensity each known alone (A), then
    conditioned in both directions (B)."""
    from test_item16_naming import naming_model, said_back
    from test_item16_scene_field import known, present
    from test_item17_echo import answer_text
    from reading_fixtures import use_eager_reading
    record = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        model = naming_model(tmp_path_factory.mktemp("meta"), monkeypatch)
        use_eager_reading(monkeypatch)
        word_row, intensity_row = dict(text=WORD, scene=None), dict(text='', scene=[PIXEL])
        level = torch.tensor([[LEVEL]])
        try:
            known(model, [word_row])
            record['said'] = said_back(model, monkeypatch, [WORD])
            known(model, [intensity_row])
            word, intensity = concepts(model)
            record['concepts'] = (word, intensity)
            record['alone'] = None if None in (word, intensity) else state(model, word, intensity)
            if None not in (word, intensity):
                optimizer = model.getOptimizer()
                # The word, then the intensity, the intensity its answer. An
                # answer the model cannot score is recorded, and that
                # direction is then presented with no penalty.
                refused = None
                for _ in range(ROUNDS):
                    try:
                        if refused is None:
                            answered(model, monkeypatch, word_row, level, optimizer=optimizer)
                    except (RuntimeError, TypeError, NotImplementedError) as error:
                        refused = f'{type(error).__name__}: {error}'
                    if refused is not None:
                        present(model, [word_row])
                    present(model, [intensity_row])
                    # The intensity, then the word, the word its answer.
                    answered(model, monkeypatch, intensity_row, WORD, optimizer=optimizer)
                    present(model, [word_row])
                record['intensity_answer_refused'] = refused
                record['conditioned'] = state(model, word, intensity)
                with torch.no_grad():
                    record['answer_to_intensity'] = answer_text(
                        answered(model, monkeypatch, intensity_row, WORD, train=False))
        finally:
            model.End()
    return record


def test_a_a_word_and_an_intensity_of_two_classes(taught):
    """The word ``two`` and the intensity 2 are each a concept, of order
    zero, one a word and the other an intensity; nothing yet links them at
    M1, neither reads the other, and the word has no object."""
    word, intensity = taught['concepts']
    alone = taught['alone']
    print(f"A said back {taught['said']}; the word {WORD!r} {word}, the intensity {PIXEL[3]} steps "
          f"{intensity}; alone: {alone}")
    assert word is not None and intensity is not None and word != intensity
    assert alone['orders'] == (0, 0)
    assert alone['tiers']['M1']['LTM1'] == dict(word_in_intensity=None, intensity_in_word=None)
    assert not alone['classes']
    assert alone['mutual'] == dict(each_reads_the_other=False, objects=(), interpreted=None)


def test_b_alternation_makes_the_word_and_the_intensity_read_each_other(taught):
    """After serial presentation in both directions, each with its output
    error, the word and the intensity read each other: interpret of the word
    is the intensity."""
    got = taught['conditioned']
    print(f"B after {ROUNDS} rounds each way: {got}; the intensity is answered with "
          f"{taught['answer_to_intensity']!r}; the intensity as the word's answer ({LEVEL:.4f}): "
          f"{'scored' if taught['intensity_answer_refused'] is None else taught['intensity_answer_refused']}")
    word, intensity = taught['concepts']
    # Each direction has its output error.
    assert taught['intensity_answer_refused'] is None
    assert taught['answer_to_intensity'] == WORD
    assert got['mutual']['each_reads_the_other'] and got['mutual']['interpreted'] == intensity


def test_c_a_word_and_its_object_read_each_other_through_their_columns(tmp_path, monkeypatch):
    """Stated (``InterpretLayer.define``), the word and the intensity read
    each other: the word's row one order up reads the intensity's
    pass-through, and the intensity's row one order up reads the word's.
    Both keep order zero, no concept is made over the two, and interpret
    gives the intensity of the word and the word of the intensity; the next
    readings keep it so."""
    from Spaces import _concept_alloc_of
    from test_item16_naming import naming_model
    from test_item16_scene_field import known, present
    from reading_fixtures import use_eager_reading
    model = naming_model(tmp_path, monkeypatch)
    use_eager_reading(monkeypatch)
    word_row, intensity_row = dict(text=WORD, scene=None), dict(text='', scene=[PIXEL])
    try:
        known(model, [word_row])
        known(model, [intensity_row])
        word, intensity = concepts(model)
        assert None not in (word, intensity)
        owner = model._concept_owner()
        alloc = _concept_alloc_of(owner)
        store = alloc.layer(0)
        before = state(model, word, intensity)
        made = set(alloc.concepts)
        assert owner.interpret.define(word, intensity)
        unchanged = set(alloc.concepts) == made
        rows = owner._concept_row_of(word), owner._concept_row_of(intensity)
        columns = store.columns()
        raised = columns[rows[0]][1], columns[rows[1]][1]
        # Each raised row reads its own row below (its slot's diagonal) and
        # the other's: the trace from the word to the intensity and back.
        read = [sorted(store.pass_through_row(column) for column in store.stated_columns(row)) for row in raised]
        linked = state(model, word, intensity)
        for _ in range(model._concept_owner().concept_mint_count + 1):
            present(model, [word_row])
            present(model, [intensity_row])
        after = state(model, word, intensity)
        back = owner.interpret.reverse(intensity)
    finally:
        model.End()
    print(f"C before: {before['mutual']}; stated: raised rows {raised} reading {read}, {linked['mutual']}; "
          f"after the readings: {after}")
    assert not before['mutual']['each_reads_the_other']
    assert [store.row_order(row) for row in raised] == [1, 1]
    assert read == [sorted(rows), sorted(rows)]
    assert unchanged
    for got in (linked, after):
        assert got['mutual'] == dict(each_reads_the_other=True, objects=(intensity,), interpreted=intensity)
        assert got['orders'] == (0, 0)
        assert not got['classes']
    assert back == word
