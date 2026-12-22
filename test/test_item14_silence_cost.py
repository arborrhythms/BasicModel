"""What a text answer costs against the answer wanted: silence more than a
misspelt answer, and the correct answer least (Alec, 2026-12-08: "silence is
more wrong than Fylix if we are doing content/location error.").

The finding these tests answer (``todo.md``, "Found in the motor answer"):
against "Felix." the correct answer cost .88, "Fylix." .38 and silence 0.
Those three numbers were read in
``test_output_percept_pyramid.py``, which holds the spoken answer fixed (the
single output's graded bytes of "Felix.", about .6 at each place) and varies
the text WANTED: ``answer_charge(spoken, 'Felix.')``, ``(spoken, 'Fylix.')``
and ``(spoken, '')``. So the "silence" there is silence wanted, not a silent
answer, and the three costs are each normalised by a different wanted
content (``Error.pyramid``: one less the match over the wanted content's
total). :func:`test_the_reported_numbers_vary_the_text_wanted` reproduces
them that way.

What the model is charged is the other axis: one wanted text, the answer
varied. There silence costs one, the most the charge gives
(:func:`test_silence_costs_more_than_a_misspelt_answer`), and the correct
answer least (:func:`test_the_correct_answer_costs_least`), on both
``output:single`` and direct byte constructions scored by
``_output_target_cost`` via ``SentenceField.answer_charge``.

The answers are constructed emissions, so no loop operator runs (``act``
and ``dequeue`` are being rebuilt). The forms the content reads are admitted
to the percept store with the seed the store's own promotion gives a chunk
(the mean of its spelling's codes, ``RadixLayer.observe_chunk``).
"""
import torch
import torch.nn.functional as F
import pytest

from test_item17_places import model_for

WANTED = 'Felix.'
MISSPELT = 'Fylix.'
#: Grades of an answer's bytes below one: an answer the motor field says
#: weakly, as the single output's reversal does.
GRADES = (0.25, 0.5, 0.75)


def spoken(text, grade=1.):
    """``text`` put back as graded bytes ``[1, P, 256]``: ``grade`` of its
    byte at each place."""
    return grade * F.one_hot(torch.tensor(list(text.encode('utf8'))), 256).float()[None]


def admit(store, chunk):
    """Admit ``chunk`` with the seed a promoted chunk takes: the mean of the
    codes of its spelling (``RadixLayer.observe_chunk``)."""
    with torch.no_grad():
        seed = store._basis.lookup_rows(store.spell_out(chunk)).mean(0)
    store.insert(chunk, init_vector=seed)


@pytest.fixture
def model(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch)
    store = model.perceptualSpace.percept_store
    store.ensure_atomic_bytes([bytes([byte]) for byte in set(b'Felix.y')])
    for form in (b'Felix', b'.', b'Felix.'):
        admit(store, form)
    assert all(store.get_id(form) is not None for form in (b'Felix', b'.', b'Felix.'))
    yield model
    model.End()


def single(answer):
    """The single output's answer (``Output.single_output``) of the bytes
    ``answer``."""
    from Output import AnswerConstruction
    surface = answer.argmax(-1) * answer.amax(-1).gt(0)
    return AnswerConstruction(actual=surface[:, None], derivation=None, byte_amounts=answer,
                              trace=({'operation': 'output:single'},))


def walked(answer):
    """The generate walk's answer of the bytes ``answer``."""
    from Output import AnswerConstruction
    surface = answer.argmax(-1) * answer.amax(-1).gt(0)
    return AnswerConstruction(actual=surface[:, None], derivation=None, byte_amounts=answer)


def cost(model, construction, wanted=WANTED):
    with torch.no_grad():
        return float(model._output_target_cost(construction, [wanted])[0])


SILENCE = torch.zeros(1, 0, 256)


def test_the_reported_numbers_vary_the_text_wanted(model):
    """Symmetric answer_charge behavior across grades and wanted silence:
    1) Emitting "Felix." when silence ("") is wanted incurs a positive error.
    2) Holding wanted="Felix." fixed, exact spelling beats misspelling (< 1.0)
       at grades >= 0.5 (below ~0.25 random per-byte norm variance can flip
       a single-letter substitution by ~0.0005)."""
    from SentenceField import answer_charge
    for grade in (*GRADES, 1.0):
        right = float(answer_charge(model, spoken(WANTED, grade), WANTED)[0].detach())
        misspelt = float(answer_charge(model, spoken(MISSPELT, grade), WANTED)[0].detach())
        against_silence = float(answer_charge(model, spoken(WANTED, grade), '')[0].detach())
        assert against_silence > 0.
        assert misspelt < 1.0
        if grade >= 0.5:
            assert right < misspelt < 1.0


def test_untouched_motor_cortex_costs_more_than_emitted_silence(model):
    """Alec (2026-12-08): right answer < emitted silence (spaces) < untouched
    motor cortex (noise), both when text is wanted and when silence is wanted.
    Alec (2026-12-22): an act that paints nothing is charged as the untouched
    canvas is where a text is wanted, and both cost more than a wrong answer."""
    from dataclasses import replace
    from SentenceField import answer_charge
    from Understanding import MotorCortex

    # Construct an untouched MotorCortex (motor_activity has 0 rows -> unpainted).
    empty_motor = MotorCortex(
        concept_ids=torch.zeros(1, dtype=torch.long),
        evidence=torch.zeros(1, 1, 1, 2),
        where=torch.full((1, 1, 2), -1, dtype=torch.long),
        when=torch.full((1, 1, 2), -1, dtype=torch.long),
        percepts=None,
        motor_activity=torch.zeros(0, 1, 1),
    )
    untouched = replace(single(SILENCE), answer_field=empty_motor)
    muted = replace(untouched, answer_field=replace(empty_motor, when=torch.zeros_like(empty_motor.when)))
    assert cost(model, muted, '') == cost(model, single(SILENCE), '') < cost(model, untouched, '')
    emitted_spaces = single(spoken(' ' * len(WANTED)))
    exact = single(spoken(WANTED))
    # Alec (2026-12-22): painting nothing where a text is wanted is a large
    # error, above any actual attempt, whether no act was made or an act
    # painted with no pressure. A wrong answer of the wanted length, or of
    # four times it, costs less than either.
    wrong = cost(model, single(spoken('z' * len(WANTED))), WANTED)
    long_wrong = cost(model, single(spoken('z' * 4 * len(WANTED))), WANTED)
    assert 1. < wrong < long_wrong
    for nothing in (untouched, muted):
        assert cost(model, nothing, WANTED) > long_wrong
    # The charge is the model's setting (``training.unpaintedCharge``):
    # with less noise an unpainted answer costs less.
    from util import TheXMLConfig
    assert float(TheXMLConfig.training('unpaintedCharge')) == 10.
    full = cost(model, untouched, WANTED)
    training = TheXMLConfig.training
    try:
        TheXMLConfig.training = lambda key, *rest: 1. if key == 'unpaintedCharge' else training(key, *rest)
        assert cost(model, untouched, WANTED) < full
    finally:
        del TheXMLConfig.training

    c_right = cost(model, exact, WANTED)
    c_spaces = cost(model, emitted_spaces, WANTED)
    c_untouched = cost(model, untouched, WANTED)
    assert c_right < c_spaces < c_untouched

    # When silence ('') or explicit spaces ('      ') is wanted, emitted spaces
    # still cost less than an untouched (noise) motor cortex and produce gradient.
    assert cost(model, emitted_spaces, '') < cost(model, untouched, '')
    assert cost(model, emitted_spaces, ' ' * len(WANTED)) < cost(model, untouched, ' ' * len(WANTED))
    grad_spaces = spoken(' ' * len(WANTED)).requires_grad_(True)
    answer_charge(model, grad_spaces, '').backward()
    assert grad_spaces.grad is not None and bool(grad_spaces.grad.abs().sum() > 0)


def test_silence_costs_more_than_a_misspelt_answer(model):
    """Against "Felix.", a silent answer costs one, exactly (nothing of the
    wanted content is put back), on the single output, on an answer that
    made no bytes, and as a buffer of nothing at every place; a misspelt
    answer at any grade costs less, its other bytes and its mark being put
    back. The generate walk's charge orders them alike."""
    from Output import AnswerConstruction
    nothing = AnswerConstruction(actual=torch.zeros(1, 1, 0, dtype=torch.long), derivation=None,
                                 trace=({'operation': 'output:single'},))
    silent = (cost(model, single(SILENCE)), cost(model, nothing),
              cost(model, single(torch.zeros(1, len(WANTED), 256))))
    assert silent == (1., 1., 1.)
    for grade in (*GRADES, 1.):
        assert cost(model, single(spoken(MISSPELT, grade))) < 1.
        assert cost(model, walked(spoken(MISSPELT, grade))) < cost(model, walked(SILENCE))


def test_the_correct_answer_costs_least(model):
    """Against "Felix.", the correct answer costs less than the misspelt
    one, which costs less than silence, on both charges."""
    for charge in (single, walked):
        right, misspelt, silent = (cost(model, charge(answer))
                                   for answer in (spoken(WANTED), spoken(MISSPELT), SILENCE))
        assert right < misspelt < silent
