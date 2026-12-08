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
production charges of a text answer: the single output's
(``SentenceField.answer_charge``) and the generate walk's
(``FieldReverse.answer_pyramid_cost``), as ``_output_target_cost`` chooses.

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
    """The finding's three numbers: one answer, "Felix." said at a grade
    below one, charged against three wanted texts. Wanted silence costs it
    nothing: the charge reads only the wanted text's extent, so nothing
    wanted is nothing missed. "Fylix." wanted costs it less than "Felix."
    wanted: "Felix." holds the forms "Felix" and "Felix." at its places,
    whose presence is the product of the graded bytes' amounts (about .6^5),
    so most of its content is not matched; "Fylix." holds neither. At full
    grade the order is the right one again."""
    from SentenceField import answer_charge
    for grade in GRADES:
        answer = spoken(WANTED, grade)
        right, misspelt, silent = (float(answer_charge(model, answer, wanted)[0])
                                   for wanted in (WANTED, MISSPELT, ''))
        assert silent == 0.
        assert misspelt < right
    whole = spoken(WANTED)
    assert float(answer_charge(model, whole, WANTED)[0]) < float(answer_charge(model, whole, MISSPELT)[0])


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
