"""Output places belong to the supervised target, read only at scoring."""
import torch

from AgeChart import echo_lesson
from Output import AnswerConstruction


def test_echo_lesson_scores_the_answer_at_its_byte_offset(tmp_path, monkeypatch):
    from test_item14_single_output import running
    from test_item17_places import nominate
    cases = echo_lesson()
    for case in cases[:3]:
        assert case.answer.place == case.text.encode().index(case.answer.encode())
    assert len({case.answer.place for case in cases[:3]}) == 3
    for case in cases:
        data = case.text.encode()
        assert data[case.answer.place:].split(b' ')[0] == case.answer.encode()

    target = next(case.answer for case in cases if case.answer.place > 0)
    model = running(tmp_path, monkeypatch, 'attend done')
    try:
        nominate(model, (str(target),))
        emitted = torch.zeros(1, 1, 16, dtype=torch.long)
        amounts = torch.zeros(1, 16, 256)
        for offset, byte in enumerate(target.encode()):
            emitted[0, 0, target.place + offset] = byte
            amounts[0, target.place + offset, byte] = 1.
        for trace in ((), ({'operation': 'output:single'},)):
            result = AnswerConstruction(actual=emitted, derivation=None, trace=trace, byte_amounts=amounts)
            at_word = model._output_target_cost(result, [target])
            at_start = model._output_target_cost(result, [str(target)])
            assert at_word < at_start
    finally:
        model.End()
