"""The age-six gate scores the current student's scalar reply to every pair."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import Assessment
import Output


@pytest.mark.parametrize('reply,status,mse', [
    ([0., 1., 1., 0.], 'passed', 0.),
    ([1., 0., 0., 1.], 'failed', 1.),
    (None, 'failed', None),
])
def test_same_text_student_xor_answers(monkeypatch, reply, status, mse):
    seen = []
    model = SimpleNamespace(
        inputSpace=SimpleNamespace(model_type='embedding', prepInput=lambda rows: seen.extend(rows) or rows),
        outputSpace=SimpleNamespace(prepOutput=lambda rows: torch.stack(rows)),
        _last_answer_construction=object())
    model.runBatch = lambda **kw: (SimpleNamespace(outputPred=torch.zeros(4, 1)), None)
    monkeypatch.setattr(Assessment, 'preserved', lambda student: nullcontext())
    def read(student, construction):
        assert student is model and construction is model._last_answer_construction
        return None if reply is None else torch.tensor(reply)[:, None]
    monkeypatch.setattr(Output, 'intensity', read)
    result = Assessment._xor_result(model)
    assert seen == ['0 xor 0', '0 xor 1', '1 xor 0', '1 xor 1']
    assert result['status'] == status
    assert result.get('mse') == mse
