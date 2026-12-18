from types import SimpleNamespace

import torch

from AgeChart import chart
from Assessment import assess_age
from Teacher import Teacher


def test_spatial_stage_reserves_wholes_and_reuses_both_parts():
    train = Teacher.practice()['spatial construction']
    age, name, held = chart()[-1]
    assert (age, name) == (18., 'spatial construction')
    assert len(train) == len(held) == 8
    assert {c.answer for c in train}.isdisjoint(c.answer for c in held)
    for part in ('left', 'right'):
        assert {getattr(c, part) for c in train} == {getattr(c, part) for c in held}
        for case in held:
            assert len({c.answer for c in held if getattr(c, part) == getattr(case, part)}) == 2


def test_wordless_assembly_is_scored_on_every_returned_cell(monkeypatch):
    from contextlib import nullcontext
    import Assessment
    monkeypatch.setattr(Assessment, 'preserved', lambda model: nullcontext())
    from data import Data
    data = Data()
    model = SimpleNamespace(inputSpace=SimpleNamespace(data=data, model_type='numeric', inputShape=(28, 28)),
        outputSpace=SimpleNamespace(outputShape=(10, 1)), age=torch.tensor(0.),
        begin_presentation=lambda: None, train=lambda: None, End=lambda: None,
        symbolSpace=SimpleNamespace(soft_reset=lambda: None))
    optimizer = object()
    error = False
    seen = []

    def run(*, batch_override, train, **kw):
        images, targets = batch_override
        assert all(q.split == kw['split'] for q in kw['questions'])
        assert images.shape == (8, 28, 28)
        # Read the two 2 x 3 pieces directly from their separate frames.
        left = images[:, 10:18:4, 1:13:4]
        right = images[:, 10:18:4, 15:27:4]
        assert torch.equal(left[:, :, -1], right[:, :, 0])
        actual = torch.cat((left, right[:, :, 1:]), dim=-1).reshape(8, 10, 1)
        answers = [data.what(q) for q in kw['questions']]
        if train:
            assert torch.equal(torch.stack([a.what for a in answers]), actual)
            assert kw['optimizer'] is optimizer
            assert torch.equal(actual, targets)
        else:
            assert not any(a.available for a in answers)
            assert not targets.any()
            if error:
                actual[0, 0] = 1 - actual[0, 0]
        seen.append(train)
        return SimpleNamespace(outputPred=actual), None

    model.runBatch = run
    Teacher.teach_stage(model, Teacher.practice()['spatial construction'], optimizer)
    report = assess_age(model)
    assert report['age'] == 0
    assert report['rows'][-1]['status'] == 'passed'
    error = True
    row = assess_age(model)['rows'][-1]
    assert row['status'] == 'failed' and row['passed'] == 7
    assert seen == [True, False, False]


def test_mahamudra_stages_are_visible_but_cannot_award_age():
    from AgeChart import measured_rows
    stages = Teacher.proposed_stages()
    assert [(row['age'], row['measure']) for row in stages] == [
        (22, 'One-pointedness'), (23, 'Simplicity'),
        (24, 'One Taste'), (25, 'Non-meditation')]
    assert all(row['practice'] and row['observation'] for row in stages)
    assert all(row['age'] <= 18 for row in measured_rows())
    model = SimpleNamespace(inputSpace=SimpleNamespace(model_type='numeric', inputShape=(1,)),
                            age=torch.tensor(0.))
    report = assess_age(model)
    assert report['proposed_stages'] == stages
    assert report['age'] == 0
    assert all(row['age'] <= 18 for row in report['rows'])
