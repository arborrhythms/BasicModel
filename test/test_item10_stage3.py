"""Synchronous refill, independent stage reads and sentence credit."""
import io
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from Attention import stage_choices
from SensoryField import Surface, SensoryField
from SentenceAttends import Attends


def test_credit_starts_at_the_physical_lane_boundary():
    stub = SimpleNamespace(
        _compose_rounds=SimpleNamespace(stages=True),
        _walk_state=SimpleNamespace(live=torch.ones(2, 1, dtype=torch.bool)),
        _stream_seg_hist=torch.tensor([[0, 0], [0, 0], [1, 0], [1, 1]]),
        decision_column=lambda name: torch.tensor([[True, False, True], [False, True, False]]))
    assert Attends._unread_text(stub, torch.empty(2, 4)).tolist() == [
        [True, False, True, False], [True, True, False, True]]


def test_look_imagine_and_stroke_share_the_old_address():
    scores = torch.tensor([[4., -1., -1., -1., 2., 3.], [4., 8., -1., -1., 2., 3.]])
    live = torch.ones(2, dtype=torch.bool)
    result = stage_choices(scores, torch.ones_like(scores, dtype=torch.bool), torch.zeros(2, 3),
                           ~live, live, live, ~live, 2, 3, 4, 6, 4, 0., 1)
    assert result['stages'].actions.tolist() == [[0, 5, 4], [6, 6, 1]]
    prior = Surface(SensoryField.empty((2, 3, 1)), torch.tensor([[1, 2], [1, 2]]), live.long())
    projection = prior.imagine(torch.ones(1, 2, 2), result['tree'] == 1)
    looked = prior.observe(torch.tensor([0]), torch.ones(1, 2, 2, 2),
                           torch.tensor([[False, True], [False, False]]), live.long())
    merged = looked.commit_image(projection)
    assert merged.focus.tolist() == [2, 1]
    assert merged.field.img_count[:, :, 0].tolist() == [[0, 1, 0], [0, 0, 0]]
    assert merged.field.obs_count[:, :, 0].tolist() == [[0, 0, 1], [0, 0, 0]]
    assert not prior.field.obs_count.any()


def test_synchronous_modal_encounters():
    from SensoryField import encounter
    noise = torch.rand(128, 2) * .5 + .5
    expected = torch.eye(2).repeat(64, 1)
    awake = encounter(noise, expected, 0.)
    dream = encounter(noise, expected, 1.)
    assert torch.equal(awake.experience, noise)
    assert torch.equal(dream.experience, noise * expected)
    assert torch.equal(dream.experience > 0, expected.bool())
    assert torch.equal(dream.surprise, awake.surprise)
    assert torch.equal(awake.imagined, expected)
    contrary = encounter(torch.tensor([0., 1.]), torch.tensor([1., 0.]), .5)
    assert torch.equal(contrary.experience, torch.tensor([0., .5]))
    assert torch.equal(contrary.surprise, torch.tensor([-1., 1.]))


def test_synchronous_sum_silent_gate_and_position():
    from MotorCortex import empty_canvas, sum_stroke
    canvas = empty_canvas(1, 2, 2, 1, device='cpu', dtype=torch.float32)
    m = torch.zeros(1, requires_grad=True)
    weights = torch.tensor([[[.25, .125]]], requires_grad=True)
    stroke = (torch.tensor([[[1, 2]]]), weights, torch.ones(1, 1, 1))
    silent = sum_stroke(canvas, stroke, m)
    for before, after in zip(canvas, silent):
        assert torch.equal(before, after)
    loss = (silent[1] - 1).square().sum()
    dm, dw = torch.autograd.grad(loss, (m, weights))
    assert dm.item() < 0 and not dw.any()
    once = sum_stroke(canvas, stroke, torch.ones_like(m))
    twice = sum_stroke(once, stroke, torch.ones_like(m))
    assert twice[3].item() == 1
    assert torch.equal(twice[1][:, :1], 2 * weights)


def test_telescope_ordered_attachments_preserve_one_opening():
    """Given the two readings, measure might/must without a new witness."""
    from SyntheticMath import clause_examples
    from SensoryField import encounter
    scene = 'I saw the man with the telescope'
    cases = [c for c in clause_examples('test') if c.text == scene and c.context]
    assert {c.answer for c in cases} == {'I', 'the man'}
    # The two addresses denote the shared seeing and using the instrument.
    source = torch.tensor([[1., 0.], [1., 1.]])
    witness = encounter(source, torch.ones_like(source), .1)
    original = witness.imagined.clone()
    for readings in (cases, cases[::-1]):
        focus = torch.tensor([[[1., 0.], [float(c.answer == 'I'), float(c.answer != 'I')]]
                              for c in readings])
        views = encounter(witness.observed, focus, 1.)
        seeing, using = views.experience[..., 0].bool().unbind(1)
        assert seeing.all() and using.any() and not using.all()
        premise = torch.tensor([c.answer == 'I' for c in readings])
        assert using[premise].all() and not using.all()
        assert torch.equal(witness.imagined, original)
        assert torch.equal(witness.observed, source)


def test_bea_focus_preserves_roles_and_source_stamp():
    """Bea stayed late to help me. Distinguish attention from role reversal."""
    from SensoryField import encounter
    words = 'Bea stayed late to help me'.split()
    roles = (words.index('Bea'), words.index('me'))
    raw = torch.ones(len(words), 2)
    opening = encounter(raw, torch.ones_like(raw), 0.)
    focus = torch.zeros_like(raw)
    focus[roles[1], 0] = 1
    first = encounter(opening.observed, focus.clone(), 1.)
    focus[words.index('late'), 0] = 1
    second = encounter(opening.observed, focus, 1.)
    assert second.experience[2, 0] > first.experience[2, 0]
    assert torch.equal(second.experience[list(roles)], first.experience[list(roles)])
    assert not torch.equal(second.experience[list(roles)], second.experience[list(reversed(roles))])
    assert opening.imagined.eq(1).all()
