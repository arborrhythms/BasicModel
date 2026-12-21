"""Sensation owns the receipt. Imagination can only paint an image."""
import pytest
import torch

from SentenceAttends import Attends, AttendBuffer
from SensoryField import Surface


def test_blink_and_rollover_have_distinct_ownership():
    where = torch.tensor([[[0, 1]], [[1, 2]]])
    on = torch.tensor([True, True])
    surface = Surface.open(where, where, 2, 4)
    surface = surface.observe(torch.tensor([2]), torch.ones(1, 2, 1, 2), on[:, None], torch.zeros_like(on, dtype=torch.long))
    surface = surface.imagine(torch.ones(4, 2, 2), on)
    ids = torch.tensor([[2], [1]])
    strength = torch.ones(2, 1)
    unit = torch.tensor([0, 1])
    painted = (ids, strength, strength, unit)
    held = AttendBuffer(unit, ids, strength, {'index': unit}, painted, strength, surface)
    mask = torch.tensor([True, False])
    cleared = held.blink(mask)
    assert all(old is new for old, new in zip(held[:-1], cleared[:-1]))
    for old, new in zip(surface.field, cleared.surface.field):
        assert not new[0].any() and torch.equal(new[1], old[1])
    reset = Attends._reset_lane_buffer(held, mask)
    assert reset.unit.tolist() == [-1, 1]
    assert reset.painted[0].tolist() == [[-1], [1]]
    torch.testing.assert_close(reset.surface, cleared.surface, rtol=0, atol=0)


def test_flag_off_matches_implicit_default_exactly(tmp_path, monkeypatch):
    from test_item18_expect import lesson, read
    from test_item17_places import nominate
    from test_item14_tree_operators import supplied

    def run(options):
        with monkeypatch.context() as patch:
            model = lesson(tmp_path, patch, 'look enqueue imagine done', options)
            try:
                assert not model.sensory_field_enabled
                assert model.sensory_permeability == .1
                assert 'blink' not in model.languageSpace.TREE_OPERATORS
                nominate(model, ('alpha',))
                supplied(model, patch, ['imagine'])
                with torch.no_grad():
                    read(model, 'alpha')
                assert model.sensory_readout() is None
                fields = model._sentence_look_fields[0]
                return tuple(item['field'].evidence.clone() for item in fields), torch.get_rng_state()
            finally:
                model.End()

    initial = torch.get_rng_state()
    implicit = run({})
    torch.set_rng_state(initial)
    explicit = run(dict(sensoryField=False, projectOnDemand=False))
    torch.testing.assert_close(implicit, explicit, atol=0, rtol=0)


def _menu_rows(network):
    """Attention's learned menu rows, the axis that runs over the menu and
    the rows there to each entry: the dense head and bias, or a Sigma/Pi
    head's last stage's output rows and offsets, two literals (for, against)
    to an entry; and the progress preferences."""
    if network.use_sigma_pi:
        sigma = network.op_head.stages[-1].sigma
        rows = (('op_head', sigma.weight, 0, 2), ('op_bias', sigma.bias, 0, 2))
    else:
        rows = (('op_head', network.op_head, 0, 1), ('op_bias', network.op_bias, 0, 1))
    return (*rows, ('progress_menu', network.progress_menu, 1, 1))


@pytest.mark.parametrize('sigma_pi', [False, True], ids=['linear', 'sigma_pi'])
def test_enabling_blink_preserves_checkpoint_menu_and_feedback(tmp_path, monkeypatch, sigma_pi):
    from test_item18_expect import lesson
    mode = {'sigmaPiPredictors': sigma_pi}
    old = lesson(tmp_path, monkeypatch, 'look enqueue imagine done', mode)
    try:
        with torch.no_grad():
            for _, rows, _, _ in _menu_rows(old.attention_network):
                rows.normal_()
        new = lesson(tmp_path, monkeypatch, 'look enqueue imagine blink done', dict(sensoryField=True, **mode))
        try:
            assert new.languageSpace.rule_names == (*old.languageSpace.rule_names, 'blink')
            assert new.languageSpace.writes('blink') == new.languageSpace.writes('imagine') == {'activation'}
            fresh = dict((name, rows.detach().clone()) for name, rows, _, _ in _menu_rows(new.attention_network))
            new.load_state_dict(old.state_dict(), strict=True)
            for (name, original, axis, each), (_, loaded, _, _) in zip(_menu_rows(old.attention_network),
                                                                       _menu_rows(new.attention_network)):
                assert loaded.size(axis) == original.size(axis) + each
                assert torch.equal(original, loaded.narrow(axis, 0, original.size(axis)))
                # blink's rows start as built.
                assert torch.equal(loaded.narrow(axis, original.size(axis), each),
                                   fresh[name].narrow(axis, original.size(axis), each))
        finally:
            new.End()
    finally:
        old.End()
