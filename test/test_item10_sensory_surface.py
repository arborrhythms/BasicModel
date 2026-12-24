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
                assert 'blink' not in model.attention.control.TREE_OPERATORS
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
    explicit = run(dict(sensoryField=False))
    torch.testing.assert_close(implicit, explicit, atol=0, rtol=0)


def _menu_rows(network):
    """Attention's learned menu: the cost critic's rows, one to each named
    operator and one to idle (``OperatorCritic``; the dense and Sigma/Pi
    policy heads went with the Bellman chooser, d557574741)."""
    critic = network.critic
    return critic.names, tuple((name, getattr(critic, name))
                               for name in ('cost_pi', 'cost_sigma', 'bias', 'coverage'))


@pytest.mark.parametrize('sigma_pi', [False, True], ids=['linear', 'sigma_pi'])
def test_enabling_blink_preserves_checkpoint_menu_and_feedback(tmp_path, monkeypatch, sigma_pi):
    from test_item18_expect import lesson
    mode = {'sigmaPiPredictors': sigma_pi}
    old = lesson(tmp_path, monkeypatch, 'look enqueue imagine done', mode)
    try:
        with torch.no_grad():
            for _, rows in _menu_rows(old.attention.network)[1]:
                rows.normal_()
        new = lesson(tmp_path, monkeypatch, 'look enqueue imagine blink done', dict(sensoryField=True, **mode))
        try:
            assert new.attention.control.rule_names == (*old.attention.control.rule_names, 'blink')
            assert new.attention.control.writes('blink') == new.attention.control.writes('imagine') == {'activation'}
            old_names, old_rows = _menu_rows(old.attention.network)
            names, _ = _menu_rows(new.attention.network)
            # blink joins the named operators; idle stays the last row.
            assert names == (*old_names[:-1], 'blink', 'idle')
            fresh = dict((name, rows.detach().clone()) for name, rows in _menu_rows(new.attention.network)[1])
            new.load_state_dict(old.state_dict(), strict=True)
            for (name, original), (_, loaded) in zip(old_rows, _menu_rows(new.attention.network)[1]):
                assert loaded.size(0) == original.size(0) + 1
                # Every row the checkpoint taught is restored to its operator.
                for row, operator in enumerate(old_names):
                    assert torch.equal(original[row], loaded[names.index(operator)]), (name, operator)
                # blink's rows start as built.
                at = names.index('blink')
                assert torch.equal(loaded[at], fresh[name][at])
        finally:
            new.End()
    finally:
        old.End()
