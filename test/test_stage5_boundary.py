import torch
from Memory import STMChunks as C
from HostReads import HostReads, accelerator_rules


def test_48_lane_reset_preserves_unrelated_rows_and_shared_children(monkeypatch):
    from TemporaryPools import BindSymbolLinks
    state = list(C.empty(48, 8, 16, nodes=256))
    state[C.BUFFER].uniform_()
    state[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    state[C.CHILDREN][:, 3] = torch.tensor([2, 2])
    state[C.ROOTS][:, :2] = torch.tensor([3, 0])
    state = C.with_roots(state, state[C.ROOTS])
    mask = torch.arange(48) % 3 != 0
    expected = C.clear(state, mask[:, None] & C.held(state))
    def expensive(*args):
        raise AssertionError('a full row reset has no surviving roots')
    monkeypatch.setattr(BindSymbolLinks, 'closure', expensive)
    with accelerator_rules(), HostReads() as census:
        result = C.soft_reset_rows(state, mask)
    census.assert_boundary()
    for a,b in zip(expected,result,strict=True):
        assert torch.equal(a,b)


def test_unresolved_mentions_count_as_misses():
    from stage5_learning import scores
    report = scores([dict(family='pronoun', binding=dict(correct=False, resolved=False)),
                     dict(family='determiner_conflict', rows=dict(correct=False, resolved=True))])
    assert report['pronoun'] == dict(cases=1, resolved=0, correct=0)
    assert report['determiner_conflict'] == dict(cases=1, resolved=1, correct=0)


def test_compose_silence_closes_unread_word_loophole_without_double_charging():
    from types import SimpleNamespace
    import Models
    active = torch.tensor([True, True, True])
    # Stream 0: words present, tried 1 round, depth 0, arrival 0 -> MUST pay compose.silence.
    # Stream 1: words present, tried 0 rounds (not_trying owns it) -> MUST NOT pay compose.silence.
    # Stream 2: no words present, tried 1 round -> MUST NOT pay compose.silence.
    word_mask = torch.tensor([[True, False], [True, False], [False, False]])
    lang_depths = torch.tensor([[0], [0], [0]])
    lang = [None] * 12
    lang[6] = torch.zeros(3, 1)
    lang[10] = torch.zeros(3, 1, 3)
    lang[11] = lang_depths
    obs = dict(arrival_count=torch.zeros(3, dtype=torch.long), record=SimpleNamespace(root=torch.zeros(3, 1)),
               reference_plans=(), rejected_literals=None)
    booked = []
    fake = SimpleNamespace(
        _tensor_pushed_ideas=torch.zeros(3, 2, 1),
        inputSpace=SimpleNamespace(_word_active_mask=word_mask),
        _sentence_operators=SimpleNamespace(answer=None, rounds=torch.tensor([1, 0, 1])),
        _trial_understanding=lambda *a, **k: obs['record'],
        _sentence_observation=lambda *a, **k: obs,
        _publish_sentence_scratch=lambda *a, **k: None,
        _sentence_reconstruction=False,
        reconstruct_in_loop=False,
    )
    orig_add = Models.Error.add
    def spy(reg, name, value, *a, **k):
        if name == 'compose.silence':
            booked.append(value.detach().clone())
        return orig_add(reg, name, value, *a, **k)
    Models.Error.add = spy
    try:
        Models.BasicModel._sentence_path_cost(fake, (None, lang, None), 0, active)
    finally:
        Models.Error.add = orig_add
    assert booked and booked[0].tolist() == [1., 0., 0.]
