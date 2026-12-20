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
