import torch


def test_markov_distance_uses_live_mentions_across_clock_domains():
    from IdentityCredit import mention_lag
    active = torch.tensor([[True, True, False, True]])
    ticks = torch.tensor([[307, 345, 1000, 0]])
    assert mention_lag(ticks, active)[active].tolist() == [2, 1, 3]
    assert torch.equal(mention_lag(ticks, active)[active],
                       mention_lag(torch.tensor([[1, 2, -1, 0]]), active)[active])


def test_close_distance_resolves_adjacent_mentions():
    from ReferenceClose import close_gap
    assert close_gap(1).shape == (4,)
    assert close_gap(1)[1] == .5 and close_gap(2)[1] == 1 / 3
    assert torch.isfinite(close_gap(0)).all()


def test_reservation_loss_is_bounded_without_flattening_large_errors():
    from IdentityCredit import reservation_error
    losses = torch.tensor([0., 1., 1.41, 1.58, 10.9, 13.6], requires_grad=True)
    result = reservation_error(losses)
    assert not result.requires_grad and result[0] == 0 and result[-1] < 1
    assert torch.all(result[1:] > result[:-1])


def test_prediction_backs_off_to_known_kind_without_equating_unknowns():
    from types import SimpleNamespace as NS
    from ReferenceClose import ReferenceClose
    from Memory import NULL_CONCEPT
    entries = {i: NS(kind=k) for i, k in enumerate((10, 10, 20, None, NULL_CONCEPT))}
    pool = NS(entries=entries, token_of=lambda x: x)
    resolver = NS(components=NS(owner=NS(mtm=pool)),
                  _matching_participants=lambda predicate: [(1, 0, 0), (2, 2, 2), (3, 0, 3)])
    def read(identity):
        return ReferenceClose.prediction(resolver, identity, torch.ones(8), 0)
    assert read(1) == read(0) == .5
    assert read(2) == read(4) == 0
