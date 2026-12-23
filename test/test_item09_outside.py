"""Replayable member streams and vectorized constituent stamping."""
import secrets
from types import SimpleNamespace

import pytest
import torch


def test_trial_replays_distinct_private_member_streams():
    from MemberCut import MemberCut, measurement_draws

    def draws(trial):
        with measurement_draws(trial):
            streams = []
            for _ in range(2):
                cut = MemberCut(8, 2, 4, dimension=8, decay=.1, code_rate=.1,
                                min_uses=2, device='cpu')
                cut.admit([2, 5])
                streams.append(cut.codes.clone())
            return torch.stack(streams)

    trial = secrets.randbits(32)
    state = torch.get_rng_state()
    first = draws(trial)
    assert torch.equal(first, draws(trial))
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(first, draws(trial + 1))
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize('shape', [(3, 8), (3, 4, 8)])
def test_radix_stream_clock_and_packed_stamp_match_indexed_writes(shape):
    from Occurrence import event_positions
    from Spaces import PartSpace, event_when_encoding
    from WhereRegistry import WhereRegistry

    registry = WhereRegistry([('text', 32)])
    width = 2 * registry.grid.size(-1)
    sub = SimpleNamespace(nWhat=16, nWhere=width, nWhen=4,
                          whereEncoding=registry.encoding, whenEncoding=event_when_encoding(4))
    cols = tuple(range(16, 16 + width))
    space = SimpleNamespace(subspace=sub, where_registry=registry, _meronomy_words=True,
                            _radix_where_indices=cols, _document_position=torch.arange(shape[0]))
    x = torch.rand(*shape, 16, requires_grad=True)
    offsets = torch.randint(-1, 32, shape)
    offsets[0] = -1
    expected = torch.nn.functional.pad(x, (0, width + 4))
    expected[..., cols] = registry.encode('text', offsets)
    expected[..., -4:] = sub.whenEncoding.encode(event_positions(space, shape, device=x.device))
    actual = PartSpace._radix_code_events(space, x, offsets)
    assert torch.equal(expected, actual)
    upstream = torch.randn_like(expected)
    for a, b in zip(*(torch.autograd.grad(y, (x, registry.grid), upstream)
                      for y in (expected, actual)), strict=True):
        assert torch.equal(a, b)
