"""Fixed-capacity ownership checks for the learned WholeSpace property basis."""

from __future__ import annotations

import math
import os
import sys
import types
import warnings

import pytest
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT = os.path.dirname(_HERE)
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

_CONFIG = os.path.join(_PROJECT, "data", "MM_text_fixture.xml")
_DEFAULTS = os.path.join(_PROJECT, "data", "model.xml")


def _make_model():
    import Language
    import Models
    from util import init_config

    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        model, _ = Models.BasicModel.from_config(_CONFIG)
    return model


def test_wholespace_W_is_fixed_and_its_property_members_are_optimizer_visible():
    model = _make_model()
    ws = model.wholeSpace
    cb = ws.subspace.what
    W = cb.W
    assert cb._capacity_frozen
    assert cb.vq is None
    assert all(param is not W for param in ws.getParameters())
    optimizer = model.getOptimizer(lr=1e-3)
    assert all(param is not W for group in optimizer.param_groups for param in group['params'])
    primitives = cb.primitive_properties.members
    assert sum(param is primitives for group in optimizer.param_groups for param in group['params']) == 1
    cb.replace_W(torch.nn.Parameter(torch.zeros_like(W)))
    assert cb.W is W
    assert torch.count_nonzero(W).item() == 0
    assert all(param is not W for param in ws.getParameters())
    assert all(param is not W for group in optimizer.param_groups for param in group['params'])


def _pending_split(ws, row=0):
    """Row ``row`` ready to divide: enough observations, a centroid whose
    squared length is above the threshold, a unit on each side, and 'a' and
    'b' on either side of the plane normal to the centroid."""
    cut = ws.member_cut
    cut.tally[row] = 8
    cut.side_tally[:, row] = 1
    cut.side_sums[:, row] = 0
    cut.side_sums[0, row, 0], cut.side_sums[1, row, 0] = 1, -1
    cut.mean[row] = 0
    cut.centroid[row] = 0
    cut.centroid[row, 0] = 1
    cut.codes[ord('a')] = 0
    cut.codes[ord('b')] = 0
    cut.codes[ord('a'), 0], cut.codes[ord('b'), 0] = .5, -.5


def test_wholespace_capacity_exhaustion_is_atomic_and_actionable():
    model = _make_model()
    ws = model.wholeSpace
    cb, W = ws.subspace.what, ws.subspace.what.W
    cap = int(cb.nVectors)
    ws._property_rows_used = set(range(cap))
    _pending_split(ws)
    before_W = W.detach().clone()
    before_properties = cb.primitive_properties.members.detach().clone()
    assert ws.maybe_split_property_row(0) is None
    assert cb.W is W
    assert tuple(W.shape) == tuple(before_W.shape)
    assert torch.equal(W, before_W)
    assert torch.equal(cb.primitive_properties.members, before_properties)
    assert ws._property_rows_used == set(range(cap))
    assert not hasattr(ws, 'insert_whole')
    assert not hasattr(cb, 'grow_to')
    with pytest.raises(RuntimeError, match='fixed capacity'):
        cb.replace_W(torch.zeros(cap + 1, W.shape[1]))
    assert cb.W is W
    assert tuple(W.shape) == tuple(before_W.shape)


def test_property_reads_are_rng_neutral_and_admit_no_rows():
    """A property query cannot recreate a word/META allocator or hidden reserve."""
    model = _make_model()
    ws, cb = model.wholeSpace, model.wholeSpace.subspace.what
    W = cb.W.detach().clone()
    before = torch.get_rng_state().clone()
    for text in ('cat', 'dog', '123', 'cat'):
        ws.property_rows_for_bytes(text)
    torch.testing.assert_close(cb.W, W, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), before)
    assert cb.active_row_count() == cb.nVectors
    assert not hasattr(ws, '_paired_next_row')
    assert not hasattr(ws, 'taxonomy')


def test_property_split_uses_an_unused_row_without_replacing_parameters():
    from Spaces import WholeSpace
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    ws = WholeSpace([8, 14], [64, 14], [8, 14])
    cb, W = ws.subspace.what, ws.subspace.what.W
    primitives = cb.primitive_properties.members
    initial = cb.active_row_count()
    _pending_split(ws)
    row = ws.maybe_split_property_row(0)
    assert row is not None and row > 0
    assert cb.W is W
    assert cb.primitive_properties.members is primitives
    assert cb.active_row_count() == initial == 64
    assert cb.primitive_properties.members[row, ord('b')] > 0


def test_empty_wholespace_inventory_has_no_parameter_identity_to_freeze():
    from Spaces import Codebook, WholeSpace
    ws = object.__new__(WholeSpace)
    torch.nn.Module.__init__(ws)
    cb = Codebook()
    cb.nVectors = 0
    object.__setattr__(ws, 'subspace', types.SimpleNamespace(what=cb))
    ws.params = []
    assert cb.W is None
    assert not cb._capacity_frozen
    assert ws.getParameters() == []




def _whole_space():
    from Spaces import WholeSpace
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    return WholeSpace([8, 14], [64, 14], [8, 14])


def test_a_division_teaches_the_new_row_only_the_old_rows_members_on_the_negative_side():
    ws = _whole_space()
    cb, W = ws.subspace.what, ws.subspace.what.W
    primitive = cb.primitive_properties
    _pending_split(ws, row=0)
    cut = ws.member_cut
    # A byte that is no letter lies on the negative side: it is not taught.
    cut.codes[ord('1')] = cut.codes[ord('b')]
    side = cut.cut(0)
    old_members = primitive.coefficients()[0].detach().clone()
    old_W = W.detach().clone()
    row = ws.maybe_split_property_row(0)
    assert row is not None
    members = primitive.coefficients()[row].detach()
    assert members[ord('b')] > .5 and members[ord('a')] < .5
    # Every letter is taught by its side, the rest not at all.
    letters = old_members > 0
    assert torch.equal(members[letters] > .5, side[letters])
    assert not primitive.observed[row, ord('1')] and members[ord('1')] == 0
    assert primitive.observed[row][letters].all() and not primitive.observed[row][~letters].any()
    # The old row keeps every member it had.
    assert torch.equal(primitive.coefficients()[0].detach(), old_members)
    # The weights move apart along the side means' difference, by lbgEpsilon each.
    from util import TheXMLConfig
    eps = float(TheXMLConfig.space('WholeSpace', 'lbgEpsilon'))
    direction = torch.zeros(W.shape[1])
    direction[0] = 1
    torch.testing.assert_close(W[0].detach(), old_W[0] + eps * direction)
    torch.testing.assert_close(W[row].detach(), old_W[0] - eps * direction)
    # The divided row starts again; the codes stay as they were.
    assert not cut.tally[0] and not cut.mean[0].any()
    assert not cut.side_sums[:, 0].any() and not cut.side_tally[:, 0].any()
    assert float(cut.centroid[0, 0]) != 1 and float(cut.separation()[0]) < _setting('lbgThreshold')
    assert cut.codes[ord('b'), 0] == -.5


def _of_squared_length(square, dimension):
    """A centroid whose squared length is exactly ``square``, a power of two:
    one coordinate for an even power, two equal ones for an odd power."""
    power = math.log2(square)
    assert power == int(power)
    centroid = torch.zeros(dimension)
    if int(power) % 2:
        centroid[:2] = 2. ** ((power - 1) / 2)
    else:
        centroid[0] = 2. ** (power / 2)
    return centroid


@pytest.mark.parametrize('tally, square, sides, divides', (
    (0., 1., (1., 1.), True),          # tally lbgMinCount, squared length 1
    (-2. ** -4, 1., (1., 1.), False),  # tally below lbgMinCount
    (0., 0., (1., 1.), False),         # squared length lbgThreshold: not above it
    (0., 1., (1., 0.), False),         # no unit on the negative side
))
def test_a_row_divides_with_enough_observations_separation_and_a_unit_on_each_side(tally, square, sides, divides):
    """The tally is given as its excess over lbgMinCount; a squared length of
    0 is the threshold itself."""
    ws = _whole_space()
    _pending_split(ws, row=5)
    cut = ws.member_cut
    minimum, threshold = _setting('lbgMinCount'), _setting('lbgThreshold')
    cut.tally[5] = minimum + tally
    cut.centroid[5] = _of_squared_length(square or threshold, cut.centroid.shape[-1])
    assert float(cut.separation()[5]) == (square or threshold)
    cut.side_tally[:, 5] = torch.tensor(sides)
    pending = cut.pending(minimum, threshold)
    assert (pending == [5]) is (divides or sides[1] == 0)
    row = ws.maybe_split_property_row(5)
    assert (row is not None) is divides


def test_byte_counts_count_each_byte_in_each_unit():
    from MemberCut import byte_counts
    raw = torch.tensor([[0, 7, 7, 255, 0, 23]])
    units = torch.tensor([[[0, 2], [2, 5], [0, 0]]])
    hist = byte_counts(raw, units)[0]
    assert hist[0, 0] == hist[0, 7] == 1
    assert hist[1, 7] == hist[1, 255] == hist[1, 0] == 1
    assert not hist[2].any() and hist.sum() == 5


def _hand(cut, held, counts, unit_codes, weights):
    """The laws of ``MemberCut`` one unit at a time, by hand in float64."""
    keep, decay, rate = cut.keep, cut.decay, cut.code_rate
    assert rate == 0
    codes = cut.codes.double()
    mean, centroid = cut.mean.double().clone(), cut.centroid.double().clone()
    n = cut.tally.double().clone()
    sums, tally = cut.side_sums.double().clone(), cut.side_tally.double().clone()
    for u in range(len(held)):
        x = counts[u].double() @ codes / counts[u].sum()
        for r in held[u].nonzero().flatten().tolist():
            n[r] = n[r] * keep + 1
            a = 1 / n[r]
            mean[r] = mean[r] + a * (x - mean[r])
            off = x - mean[r]
            sign = 1. if float(off @ centroid[r]) >= 0 else -1.
            centroid[r] = centroid[r] + 4 * decay * (sign * off - centroid[r])
            s = int(sign < 0)
            sums[s, r] = keep * sums[s, r] + (unit_codes[u].double() - weights[r].double())
            tally[s, r] = keep * tally[s, r] + 1
    return dict(mean=mean, centroid=centroid, tally=n, side_sums=sums, side_tally=tally)


def _units(n, members, rows, width, generator=None):
    held = torch.rand(n, rows, generator=generator) < .6
    held[:, -1] = False
    counts = torch.randint(0, 3, (n, members), generator=generator)
    counts[:, 0] += 1
    return held, counts, torch.randn(n, width, generator=generator)


def test_the_mean_centroid_tally_and_side_means_are_the_laws_by_hand():
    """Codes held still (codeRate 0): each row's state after a short sequence
    equals the laws applied one unit at a time; one presentation of the units
    equals presenting them one at a time; the row no unit holds is unchanged."""
    from MemberCut import MemberCut
    cut = MemberCut(5, 4, 3, dimension=2, decay=2. ** -2, code_rate=0)
    single = MemberCut(5, 4, 3, dimension=2, decay=2. ** -2, code_rate=0)
    single.load_state_dict(cut.state_dict())
    weights = torch.randn(4, 3)
    before = {k: v.clone() for k, v in cut.state_dict().items()}
    expected = None
    for n in (3, 6):
        held, counts, unit_codes = _units(n, 5, 4, 3)
        hand = _hand(cut, held, counts, unit_codes, weights)
        cut.observe(held, unit_codes, weights, counts)
        for u in range(n):
            single.observe(held[u:u + 1], unit_codes[u:u + 1], weights, counts[u:u + 1])
        for name, value in hand.items():
            # The state is float32: it is compared at float32's precision.
            torch.testing.assert_close(getattr(cut, name), value.to(torch.float32))
        expected = hand
    assert (cut.tally[:3] > 1).all()
    for name in expected:
        torch.testing.assert_close(getattr(cut, name), getattr(single, name))
    for name in ('mean', 'centroid', 'tally', 'first'):
        assert torch.equal(getattr(cut, name)[3], before[name][3])
    assert torch.equal(cut.side_sums[:, 3], before['side_sums'][:, 3])
    assert torch.equal(cut.side_tally[:, 3], before['side_tally'][:, 3])
    # With codeRate 0 no code moves.
    assert torch.equal(cut.codes, before['codes'])
    # The side means are the side sums over the side tallies.
    for row in range(3):
        if (cut.side_tally[:, row] > 0).all():
            means = cut.side_sums[:, row] / cut.side_tally[:, row, None]
            torch.testing.assert_close(cut.direction(row), (means[0] - means[1]) / (means[0] - means[1]).norm())


@pytest.mark.parametrize('sign', (1., -1.))
def test_one_observation_draws_the_winning_centroid_toward_the_point(sign):
    """The stored centroid wins a point on its side and its reflection the
    point on the other; the winner steps by 4 * decay toward the point, and
    the unit is counted on the winner's side."""
    from MemberCut import MemberCut
    decay = 2. ** -3
    cut = MemberCut(3, 1, 2, dimension=3, decay=decay, code_rate=0)
    cut.codes.copy_(torch.tensor([[.5, 0., 0.], [0., .25, -.5], [0., 0., 0.]]))
    start = torch.tensor([.125, -.25, 0.])
    stored = sign * torch.tensor([.25, .5, 0.])
    cut.mean[0] = start
    cut.centroid[0] = stored
    cut.tally[0] = 4
    counts = torch.tensor([[1, 3, 0]])
    cut.observe(torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 2), torch.zeros(1, 2), counts)
    # The unit's point: one of member 0 and three of member 1.
    x = torch.tensor([.5, .75, -1.5]) / 4
    n = 4 * (1 - decay) + 1
    mean = start + (x - start) / n
    z = x - mean
    assert float(z @ torch.tensor([.25, .5, 0.])) > 0
    s = 1. if float(z @ stored) >= 0 else -1.
    assert s == sign
    torch.testing.assert_close(cut.mean[0], mean)
    torch.testing.assert_close(cut.centroid[0], stored + 4 * decay * (s * z - stored))
    assert float(cut.tally[0]) == n
    assert float(cut.side_tally[0, 0]) == (sign > 0) and float(cut.side_tally[1, 0]) == (sign < 0)


def test_with_no_decay_the_centroid_does_not_move():
    from MemberCut import MemberCut
    cut = MemberCut(4, 1, 2, dimension=3, decay=0, code_rate=0)
    before = cut.centroid.clone()
    cut.observe(torch.ones(5, 1, dtype=torch.bool), torch.zeros(5, 2), torch.zeros(1, 2),
                torch.randint(1, 3, (5, 4)))
    assert torch.equal(cut.centroid, before) and float(cut.tally[0]) == 5


def test_codes_move_by_use_and_stay_within_length_one():
    from MemberCut import MemberCut
    cut = MemberCut(16, 2, 2, dimension=4, decay=2. ** -9, code_rate=2. ** -1)
    before = cut.codes.clone()
    counts = torch.zeros(64, 16, dtype=torch.int32)
    counts[:, :4] = 1
    cut.observe(torch.zeros(64, 2, dtype=torch.bool), torch.zeros(64, 2), torch.zeros(2, 2), counts)
    # The members used moved; the others did not; no code is longer than 1.
    assert not torch.equal(cut.codes[:4], before[:4])
    assert torch.equal(cut.codes[4:], before[4:])
    assert (cut.codes.norm(dim=-1) <= 1 + 2 ** -20).all()
    # No row holds a unit: no row's state changed.
    assert not cut.tally.any() and not cut.mean.any() and not cut.side_tally.any()


_UNITS_PER_MEMBER = 224     # 16 of 16 starts divide exactly from 112


def _two_kinds(cut, units_per_member, kinds=2, row=0, size=4, chunk=256):
    """Units of ``size`` members drawn from one hidden kind each (two kinds,
    each member's kind drawn at random), all held by ``row``."""
    members, rows = cut.codes.shape[0], cut.tally.shape[0]
    kind = torch.rand(members) < .5
    pools = [kind.nonzero().flatten(), (~kind).nonzero().flatten()] if kinds == 2 else [torch.arange(members)]
    total = units_per_member * members // size
    for start in range(0, total, chunk):
        n = min(chunk, total - start)
        which = torch.randint(0, len(pools), (n,))
        counts = torch.zeros(n, members, dtype=torch.int32)
        for u in range(n):
            pool = pools[int(which[u])]
            counts[u].index_add_(0, pool[torch.randint(0, len(pool), (size,))], torch.ones(size, dtype=torch.int32))
        held = torch.zeros(n, rows, dtype=torch.bool)
        held[:, row] = True
        cut.observe(held, torch.zeros(n, 2), torch.zeros(rows, 2), counts)
    return kind


def _setting(name):
    from util import TheXMLConfig, init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    return float(TheXMLConfig.space('WholeSpace', name))


def _model_cut(members=256, rows=1):
    from MemberCut import MemberCut
    return MemberCut(members, rows, 2, dimension=int(_setting('codeDimension')),
                     decay=_setting('propertyPullDecay'), code_rate=_setting('codeRate'))


def test_two_hidden_kinds_are_divided_exactly_on_every_start():
    threshold = _setting('lbgThreshold')
    for start in range(16):
        cut = _model_cut()
        kind = _two_kinds(cut, _UNITS_PER_MEMBER)
        side = cut.cut(0)
        assert torch.equal(side, kind) or torch.equal(side, ~kind), start
        assert cut.pending(_setting('lbgMinCount'), threshold) == [0]


def test_one_kind_alone_does_not_pass_the_threshold():
    cut = _model_cut()
    _two_kinds(cut, _UNITS_PER_MEMBER, kinds=1)
    assert float(cut.separation()[0]) < _setting('lbgThreshold')
    assert cut.pending(_setting('lbgMinCount'), _setting('lbgThreshold')) == []


def test_a_whole_space_divides_two_kinds_of_bytes_into_a_new_row():
    """A row whose members are all 256 bytes, read in units of one hidden kind
    each, divides at reset into itself and a new row holding one kind."""
    ws = _whole_space()
    primitive = ws.subspace.what.primitive_properties
    primitive.teach(20, torch.arange(256), torch.ones(256))
    W = ws.subspace.what.W.detach().clone()
    kind = torch.rand(256) < .5
    pools = [kind.nonzero().flatten(), (~kind).nonzero().flatten()]
    total = _UNITS_PER_MEMBER * 256 // 4
    for start in range(0, total, 512):
        rows, codes, spellings = [], [], []
        for u in range(min(512, total - start)):
            k = int(torch.rand(()) < .5)
            pool = pools[k]
            spellings.append(pool[torch.randint(0, len(pool), (4,))].tolist())
            rows.append([20])
            shift = torch.zeros(W.shape[1])
            shift[0] = 1. if k else -1.
            codes.append(W[20] + shift)
        ws.observe_listed_units(rows, torch.stack(codes), spellings)
    cut = ws.member_cut
    assert cut.pending(_setting('lbgMinCount'), _setting('lbgThreshold')) == [20]
    side = cut.cut(20)
    row = ws.maybe_split_property_row(20)
    assert row is not None
    taught = primitive.coefficients()[row].detach() > .5
    assert torch.equal(taught, side) and (torch.equal(side, kind) or torch.equal(side, ~kind))
    # The new row moves toward the displacement of the units of its kind.
    toward = -1. if torch.equal(side, kind) else 1.
    assert float(ws.subspace.what.W.detach()[row, 0] - W[20, 0]) * toward > 0
    assert (primitive.coefficients()[20].detach() > .5).all()


def test_member_cut_state_survives_half_and_saves_and_loads(tmp_path):
    ws = _whole_space()
    cut = ws.member_cut
    held, counts, unit_codes = _units(9, 256, cut.tally.shape[0], 14)
    cut.observe(held, unit_codes, ws.subspace.what.W.detach(), counts)
    state = {k: v.clone() for k, v in cut.state_dict().items()}
    assert set(state) == {'codes', 'mean', 'centroid', 'tally', 'side_sums', 'side_tally',
                          'first', 'clock'}
    cut.half()
    for name, value in state.items():
        assert getattr(cut, name).dtype == value.dtype
        assert torch.equal(getattr(cut, name), value), name
    path = tmp_path / 'whole.pt'
    torch.save(ws.state_dict(), path)
    loaded = _whole_space()
    assert not torch.equal(loaded.member_cut.codes, cut.codes)
    loaded.load_state_dict(torch.load(path), strict=True)
    for name, value in state.items():
        assert torch.equal(getattr(loaded.member_cut, name), value), name


def test_rows_are_offered_in_the_order_they_were_first_observed():
    from MemberCut import MemberCut
    cut = MemberCut(4, 3, 2, dimension=2, decay=2. ** -9, code_rate=0)
    counts = torch.ones(1, 4, dtype=torch.int32)
    for row in (2, 0, 1):
        held = torch.zeros(1, 3, dtype=torch.bool)
        held[0, row] = True
        cut.observe(held, torch.zeros(1, 2), torch.zeros(3, 2), counts)
    cut.centroid.fill_(1)
    assert cut.pending(1, .5) == [2, 0, 1]
    cut.reset_row(2)
    assert cut.pending(0, .5) == [0, 1]


def _no_host_reads(monkeypatch):
    """Every read of a tensor's value back to the host raises."""
    def guard(name):
        def guarded(self, *args, **kwargs):
            raise AssertionError(f'a tensor was read back to the host by {name}')
        monkeypatch.setattr(torch.Tensor, name, guarded)
    for name in ('nonzero', 'item', 'tolist', '__int__', '__bool__', '__float__', '__index__'):
        guard(name)


def test_an_observation_reads_nothing_back_to_the_host(monkeypatch):
    from MemberCut import MemberCut
    cut = MemberCut(256, 6, 2, dimension=8, decay=2. ** -9, code_rate=2. ** -4)
    held, counts, unit_codes = _units(9, 256, 6, 2)
    before = torch.get_rng_state()
    with monkeypatch.context() as patch:
        _no_host_reads(patch)
        cut.observe(held, unit_codes, torch.zeros(6, 2), counts)
    assert (cut.tally[:5] > 0).any()
    # Its draws take its own generator: the rest of the model's draws stand.
    assert torch.equal(torch.get_rng_state(), before)
