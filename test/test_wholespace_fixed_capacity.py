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
    # The one trainer is the local session (4011121613). It keeps no
    # optimizer groups: what it can reach is the model's own parameters,
    # which hold the property members once and never the fixed table.
    from LocalLearning import LocalLearningSession
    optimizer = model.getOptimizer(lr=1e-3)
    assert isinstance(optimizer, LocalLearningSession) and optimizer.model is model
    assert not any(group['params'] for group in optimizer.param_groups)
    assert all(param is not W for param in model.parameters())
    primitives = cb.primitive_properties.members
    assert sum(param is primitives for param in model.parameters()) == 1
    assert any(param is primitives for param in ws.getParameters())
    cb.replace_W(torch.nn.Parameter(torch.zeros_like(W)))
    assert cb.W is W
    assert torch.count_nonzero(W).item() == 0
    assert all(param is not W for param in ws.getParameters())
    assert all(param is not W for param in model.parameters())


def _pending_split(ws, row=0, axis=0):
    """Row ``row`` ready to divide: enough observations, a centroid along
    ``axis`` whose squared length is above the threshold, a unit on each side
    (the side means apart along the weights' coordinate ``axis``), and 'a'
    and 'b' admitted, placed, and on either side of the plane normal to the
    centroid."""
    cut = ws.member_cut
    cut.tally[row] = 8
    cut.samples[row] = 8
    cut.side_tally[:, row] = 1
    cut.side_sums[:, row] = 0
    cut.side_sums[0, row, axis], cut.side_sums[1, row, axis] = 1, -1
    cut.mean[row] = 0
    cut.centroid[row] = 0
    cut.centroid[row, axis] = 1
    for byte, sign in ((ord('a'), 1), (ord('b'), -1)):
        cut.codes[byte, axis] = .5 * sign
        cut.uses[byte] = cut.min_uses
    cut.admit(torch.tensor([ord('a'), ord('b')]))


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
    from Spaces import PropertySpace
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    ws = PropertySpace([8, 14], [64, 14], [8, 14])
    cb, W = ws.subspace.what, ws.subspace.what.W
    primitives = cb.primitive_properties.members
    initial = cb.active_row_count()
    _pending_split(ws)
    rows = ws.maybe_split_property_row(0)
    assert rows is not None and min(rows) > 0 and rows[0] != rows[1]
    assert cb.W is W
    assert cb.primitive_properties.members is primitives
    assert cb.active_row_count() == initial == 64
    assert cb.primitive_properties.members[rows[1], ord('b')] > 0


def test_empty_wholespace_inventory_has_no_parameter_identity_to_freeze():
    from Spaces import Codebook, PropertySpace
    ws = object.__new__(PropertySpace)
    torch.nn.Module.__init__(ws)
    cb = Codebook()
    cb.nVectors = 0
    object.__setattr__(ws, 'subspace', types.SimpleNamespace(what=cb))
    ws.params = []
    assert cb.W is None
    assert not cb._capacity_frozen
    assert ws.getParameters() == []




def _whole_space():
    from Spaces import PropertySpace
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    return PropertySpace([8, 14], [64, 14], [8, 14])


def _spread(ws, row=0, axis=0):
    """Every member of ``row`` admitted, placed, and given a code at +-1/2
    along ``axis`` at random; returns their side of the plane (1 negative)."""
    cut = ws.member_cut
    members = ws.subspace.what.primitive_properties.coefficients()[row].detach() > 0
    sign = torch.where(torch.rand(members.shape) < .5, 1., -1.)
    cut.codes[members, axis] = .5 * sign[members]
    cut.uses[members] = cut.min_uses
    cut.admit(members)
    return members, (sign < 0).long()


def _members(ws, row):
    return ws.subspace.what.primitive_properties.coefficients()[row].detach() > 0


def _tree_agrees(cut):
    """Each divided row is the parent of its two children, and each row
    with a parent is one of its parent's children."""
    for row in range(cut.parent.numel()):
        a, b = cut.child[row].tolist()
        assert (a < 0) == (b < 0)
        if a >= 0:
            assert cut.parent[a] == cut.parent[b] == row and a != b
        if cut.parent[row] >= 0:
            assert row in cut.child[int(cut.parent[row])].tolist()


def test_a_division_makes_two_children_each_member_in_one_by_its_side():
    ws = _whole_space()
    cb, W = ws.subspace.what, ws.subspace.what.W
    primitive = cb.primitive_properties
    _pending_split(ws, row=0)
    members, side = _spread(ws, row=0)
    cut = ws.member_cut
    # A byte that is no letter lies on the negative side: it is given to neither child.
    cut.codes[ord('1')] = cut.codes[ord('b')]
    cut.uses[ord('1')] = cut.min_uses
    cut.admit(torch.tensor([ord('1')]))
    old_members = primitive.coefficients()[0].detach().clone()
    old_W = W.detach().clone()
    codes = cut.codes.clone()
    a, b = ws.maybe_split_property_row(0)
    assert cut.child[0].tolist() == [a, b] and cut.parent[a] == cut.parent[b] == 0
    assert cut.parent[0] == -1 and (cut.child[[a, b]] == -1).all()
    _tree_agrees(cut)
    # The parent keeps its members; each member is in exactly one child, by the sign rule.
    assert torch.equal(primitive.coefficients()[0].detach(), old_members)
    assert torch.equal(_members(ws, a), members & (side == 0))
    assert torch.equal(_members(ws, b), members & (side == 1))
    assert not _members(ws, a)[ord('1')] and not _members(ws, b)[ord('1')]
    # Each child witnesses the other's members as not its own.
    assert torch.equal(primitive.observed[a], members) and torch.equal(primitive.observed[b], members)
    # The children lie lbgEpsilon either side of the parent, which does not move.
    eps = _setting('lbgEpsilon')
    direction = torch.zeros(W.shape[1])
    direction[0] = 1
    assert torch.equal(W[0].detach(), old_W[0])
    torch.testing.assert_close(W[a].detach(), old_W[0] + eps * direction)
    torch.testing.assert_close(W[b].detach(), old_W[0] - eps * direction)
    # The children start from zero; the parent's state is kept.
    assert not cut.tally[[a, b]].any() and not cut.mean[[a, b]].any()
    assert not cut.centroid[[a, b]].any() and not cut.samples[[a, b]].any()
    assert not cut.side_sums[:, [a, b]].any() and not cut.side_tally[:, [a, b]].any()
    assert cut.centroid[0, 0] == 1 and float(cut.tally[0]) == 8 and int(cut.samples[0]) == 8
    assert torch.equal(cut.codes, codes)


def _one_unit(ws, byte):
    """Observe one unit of ``byte`` that no row holds."""
    cut = ws.member_cut
    counts = torch.zeros(1, 256, dtype=torch.int32)
    counts[0, byte] = 1
    rows = cut.tally.numel()
    cut.observe(torch.zeros(1, rows, dtype=torch.bool), torch.zeros(1, 2), torch.zeros(rows, 2), counts)


def test_a_member_too_little_used_comes_down_at_the_first_boundary_after_the_bar():
    ws = _whole_space()
    _pending_split(ws, row=0)
    cut = ws.member_cut
    q = ord('q')
    cut.codes[q] = 0
    cut.codes[q, 0] = -.5
    cut.admit(torch.tensor([q]))
    cut.uses[q] = cut.min_uses - 2
    a, b = ws.maybe_split_property_row(0)
    assert not _members(ws, a)[q] and not _members(ws, b)[q]
    _one_unit(ws, q)
    ws.Reset()
    assert int(cut.uses[q]) == cut.min_uses - 1
    assert not _members(ws, a)[q] and not _members(ws, b)[q]
    _one_unit(ws, q)
    assert int(cut.uses[q]) == cut.min_uses
    ws.Reset()
    assert _members(ws, b)[q] and not _members(ws, a)[q]


def test_a_member_in_a_child_stays_when_its_code_moves_to_the_other_side():
    ws = _whole_space()
    _pending_split(ws, row=0)
    cut = ws.member_cut
    a, b = ws.maybe_split_property_row(0)
    assert _members(ws, a)[ord('a')] and _members(ws, b)[ord('b')]
    before = ws.subspace.what.primitive_properties.members.detach().clone()
    cut.codes[ord('a'), 0], cut.codes[ord('b'), 0] = -.5, .5
    ws.Reset()
    assert torch.equal(ws.subspace.what.primitive_properties.members.detach(), before)
    assert _members(ws, a)[ord('a')] and not _members(ws, b)[ord('a')]
    assert _members(ws, b)[ord('b')] and not _members(ws, a)[ord('b')]


def test_a_member_taught_into_the_parent_after_the_division_comes_down_once_placed():
    ws = _whole_space()
    primitive = ws.subspace.what.primitive_properties
    _pending_split(ws, row=0)
    cut = ws.member_cut
    a, b = ws.maybe_split_property_row(0)
    z = ord('3')
    assert not _members(ws, 0)[z]
    primitive.teach(0, torch.tensor([z]), torch.ones(1))
    cut.codes[z] = 0
    cut.codes[z, 0] = -.5
    ws.Reset()
    # Not yet met: the ignoto holds it, and it is in neither child.
    assert not cut.admitted[z] and not _members(ws, a)[z] and not _members(ws, b)[z]
    cut.admit(torch.tensor([z]))
    cut.uses[z] = cut.min_uses
    ws.Reset()
    assert _members(ws, b)[z] and not _members(ws, a)[z] and _members(ws, 0)[z]


def test_a_divided_row_goes_on_moving_by_the_laws_and_is_never_pending_again():
    """Codes held still (codeRate 0 on this cut): after the division the
    row's mean, centroid, tally, samples and side sums take each further
    unit by the laws, and the row is not offered and does not divide again."""
    ws = _whole_space()
    _pending_split(ws, row=0)
    cut = ws.member_cut
    cut.code_rate = 0
    ws.maybe_split_property_row(0)
    centroid = cut.centroid[0].clone()
    held, counts, unit_codes = _units(16, 256, cut.tally.numel(), 14)
    held[:, 0] = True
    cut.admit(counts.any(0))
    W = ws.subspace.what.W.detach()
    hand = _hand(cut, held, counts, unit_codes, W)
    cut.observe(held, unit_codes, W, counts)
    for name, value in hand.items():
        torch.testing.assert_close(getattr(cut, name), value.to(getattr(cut, name).dtype))
    assert int(cut.samples[0]) == 8 + 16
    assert not torch.equal(cut.centroid[0], centroid)
    cut.centroid[0] = _of_squared_length(1., cut.centroid.shape[-1])
    assert 0 not in cut.pending(_setting('lbgMinCount'), _setting('lbgThreshold'))
    assert ws.maybe_split_property_row(0) is None


def test_a_member_in_a_child_stays_when_the_parents_plane_moves_across_it():
    """After the division the parent's centroid moves by observation until
    member 'a' lies on its reflection's side; 'a' stays in the child it was
    given to."""
    ws = _whole_space()
    _pending_split(ws, row=0)
    cut = ws.member_cut
    cut.code_rate = 0
    cut.codes[ord('a')] = 0
    cut.codes[ord('a'), :2] = torch.tensor([.25, -.5])
    a, b = ws.maybe_split_property_row(0)
    assert _members(ws, a)[ord('a')] and int(cut.place(0)[0][ord('a')]) == 0
    before = ws.subspace.what.primitive_properties.members.detach().clone()
    # Units of p and q alternately, at +-(1/16, 1/2): each is won with the
    # point's sign along axis 0, so the centroid turns toward (1/16, 1/2).
    p, q = ord('%'), ord('&')
    cut.codes[[p, q]] = 0
    cut.codes[p, :2] = torch.tensor([2. ** -4, .5])
    cut.codes[q, :2] = -cut.codes[p, :2]
    counts = torch.zeros(64, 256, dtype=torch.int32)
    counts[0::2, p] = 1
    counts[1::2, q] = 1
    held = torch.zeros(64, cut.tally.numel(), dtype=torch.bool)
    held[:, 0] = True
    cut.observe(held, torch.zeros(64, 2), torch.zeros(cut.tally.numel(), 2), counts)
    assert int(cut.place(0)[0][ord('a')]) == 1
    ws.Reset()
    assert torch.equal(ws.subspace.what.primitive_properties.members.detach(), before)
    assert _members(ws, a)[ord('a')] and not _members(ws, b)[ord('a')]


def test_a_child_divides_in_turn():
    ws = _whole_space()
    _pending_split(ws, row=0)
    members, side = _spread(ws, row=0)
    cut = ws.member_cut
    a, b = ws.maybe_split_property_row(0)
    _pending_split(ws, row=a, axis=1)
    inner, inner_side = _spread(ws, row=a, axis=1)
    assert torch.equal(inner, members & (side == 0))
    c, d = ws.maybe_split_property_row(a)
    assert cut.child[a].tolist() == [c, d] and cut.parent[c] == cut.parent[d] == a
    assert cut.parent[a] == 0 and len({0, a, b, c, d}) == 5
    _tree_agrees(cut)
    assert torch.equal(_members(ws, c), inner & (inner_side == 0))
    assert torch.equal(_members(ws, d), inner & (inner_side == 1))
    assert torch.equal(_members(ws, c) | _members(ws, d), _members(ws, a))
    # Three levels: the grandchildren are children of a child of row 0.
    assert cut.parent[int(cut.parent[c])] == 0


def test_no_division_when_fewer_than_two_rows_are_free():
    ws = _whole_space()
    cb, W = ws.subspace.what, ws.subspace.what.W
    cap = int(cb.nVectors)
    ws._property_rows_used = set(range(cap)) - {cap - 1}
    _pending_split(ws)
    before = W.detach().clone(), cb.primitive_properties.members.detach().clone()
    assert ws.maybe_split_property_row(0) is None
    assert (ws.member_cut.child == -1).all() and (ws.member_cut.parent == -1).all()
    assert torch.equal(W, before[0]) and torch.equal(cb.primitive_properties.members, before[1])
    assert ws._property_rows_used == set(range(cap)) - {cap - 1}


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
    rows = ws.maybe_split_property_row(5)
    assert (rows is not None) is divides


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
    keep, rate = cut.keep, cut.code_rate
    assert rate == 0
    codes = cut.codes.double()
    mean, centroid = cut.mean.double().clone(), cut.centroid.double().clone()
    n, samples = cut.tally.double().clone(), cut.samples.clone()
    sums, tally = cut.side_sums.double().clone(), cut.side_tally.double().clone()
    for u in range(len(held)):
        x = counts[u].double() @ codes / counts[u].sum()
        for r in held[u].nonzero().flatten().tolist():
            n[r] = n[r] * keep + 1
            a = 1 / n[r]
            mean[r] = mean[r] + a * (x - mean[r])
            off = x - mean[r]
            sign = 1. if float(off @ centroid[r]) >= 0 else -1.
            samples[r] += 1
            centroid[r] = centroid[r] + (sign * off - centroid[r]) / int(samples[r])
            s = int(sign < 0)
            sums[s, r] = keep * sums[s, r] + (unit_codes[u].double() - weights[r].double())
            tally[s, r] = keep * tally[s, r] + 1
    return dict(mean=mean, centroid=centroid, tally=n, samples=samples, side_sums=sums, side_tally=tally)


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
    cut = MemberCut(5, 4, 3, dimension=2, decay=2. ** -2, code_rate=0, min_uses=128)
    single = MemberCut(5, 4, 3, dimension=2, decay=2. ** -2, code_rate=0, min_uses=128)
    cut.admit(torch.arange(5))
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
            torch.testing.assert_close(getattr(cut, name), value.to(getattr(cut, name).dtype))
        expected = hand
    assert (cut.tally[:3] > 1).all()
    for name in expected:
        torch.testing.assert_close(getattr(cut, name), getattr(single, name))
    for name in ('mean', 'centroid', 'tally', 'samples', 'first'):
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


def test_the_first_observation_takes_the_point_whole_and_the_second_weighs_it_one_half():
    """At a row's first observation the mean becomes the point, so the point
    less the mean is zero and the centroid, zero at the start, stays zero (the
    tie is won by the stored centroid). At the second, with ``n = keep + 1``,
    the mean moves ``1 / n`` of the way and the centroid becomes half the
    point less the mean."""
    from MemberCut import MemberCut
    decay = 2. ** -3
    cut = MemberCut(2, 1, 2, dimension=3, decay=decay, code_rate=0, min_uses=128)
    assert not cut.centroid.any() and not cut.samples.any()
    cut.codes.copy_(torch.tensor([[.5, -.25, 0.], [-.25, .5, .125]]))
    held = torch.ones(1, 1, dtype=torch.bool)
    cut.observe(held, torch.zeros(1, 2), torch.zeros(1, 2), torch.tensor([[1, 0]]))
    x1 = cut.codes[0]
    assert torch.equal(cut.mean[0], x1) and not cut.centroid.any()
    assert int(cut.samples[0]) == 1 and float(cut.tally[0]) == 1 and float(cut.side_tally[0, 0]) == 1
    cut.observe(held, torch.zeros(1, 2), torch.zeros(1, 2), torch.tensor([[0, 1]]))
    x2 = cut.codes[1]
    n = (1 - decay) + 1
    mean = x1 + (x2 - x1) / n
    torch.testing.assert_close(cut.mean[0], mean)
    torch.testing.assert_close(cut.centroid[0], (x2 - mean) / 2)
    assert int(cut.samples[0]) == 2 and float(cut.tally[0]) == n


@pytest.mark.parametrize('sign', (1., -1.))
def test_the_nth_observation_weighs_the_winners_point_one_over_n(sign):
    """The stored centroid wins a point on its side and its reflection the
    point on the other; the stored centroid moves ``1 / samples`` of the way
    to the winner's sign times the point less the mean, and the unit is
    counted on the winner's side."""
    from MemberCut import MemberCut
    decay = 2. ** -3
    cut = MemberCut(3, 1, 2, dimension=3, decay=decay, code_rate=0, min_uses=128)
    cut.codes.copy_(torch.tensor([[.5, 0., 0.], [0., .25, -.5], [0., 0., 0.]]))
    start = torch.tensor([.125, -.25, 0.])
    stored = sign * torch.tensor([.25, .5, 0.])
    cut.mean[0] = start
    cut.centroid[0] = stored
    cut.tally[0] = 4
    cut.samples[0] = 5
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
    torch.testing.assert_close(cut.centroid[0], stored + (s * z - stored) / 6)
    assert float(cut.tally[0]) == n and int(cut.samples[0]) == 6
    assert float(cut.side_tally[0, 0]) == (sign > 0) and float(cut.side_tally[1, 0]) == (sign < 0)


def test_with_no_decay_the_tally_is_the_samples_and_the_mean_the_plain_mean():
    """With decay 0 nothing is forgotten: the tally counts as samples does,
    the mean is the plain mean of the points, and the centroid still moves,
    by the same law."""
    from MemberCut import MemberCut
    cut = MemberCut(4, 1, 2, dimension=3, decay=0, code_rate=0, min_uses=128)
    counts = torch.randint(1, 3, (5, 4))
    held = torch.ones(5, 1, dtype=torch.bool)
    cut.admit(counts.any(0))
    hand = _hand(cut, held, counts, torch.zeros(5, 2), torch.zeros(1, 2))
    cut.observe(held, torch.zeros(5, 2), torch.zeros(1, 2), counts)
    assert float(cut.tally[0]) == int(cut.samples[0]) == 5
    points = counts.double() @ cut.codes.double() / counts.sum(-1, keepdim=True)
    torch.testing.assert_close(cut.mean[0], points.mean(0).to(torch.float32))
    torch.testing.assert_close(cut.centroid, hand['centroid'].to(torch.float32))
    assert cut.centroid.any()


def test_codes_move_by_use_and_stay_within_length_one():
    from MemberCut import MemberCut
    cut = MemberCut(16, 2, 2, dimension=4, decay=2. ** -9, code_rate=2. ** -1, min_uses=128)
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


# The centroid first passes lbgThreshold at 147 to 184 uses per member (16
# starts); 32 of 32 starts are exact and pending from 192.
_UNITS_PER_MEMBER = 224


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
                     decay=_setting('propertyPullDecay'), code_rate=_setting('codeRate'),
                     min_uses=int(_setting('codeMinUses')))


def test_two_hidden_kinds_are_divided_exactly_on_every_start():
    threshold = _setting('lbgThreshold')
    for start in range(16):
        cut = _model_cut()
        kind = _two_kinds(cut, _UNITS_PER_MEMBER)
        side = cut.place(0)[0].bool()
        assert torch.equal(side, kind) or torch.equal(side, ~kind), start
        assert cut.pending(_setting('lbgMinCount'), threshold) == [0]


def test_one_kind_alone_does_not_pass_the_threshold():
    cut = _model_cut()
    _two_kinds(cut, _UNITS_PER_MEMBER, kinds=1)
    assert float(cut.separation()[0]) < _setting('lbgThreshold')
    assert cut.pending(_setting('lbgMinCount'), _setting('lbgThreshold')) == []


# Uses per member, per admission schedule: on 32 starts the children hold
# the two kinds exactly from 212 met at once and from 252 met gradually,
# where the bytes met last reach codeMinUses last.
_TREE_USES_PER_MEMBER = {False: 256, True: 320}


@pytest.mark.parametrize('gradually', (False, True))
def test_two_kinds_of_bytes_end_as_the_two_childrens_members_on_every_start(gradually):
    """A row whose members are all 256 bytes, read in units of one hidden kind
    each, with a boundary after every 256 units, divides into two children
    whose members are the two kinds exactly, on 16 starts. Met gradually,
    each kind's bytes are first met 8 at a time, 8 more after each boundary."""
    for start in range(16):
        ws = _whole_space()
        primitive = ws.subspace.what.primitive_properties
        primitive.teach(20, torch.arange(256), torch.ones(256))
        W = ws.subspace.what.W.detach().clone()
        cut = ws.member_cut
        assert not cut.admitted.any()
        kind = torch.rand(256) < .5
        pools = [kind.nonzero().flatten(), (~kind).nonzero().flatten()]
        pools = [pool[torch.randperm(len(pool))] for pool in pools]
        total = _TREE_USES_PER_MEMBER[gradually] * 256 // 4
        for boundary, first in enumerate(range(0, total, 256)):
            met = [min(len(pool), 8 * (boundary + 1)) if gradually else len(pool) for pool in pools]
            rows, codes, spellings = [], [], []
            for u in range(min(256, total - first)):
                k = int(torch.rand(()) < .5)
                pool = pools[k][:met[k]]
                spellings.append(pool[torch.randint(0, len(pool), (4,))].tolist())
                rows.append([20])
                shift = torch.zeros(W.shape[1])
                shift[0] = 1. if k else -1.
                codes.append(W[20] + shift)
            ws.observe_listed_units(rows, torch.stack(codes), spellings)
            ws.Reset()
        a, b = cut.child[20].tolist()
        assert a >= 0, start
        children = _members(ws, a), _members(ws, b)
        assert (
            torch.equal(children[0], kind) and torch.equal(children[1], ~kind)) or (
            torch.equal(children[0], ~kind) and torch.equal(children[1], kind)), start
        # Each child lies toward the displacement of the units of its kind.
        toward = -1. if torch.equal(children[0], kind) else 1.
        assert float(ws.subspace.what.W.detach()[a, 0] - W[20, 0]) * toward > 0
        assert _members(ws, 20).all() and torch.equal(ws.subspace.what.W.detach()[20], W[20])


def test_member_cut_state_survives_half_and_saves_and_loads(tmp_path):
    ws = _whole_space()
    cut = ws.member_cut
    held, counts, unit_codes = _units(9, 256, cut.tally.shape[0], 14)
    counts[:, 128:] = 0
    cut.observe(held, unit_codes, ws.subspace.what.W.detach(), counts)
    _pending_split(ws, row=0)
    assert ws.maybe_split_property_row(0) is not None
    state = {k: v.clone() for k, v in cut.state_dict().items()}
    assert set(state) == {'codes', 'mean', 'centroid', 'tally', 'samples', 'side_sums', 'side_tally',
                          'first', 'clock', 'parent', 'child', 'uses', 'admitted'}
    assert cut.uses.any() and cut.samples.any() and cut.admitted.any() and not cut.admitted.all()
    assert (cut.parent >= 0).any() and (cut.child >= 0).any()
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
    cut = MemberCut(4, 3, 2, dimension=2, decay=2. ** -9, code_rate=0, min_uses=128)
    counts = torch.ones(1, 4, dtype=torch.int32)
    for row in (2, 0, 1):
        held = torch.zeros(1, 3, dtype=torch.bool)
        held[0, row] = True
        cut.observe(held, torch.zeros(1, 2), torch.zeros(3, 2), counts)
    cut.centroid.fill_(1)
    assert cut.pending(1, .5) == [2, 0, 1]
    cut.divide(2, 0, 1)
    assert cut.pending(0, .5) == []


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
    cut = MemberCut(256, 6, 2, dimension=8, decay=2. ** -9, code_rate=2. ** -4, min_uses=128)
    held, counts, unit_codes = _units(9, 256, 6, 2)
    before = torch.get_rng_state()
    with monkeypatch.context() as patch:
        _no_host_reads(patch)
        cut.observe(held, unit_codes, torch.zeros(6, 2), counts)
    assert (cut.tally[:5] > 0).any()
    # Its draws take its own generator: the rest of the model's draws stand.
    assert torch.equal(torch.get_rng_state(), before)


def test_members_begin_unadmitted_and_a_unit_admits_exactly_its_members():
    from MemberCut import MemberCut
    cut = MemberCut(16, 2, 2, dimension=4, decay=2. ** -9, code_rate=2. ** -2, min_uses=4)
    assert not cut.admitted.any() and not cut.uses.any()
    counts = torch.zeros(3, 16, dtype=torch.int32)
    counts[0, [1, 2]] = 1
    counts[1, 2] = 3
    counts[2, [5, 1]] = 2
    cut.observe(torch.zeros(3, 2, dtype=torch.bool), torch.zeros(3, 2), torch.zeros(2, 2), counts)
    assert cut.admitted.nonzero().flatten().tolist() == [1, 2, 5]
    # One use per unit a member occurs in, whatever its count there.
    assert cut.uses[[1, 2, 5]].tolist() == [2, 2, 1] and not cut.uses[[0, 3, 4]].any()


def test_an_unadmitted_member_does_not_move_and_is_never_the_other():
    """Codes of members 0 and 1 only move toward each other and away from an
    admitted member; the 14 unadmitted codes stay bit for bit. With members
    0 and 1 at one point, a move away from either is a move of length 0, so
    a move away from an unadmitted member would show as a change."""
    from MemberCut import MemberCut
    cut = MemberCut(16, 1, 2, dimension=4, decay=2. ** -9, code_rate=2. ** -2, min_uses=4)
    cut.admit([0, 1])
    cut.codes[1] = cut.codes[0]
    before = cut.codes.clone()
    counts = torch.zeros(64, 16, dtype=torch.int32)
    counts[:, [0, 1]] = 1
    cut.observe(torch.zeros(64, 1, dtype=torch.bool), torch.zeros(64, 2), torch.zeros(1, 2), counts)
    assert torch.equal(cut.codes[2:], before[2:])
    assert torch.equal(cut.codes[:2], before[:2])
    assert cut.admitted.nonzero().flatten().tolist() == [0, 1]
    # A third member met moves away from the admitted ones.
    counts[:, 2] = 1
    cut.observe(torch.zeros(64, 1, dtype=torch.bool), torch.zeros(64, 2), torch.zeros(1, 2), counts)
    assert not torch.equal(cut.codes[:3], before[:3]) and torch.equal(cut.codes[3:], before[3:])


def test_admit_is_idempotent_and_an_unadmitted_member_is_never_placed():
    from MemberCut import MemberCut
    cut = MemberCut(8, 1, 2, dimension=2, decay=2. ** -9, code_rate=0, min_uses=4)
    cut.uses.fill_(4)
    assert not cut.place(0)[1].any()
    cut.admit(torch.tensor([3, 5]))
    once = cut.admitted.clone()
    cut.admit(torch.tensor([3, 5]))
    cut.admit(torch.tensor([5]))
    assert torch.equal(cut.admitted, once) and once.nonzero().flatten().tolist() == [3, 5]
    assert cut.place(0)[1].nonzero().flatten().tolist() == [3, 5]
    assert not cut.uses.ne(4).any()


def test_an_unadmitted_member_of_a_divided_row_comes_down_once_met_and_used():
    ws = _whole_space()
    _pending_split(ws, row=0)
    cut = ws.member_cut
    q = ord('q')
    cut.codes[q] = 0
    cut.codes[q, 0] = -.5
    cut.uses[q] = cut.min_uses
    assert not cut.admitted[q]
    a, b = ws.maybe_split_property_row(0)
    assert not _members(ws, a)[q] and not _members(ws, b)[q]
    ws.Reset()
    assert not _members(ws, a)[q] and not _members(ws, b)[q]
    # Met: it is admitted, and its uses count from then.
    cut.uses[q] = 0
    for _ in range(cut.min_uses):
        _one_unit(ws, q)
    assert cut.admitted[q] and int(cut.uses[q]) == cut.min_uses
    ws.Reset()
    assert _members(ws, b)[q] and not _members(ws, a)[q]
