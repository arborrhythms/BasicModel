"""Fixed-capacity ownership checks for the learned WholeSpace property basis."""

from __future__ import annotations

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


def _pending_split(ws):
    W = ws.subspace.what.W
    width = W.shape[-1]
    mean = torch.ones(width)
    sums = torch.zeros(256, width)
    sums[ord('a')], sums[ord('b')] = mean, -mean
    ws._property_lbg = {0: dict(n=8, mean=mean, var=mean * 2, bytes=sums)}
    ws._lbg_threshold, ws._lbg_min_count = .5, 8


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


def _quarters(generator, *shape):
    """Multiples of a quarter: their float sums are exact in any order."""
    return torch.randint(-8, 9, shape, generator=generator).float() / 4


def _hand_sums(observations, rows, width, keep=1.):
    """Per row and byte, the sum of (the unit's count of the byte) times
    (the unit's displacement from the row) over the units the row holds,
    taken one unit at a time: each unit of a row first multiplies that
    row's sums by ``keep``."""
    sums = torch.zeros(rows, 256, width)
    for held, codes, weights, letters in observations:
        for i, row in held.nonzero().tolist():
            sums[row] = sums[row] * keep + letters[i].float()[:, None] * (codes[i] - weights[row])[None]
    return sums


def test_property_pulls_without_decay_hold_the_plain_sums_of_displacement_by_byte():
    from PropertyPulls import PropertyPulls, byte_counts

    weights = torch.tensor([[0.25, -0.5], [-0.75, 1.5]])
    pulls = PropertyPulls(weights, 0)
    assert pulls.byte_pulls.shape == (2, 256, 2) and pulls.byte_pulls.dtype == torch.int32
    raw = torch.tensor([[0, 7, 7, 255, 0, 23]])
    units = torch.tensor([[[0, 2], [2, 5], [0, 0]]])
    hist = byte_counts(raw, units)[0]
    assert hist[0, 0] == hist[0, 7] == 1
    assert hist[1, 7] == hist[1, 255] == hist[1, 0] == 1
    assert not hist[2].any() and hist.sum() == 5
    generator = torch.Generator().manual_seed(447)
    observations = []
    for n in (7, 518, 13):
        codes = _quarters(generator, n, 2)
        held = torch.stack((torch.arange(n) % 3 != 0, torch.ones(n, dtype=torch.bool)), -1)
        bytes_ = torch.randint(0, 64, (n, 3), generator=generator)
        # The second copy of each spelling counts each byte twice.
        letters = torch.zeros(n, 256, dtype=torch.int32).scatter_add_(
            1, bytes_, torch.full_like(bytes_, 2, dtype=torch.int32))
        pulls.observe(held, codes, weights, letters)
        observations.append((held, codes, weights, letters))
    # With no decay every observation counts in full, all 538 of them.
    sums = _hand_sums(observations, 2, 2)
    assert torch.equal(pulls.byte_pulls.view(torch.float32), sums)
    assert pulls.pending(1) == [1, 0]
    direction = torch.tensor([0.5, -1.75])
    for row in range(2):
        assert pulls.count[row] == sum(int(h[:, row].sum()) for h, *_ in observations)
        side = pulls.split_bytes(row, direction)
        assert torch.equal(side, sums[row] @ direction < 0)
        # A byte never seen has a zero sum and is not on the negative side.
        assert not side[64:].any()
    pulls.reset_row(1)
    assert pulls.pending(1) == [0]
    assert not pulls.byte_pulls[1].any() and not pulls.split_bytes(1, direction).any()
    moments, count = pulls.moments.clone(), pulls.count.clone()
    pulls.half()
    assert torch.equal(pulls.moments, moments) and torch.equal(pulls.count, count)
    assert pulls.count.dtype == torch.float32
    assert torch.equal(pulls.byte_pulls.view(torch.float32)[0], sums[0])


def test_property_byte_sums_decay_once_per_observation_of_their_row():
    """Each unit of a row multiplies the row's byte sums by (1 - decay)
    before adding its own; a presentation of several units equals their
    observation one at a time, in order."""
    from PropertyPulls import PropertyPulls
    generator = torch.Generator().manual_seed(29)
    weights = _quarters(generator, 3, 2)
    # A decay of a half keeps every sum here exact in float32.
    batch, single = PropertyPulls(weights, 2 ** -1), PropertyPulls(weights, 2 ** -1)
    observations = []
    for n in (3, 5, 4):
        held = torch.rand(n, 3, generator=generator) < .6
        held[:, 2] = False
        codes = _quarters(generator, n, 2)
        bytes_ = torch.randint(0, 64, (n, 3), generator=generator)
        letters = torch.zeros(n, 256, dtype=torch.int32).scatter_add_(
            1, bytes_, torch.ones_like(bytes_, dtype=torch.int32))
        batch.observe(held, codes, weights, letters)
        for u in range(n):
            single.observe(held[u:u + 1], codes[u:u + 1], weights, letters[u:u + 1])
        observations.append((held, codes, weights, letters))
    assert batch.count[:2].min() > 1
    assert torch.equal(batch.byte_pulls.view(torch.float32), _hand_sums(observations, 3, 2, keep=.5))
    assert torch.equal(batch.byte_pulls, single.byte_pulls)
    assert torch.equal(batch.moments, single.moments) and torch.equal(batch.count, single.count)


def test_an_observation_keeps_a_share_of_its_sum_to_the_power_of_later_observations():
    from PropertyPulls import PropertyPulls
    decay = 2 ** -9
    keep = torch.tensor(1 - decay)
    weights = torch.zeros(3, 2)
    one, many = PropertyPulls(weights, decay), PropertyPulls(weights, decay)
    first = torch.zeros(2, 256, dtype=torch.int32)
    first[0, ord('q')] = first[1, ord('q')] = 1
    held = torch.tensor([[True, False, False], [False, False, True]])
    old = torch.tensor([[1.5, -2.], [.75, .25]])
    for pulls in (one, many):
        pulls.observe(held, old, weights, first)
    rows_kept = one.byte_pulls[2].clone()
    later = torch.zeros(1, 256, dtype=torch.int32)
    later[0, ord('z')] = 1
    n = 37
    for _ in range(n):
        one.observe(held[:1], torch.tensor([[1., 1.]]), weights, later)
    many.observe(held[:1].expand(n, 3), torch.ones(n, 2), weights, later.expand(n, 256))
    # Observed one at a time, the old share is multiplied by (1 - decay) n times;
    # in one presentation, by (1 - decay)**n.
    share = old[0]
    for _ in range(n):
        share = share * keep
    assert torch.equal(one.byte_pulls.view(torch.float32)[0, ord('q')], share)
    assert torch.equal(many.byte_pulls.view(torch.float32)[0, ord('q')], old[0] * keep ** n)
    # A row not observed does not decay: not its byte sums, its count, its
    # mean or its variance.
    assert torch.equal(one.byte_pulls[2], rows_kept) and torch.equal(many.byte_pulls[2], rows_kept)
    for pulls in (one, many):
        assert float(pulls.count[2]) == 1 and torch.equal(pulls.mean(2), old[1])
        assert not pulls.variance()[2].any()
    # One presentation of the n units is their observation one at a time.
    assert torch.equal(one.moments, many.moments) and torch.equal(one.count, many.count)
    assert torch.equal(rows_kept.view(torch.float32)[ord('q')], old[1])


def test_a_division_sends_a_byte_by_the_sign_of_its_summed_displacement():
    """One unit with a small displacement along the direction and one with a
    large displacement against it: the byte both hold goes to the negative
    side, by the sum, though one unit lies on each side."""
    from PropertyPulls import PropertyPulls
    weights = torch.zeros(3, 2)
    pulls = PropertyPulls(weights, 0)
    held = torch.tensor([[True, False, False], [True, False, False]])
    codes = torch.tensor([[0.25, 0.], [-4., 0.]])
    letters = torch.zeros(2, 256, dtype=torch.int32)
    letters[0, ord('x')] = letters[1, ord('x')] = 1
    letters[0, ord('p')] = letters[1, ord('n')] = 1
    pulls.observe(held, codes, weights, letters)
    side = pulls.split_bytes(0, torch.tensor([1., 0.]))
    assert side.nonzero().flatten().tolist() == sorted((ord('x'), ord('n')))
    # A row never observed votes for no byte.
    assert not pulls.split_bytes(1, torch.tensor([1., 0.])).any()


def _no_host_reads(monkeypatch, allowed=()):
    """Every read of a tensor's value back to the host raises, except the
    named ones, which are counted."""
    counts = {}

    def guard(name):
        original = getattr(torch.Tensor, name)

        def guarded(self, *args, **kwargs):
            if name not in allowed:
                raise AssertionError(f'a tensor was read back to the host by {name}')
            counts[name] = counts.get(name, 0) + 1
            return original(self, *args, **kwargs)
        monkeypatch.setattr(torch.Tensor, name, guarded)
    for name in ('nonzero', 'item', 'tolist', '__int__', '__bool__', '__float__', '__index__'):
        guard(name)
    return counts


def _observation(generator, n, rows, held_rows):
    codes = _quarters(generator, n, 2)
    held = torch.zeros(n, rows, dtype=torch.bool)
    held[:, held_rows] = True
    bytes_ = torch.randint(0, 256, (n, 3), generator=generator)
    letters = torch.zeros(n, 256, dtype=torch.int32).scatter_add_(
        1, bytes_, torch.ones_like(bytes_, dtype=torch.int32))
    return held, codes, letters


def test_an_observation_where_every_row_is_seated_reads_nothing_back_to_the_host(monkeypatch):
    from PropertyPulls import PropertyPulls
    weights = torch.randn(6, 2, generator=torch.Generator().manual_seed(3))
    pulls = PropertyPulls(weights, 2 ** -9)
    assert pulls.row_of is None
    observation = _observation(torch.Generator().manual_seed(5), 9, 6, [1, 4])
    with monkeypatch.context() as patch:
        _no_host_reads(patch)
        pulls.observe(observation[0], observation[1], weights, observation[2])
    # Nine observations at a decay of 2**-9: n -> n * (1 - 2**-9) + 1 nine times.
    n = torch.zeros((), dtype=torch.float32)
    for _ in range(9):
        n = n * (1 - 2 ** -9) + 1
    assert pulls.count.tolist() == [0, n, 0, 0, n, 0]


def test_wide_byte_sums_take_the_seat_observed_longest_ago(monkeypatch):
    """With more rows than seats, a row takes a seat when it is observed.
    When none is free, the row observed longest ago gives up its seat and
    starts again; a row taking a seat starts from zero, and the rows that
    keep their seats hold the sums they would with a seat for every row."""
    from PropertyPulls import PropertyPulls

    class Narrow(PropertyPulls):
        SEATS = 2

    generator = torch.Generator().manual_seed(11)
    weights = _quarters(generator, 5, 2)
    # A decay of a half keeps every sum here exact in float32.
    wide, dense = Narrow(weights, 2 ** -1), PropertyPulls(weights, 2 ** -1)
    assert wide.row_of is not None and wide.byte_pulls.shape == (2, 256, 2) and dense.row_of is None
    direction = torch.tensor([0.5, -1.75])

    def observe(n, rows):
        observation = _observation(generator, n, 5, rows)
        with monkeypatch.context() as patch:
            counts = _no_host_reads(patch, allowed=('nonzero',))
            wide.observe(observation[0], observation[1], weights, observation[2])
        # One read of how many rows are held, and no other.
        assert counts == {'nonzero': 1}
        dense.observe(observation[0], observation[1], weights, observation[2])
        return observation[0], observation[1], weights, observation[2]

    def sums(row):
        return wide.byte_pulls.view(torch.float32)[int(wide.seat_of[row])]

    def same_as_dense(row):
        assert torch.equal(wide.count[row], dense.count[row])
        assert torch.equal(wide.moments[:, row], dense.moments[:, row])
        assert torch.equal(sums(row), dense.byte_pulls.view(torch.float32)[row])
        assert torch.equal(wide.split_bytes(row, direction), dense.split_bytes(row, direction))

    observe(4, [3])
    observe(3, [0])
    observe(5, [3])                      # row 3 again: row 0 is now the longest unobserved
    assert sorted(wide.row_of.tolist()) == [0, 3]
    same_as_dense(0), same_as_dense(3)
    observe(6, [4])                      # no seat is free: row 0 gives up its seat
    assert sorted(wide.row_of.tolist()) == [3, 4]
    assert int(wide.seat_of[0]) == -1 and int(wide.count[0]) == 0 and not wide.moments[:, 0].any()
    assert not wide.split_bytes(0, direction).any()
    same_as_dense(3), same_as_dense(4)
    last = observe(2, [0])               # row 0 comes back and starts again, on row 3's seat
    assert sorted(wide.row_of.tolist()) == [0, 4]
    # Two observations at a decay of a half: 1, then 1 / 2 + 1.
    assert float(wide.count[0]) == 1.5 and float(wide.count[3]) == 0 and int(wide.seat_of[3]) == -1
    # Row 0 starts from zero: its sums are those of this observation alone.
    assert torch.equal(sums(0), _hand_sums([last], 5, 2, keep=.5)[0])
    same_as_dense(4)
    # More rows held at once than there are seats: the first two are observed.
    observe(1, [1, 2, 4])
    assert sorted(wide.row_of.tolist()) == [1, 2]
    assert wide.count.tolist() == [0, 1, 1, 0, 0]
    same_as_dense(1), same_as_dense(2)


# A float32 rounding moves a value by at most this times itself.
_U = 2. ** -24


def _weighted(x, rate):
    """By hand, in float64, for one row's displacements ``x`` (one
    coordinate, in observation order): the count, mean and variance under
    the weights ``(1 - rate)**k`` of the observations ``k`` back, and how far
    the float32 law may read from each.

    The bounds are to first order in ``_U`` and hold where, as in the data
    here, the displacements and the means all lie within a factor of two of
    each other (so ``x - mean`` is exact) and the mean's exponent is above
    the step's (so its remainder is exact). ``N`` is the count, ``M`` the
    mean, ``D`` the range of ``x``, ``X`` the largest ``|x - M|`` and ``W``
    half the range of ``(x - M)**2``.

    Count: each observation rounds ``n * keep`` and ``n * keep + 1``, each
    by at most ``_U * N``, and the error decays by ``keep``, so
    ``|n - N| <= 2 _U N**2``; at rate 0 the count is an integer, exact.

    Weights: ``a = 1 / n`` is then off by a fraction ``alpha <= _U (1 + 2N)``
    (``_U`` at rate 0). The law with these ``a`` gives the exact mean and
    variance under weights ``omega`` that sum to one, each ``omega_i / w_i``
    off by ``alpha (1 + sum_{j>i} a_j / (1 - a_j))``, whose ``w``-weighted
    sum is ``2 alpha``. So their mean is within ``2 alpha X`` of ``M``, and
    since ``sum (omega - w) = 0`` lets any constant come off ``(x - M)**2``,
    their variance is within ``2 alpha W + (2 alpha X)**2`` of the variance.

    Rounding: per observation the gap ``x - mean - rest`` and the mean's
    step are rounded twice each, ``2 _U a |gap|`` each, and errors decay by
    ``1 - a``: the held mean (float and remainder) is off by at most
    ``4 _U D``, and its read rounds their sum once, ``_U |M|``. The variance step
    rounds ``1 - a``, the sum and the product (``3 _U v``, with
    ``v <= D**2 / 4``) and ``a gap**2`` (``2 _U a gap**2``), and the gap's
    error enters as ``2 a |gap| (|mean error| + 2 _U |gap|)``. Decaying by
    ``1 - a``, the ``3 _U v`` terms sum to ``3 _U S D**2 / 4`` with
    ``S = sum_k prod_{j>k} (1 - a_j) = sum_k keep**(t-k) N_k / N_t``, and the
    terms with a factor ``a`` to at most their largest,
    ``(2 + 4 + 8) _U D**2``.
    """
    x = x.double()
    t = len(x)
    keep = 1. - rate
    w = keep ** torch.arange(t - 1, -1, -1, dtype=torch.float64)
    n = w.sum()
    mean = (w * x).sum() / n
    square = (x - mean).square()
    var = (w * square).sum() / n
    counts = (keep ** torch.arange(t, dtype=torch.float64)).cumsum(0)
    S = (w[1:] * counts[1:]).sum() / n
    D, X = x.max() - x.min(), (x - mean).abs().max()
    W = (square.max() - square.min()) / 2
    alpha = _U * (1 + 2 * n) if rate else _U
    bounds = dict(count=2 * _U * n * n if rate else 0.,
                  mean=4 * _U * D + _U * mean.abs() + 2 * alpha * X,
                  var=_U * (3 * S * D * D / 4 + 14 * D * D) + 2 * alpha * W + (2 * alpha * X) ** 2)
    return dict(count=n, mean=mean, var=var), bounds


def _check_row(pulls, row, x, rate):
    """Every coordinate of ``row`` reads within the bounds of ``_weighted``."""
    for k in range(x.shape[1]):
        value, bound = _weighted(x[:, k], rate)
        read = dict(count=pulls.count[row], mean=pulls.mean(row)[k], var=pulls.variance()[row, k])
        for name in value:
            assert abs(float(read[name]) - float(value[name])) <= float(bound[name]), (name, row, k)


@pytest.mark.parametrize('rate', (0., 2. ** -2))
def test_property_moments_are_the_weighted_count_mean_and_variance(rate):
    """At rate 0 the count is the plain count and the mean and variance the
    plain mean and population variance; with decay they are the weighted
    ones. A presentation equals observing its units one at a time, and a
    row not held keeps what it holds."""
    from PropertyPulls import PropertyPulls
    generator = torch.Generator().manual_seed(53)
    # Sixteenths, so every displacement is exact; all lie in [5.5, 10.5].
    weights = _quarters(generator, 4, 3) / 4
    batch, single = PropertyPulls(weights, rate), PropertyPulls(weights, rate)
    seen = [[] for _ in range(4)]
    for n in (5, 11, 7):
        held = torch.rand(n, 4, generator=generator) < .7
        held[:, 3] = False
        codes = 8 + _quarters(generator, n, 3)
        letters = torch.zeros(n, 256, dtype=torch.int32)
        batch.observe(held, codes, weights, letters)
        for u in range(n):
            single.observe(held[u:u + 1], codes[u:u + 1], weights, letters[u:u + 1])
        for u, row in held.nonzero().tolist():
            seen[row].append(codes[u] - weights[row])
        if n == 11:
            # Row 0 is not held by the last presentation: it keeps its bits.
            kept = batch.moments[:, 0].clone(), batch.count[0].clone()
    assert torch.equal(batch.moments, single.moments) and torch.equal(batch.count, single.count)
    for row in range(3):
        x = torch.stack(seen[row])
        assert len(x) > 2
        _check_row(batch, row, x, rate)
        if not rate:
            assert float(batch.count[row]) == len(x)
    assert not batch.count[3] and not batch.moments[:, 3].any()


def test_property_variance_keeps_its_digits_when_the_mean_is_large():
    """Mean 1000, spread a quarter, in float32: 100,000 observations at a
    decay of 2**-9 read the weighted variance, about 1/16, within the bound
    of ``_weighted`` (about 2**-17 here), and the count tends to 2**9. The
    variance as the mean square less the squared mean would lose about
    1000**2 * 2**-24 of it at once."""
    from PropertyPulls import PropertyPulls
    rate, total, chunk = 2. ** -9, 100_000, 2 ** 12
    generator = torch.Generator().manual_seed(61)
    signs = torch.randint(0, 2, (total, 4), generator=generator).float() * 2 - 1
    x = 1000 + signs / 4
    weights = torch.zeros(1, 4)
    pulls = PropertyPulls(weights, rate)
    for start in range(0, total, chunk):
        codes = x[start:start + chunk]
        held = torch.ones(len(codes), 1, dtype=torch.bool)
        pulls.observe(held, codes, weights, torch.zeros(len(codes), 256, dtype=torch.int32))
    _check_row(pulls, 0, x, rate)
    # The count tends to 1 / rate: N_t = (1 - keep**t) / rate.
    limit = 1 / rate
    assert abs(float(pulls.count[0]) - limit) <= 2 * _U * limit ** 2 + limit * (1 - rate) ** total


def _divisible(ws, row, spread, units):
    """Observe ``units`` units of ``row`` whose displacement is ``spread``
    and ``-spread`` in turn on the first coordinate and a quarter on the
    second, so their mean is not zero."""
    W = ws.subspace.what.W.detach()
    shift = torch.zeros(units, W.shape[1])
    shift[:, 0] = spread * (1 - 2 * (torch.arange(units) % 2))
    shift[:, 1] = .25
    ws.record_property_pulls([[row]] * units, W[row] + shift, [b'ab'] * units)


@pytest.mark.parametrize('spread, units, divides', (
    (1., 9, True),        # variance about 1, decayed count about 8.93
    (1., 8, False),       # decayed count about 7.95: below lbgMinCount
    (.5, 64, False),      # variance about 1/4: below lbgThreshold
))
def test_a_row_divides_at_the_threshold_with_enough_decayed_observations(spread, units, divides):
    from Spaces import WholeSpace
    from util import init_config
    init_config(path=_CONFIG, defaults_path=_DEFAULTS)
    ws = WholeSpace([8, 14], [64, 14], [8, 14])
    _divisible(ws, 5, spread, units)
    pulls = ws.property_pulls
    minimum, threshold = 8, .5
    assert (pulls.pending(minimum, threshold) == [5]) is divides
    assert (float(pulls.count[5]) >= minimum) is (units > 8)
    assert (float(pulls.variance()[5].max()) > threshold) is (spread > .5)
    row = ws.maybe_split_property_row(5)
    assert (row is not None) is divides
    if divides:
        # The row starts again; the new row holds the bytes on the negative side.
        assert not pulls.count[5] and not pulls.moments[:, 5].any()


def test_restored_row_records_keep_their_sums_when_they_take_a_seat():
    from PropertyPulls import PropertyPulls

    class Narrow(PropertyPulls):
        SEATS = 2

    weights = torch.zeros(5, 2)
    pulls = Narrow(weights, 2 ** -9)
    delta = torch.tensor([1., -2.])
    byte_sums = torch.zeros(256, 2)
    byte_sums[ord('a')] = byte_sums[ord('b')] = 3 * delta
    record = dict(n=3, mean=delta, var=delta.square() / 4, bytes=byte_sums)
    pulls.restore_records({4: record})
    assert float(pulls.count[4]) == 3 and int(pulls.seat_of[4]) >= 0
    assert torch.equal(pulls.moments.view(torch.float32)[:, 4],
                       torch.stack((delta, torch.zeros(2), delta.square() / 4)))
    assert torch.equal(pulls.mean(4), delta) and torch.equal(pulls.variance()[4], delta.square() / 4)
    assert torch.equal(pulls.byte_pulls.view(torch.float32)[int(pulls.seat_of[4])], byte_sums)
    votes = pulls.split_bytes(4, torch.tensor([-1., 0.]))
    assert votes[ord('a')] and votes[ord('b')] and int(votes.sum()) == 2


@pytest.mark.parametrize('form', ('sums', 'no bytes', 'more'))
def test_a_row_record_in_another_form_is_refused(form):
    from PropertyPulls import PropertyPulls
    pulls = PropertyPulls(torch.zeros(5, 2), 2 ** -9)
    delta = torch.tensor([1., -2.])
    record = {'sums': dict(n=3, sum=3 * delta, sq=3 * delta.square(), bytes=torch.zeros(256, 2)),
              'no bytes': dict(n=3, mean=delta, var=delta.square()),
              'more': dict(n=3, mean=delta, var=delta.square(), bytes=torch.zeros(256, 2),
                           sum=3 * delta)}[form]
    with pytest.raises(ValueError, match='a record holds n, mean, var and bytes'):
        pulls.restore_records({4: record})
    assert not pulls.count.any() and not pulls.moments.any()
