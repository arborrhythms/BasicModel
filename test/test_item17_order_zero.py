"""Item 1.7, order zero. Sensory observation reserves a Pi row and
declaration supplies its word. The Sigma reads the rows' presences
with no Not, full in the model (every concept reads every row), its weights
signed and its value, as every concept's, from -1 to 1: a present row read
by a weight below zero can lower a concept below nothing (inhibition); an
absent row changes nothing.

Certificates 5, 11, 12 and 23 (a) to (c) of the sigma-pi specification, §21.
A learning result draws its starts from the system and prints them.
"""
import json
import os
from pathlib import Path

import pytest
import torch

from Layers import EPS_LOG, SelectedSigma
from symbol_fixtures import write_place
from OrderZero import SparsePositivePi, read_word


def _drawn(count):
    return [int.from_bytes(os.urandom(4), 'little') for _ in range(count)]


# The first Pi.

def test_the_first_pi_gives_the_product_of_a_rows_members():
    """A row over two members gives the product of their memberships on its
    own lane, as a dense product with weight one on the two members."""
    pi = SparsePositivePi(4, 16)
    pi.append([('ps', (1,)), ('ws', 7)])
    pi.append([('ps', (2,))])
    m = torch.tensor([[.9, .2], [.8, .5], [.3, 0.]])  # three keys, two lanes
    keys = [('ps', (1,)), ('ws', 7), ('ps', (2,))]
    got = pi(m, (0, 1), keys)
    lanes = m.t()  # [lane, key]
    logs = torch.log(lanes.clamp(EPS_LOG, 1.))
    weights = torch.tensor([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.]])  # members of row 0 and row 1
    expected = torch.exp(logs @ weights)[:, :2].t()
    expected[1, 1] = 0.  # a member below the floor annihilates the row
    torch.testing.assert_close(got, expected)
    assert pi.rows_reading(('ws', 7)) == [0] and pi.rows_reading(('ps', (2,))) == [1]
    assert pi.row_members(0) == [('ps', (1,)), ('ws', 7)]


def test_the_first_pi_is_stored_in_capacity_allocated_beforehand():
    pi = SparsePositivePi(2, 3)
    before = (pi.indices.data_ptr(), pi.mask.data_ptr(), pi.raw_values.data_ptr())
    pi.append([('ps', (1,)), ('ws', 3)])
    assert (pi.indices.data_ptr(), pi.mask.data_ptr(), pi.raw_values.data_ptr()) == before
    assert pi.row_members(0) == [('ps', (1,)), ('ws', 3)]
    with pytest.raises(OverflowError):
        pi.append([('ps', (2,)), ('ws', 4)])


def test_refreshed_pi_preserves_weights_until_a_row_changes():
    pi = SparsePositivePi(3, 6)
    pi.append(['a', 'b', 'c'], weight=.25)
    pi.refresh_members([['a', 'b', 'c']])
    row0_weights = [float(pi.weights()[r, s]) for r in pi.tied_chain(0) for s in range(pi.max_k) if pi.mask[r, s]]
    assert row0_weights == [.25] * 3
    rows = [['a', 'a', 'c', 'd'], [], ['b']]
    pi.refresh_members(rows)
    expected = SparsePositivePi(3, 6)
    for keys in rows:
        expected.append(keys)
    assert pi.keys == expected.keys
    for name in ('indices', 'mask', 'raw_values'):
        assert torch.equal(getattr(pi, name), getattr(expected, name))
    assert pi.rows_reading('d') == expected.rows_reading('d')
    with pytest.raises(OverflowError):
        pi.refresh_members(rows + [['overflow']])
    assert pi.keys == expected.keys


def test_a_row_with_no_member_present_or_none_at_all_reads_nothing():
    pi = SparsePositivePi(4, 8)
    pi.append([('ps', (1,)), ('ws', 2)])
    pi.append([])
    got = pi(torch.tensor([[1., 0.]]), (0, 1), [('ps', (1,))])
    assert torch.equal(got, torch.zeros(2, 2))


def test_sparse_positive_pi_keeps_candidates_compact_svd_forgetting_and_grad():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    pi = SparsePositivePi(4, 16)
    keys = [('k', 0), ('k', 1), ('k', 2)]
    pi.append([keys[0], keys[1]], weight=0.5)
    pi.append([keys[2]], weight=1.0)

    # Sensory conjunctions are observed wholes, never dense candidates
    # (8945332045). The layer it shares with the conceptual Pis has the pool.
    assert pi.n_candidates == 0 and getattr(pi, 'candidate_weight', None) is None
    from Layers import SparsePositiveSVDLayer
    shared = SparsePositiveSVDLayer(pi.nInput, 4, max_k=4)
    assert shared.n_candidates == 8 and shared.candidate_weight is not None
    probe = torch.zeros(1, shared.nInput)
    probe[0, 0] = 1.0
    cand_out = shared.forward_candidates(probe, competitive=True)
    cand_out.sum().backward()
    assert shared.candidate_weight.grad is not None and torch.isfinite(shared.candidate_weight.grad).all()
    assert float(shared.candidate_weight.grad.abs().sum()) > 0.0

    # Compact SVD (zero dense svd_u bloat) + forward_pi / reverse_pi round-trip
    pi.consolidate()
    assert pi._svd_active and pi.svd_u.numel() == 0
    m = torch.ones(1, pi.nInput)
    m[0, 0], m[0, 1], m[0, 2] = 0.5, 0.25, 0.75
    with torch.no_grad():
        y_pi = pi.forward_pi(m)
        rec = pi.reverse_pi(y_pi)
        assert float(rec[0, 2]) == pytest.approx(0.75, rel=2.0 ** -8, abs=2.0 ** -8)
        torch.testing.assert_close(pi.forward_pi(rec.clamp(0.0, 1.0))[:, :2], y_pi[:, :2], rtol=2.0 ** -8, atol=2.0 ** -8)

    # Raw weights remain trainable with finite non-zero gradients
    assert pi.raw_values.requires_grad
    pi.zero_grad()
    memberships = torch.tensor([[0.5, 0.25], [0.5, 0.5], [0.75, 0.25]])
    pi(memberships, (0, 1), keys).sum().backward()
    assert pi.raw_values.grad is not None and torch.isfinite(pi.raw_values.grad).all()
    assert float(pi.raw_values.grad.abs().sum()) > 0.0

    # Forgetting zeroed entries updates nnz, row_members, and rows_reading
    with torch.no_grad():
        pi.raw_values.data[0, 1] = 0.0
    assert pi.forget_zeroed() == 1
    assert pi.nnz == 2
    assert pi.row_members(0) == [keys[0]]
    assert pi.rows_reading(keys[1]) == []


# Certificate 5: order zero, on rows (rule 62).

class Order0:
    """Order zero's Sigma over ``rows`` rows and ``concepts`` concepts, each
    concept's list the rows of ``entries`` ``[(concept, row, weight)]``,
    each weight written by hand: at or above zero on the row's value, below
    zero its size on the row's not-value (the Not, :class:`Layers.NotLayer`).
    Each row is given as its two lanes and read by its presence, its for
    lane (a basic percept has nothing against)."""

    def __init__(self, rows, concepts, entries=()):
        lists = {}
        for concept, row, weight in entries:
            lists.setdefault(concept, []).append(row + (rows if weight < 0 else 0))
        K = max([1] + [len(held) for held in lists.values()])
        self.sigma = SelectedSigma(rows, concepts, K)
        if lists:
            table = torch.full((len(lists), K), -1)
            for k, held in enumerate(lists.values()):
                table[k, :len(held)] = torch.tensor(held)
            self.sigma.select(list(lists), table)
        for concept, row, weight in entries:
            write_place(self.sigma, concept, row, abs(float(weight)), negated=weight < 0)

    def __call__(self, lanes, inputs, rows):
        return self.sigma(lanes[..., 0], inputs, rows)


@pytest.mark.usefixtures('reduced_evidence')
def test_the_sigma_reads_each_rows_presence_and_an_absent_row_changes_nothing():
    """A concept reads each row it has an entry on, its presence, by its
    signed weight, ``tanh(sum w p)``, from -1 to 1: a present row read by
    a weight below zero lowers it, below zero where it outweighs the rest;
    a row at zero, a row not among the inputs and a row it has no entry on
    change nothing; a concept with no entry reads zero."""
    order = Order0(6, 4, [(0, 0, 1), (0, 2, 1), (1, 1, 1), (1, 2, -1), (2, 5, 1)])
    sigma = order.sigma
    with torch.no_grad():
        sigma.value.mul_(1 + torch.rand_like(sigma.value))
    lanes = torch.rand(4, 3, 2)
    inputs = [2, 0, 1, 4]
    y = order(lanes, inputs, [0, 1, 2, 3, -1])
    dense = torch.zeros(6, 4)
    for concept, row, weight in sigma.pairs():
        dense[row, concept] = weight
    presence = torch.zeros(6, 3)
    presence[inputs] = lanes[..., 0]
    expected = torch.tanh(presence.t() @ dense).t()
    # The weight written below zero stays so; values lie within -1 to 1.
    assert (sigma.w(occupied_only=True) < 0).tolist() == [False, False, False, True, False]
    assert bool((y.abs() <= 1).all())
    torch.testing.assert_close(y[:4], expected, atol=1e-6, rtol=0)
    assert torch.equal(y[3], torch.zeros(3)) and torch.equal(y[4], torch.zeros(3))
    # An input row at zero, or one left out, changes nothing.
    torch.testing.assert_close(order(torch.cat((lanes, torch.zeros(1, 3, 2))), inputs + [5], [0, 1, 3]),
                               y[[0, 1, 3]])
    torch.testing.assert_close(order(lanes[:3], inputs[:3], [0, 1]), y[:2])
    # The order of the inputs is not read.
    torch.testing.assert_close(order(lanes.flip(0), inputs[::-1], [0, 1, 2]), y[:3])


def test_a_percept_never_given_to_a_concept_reads_zero():
    """Given up with rule 62 (§18.24, certificate 15): a concept answers
    only to the rows it has entries on. The concept of ``cat`` reads its
    own row at tanh(1) and the row of ``cats``, whose code holds all of
    cat's, at zero."""
    order = Order0(3, 1, [(0, 0, 1)])
    read = {name: float(order(torch.tensor([[[1., 0.]]]), [row], [0]).detach())
            for name, row in (('cat', 0), ('cats', 1), ('dog', 2))}
    print(read)
    assert read['cat'] == pytest.approx(torch.tanh(torch.tensor(1.)).item(), abs=1e-6)
    assert read['cats'] == 0. and read['dog'] == 0.


def test_the_mereological_order_of_the_lesson_percepts(lesson):
    """§18.24, certificate 18: every basic percept's code is at or above each
    part's and at or below each whole's; a conjunction multiplies its members'
    codes in the same space. No code is its bytes' sum."""
    basic = lesson['basic']
    checked = 0
    for row in range(len(basic.index)):
        code = basic.code(row)
        if row in basic.conjunctions:
            factors = torch.stack([basic.code(member) for member in basic.conjunctions[row]])
            torch.testing.assert_close(code, factors.prod(0))
            checked += 1
            continue
        if row in basic.place_rows:
            # A place has no part and no whole: it is read on the where wires.
            assert not basic.occurrences[row][0] and not bool(code.any())
            checked += 1
            continue
        parts, wholes = basic.occurrences[row]
        identity = code[:basic.identity_width]
        part_codes = basic.part_codes(torch.tensor(parts))
        assert bool((identity[None] >= part_codes).all())
        # The greatest over its parts, not the sum of its bytes' codes.
        assert torch.equal(identity, part_codes.amax(0))
        if wholes and basic.property_width:
            whole_codes = basic.whole_codes(torch.tensor(wholes))
            assert bool((code[basic.identity_width:][None] <= whole_codes).all())
        checked += 1
    print(dict(rows=len(basic.index), checked=checked))
    assert checked == len(basic.index) > 0


def test_how_many_concepts_are_told_apart(lesson):
    """§18.24, certificate 17, reported, on rows: each nominated row read
    alone, at for 1 and against 0; the share of its concepts that read it
    above every other concept, and the largest reading a concept takes from
    a row that is not its own."""
    owner, basic = lesson['owner'], lesson['basic']
    pairs = [(row, owner.concept_of_basic_percept(row)) for row in range(len(basic.index))
             if bool(basic.promoted[row])]
    pairs = [(row, concept) for row, concept in pairs if concept is not None]
    if not pairs:
        print(dict(nominated=0))
        return
    rows = [row for row, _ in pairs]
    concepts = [concept for _, concept in pairs]
    presence = torch.eye(len(rows))[..., None].expand(-1, -1, 2).clone()
    presence[..., 1] = 0.
    y = owner.order_zero_field(presence[:, :, None], rows, concepts)[:, :, 0].detach()
    y = y[..., 0] - y[..., 1]  # [concept, reading]
    own = y.diagonal()
    other = y - torch.diag(own) - torch.eye(len(rows)) * 2
    apart = float(((own[:, None] > other.max(1, keepdim=True).values) | (len(rows) == 1)).float().mean())
    print(dict(nominated=len(rows), told_apart=apart, own_least=float(own.min()),
               largest_other=float(other.max()) if len(rows) > 1 else None))


def test_the_order_zero_sigma_is_wired_and_not_penalized(lesson):
    """After the first Pi and the Sigma of order zero: the Sigma is the rows
    by the order-zero concepts, each concept reading at most ``sigmaInputs``
    of them through the order-zero wiring, a parameter of the model, saved
    with it (its weights, its lists and its slots), with no penalty. It has
    no input but the rows' signed values: no code and no place (rule 62)."""
    owner, basic = lesson['owner'], lesson['basic']
    # Item 1.4: no Not stands between the first Pi and this Sigma.
    sigma = owner.order_zero
    assert isinstance(sigma, SelectedSigma) and not hasattr(sigma, 'full') and not hasattr(owner, 'order_zero_not')
    # With the unit delay (architecture.perceptDelay, on by default) each
    # row has a second input, its signed value one step back, at
    # ``capacity + row``. Proprioception's rows follow them.
    rows = basic.capacity * (2 if owner.percept_delay else 1) + owner.proprioceptive_rows
    assert (sigma.nInput, sigma.nOutput) == (rows, owner._order_caps()[0])
    assert sigma.K == owner._concept_allocator.layer(0).K and sigma.capacity == sigma.K * sigma.nOutput
    assert sigma.nnz <= sigma.capacity
    assert any(p is sigma.value for p in owner.getParameters())
    keys = {key[key.index('order_zero.'):] for key in owner.state_dict() if 'order_zero.' in key}
    # Its numbers (the weights, each entry's two coefficients of the
    # contrary lane and its two of the evidence common to both piles), its
    # lists, and the input each concept's slot holds (none: order zero is
    # built without pivots).
    expected_keys = {'order_zero.value', 'order_zero.contrary',
                     'order_zero.held', 'order_zero.table', 'order_zero.stated'}
    # Two channels keep each entry's four nonnegative routes, and the
    # candidates' contrary wires (7a23c593db).
    two_channel = not sigma.negation.scale
    if two_channel:
        expected_keys.add('order_zero.four_routes')
    if getattr(sigma, 'n_candidates', 0) > 0:
        expected_keys.update(('order_zero.candidate_weight', 'order_zero.candidate_gain'))
        if two_channel:
            expected_keys.add('order_zero.candidate_against')
    # The promoted receptive fields of the sparse graph, the default.
    if hasattr(sigma, 'rf_weights'):
        expected_keys.update('order_zero.rf_' + name for name in
                             ('weights', 'indices', 'live', 'stability', 'previous'))
    # Its candidate pool's frame, the three factors the local session
    # steps it by (LocalLearning.LocalLearningSession, the trainer since
    # 4011121613), once a session has bound the model.
    if hasattr(sigma, '_local_s'):
        assert getattr(sigma, '_factor_learning', False)
        expected_keys.update('order_zero._local_' + name for name in 'usv')
    assert keys == expected_keys
    assert not hasattr(sigma, 'pivotless') and not hasattr(sigma, 'common') and bool((sigma.held < 0).all())
    for row in range(sigma.nOutput):
        assert len(sigma.inputs_read(row)) <= sigma.K
    print(dict(capacity=sigma.capacity, concepts=sigma.nOutput, rows=sigma.nInput,
               below_zero=int((sigma.w() < 0).sum())))


def test_the_sigma_is_held_in_tensors_allocated_beforehand():
    """Selecting a list writes the table and the weights in place."""
    sigma = SelectedSigma(4, 3, 2)
    before = (sigma.value.data_ptr(), sigma.table.data_ptr())
    sigma.select([0, 2], torch.tensor([[2, -1], [1, 3]]))
    write_place(sigma, 2, 1, .5)
    assert (sigma.value.data_ptr(), sigma.table.data_ptr()) == before
    assert [i for i, _ in sigma.entries(0)] == [2] and sigma.entries(2)[0] == (1, .5)
    assert [len(sigma.entries(c)) for c in range(3)] == [1, 0, 2] and sigma.rows_reading(2) == [0]
    restored = SelectedSigma(4, 3, 2)
    restored.load_state_dict(sigma.state_dict())
    assert restored.entries(2) == sigma.entries(2) and restored.rows_reading(1) == [2]


@pytest.mark.usefixtures('reduced_evidence')
def test_a_word_reads_its_rows_entry():
    """The word step reads its basic percept by the Pi of its two members
    and its concept by its entry on the row: the same value the field read
    gives, for a weight above zero and one below (below nothing)."""
    evidence = torch.tensor([[[.9, .8], [.5, -1.]]])
    mask = torch.ones(1, 2, 2, dtype=torch.bool)
    # The percept's value is the product of its members read at zero or
    # above, and nothing against: [.9 * .8, 0] and [0, 0].
    presence = torch.tensor([[.72, 0.], [0., 0.]])
    for weight in (1, -1):
        order = Order0(1, 1, [(0, 0, weight)])
        with torch.no_grad():
            order.sigma.value[0] *= .7
        y = read_word(evidence, mask, order.sigma.entry([0], [0])[None, :, None])
        for location in range(2):
            expected = order(presence[location][None, None], [0], [0])[0, 0]
            torch.testing.assert_close(y[0, location], expected)
    # No against value at a percept: a present run whose whole does not
    # hold reads nothing, as an absent run does.
    start = torch.tensor([[[1.]]])
    assert float(read_word(torch.tensor([[[.5, -1.]]]), torch.ones(1, 1, 2, dtype=torch.bool), start)) == 0
    assert float(read_word(torch.tensor([[[-.5, -1.]]]), torch.ones(1, 1, 2, dtype=torch.bool), start)) == 0


def test_a_gradient_reaches_only_the_entries_read():
    order = Order0(5, 6, [(1, 0, 1), (4, 2, 1), (2, 3, 1), (1, 4, 1)])
    order(torch.rand(3, 2, 2), [0, 2, 4], [1, 4, -1]).sum().backward()
    sigma = order.sigma
    touched = sorted(int(sigma.entry_row[e]) * 10 + int(sigma.entry_input[e])
                     for e in sigma.value.grad.abs().nonzero().flatten().tolist())
    assert touched == [10, 14, 42]


# Certificates 11 and 12 cover unnamed observations and declared concepts.

def test_repeated_observations_reserve_one_unnamed_row(lesson):
    """A new form has sensory support. Only a declaration gives it a name."""
    model, owner, basic = lesson['model'], lesson['owner'], lesson['basic']
    identity = model.perceptualSpace.percept_store.identity
    form = 'zorbix'
    parts = identity.admit(form.encode())
    wholes = model.wholeSpace.property_rows_for_bytes(form)
    rows_before, words_before = len(basic.index), dict(basic.words)
    for reading in range(8):
        result = owner.interpret_word(parts, wholes, key=form, occurrence=(10_000 + reading, 0, 0))
        assert result is None and form not in {f for v in owner.interpret.objectless().values()
                                               for f in v['forms']}
        assert len(basic.index) == rows_before + 1 and basic.words == words_before
        assert not bool(basic.promoted[rows_before])
    word = owner.interpret.declare_word(parts, wholes, form=form)
    assert word is not None
    assert owner.interpret.lookup_word(parts, wholes, form=form, reading=('again', 0)) == word
    row = basic.words[word]
    # The declared form's row is published at the close (8945332045).
    assert row == rows_before and not bool(basic.promoted[row])
    model._flush_partspace_promotions()
    assert bool(basic.promoted[row])
    c_row = owner._concept_row_of(word)
    assert owner._row_order(c_row) == 0 and owner.concept_percepts(c_row) == [row]
    lesson['nominated'] = (word, row, c_row)


def test_square_every_nominated_row_brings_a_concept(lesson):
    """Certificate 12: at order zero every declared form's row brings one
    concept of its own, and a row only observed brings none (b6ee83f84e); a new concept reads its own row first, its diagonal, and at
    most ``sigmaInputs`` rows in all, chosen by its wiring among the
    admitted rows and their rows one step back, each weight from the random
    start and then learned, none set by rule (rule 62)."""
    owner, basic = lesson['owner'], lesson['basic']
    if 'nominated' not in lesson:
        test_repeated_observations_reserve_one_unnamed_row(lesson)
    word, row, c_row = lesson['nominated']
    # A concept nominated in a sentence's read is wired at the sentence's end.
    owner.admit_pending()
    sigma = owner.order_zero
    entries = sigma.entries(c_row)
    print(entries)
    assert entries[0][0] == row and 0 < len(entries) <= sigma.K
    assert all(bool(owner._order_zero_admitted()[i]) for i, _ in entries)
    assert not any(weight == 1. for _, weight in entries)
    nominated = sorted(basic.words.values())
    assert row in nominated and all(bool(basic.promoted[r]) for r in nominated)
    concepts = {r: owner.concept_of_basic_percept(r) for r in nominated}
    print(dict(nominated_rows=len(nominated),
               rows_without_concept=sum(concept is None for concept in concepts.values())))
    assert all(concept is not None for concept in concepts.values())
    assert len(set(concepts.values())) == len(concepts)


# Certificate 23 (a) to (c): Pi and Sigma at the basic level, the Not one order up.

def _presences(rows):
    """Each row's presence for a case: the base rows given present at one,
    a conjunction row read by the first Pi from its members."""
    pi = SparsePositivePi(len(rows), 4 * len(rows))
    keys = [('bp', r) for r in range(len(rows))]
    for members in rows:
        pi.append([('bp', m) for m in members] if members else [])

    def presence(present):
        lanes = torch.zeros(len(rows), 2)
        for r in present:
            lanes[r, 0] = 1.
        values = list(lanes)
        for r, members in enumerate(rows):
            if members:
                values[r] = pi(torch.stack(values), (r,), keys)[0]
        return torch.stack(values)
    return presence


def _taught(cases, *, rows, steps=2000, seed, scale=1.):
    """One concept of order zero taught on readings of nominated rows.
    ``cases`` maps the present base percepts to the target; a conjunction
    row is present when all its members are. The concept is brought by a
    row of its own, never present here (its diagonal), and reads every
    row's value and its not-value (the Not, ``scale`` its
    ``architecture.notScale``), each weight at zero, so what is learned does
    not depend on a draw. Every weight is held at or above zero (the step's
    projection): a row lowers the concept only by its not-value, so its
    value is from -1 to 1."""
    torch.manual_seed(seed)
    presence = _presences(rows)
    own = len(rows)
    order = Order0(len(rows) + 1, 1, [(0, own, 1)] + [(0, r, w) for r in range(len(rows)) for w in (1, -1)])
    sigma = order.sigma
    sigma.negation.scale = float(scale)
    with torch.no_grad():
        sigma.value.copy_(sigma.floor())
    with torch.no_grad():
        inputs = torch.stack([presence(present) for present in cases], 1)  # [rows, case, 2]
    target = torch.tensor(list(cases.values()))
    optimizer = torch.optim.Adam(sigma.parameters(), lr=.05)
    every = list(range(len(rows)))
    for step in range(steps):
        optimizer.zero_grad()
        y = order(inputs, every, [0])[0]
        ((y - target) ** 2).mean().backward()
        optimizer.step()

    def read(present):
        return float(order(presence(present)[:, None], every, [0]).detach())
    return order, read


def _against(order, floor=0.):
    """Entries on a not-value whose weight is above ``floor``: rows that
    lower the concept."""
    sigma = order.sigma
    return int(((sigma.w(unsigned=True).detach() > floor) & sigma.place_negated).sum())


def _with_rows(supports, conjunctions):
    """Base rows, one for each support, and conjunction rows over them."""
    return [()] * len(supports) + [tuple(c) for c in conjunctions]


def test_with_no_omission_no_weight_goes_below_zero_and_nothing_is_against():
    """Certificate 23 (a): nothing expected fails to come, so nothing
    teaches a row to tell against, and the gradient carries no weight below
    zero; no reading is below zero."""
    rows = _with_rows(((0, 1, 2), (3, 4, 5), (6, 7, 8)), ((0, 1),))
    seed = _drawn(1)[0]
    # What came is one; nothing expected failed to come.
    order, read = _taught({(0,): 1., (1,): 1., (0, 1, 3): 1.}, rows=rows, seed=seed)
    assert _against(order) == 0
    readings = {present: read(present) for present in [(), (0,), (1,), (2,), (0, 1, 3), (0, 2), (1, 2)]}
    print(dict(seed=seed, readings=readings))
    assert all(value >= 0 for value in readings.values())
    assert readings[(0, 2)] >= readings[(0,)] and readings[(1, 2)] >= readings[(1,)]


def test_the_basic_level_learns_negative_patterning_and_conditioned_inhibition():
    """Certificate 23 (b): "A or B, not both" and "A alone, not A with X",
    from what was expected and what came, at order zero, by inhibition: a
    row's not-value is carried above zero and lowers the concept, below zero
    where it is present and outweighs the rest; an absent row contributes
    nothing, so after it nothing present reads nothing. Rows for the
    compounds are nominated (AB, AX). Every weight starts at zero but the
    concept's diagonal, at one on its own row, which is never present here,
    so what is learned does not depend on a draw: one run."""
    seeds = _drawn(1)
    rows = _with_rows(((0, 1, 2), (3, 4, 5), (6, 7, 8)), ((0, 1), (0, 2)))
    A, B, X, AB, AX = range(5)
    patterning = inhibition = 0
    report = []
    cases = [(), (A,), (B,), (X,), (A, B, AB), (A, X, AX)]
    for seed in seeds:
        order, read = _taught({(A,): 1., (B,): 1., (A, B, AB): 0.}, rows=rows, seed=seed)
        one = dict(A=read((A,)), B=read((B,)), AB=read((A, B, AB)), nothing=read(()), against=_against(order, .01),
                   least=min(read(case) for case in cases))
        patterning += (one['A'] > .5 and one['B'] > .5 and one['AB'] < .5 and one['against'] > 0
                       and one['nothing'] == 0. and one['least'] >= -1.)
        order, read = _taught({(A,): 1., (A, X, AX): 0., (B,): 1.}, rows=rows, seed=seed)
        two = dict(A=read((A,)), AX=read((A, X, AX)), X=read((X,)), against=_against(order, .01),
                   least=min(read(case) for case in cases))
        inhibition += (two['A'] > .5 and two['AX'] < .5 and two['against'] > 0
                       and two['least'] >= -1.)
        report.append(dict(seed=seed, patterning=one, inhibition=two))
    print(report)
    assert patterning == len(seeds) and inhibition == len(seeds)


def test_the_basic_level_learns_xor_of_two_perceived_words_with_no_weight_below_zero():
    """Certificate 23 (c): true and false each perceived at two places, a
    row for each pair; every weight held at zero or above. A row for each
    pair makes it learnable with no not-value read: so it is with the Not
    turned off (``notScale`` 0), where no reading is below zero. The Sigma
    starts at zero but the concept's diagonal, at one on its own row, which
    is never present here, so what is learned does not depend on a draw:
    one run at each scale."""
    seeds = _drawn(1)
    words = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))  # true1, false1, true2, false2
    pairs = ((0, 2), (0, 3), (1, 2), (1, 3))
    rows = _with_rows(words, pairs)
    cases = {(0, 2, 4): 0., (0, 3, 5): 1., (1, 2, 6): 1., (1, 3, 7): 0.}
    solved, report = 0, []
    for seed in seeds:
        for scale in (1., 0.):
            order, read = _taught(cases, rows=rows, seed=seed, scale=scale)
            readings = {present: read(present) for present in cases}
            ok = all((value > .5) == (target > .5) for value, target in
                     zip(readings.values(), cases.values()))
            solved += ok and (scale or all(value >= 0 for value in readings.values()))
            report.append(dict(seed=seed, scale=scale, readings=list(readings.values()),
                               against=_against(order)))
    print(report)
    assert solved == 2 * len(seeds)


# The lesson's sixteen sentences, read once for the tests that read a model.

def _read_lesson(sentences):
    """The lesson's model after its first ``sentences`` sentences (a count,
    or a function of the model), one stream; returns the model and the
    patch to undo."""
    from pytest import MonkeyPatch
    from reading_fixtures import use_eager_reading
    patch = MonkeyPatch()
    use_eager_reading(patch)
    import Language
    from Models import BaseModel
    from data import TheData
    from MathChainTraining import present
    from corpus_lessons import stage_documents
    from nomination_fixtures import nominated_forms
    TheData.processLM({split: dict(text=['.'] if split == 'train' else [], label=[])
                      for split in ('train', 'validation', 'test')})
    Language.TheGrammar._configured = False
    model = BaseModel.from_config('data/MM_corpus_lessons.xml', data=TheData)[0]
    model._tensor_peer_while_eager = True
    optimizer = model.getOptimizer(lr=.001)
    curriculum = json.loads(Path('data/corpus-lessons.json').read_text())
    texts, targets = stage_documents(TheData, curriculum['stages'][0])
    # The lesson declares its vocabulary: reading a form does not (b6ee83f84e).
    nominated_forms(model, (*texts, *(target for target in targets if isinstance(target, str))))
    sentences = sentences(model) if callable(sentences) else int(sentences)
    count = 0

    class Complete(Exception):
        pass

    def batch(*args, **kwargs):
        nonlocal count
        count += 1
        if count == sentences:
            raise Complete
    try:
        present(model, split='train', optimizer=optimizer, batch_size=1, after_batch=batch)
    except Complete:
        pass
    return model, patch


@pytest.fixture(scope='module')
def lesson():
    model, patch = _read_lesson(16)
    owner = model._concept_owner()
    yield dict(model=model, owner=owner, basic=owner.basic_percepts)
    model.End()
    patch.undo()


def test_sentence_trees_are_released_without_the_collector():
    """With automatic collection off, the lesson reads more sentences than
    a stream has trials; every trial's tree is released when its sentence
    closes, so no capture finds its trials all retained and the collector
    finds no sentence tree."""
    import gc
    from SentenceStrata import Tree
    read = []

    def sentences(model):
        trials = model.conceptualSpace.stm.strata.trials
        read.append(trials + 2)
        return trials + 2
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        model, patch = _read_lesson(sentences)
        try:
            strata = model.conceptualSpace.stm.strata
            print(f'{read[0]} sentences read, {strata.trials} trials a stream')
            assert all(lease is None or lease() is None for lease in strata._leases)
            gc.set_debug(gc.DEBUG_SAVEALL)
            try:
                gc.collect()
                # This model's trees (another model of the module may
                # release its own here).
                stores = {id(store) for store in strata.idea_stores}
                left = [item for item in gc.garbage
                        if isinstance(item, Tree) and id(item.ideas) in stores]
            finally:
                gc.set_debug(0)
                gc.garbage.clear()
            assert not left
        finally:
            model.End()
            patch.undo()
    finally:
        if enabled:
            gc.enable()
