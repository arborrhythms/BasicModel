"""The open look and the one way back (plan §9.17.5.18, "Reconstruction and
attention from concepts; the open pass"): the request is over concepts and
goes down by the model's way back (:func:`Salience.reverse`), which the
reconstruction takes too (:func:`FieldReverse._reverse_core`); the first
top-down step of a sentence is ``attend`` with attention fully open."""
import torch

import Salience
from symbol_fixtures import readable
from test_cs_sparse_weights import _cs, _mint_row


def _order_zero(cs, *entries):
    sigma = cs.install_order_zero()
    for row, percept, weight in entries:
        sigma.add(row, percept, weight)
    return sigma


def test_a_request_over_concepts_reaches_the_percepts_in_a_model_with_no_symbols():
    """A model with no symbols: the way back has no symbols' Pi, and a
    request for a concept reaches the basic percept its entry reads, by the
    order-zero Sigma's way back (the inverse of the entry, 1 / .5)."""
    import ConceptSpread
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    _order_zero(cs, (x, 0, .5))
    assert ConceptSpread.structure(cs).symbols == 0
    request = torch.zeros(int(cs.nVectors), 1, 1, 2)
    request[x, 0, 0, 0] = 1.
    rows = Salience.reverse(cs, request, [0, 1])
    print(dict(rows=rows[:, 0, 0].tolist()))
    assert rows[0, 0, 0].tolist() == [2., 0.] and float(rows[1].abs().sum()) == 0.


def _kind():
    """Order zero: ``x`` and ``y`` on percepts 0 and 1; order one: ``A``,
    whose Sigma reads the symbols that hold ``x`` and ``y``."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    sigma = _order_zero(cs, (x, 0, .5), (y, 1, .25))
    concepts = torch.zeros(int(cs.nVectors), 1, 1, 2)
    concepts[x, 0, 0, 0], concepts[y, 0, 0, 0], concepts[A, 0, 0, 0] = .3, .6, .8
    return cs, sigma, (x, y, A), concepts


def _reconstructed(cs, concepts, rows=(0, 1)):
    """What the reconstruction gives each row, as FieldReverse takes it:
    the concepts nothing reached above them reads, down the one way back."""
    top = Salience.tops(cs, concepts.amax(-1) > 0)[..., None].to(concepts)
    return Salience.reverse(cs, concepts * top, list(rows), values=concepts.detach(), charted=True)[..., 0]


def test_with_nothing_above_order_zero_the_reconstruction_is_the_order_zero_one():
    """With no entry above order zero every concept is one nothing above
    reads, and the way back gives exactly what the order-zero Sigma's
    reverse gives (each lane apart, against negated, summed above
    nothing); so too where the entries above are at zero."""
    from CandidateGrowth import visible_store
    cs, sigma, (x, y, A), concepts = _kind()
    n = sigma.nOutput
    order_zero = sigma.reverse(torch.stack((concepts[:n, ..., 0], -concepts[:n, ..., 1]), -1),
                               [0, 1]).clamp_min(0).sum(-1)
    assert bool(Salience.tops(cs, concepts.amax(-1) > 0).all())
    assert torch.equal(_reconstructed(cs, concepts), order_zero)
    for part in (x, y):
        cs.add_concept_edge(A, part, weight=1.)
    with torch.no_grad():
        visible_store(cs._concept_allocator.layer(0)).values.zero_()
    print(dict(order_zero=order_zero.flatten().tolist()))
    assert bool(Salience.tops(cs, concepts.amax(-1) > 0).all())
    assert torch.equal(_reconstructed(cs, concepts), order_zero)


def test_the_reconstructions_gradient_reaches_a_weight_above_order_zero():
    """``A`` reads ``x`` and ``y``: they are no longer where the way back
    starts, and each is given what comes down from ``A`` (.8 by the
    entry's .5). The reconstruction's gradient reaches ``A``'s entries."""
    from CandidateGrowth import visible_store
    cs, sigma, (x, y, A), concepts = _kind()
    for part in (x, y):
        cs.add_concept_edge(A, part, weight=.5)
    store = visible_store(cs._concept_allocator.layer(0))
    tops = Salience.tops(cs, concepts.amax(-1) > 0)
    assert not bool(tops[x].all()) and not bool(tops[y].all()) and bool(tops[A].all())
    # Where A is not reached, x and y are where the way back starts.
    unlit = concepts.clone()
    unlit[A] = 0.
    assert bool(Salience.tops(cs, unlit.amax(-1) > 0).all())
    held = _reconstructed(cs, concepts)
    alone = concepts.clone()
    alone[A] = 0.
    alone[x, 0, 0, 0] = alone[y, 0, 0, 0] = .4
    expected = sigma.reverse(torch.stack((alone[:sigma.nOutput, ..., 0], -alone[:sigma.nOutput, ..., 1]), -1),
                             [0, 1]).clamp_min(0).sum(-1)
    torch.testing.assert_close(held, expected)
    grad, = torch.autograd.grad(held.sum(), store.values)
    print(dict(held=held.flatten().tolist(), grad=grad.tolist()))
    assert bool((grad != 0).all())


def test_the_open_look_masks_nothing_and_leaves_a_slot_and_a_trace(tmp_path, monkeypatch):
    """On a sentence: the first top-down step is ``attend`` with attention
    fully open. Its request asks every concept at one and no place;
    carried down it is at one or more on every concept, so the mask it
    makes on the opening's cycle passes everything: the trace look zero
    leaves is the one with nothing masked. Each path keeps the opening's
    slot in STM, as a look keeps its own."""
    import SentenceLooks
    import RequestRead
    from Memory import STMChunks
    from test_item14_unit_delay import _lesson
    from test_item18_expect import read
    model = _lesson(tmp_path, monkeypatch)
    owner = model._concept_owner()
    try:
        assert owner.percept_delay
        primed, opened, requests = [], [], []
        prime, hold, attend = RequestRead.prime, STMChunks.hold, SentenceLooks.attend

        def recorded_prime(model_, owner_, observed, before=None, rows=None, asked=None):
            trace = prime(model_, owner_, observed, before, rows, asked)
            if rows is None:
                primed.append((observed, before, asked, trace))
            return trace

        def recorded_hold(state, percepts, activity, gate, slot=None, *, where=None, when=None, opening=False):
            opened.append(opening)
            return hold(state, percepts, activity, gate, slot, where=where, when=when, opening=opening)

        def recorded_attend(model_, units, *, open=False):
            request = attend(model_, units, open=open)
            requests.append((open, request))
            return request
        monkeypatch.setattr(RequestRead, 'prime', recorded_prime)
        monkeypatch.setattr(STMChunks, 'hold', staticmethod(recorded_hold))
        monkeypatch.setattr(SentenceLooks, 'attend', recorded_attend)
        read(model, 'delta gamma beta alpha')
        rows = model.request_read.rows
        assert requests and requests[0][0], 'the first top-down step is the open attend'
        request = requests[0][1]
        assert bool((request[:rows, :, 0] == 1).all()) and float(request[:rows, :, 1].abs().sum()) == 0.
        assert float(request[rows:].abs().sum()) == 0.
        from Salience import concepts_asked
        assert bool((concepts_asked(owner, request[:rows])[..., 0] >= 1).all())
        # Look zero's cycle: masked by the open request, it is the cycle with
        # nothing masked.
        observed, before, asked, trace = primed[0]
        assert asked is not None
        assert torch.equal(trace, prime(model, owner, observed, before, None, None))
        # The opening keeps its slot in STM, and the looks after it theirs.
        print(dict(requests=[open for open, _ in requests], holds=opened))
        assert opened and opened[0] is True and False in opened
    finally:
        model.End()


def _read_up_and_back(entries):
    """``A`` reads the symbols of ``x`` and ``y`` with its entries at
    ``entries``; ``x`` at .3 and ``y`` at .6 are read up through every
    order (:meth:`Spaces.ConceptualSpace.cs_forward_content`) and the field
    goes back down as the reconstruction takes it. ``A``'s value and the
    gradient of the reconstruction alone on each of its entries."""
    from CandidateGrowth import visible_store
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    _order_zero(cs, (x, 0, .5), (y, 1, .25))
    for part in (x, y):
        cs.add_concept_edge(A, part, weight=1.)
    store = visible_store(cs._concept_allocator.layer(0))
    with torch.no_grad():
        store.values.copy_(torch.tensor(entries))
    opening = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    opening[x, 0, 0, 0], opening[y, 0, 0, 0] = .3, .6
    field = cs.cs_forward_content(opening)
    V = int(cs.nVectors)
    rows = cs._field_inventory_rows()
    concepts = torch.zeros(V + 1, 1, 1, 2).index_add(0, torch.where(rows >= 0, rows, V), field)[:V]
    grad, = torch.autograd.grad(_reconstructed(cs, concepts).sum(), store.values)
    return float(concepts[A, 0, 0, 0]), grad


def test_an_entry_above_order_zero_at_zero_learns_where_its_concept_has_another():
    """Read up and back down: ``A``'s entry on ``x`` stands at exactly
    zero and its entry on ``y`` at .5, so ``A`` is reached by the reading
    and what comes down from it is the reconstruction of ``y``. The error
    of the reconstruction alone reaches the entry at zero, by the way up
    (``A``'s value reads it)."""
    value, grad = _read_up_and_back([0., .5])
    print(dict(A=value, grad=grad.tolist()))
    assert value > 0 and float(grad[0]) != 0. and float(grad[1]) != 0.


def test_an_entry_above_order_zero_at_zero_takes_nothing_where_all_its_concepts_are():
    """Every entry of ``A`` at zero: ``A`` is not reached, nothing comes
    down from it, and the reconstruction's error gives its entries
    nothing."""
    value, grad = _read_up_and_back([0., 0.])
    print(dict(A=value, grad=grad.tolist()))
    assert value == 0. and float(grad.abs().sum()) == 0.
