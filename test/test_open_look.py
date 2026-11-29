"""The open look and the one way back (plan §9.17.5.18, "Reconstruction and
attention from concepts; the open pass"): the request is over concepts and
goes down by the model's way back (:func:`Salience.reverse`), which the
reconstruction takes too (:func:`FieldReverse._reverse_core`); the first
top-down step of a sentence is ``attend`` with attention fully open."""
import torch

import Salience
from symbol_fixtures import readable
from test_cs_sparse_weights import _cs, _mint_row
from symbol_fixtures import entry_grads, weigh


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
        weigh(cs, cs.add_concept_edge(A, part), 1.)
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 0.)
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
        weigh(cs, cs.add_concept_edge(A, part), .5)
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
    grad = entry_grads(held.sum(), store, [cs.concept_entries(A, part)[0] for part in (x, y)])
    print(dict(held=held.flatten().tolist(), grad=grad.tolist()))
    assert bool((grad != 0).all())


def test_the_open_look_leaves_a_place_a_slot_and_a_trace_and_every_word_readable(tmp_path, monkeypatch):
    """On a sentence, each path's look zero is the open look: ``attend``
    with attention fully open, its request every concept at one and no
    place; then the part of a look before its interpretation. It reads
    every occurrence at its own activity, observes the extent it passed,
    keeps a slot of STM of its own (the sentence's opening) and leaves the
    trace with nothing masked. It interprets nothing, hands nothing to the
    grammar, marks no word read, consults no chooser and takes no round of
    ``attentionBudget``: every word is still there for the looks after."""
    import SentenceLooks
    import RequestRead
    from Memory import STMChunks
    from test_item14_unit_delay import _lesson
    from test_item18_expect import read
    model = _lesson(tmp_path, monkeypatch)
    owner = model._concept_owner()
    try:
        assert owner.percept_delay
        primed, holds, requests, after = [], [], [], []
        prime, hold, attend = RequestRead.prime, STMChunks.hold, SentenceLooks.attend
        begin = SentenceLooks.Looks.begin

        def recorded_prime(model_, owner_, observed, before=None, rows=None, asked=None):
            trace = prime(model_, owner_, observed, before, rows, asked)
            primed.append((observed, before, rows, asked, trace))
            return trace

        def recorded_hold(state, percepts, activity, gate, slot=None, *, where=None, when=None, opening=False):
            holds.append((opening, slot))
            return hold(state, percepts, activity, gate, slot, where=where, when=when, opening=opening)

        def recorded_attend(model_, units, *, open=False):
            request = attend(model_, units, open=open)
            requests.append((open, request))
            return request

        def recorded_begin(self, stack=None):
            begin(self, stack)
            walk = self.walk
            live = (walk.spans[..., 1] > walk.spans[..., 0]) & self.present[:, None]
            after.append(dict(taken=int(walk.taken), accepted=int(walk.accepted.sum()), live=int(live.sum()),
                              rounds=len(self.rounds), decisions=len(self.decisions),
                              observed=model.conceptualSpace.stm.model_state.last_where.tolist()))
        monkeypatch.setattr(RequestRead, 'prime', recorded_prime)
        monkeypatch.setattr(STMChunks, 'hold', staticmethod(recorded_hold))
        monkeypatch.setattr(SentenceLooks, 'attend', recorded_attend)
        monkeypatch.setattr(SentenceLooks.Looks, 'begin', recorded_begin)
        read(model, 'delta gamma beta alpha')
        rows = model.request_read.rows
        print(dict(after=after, requests=[open for open, _ in requests], holds=[h[0] for h in holds]))
        assert requests and requests[0][0], 'look zero is the open attend'
        request = requests[0][1]
        assert bool((request[:rows, :, 0] == 1).all()) and float(request[:rows, :, 1].abs().sum()) == 0.
        assert float(request[rows:].abs().sum()) == 0.
        assert after and all(path['taken'] == 0 and path['accepted'] == 0 and path['rounds'] == 0
                             and path['decisions'] == 0 for path in after)
        assert all(path['live'] > 0 for path in after)
        # The extent the open look passed is observed.
        assert all(start >= 0 and end > start for path in after for start, end in path['observed'])
        # Look zero's cycle has nothing masked.
        observed, before, rows_, asked, trace = primed[0]
        assert asked is None and rows_ is None
        # The opening keeps its slot of its own in STM, and the looks after it theirs.
        assert holds and holds[0] == (True, holds[0][1]) and bool((holds[0][1] < 0).all())
        assert any(not opening for opening, _ in holds)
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
        weigh(cs, cs.add_concept_edge(A, part), 1.)
    store = visible_store(cs._concept_allocator.layer(0))
    for part, entry in zip((x, y), entries):
        weigh(cs, cs.add_concept_edge(A, part), entry)
    opening = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    opening[x, 0, 0, 0], opening[y, 0, 0, 0] = .3, .6
    field = cs.cs_forward_content(opening)
    V = int(cs.nVectors)
    rows = cs._field_inventory_rows()
    concepts = torch.zeros(V + 1, 1, 1, 2).index_add(0, torch.where(rows >= 0, rows, V), field)[:V]
    grad = entry_grads(_reconstructed(cs, concepts).sum(), store,
                       [cs.concept_entries(A, part)[0] for part in (x, y)])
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
