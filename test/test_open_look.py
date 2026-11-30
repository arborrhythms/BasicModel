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
    every active concept down the one way back."""
    return Salience.reverse(cs, concepts, list(rows), charted=True)[..., 0]


def test_with_nothing_above_order_zero_the_reconstruction_is_the_order_zero_one():
    """With no entry above order zero the way back gives exactly what the
    order-zero Sigma's reverse gives (each lane apart, against negated,
    summed above nothing); so too where the entries above are at zero: a
    concept with no diagonal returns nothing to the rows it reads."""
    from CandidateGrowth import visible_store
    cs, sigma, (x, y, A), concepts = _kind()
    n = sigma.nOutput
    order_zero = sigma.reverse(torch.stack((concepts[:n, ..., 0], -concepts[:n, ..., 1]), -1),
                               [0, 1]).clamp_min(0).sum(-1)
    assert torch.equal(_reconstructed(cs, concepts), order_zero)
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 1.)
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 0.)
    print(dict(order_zero=order_zero.flatten().tolist()))
    assert torch.equal(_reconstructed(cs, concepts), order_zero)


def _read_kind(links=.5):
    """``A`` reads the symbols of ``x`` and ``y`` by links at ``links``;
    each of ``x`` and ``y`` has its own concept at order one, its slot's
    diagonal at one. ``x`` at .3 and ``y`` at .6 are read up through every
    order (:meth:`Spaces.ConceptualSpace.cs_forward_content`). Returns the
    space, the rows ``(x, y, A, X, Y)`` and every concept's lanes."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    _order_zero(cs, (x, 0, .5), (y, 1, .25))
    store = cs._concept_allocator.layer(0)
    own = []
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), links)
        thing, = cs.things_reading(A, part)
        own.append(store.owner_of_column(1, store.column_of_thing(thing)))
    opening = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    opening[x, 0, 0, 0], opening[y, 0, 0, 0] = .3, .6
    field = cs.cs_forward_content(opening)
    V = int(cs.nVectors)
    rows = cs._field_inventory_rows()
    concepts = torch.zeros(V + 1, 1, 1, 2).index_add(0, torch.where(rows >= 0, rows, V), field)[:V]
    return cs, (x, y, A, *own), concepts


def test_with_nothing_primed_beyond_the_reading_every_row_keeps_its_own_value():
    """Read up and straight back down: every concept above order zero is
    what it reads of the rows below, so no difference goes down, every row
    keeps its own value exactly, and the reconstruction is the order-zero
    one of the order-zero concepts alone."""
    cs, (x, y, A, X, Y), concepts = _read_kind()
    n = cs.order_zero.nOutput
    assert float(concepts[A].amax()) > 0 and float(concepts[X].amax()) > 0
    down = Salience.above(cs, concepts, charted=True)
    assert torch.equal(down, concepts)
    alone = concepts.clone()
    alone[n:] = 0.
    assert torch.equal(_reconstructed(cs, concepts), _reconstructed(cs, alone))


def test_a_concept_primed_by_spreading_changes_the_reconstruction_of_the_rows_it_reads():
    """One priming round (:func:`ConceptSpread.prime`) from the read raises
    ``x``'s own concept above what it reads of ``x``'s symbol; the
    difference goes down its diagonal to ``x``, whose reconstruction rises.
    The order-zero concepts' own values are kept where nothing came down."""
    import ConceptSpread
    cs, (x, y, A, X, Y), concepts = _read_kind()
    primed = ConceptSpread.prime(cs, concepts)
    assert float(primed[X, 0, 0, 0]) > float(concepts[X, 0, 0, 0])
    before, after = _reconstructed(cs, concepts), _reconstructed(cs, primed)
    print(dict(X=(float(concepts[X, 0, 0, 0]), float(primed[X, 0, 0, 0])),
               before=before.flatten().tolist(), after=after.flatten().tolist()))
    assert float(after[0, 0, 0]) > float(before[0, 0, 0])


def test_a_request_on_a_concept_above_order_zero_returns_its_own_row():
    """A request for ``x``'s own concept at order one goes down its
    diagonal to ``x``'s symbol, the symbols' Pi to ``x`` and the order-zero
    Sigma to ``x``'s basic percept: its own row, by the inverse of each
    weight on the way (1, 1, 1 / .5); ``y``'s row is asked nothing."""
    cs, (x, y, A, X, Y), _ = _read_kind()
    request = torch.zeros(int(cs.nVectors), 1, 1, 2)
    request[X, 0, 0, 0] = 1.
    rows = Salience.reverse(cs, request, [0, 1])
    print(dict(rows=rows[:, 0, 0].tolist()))
    torch.testing.assert_close(rows[0, 0, 0], torch.tensor([2., 0.]))
    assert float(rows[1].abs().sum()) == 0.


def test_an_order_above_zero_grows_a_link_by_gradient():
    """The read above order zero goes through each order's own Sigma, so a
    cost on an order-one concept taps its error (``_tap``) and, at the
    period's end, admits the absent pair its gradient names: ``X``, which
    reads only ``x``'s symbol, is given a link on ``y``'s."""
    from CandidateGrowth import visible_store
    cs, (x, y, A, X, Y), _ = _read_kind()
    store = visible_store(cs._concept_allocator.layer(0))
    _, sigma, local = store.sigma_of(X)
    thing, = cs.things_reading(A, y)
    column = store.column_of_thing(thing)
    assert sigma.find(local, column) is None
    sigma.period, sigma.held = 1, 4
    opening = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    opening[x, 0, 0, 0], opening[y, 0, 0, 0] = .3, .6
    field = cs.cs_forward_content(opening)
    rows = cs._field_inventory_rows()
    seat = int((rows == X).nonzero()[0, 0])
    (field[seat, 0, 0, 0] - 1.).square().backward()
    assert sigma._keys is not None and bool((sigma._keys == local * sigma.nInput + column).any())
    sigma.end_period()
    print(dict(last_period=sigma.last_period))
    assert sigma.find(local, column) is not None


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


def test_an_entry_above_order_zero_takes_nothing_where_nothing_is_primed():
    """Read up and back down with nothing primed: ``A`` (its entry on
    ``x`` at zero, on ``y`` at .5) is what it reads, so no difference goes
    down from it and the reconstruction gives its entries nothing."""
    value, grad = _read_up_and_back([0., .5])
    print(dict(A=value, grad=grad.tolist()))
    assert value > 0 and float(grad.abs().sum()) == 0.


def test_an_entry_above_order_zero_at_zero_takes_nothing_where_all_its_concepts_are():
    """Every entry of ``A`` at zero: ``A`` is not reached, nothing comes
    down from it, and the reconstruction's error gives its entries
    nothing."""
    value, grad = _read_up_and_back([0., 0.])
    print(dict(A=value, grad=grad.tolist()))
    assert value == 0. and float(grad.abs().sum()) == 0.


def test_the_open_pass_primes_and_reconstructs_with_nothing_of_system_two(tmp_path, monkeypatch):
    """On a sentence, the open pass (the read up, the priming round and the
    reconstruction, :func:`SentenceField.open_field` and
    :func:`SentenceLooks.open_look`) calls no interpret and no chooser; the
    open field holds every concept's values after priming, and its seats
    hold their rows' values."""
    import Interpret
    import Language
    import SentenceField
    import SentenceLooks
    import Spaces
    from test_item14_unit_delay import _lesson
    from test_item18_expect import read
    model = _lesson(tmp_path, monkeypatch)
    inside, called, opened = [False], [], []

    def within(function, keep=False):
        def run(*args, **kwargs):
            inside[0] = True
            try:
                result = function(*args, **kwargs)
            finally:
                inside[0] = False
            if keep:
                opened.append(result)
            return result
        return run

    def watched(cls, name):
        original = getattr(cls, name)

        def call(*args, **kwargs):
            if inside[0]:
                called.append(name)
            return original(*args, **kwargs)
        monkeypatch.setattr(cls, name, call)
    try:
        monkeypatch.setattr(SentenceField, 'open_field', within(SentenceField.open_field, keep=True))
        monkeypatch.setattr(SentenceLooks, 'open_look', within(SentenceLooks.open_look))
        for name in ('choose_look', 'interpret_at_look'):
            watched(Language.OperationSelectionLayer, name)
        watched(Spaces.ConceptualSpace, 'interpret_word')
        watched(Interpret.InterpretLayer, 'forward')
        read(model, 'delta gamma beta alpha')
        print(dict(opened=len(opened), called=called))
        assert opened and not called
        owner = model._concept_owner()
        for field in opened:
            assert field.primed is not None and field.primed.shape[0] == int(owner.nVectors)
            rows = SentenceField.inventory(owner, field)
            rows = rows[:, None].expand(-1, field.evidence.shape[1]) if rows.ndim == 1 else rows
            seated = rows >= 0
            streams = torch.arange(rows.shape[1])[None].expand_as(rows)
            assert torch.equal(field.evidence[seated], field.primed[rows[seated], streams[seated]])
    finally:
        model.End()
