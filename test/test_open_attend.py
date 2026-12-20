"""The open look and the one way back (plan §9.17.5.18, "Reconstruction and
attention from concepts; the open pass"): the request is over concepts and
goes down by the model's way back (:func:`Salience.reverse`), which the
reconstruction takes too (:func:`FieldReverse._reverse_core`); the first
top-down step of a sentence is ``look`` with attention fully open."""
import pytest
import torch

import Salience
from symbol_fixtures import readable
from test_cs_sparse_weights import _cs, _mint_row
from symbol_fixtures import entry_grads, weigh, wire_percepts, write_place


def _order_zero(cs, *entries):
    """The order-zero Sigma with each concept of ``entries`` ``(concept,
    percept, weight)`` wired by hand to its percept alone, at ``weight``.
    Order zero is built without pivots: the concept reads its percept at a
    place of its list, and no place is a diagonal."""
    sigma = cs.install_order_zero()
    for row, percept, weight in entries:
        wire_percepts(cs, row, percept)
        assert sigma.diagonal(row) is None and bool((sigma.held < 0).all())
        assert sigma.find(row, percept) is not None
        write_place(sigma, row, percept, weight)
    return sigma


def test_a_request_over_concepts_reaches_the_percepts_in_a_model_with_no_symbols():
    """A model with no symbols: the way back has no symbols' Pi, and a
    request for a concept reaches the basic percept its entry reads, by the
    order-zero Sigma's way back (edge mass is normalized, so its one
    input takes the whole request, 1.)."""
    import ConceptSpread
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    _order_zero(cs, (x, 0, .5))
    assert ConceptSpread.structure(cs).symbols == 0
    request = torch.zeros(int(cs.nVectors), 1, 1, 2)
    request[x, 0, 0, 0] = 1.
    rows = Salience.reverse(cs, request, [0, 1])
    print(dict(rows=rows[:, 0, 0].tolist()))
    assert float(rows[0, 0, 0]) == 1. and float(rows[1].abs().sum()) == 0.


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
    return Salience.reverse(cs, concepts, list(rows), charted=True)


def test_attention_forecast_reverses_the_current_field_on_attended_rows():
    from types import SimpleNamespace
    from LookForecast import OccurrenceCredit
    cs = _cs(nS=64, order=2)
    field = torch.zeros(cs.nVectors, 1, 1, 2)
    for percept in (0, 1):
        row = _mint_row(cs, 0, 9001 + percept)
        sigma = wire_percepts(cs, row, percept)
        sigma.set_w(sigma.find(row, percept), 1.)
        field[row, 0, 0, 0] = .2
    forecast = OccurrenceCredit.__new__(OccurrenceCredit)
    forecast.owner = cs
    forecast.choose_extent = True
    forecast.bank = SimpleNamespace(rows=(0, 1), row_ids=torch.arange(2),
                                    span=torch.zeros(1, 1, 2), registry=None, place_axes=None)
    request = torch.ones(cs.nVectors, 1, 2)
    expected = _reconstructed(cs, field)[:, 0, 0].clamp(0., 1.) * .5
    assert expected.min() > 0
    for row in (0, 1):
        active = torch.tensor([[row, -1]])
        value = forecast.forecast(request, field, attended=active)[0, 0]
        torch.testing.assert_close(value[row], expected[row])
        assert value[1-row] == 0
        half = forecast.forecast(request * .5, field, attended=active)[0, 0]
        torch.testing.assert_close(half, value * .5)
        assert not forecast.forecast(request, torch.zeros_like(field), attended=active).any()


def test_with_nothing_above_order_zero_the_reconstruction_is_the_order_zero_one():
    """With no entry above order zero the way back gives exactly what the
    order-zero Sigma's reverse gives from each concept's signed value (for
    less against), one signed number for each row; so too where the entries
    above are at zero: a
    concept whose weights are all nothing returns nothing to the rows it
    reads."""
    cs, sigma, (x, y, A), concepts = _kind()
    n = sigma.nOutput
    order_zero = sigma.reverse(concepts[:n, ..., 0] - concepts[:n, ..., 1], [0, 1])
    assert torch.equal(_reconstructed(cs, concepts), order_zero)
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 1.)
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 0.)
    print(dict(order_zero=order_zero.flatten().tolist()))
    assert torch.equal(_reconstructed(cs, concepts), order_zero)


def _read_kind(links=.5):
    """``A`` is stated to read the symbols of ``x`` and ``y``, its weights
    written at ``links``. ``x`` at .3 and ``y`` at .6 are read up through
    every order (:meth:`Spaces.ConceptualSpace.cs_forward_content`).
    Returns the space, the rows ``(x, y, A)`` and every concept's lanes."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    _order_zero(cs, (x, 0, .5), (y, 1, .25))
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), links)
    opening = torch.zeros(cs._order_caps()[0], 1, 1, 2)
    opening[x, 0, 0, 0], opening[y, 0, 0, 0] = .3, .6
    field = cs.cs_forward_content(opening)
    V = int(cs.nVectors)
    rows = cs._field_inventory_rows()
    concepts = torch.zeros(V + 1, 1, 1, 2).index_add(0, torch.where(rows >= 0, rows, V), field)[:V]
    return cs, (x, y, A), concepts


def test_with_nothing_primed_beyond_the_reading_every_row_keeps_its_own_value():
    """Read up and straight back down: every concept above order zero is
    what it reads of the rows below, so no difference goes down, every row
    keeps its own value exactly, and the reconstruction is the order-zero
    one of the order-zero concepts alone."""
    cs, (x, y, A), concepts = _read_kind()
    n = cs.order_zero.nOutput
    assert float(concepts[A].amax()) > 0
    down = Salience.descend_orders(cs, concepts, charted=True)
    assert torch.equal(down, concepts)
    alone = concepts.clone()
    alone[n:] = 0.
    assert torch.equal(_reconstructed(cs, concepts), _reconstructed(cs, alone))


def test_a_concept_primed_by_spreading_changes_the_reconstruction_of_the_rows_it_reads():
    """One priming round (:func:`ConceptSpread.prime`) from the read moves
    ``A`` from what it reads of ``x``'s and ``y``'s symbols; the difference
    goes down its Sigma's way back to ``x``, whose reconstruction moves
    with it."""
    import ConceptSpread
    cs, (x, y, A), concepts = _read_kind()
    primed = ConceptSpread.prime(cs, concepts)
    before, after = _reconstructed(cs, concepts), _reconstructed(cs, primed)
    print(dict(A=(float(concepts[A, 0, 0, 0]), float(primed[A, 0, 0, 0])),
               before=before.flatten().tolist(), after=after.flatten().tolist()))
    assert float(primed[A, 0, 0, 0]) != float(concepts[A, 0, 0, 0])
    assert not torch.equal(after, before)


def test_open_priming_with_a_learned_delayed_edge_uses_only_current_evidence(monkeypatch):
    from ConceptSpread import prepare_prime, prime
    from test_item14_unit_delay import _two_orders

    cs, _, rows = _two_orders(monkeypatch)
    source, target = rows['x'], rows['before']
    weigh(cs, cs.link_delayed_concept(target, source), 1.)
    present = torch.zeros(cs.nVectors, 1, 1, 2)
    present[rows['y'], 0, 0] = torch.tensor([.25, .75])
    cs.prepare_delay(1, present.device)

    reference = prime(cs, present)
    assert torch.all(reference[rows['y']] >= present[rows['y']])
    for lanes in ([1., 0.], [0., 1.], [1., 1.]):
        cs._concept_delay_previous[source, 0] = torch.tensor(lanes)
        for graph in (None, prepare_prime(cs, present.device)):
            torch.testing.assert_close(prime(cs, present, prepared=graph), reference, rtol=0, atol=0)


@pytest.mark.usefixtures('reduced_evidence')
def test_a_request_on_a_concept_above_order_zero_returns_the_rows_it_reads():
    """A request for ``A`` goes down its Sigma's way back: through its
    slot's diagonal, its first symbol, ``x``'s; ``y``'s symbol, which no
    slot holds, takes nothing. The symbols' Pi takes it to ``x`` and the
    order-zero Sigma to its basic percept. Edge mass is normalized, so each
    step gives its one input the whole request."""
    cs, (x, y, A), _ = _read_kind()
    request = torch.zeros(int(cs.nVectors), 1, 1, 2)
    request[A, 0, 0, 0] = 1.
    rows = Salience.reverse(cs, request, [0, 1])
    print(dict(rows=rows[:, 0, 0].tolist()))
    torch.testing.assert_close(rows[0, 0, 0], torch.tensor(1.))
    torch.testing.assert_close(rows[1, 0, 0], torch.tensor(0.))


@pytest.mark.usefixtures('serial_loop')
def test_the_open_look_leaves_a_place_a_slot_and_a_trace_and_every_word_readable(tmp_path, monkeypatch):
    """On a sentence, each path's look zero is the open look:
    ``CognitiveState.everything`` on the percepts, with no request; then
    the part of a look before its interpretation. It reads every occurrence
    at its own activity, sought and avoided alike, observes the extent it passed,
    keeps a slot of STM of its own (the sentence's opening) and leaves the
    trace with nothing masked. It interprets nothing, hands nothing to the
    grammar, marks no word read, consults no chooser and takes no round of
    ``attentionBudget``: every word is still there for the looks after."""
    import SentenceAttends
    import LookNetwork
    from Memory import STMChunks
    from test_item14_unit_delay import _lesson
    from test_item18_expect import read
    model = _lesson(tmp_path, monkeypatch)
    owner = model._concept_owner()
    try:
        assert owner.percept_delay
        primed, holds, requests, after = [], [], [], []
        prime, hold, look = LookNetwork.prime, STMChunks.hold, SentenceAttends.mapped_look
        begin = SentenceAttends.Attends.begin

        def recorded_prime(model_, owner_, observed, before=None, rows=None, asked=None):
            trace = prime(model_, owner_, observed, before, rows, asked)
            primed.append((observed, before, rows, asked, trace))
            return trace

        def recorded_hold(state, percepts, activity, gate, slot):
            holds.append((gate, slot))
            return hold(state, percepts, activity, gate, slot)

        def recorded_look(model_, bank, request, own, field=None, *, lit=None, **options):
            requests.append((request, own, lit, options.get('opening', False)))
            return look(model_, bank, request, own, field, lit=lit, **options)

        def recorded_begin(self, stack=None):
            begin(self, stack)
            walk = self.walk
            live = (walk.spans[..., 1] > walk.spans[..., 0]) & self.present[:, None]
            after.append(dict(taken=int(walk.taken), accepted=int(walk.accepted.sum()), live=int(live.sum()),
                              rounds=len(self.rounds), decisions=len(self.decisions),
                              observed=model.conceptualSpace.stm.proprioception.last_where.tolist()))
        monkeypatch.setattr(LookNetwork, 'prime', recorded_prime)
        monkeypatch.setattr(STMChunks, 'hold', staticmethod(recorded_hold))
        monkeypatch.setattr(SentenceAttends, 'mapped_look', recorded_look)
        monkeypatch.setattr(SentenceAttends.Attends, 'begin', recorded_begin)
        read(model, 'delta gamma beta alpha')
        request, own, lit, opening = requests[0]
        assert request is None and opening, 'look zero is the open look'
        activity, state = lit
        assert bool(own.gt(0).any()) and torch.equal(activity, own)
        assert bool((state[own > 0] == 1).all())
        assert after and all(path['taken'] == 0 and path['accepted'] == 0 and path['rounds'] == 0
                             and path['decisions'] == 0 for path in after)
        assert all(path['live'] > 0 for path in after)
        # The extent the open look passed is observed.
        assert all(start >= 0 and end > start for path in after for start, end in path['observed'])
        # Look zero's cycle has nothing masked.
        observed, before, rows_, asked, trace = primed[0]
        assert before is None and asked is None and rows_ is None
        # A look keeps nothing in STM, the open look among them: what is
        # kept there is kept by a push, in the chunk of the unit pushed.
        assert all(bool((slot[gate] >= 0).all()) for gate, slot in holds)
    finally:
        model.End()


def _read_up_and_back(entries):
    """``A`` reads the symbols of ``x`` and ``y`` with its entries at
    ``entries``; ``x`` at .3 and ``y`` at .6 are read up through every
    order (:meth:`Spaces.ConceptualSpace.cs_forward_content`) and the field
    goes back down as the reconstruction takes it. ``A``'s value and the
    gradient of the reconstruction alone on each of its entries."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    _order_zero(cs, (x, 0, .5), (y, 1, .25))
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 1.)
    store = cs._concept_allocator.layer(0)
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
    :func:`SentenceAttends.open_look`) calls no interpret and no chooser; the
    open field holds every concept's values after priming, and its seats
    hold their rows' values."""
    import Interpret
    import Language
    import SentenceField
    import SentenceAttends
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
        monkeypatch.setattr(SentenceAttends, 'open_look', within(SentenceAttends.open_look))
        watched(Language.OperationSelectionLayer, 'choose_look')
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


def test_sentence_opening_and_inverse_are_invariant_to_both_delay_lanes(tmp_path, monkeypatch):
    import SentenceField
    import SentenceAttends
    from test_item14_unit_delay import _lesson
    from test_item18_expect import read

    model = _lesson(tmp_path, monkeypatch)
    owner = model._concept_owner()
    open_look = SentenceAttends.open_look
    compared = []

    def compare(model, sid):
        bank = model.perceptualSpace.sentence_bank(sid)
        reference = None
        for lanes in ([0., 0.], [1., 0.], [0., 1.], [1., 1.]):
            for kind in ('concept', 'percept'):
                for buf in owner._delay_state(kind):
                    buf.copy_(buf.new_tensor(lanes))
            owner._concept_delay_opening.copy_(owner._concept_delay_previous)
            # The inverse draws among tied spellings and places.
            with torch.random.fork_rng(devices=[]):
                basic = owner.cs_read_bank(bank)
                evidence = owner.cs_forward_content(basic, publish=True)
                field = SentenceField.open_field(model, sid, evidence)
                result = open_look(model, sid)
            native = result._radix_activity
            reading = (owner._percept_field.events, field.where, field.concept_ids,
                       field.primed, native.rows, native.strength, native.percepts)
            if reference is None:
                reference = tuple(t.detach().clone() for t in reading)
                assert field.primed.any()
            else:
                for actual, expected in zip(reading, reference, strict=True):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        compared.append(sid)
        return result

    monkeypatch.setattr(SentenceAttends, 'open_look', compare)
    try:
        read(model, 'delta gamma beta alpha')
        assert compared
    finally:
        model.End()
