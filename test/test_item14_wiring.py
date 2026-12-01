"""The Sigmas by geometry (item 1.4, plan of 2026-11-30, S1 to S4): each
concept above order zero reads a list of at most ``sigmaInputs`` columns
selected from a wiring space (:class:`Layers.WiringSpace`), its stated
columns first, then the nearest of lower orders (:class:`Layers.WiringSelector`);
a kept index keeps its weight, a new one begins anew; the positions are
learned by skip-gram with negative sampling; the way down of a concept is
the pseudoinverse of its row; and a checkpoint keeps the positions, the
tables and the weights. A statement states its pair and gives neither a
weight nor a side; a full list is continued by a further row of its order;
order zero reads each basic percept's presence by a signed weight, with no
Not, and nothing gives a brought concept a weight. Above order zero every
weight is at or above zero, and each floating symbol reads its owner's
pair through its own Not number in -1 to 1, begun at one (or fixed by
``notValue``)."""
import pytest
import torch

from Layers import ConceptStore, Layer, SelectedSigma, WiringSelector, WiringSpace
from symbol_fixtures import readable, write_place
from test_cs_sparse_weights import _cs, _mint_row


def _positions(*points):
    """Points of the wiring space, each on the first axis."""
    held = torch.zeros(len(points), 4)
    held[:, 0] = torch.tensor(points, dtype=torch.float32)
    return held


def test_the_selector_takes_the_stated_columns_first_then_the_nearest_of_lower_orders():
    """Symbols at 0, 1, 2, ..., 7 on one axis, of orders 0, 0, 1, 1, 0,
    -1 (never chosen), 0, 2; a concept of order 1 at 0.9 and one of order 2
    at 6.6. The first states column 6; the second states nothing."""
    selector = WiringSelector('nearest')
    symbols = _positions(*range(8))
    column_orders = torch.tensor([0, 0, 1, 1, 0, -1, 0, 2])
    concepts = _positions(.9, 6.6)
    stated = torch.full((2, 4), -1)
    stated[0, 2] = 6
    table = selector.select(concepts, symbols, torch.tensor([1, 2]), column_orders, stated, 4)
    print(table.tolist())
    # Order one reads order zero only: 6 stated, then 1, 0, 4 by distance.
    assert table[0].tolist() == [6, 1, 0, 4]
    # Order two reads orders zero and one, nearest first; 5 is never chosen
    # and 7 is of its own order.
    assert table[1].tolist() == [6, 4, 3, 2]


def test_the_selector_is_named_by_its_setting():
    with pytest.raises(ValueError):
        WiringSelector('farthest')
    assert WiringSelector('nearest').select.__self__.name == 'nearest'


def test_a_kept_index_keeps_its_weight_and_a_new_one_begins_anew():
    """Two selections of one row: the index kept moves to another place and
    keeps its weight; the index new to the row is drawn by the one start
    (:meth:`Layer.random_start`, its size above order zero), and an index
    dropped leaves nothing."""
    sigma = SelectedSigma(16, 2, 3)
    sigma.select([1], torch.tensor([[4, 9, -1]]))
    first = sigma.weights().detach().clone()
    assert sigma.inputs_read(1) == [4, 9] and sigma.inputs_read(0) == []
    assert bool((first[1, :2] != 0).all()) and float(first[1, 2]) == 0. and float(first[0].abs().sum()) == 0.
    starts = []
    original = Layer.random_start

    def recorded(shape, **kwargs):
        drawn = original(shape, **kwargs)
        starts.append(drawn.clone())
        return drawn
    Layer.random_start = staticmethod(recorded)
    try:
        sigma.select([1], torch.tensor([[11, 9, -1]]))
    finally:
        Layer.random_start = staticmethod(original)
    after = sigma.weights().detach()
    assert sigma.inputs_read(1) == [11, 9]
    assert float(after[1, 1]) == float(first[1, 1])
    # Above order zero a weight begins at the size of the start drawn.
    assert len(starts) == 1 and float(after[1, 0]) == abs(float(starts[0][0, 0]))
    assert sigma.find(1, 4) is None and float(after[1, 2]) == 0.


def test_a_kept_index_keeps_its_optimizer_state():
    sigma = SelectedSigma(16, 1, 2)
    sigma.select([0], torch.tensor([[3, 5]]))
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -6)
    sigma(torch.ones(16, 1), torch.arange(16), [0]).sum().backward()
    optimizer.step()
    moment = optimizer.state[sigma.value]['exp_avg'].clone()
    sigma.select([0], torch.tensor([[5, 7]]), optimizer)
    state = optimizer.state[sigma.value]['exp_avg']
    assert float(state[0]) == float(moment[1]) and float(state[1]) == 0.


def test_co_active_symbols_and_concepts_move_together_and_negatives_apart():
    """A concept at 0, a symbol read with it at 3 and a symbol at -0.5 on
    the other side: a few steps of the wiring's loss bring the pair read
    together nearer and leave the other farther, whatever symbols are drawn
    as negatives."""
    space = WiringSpace(2, 1, 4, 4)
    with torch.no_grad():
        space.symbols.copy_(_positions(3., -.5))
        space.concepts.copy_(_positions(0.))
    pair, other = torch.tensor([0]), torch.tensor([1])
    concept = torch.tensor([0])
    before = float(space.distance(concept, pair)), float(space.distance(concept, other))
    optimizer = torch.optim.SGD(space.parameters(), lr=2 ** -6)
    for _ in range(8):
        space.observe(concept, pair, torch.ones(1))
        optimizer.zero_grad()
        space.loss().backward()
        optimizer.step()
    after = float(space.distance(concept, pair)), float(space.distance(concept, other))
    print(dict(before=before, after=after))
    assert after[0] < before[0] and after[1] > before[1]


def test_a_stated_pair_is_a_standing_positive():
    space = WiringSpace(3, 2, 4, 4)
    with torch.no_grad():
        space.symbols.copy_(_positions(5., -5., 0.))
        space.concepts.copy_(_positions(0., 1.))
    stated = torch.tensor([0]), torch.tensor([0])
    before = float(space.distance(*stated))
    optimizer = torch.optim.SGD(space.parameters(), lr=2 ** -6)
    for _ in range(4):
        optimizer.zero_grad()
        space.loss(stated).backward()
        optimizer.step()
    assert float(space.distance(*stated)) < before
    assert space.loss() is None


def test_the_way_down_of_one_concept_alone_is_the_pseudoinverse_of_its_row():
    """A concept reading inputs 2 and 5 at .5 and .25, input 5 through its
    Not at -1, gives each its sum times its weight times its Not over the
    sum of the squares of its weights; a concept whose weights are all
    nothing gives nothing, and an input nothing reads takes nothing."""
    sigma = SelectedSigma(8, 2, 2, nonlinear=False)
    sigma.select([0, 1], torch.tensor([[2, 5], [3, -1]]))
    write_place(sigma, 0, 2, .5)
    write_place(sigma, 0, 5, .25)
    write_place(sigma, 1, 3, 0.)
    with torch.no_grad():
        sigma.nots.value[5] = -1.
    a = torch.tensor([[.3], [.7]])
    back = sigma.back_rows(a, [2, 5, 3, 0])
    w = torch.tensor([.5, .25])
    expected = .3 * w * torch.tensor([1., -1.]) / w.square().sum()
    print(back.flatten().tolist())
    assert torch.allclose(back[:2, 0], expected) and float(back[2:].abs().sum()) == 0.
    # The pseudoinverse undoes the row: reading the inputs given back gives the sum again.
    values = torch.zeros(8, 1)
    values[[2, 5], 0] = back[:2, 0]
    assert torch.allclose(sigma.sums(values, torch.arange(8), [0]), a[:1])


def test_a_full_sigma_reads_every_input_and_its_way_down_is_its_rows_pseudoinverse():
    sigma = SelectedSigma(5, 3, full=True, nonlinear=False)
    assert sigma.nnz == 15 and bool((sigma.weights() > 0).all())
    W = sigma.weights().detach()
    values = torch.randn(5, 2)
    expected = W @ values
    assert torch.allclose(sigma.sums(values, torch.arange(5), torch.arange(3)), expected, atol=1e-6)
    a = torch.randn(3, 2)
    expected = (W / W.square().sum(1, keepdim=True)).T @ a
    assert torch.allclose(sigma.back_rows(a, torch.arange(5)), expected, atol=1e-6)


def _kind():
    """Order zero: ``x`` and ``y``; order one: ``A``, stated to read ``x``."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    cs.add_concept_edge(A, x)
    return cs, (x, y, A)


def test_a_stated_relation_is_read_at_once_and_gives_no_weight_by_rule():
    """A stated pair is first in the concept's list, its weight's size drawn
    as any new weight's is, at or above zero; the rest of the list is the nearest columns of lower
    orders; a row of order zero reads none of the store."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    column, = (store.column_of_thing(thing) for thing in cs.things_reading(A, x))
    order, sigma, local = store.sigma_of(A)
    assert store.stated_columns(A) == [column]
    assert sigma.inputs_read(local)[0] == column
    orders = store.column_orders()
    assert all(int(orders[c]) < order for c in sigma.inputs_read(local)[1:])
    assert all(int(orders[c]) >= 0 for c in sigma.inputs_read(local)[1:])
    weight = float(sigma.entry([local], [column])[0])
    assert 0. < weight < 1.
    with pytest.raises(ValueError):
        store.state(x, column)


def _continued():
    """Row 1 of order one states ``sigmaInputs`` columns and one more: the
    last is stated on a further row of order one that continues it."""
    store = ConceptStore(80, 4, blocks=(1, 3))
    for col in range(store.K + 1):
        store.state(1, col)
    return store


def _own_sums(sigma, rows, x):
    """Each of ``rows`` its own list's sum over the inputs' values ``x``."""
    read = sigma.owner_table()
    W = sigma.weights().detach()
    return torch.stack([sum((W[r, k] * x[int(read[r, k])] for k in range(sigma.K) if int(read[r, k]) >= 0),
                            torch.zeros(())) for r in rows])


def test_a_full_list_is_continued_by_a_row_of_the_same_order():
    """The 33rd statement on a concept makes a row of its order that
    continues it: the statement is that row's, the continuing row's value
    is the concept's, and the concept's sum is both rows' own sums."""
    store = _continued()
    sigma = store.order_sigma(1)
    assert store.K == 32 and store.stated_columns(1) == list(range(store.K))
    chain = store.chain_rows(1)
    print(dict(chain=chain))
    assert len(chain) == 2 and chain[0] == 1 and store.row_order(chain[1]) == 1
    assert store.continues(chain[1]) and not store.continues(1)
    assert store.stated_columns(chain[1]) == [store.K]
    assert sigma.inputs_read(chain[1] - 1)[0] == store.K
    x = torch.rand(store.nInput)
    values = x[:, None]
    both = sigma(values, torch.arange(store.nInput), torch.tensor([0, chain[1] - 1]))
    assert torch.equal(both[0], both[1])
    sums = sigma.sums(values, torch.arange(store.nInput), [0, chain[1] - 1])
    expected = _own_sums(sigma, [0, chain[1] - 1], x).sum()
    assert torch.allclose(sums[:, 0], expected.expand(2), atol=1e-6)


def test_a_chain_is_longer_than_two_and_its_way_down_goes_through_every_row():
    store = ConceptStore(120, 5, blocks=(1, 4))
    for col in range(2 * store.K + 1):
        store.state(1, col)
    sigma = store.order_sigma(1)
    rows = [row - 1 for row in store.chain_rows(1)]
    assert len(rows) == 3 and sigma.longest == 2
    a = torch.zeros(sigma.nOutput, 1)
    a[0] = .5
    W = sigma.weights().detach()
    norm = W[rows].square().sum()
    back = sigma.back_rows(a, torch.arange(store.nInput))
    read = sigma.owner_table()
    expected = torch.zeros(store.nInput)
    for r in rows:
        for k in range(sigma.K):
            if int(read[r, k]) >= 0:
                expected[int(read[r, k])] += .5 * W[r, k] / norm
    assert torch.allclose(back[:, 0], expected, atol=1e-6)


def test_a_full_list_with_no_row_left_in_its_order_raises_the_capacity_error():
    from Spaces import ConceptRowCapacityError
    store = ConceptStore(40, 2, blocks=(1, 1))
    for col in range(store.K):
        store.state(1, col)
    with pytest.raises(ConceptRowCapacityError, match='capacity exhausted'):
        store.state(1, store.K)


def test_a_chain_survives_a_checkpoint():
    store = _continued()
    store.select()
    saved = store.orders_state()
    again = ConceptStore(80, 4, blocks=(1, 3))
    again.load_orders_state(saved)
    one, two = store.order_sigma(1), again.order_sigma(1)
    assert torch.equal(one.next_row, two.next_row) and torch.equal(one.head, two.head)
    assert one.longest == two.longest == 1
    values = torch.rand(store.nInput)[:, None]
    rows = torch.arange(one.nOutput)
    assert torch.equal(one(values, torch.arange(store.nInput), rows),
                       two(values, torch.arange(store.nInput), rows))
    del saved['orders'][1]['next']
    with pytest.raises(ValueError, match='teach the model again'):
        ConceptStore(80, 4, blocks=(1, 3)).load_orders_state(saved)


def test_a_statement_gives_neither_a_weight_nor_a_side():
    """A stated pair's weight is drawn as any new weight's is, at or above
    zero, and its symbol's Not number is at one; the statement takes no
    side, and a floating symbol is a pair pointing at one owner."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    store = cs._concept_allocator.layer(0)
    for position in (cs.add_concept_edge(A, x), cs.add_concept_edge(A, y)):
        assert 0. <= float(store.values[position]) < 1. and float(store.nots[position]) == 1.
    stated = store.stated[A][store.stated[A] >= 0]
    assert set(store.owners[stated].tolist()) == set(store.stated_columns(A))
    import inspect
    for writer in (cs.add_concept_edge, cs.add_thing_edge, cs.link_delayed_concept, store.state):
        assert 'negated' not in inspect.signature(writer).parameters


def test_nothing_gives_a_brought_concept_a_weight_of_one():
    """Bringing a concept records it and writes no weight: every weight of
    the order-zero Sigma keeps its random start."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    sigma = cs.install_order_zero()
    before = sigma.value.detach().clone()
    assert cs.bring_concept(p, x) and cs.concept_percepts(x) == [p]
    assert torch.equal(sigma.value.detach(), before) and float(sigma.value[x * sigma.K + p]) != 1.
    # The row brought its concept already: another records nothing.
    assert not cs.bring_concept(p, y)
    assert torch.equal(sigma.value.detach(), before)


def test_a_pair_at_one_reads_for_less_against_and_at_minus_one_the_exchange():
    """Row 1 states column 3 (lanes .8 for, .2 against): with its symbol's
    Not at one it reads tanh(w * .6); at -1, tanh(-w * .6); the way down
    gives the column its share times the Not."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    position = store.state(1, 3)
    from symbol_fixtures import write_not
    sigma = store.order_sigma(1)
    w = float(store.values[position])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0] = torch.tensor([.8, .2])
    from Layers import NotLayer3
    for n in (1., -1.):
        write_not(store, position, n)
        values = NotLayer3.difference(lanes)
        read = sigma(values, torch.arange(store.nInput), [0])
        print(n, read.tolist())
        torch.testing.assert_close(read[0, 0], torch.tanh(torch.tensor(n * w * .6)))
        back = sigma.back_rows(torch.tensor([[.5], [0.]]), [3])
        torch.testing.assert_close(back[0, 0], torch.tensor(.5 * n / w))
    # The Not layer's own read: one passes the pair, minus one exchanges it.
    layer = NotLayer3(2)
    with torch.no_grad():
        layer.value[1] = -1.
    pair = torch.tensor([[.8, .2], [.8, .2]])
    torch.testing.assert_close(layer(pair), torch.tensor([.6, -.6]))
    torch.testing.assert_close(NotLayer3.exchange(pair, layer.value), torch.tensor([[.8, .2], [.2, .8]]))


def _learn(store, steps, optimizer, lanes, target):
    """``steps`` optimizer steps on a loss that pushes every read of
    order one toward ``target``."""
    from Layers import NotLayer3
    sigma = store.order_sigma(1)
    for _ in range(steps):
        optimizer.zero_grad()
        read = sigma(NotLayer3.difference(lanes), torch.arange(store.nInput), torch.arange(sigma.nOutput))
        (read - target).square().sum().backward()
        optimizer.step()


def test_the_not_stays_within_minus_one_and_one_and_takes_the_gradient():
    from Layers import CLAMPS, set_clamps
    set_clamps('project', CLAMPS['activations'])
    """Column 3 is read against alone and the read is pushed toward one:
    the symbol's Not takes the gradient and goes down from one, and the
    clamp after each step keeps it at -1 at the least. The weight is
    written by hand at two, so that it does not reach zero (where the Not
    takes no gradient) before the Not crosses zero."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    position = store.state(1, 3)
    write_place(store.order_sigma(1), 0, 3, 2.)
    symbol = int(store.order_sigma(1).table[0, 0])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0, 1] = 1.
    optimizer = torch.optim.SGD([*store.parameters()], lr=2 ** -1)
    seen = []
    for _ in range(8):
        _learn(store, 1, optimizer, lanes, 1.)
        n = store.not_layer.value
        assert n.grad is not None and float(n.grad[symbol]) != 0.
        assert float(n.min()) >= -1. and float(n.max()) <= 1.
        seen.append(float(n[symbol]))
    print(seen)
    assert seen[-1] == -1. and float(store.nots[position]) == seen[-1]


def test_a_set_not_value_is_fixed_and_not_learned():
    from util import TheXMLConfig
    TheXMLConfig.set('architecture.notValue', '-0.5')
    try:
        store = ConceptStore(8, 3, blocks=(1, 2))
    finally:
        TheXMLConfig.set('architecture.notValue', '')
    store.state(1, 3)
    assert not list(store.not_layer.parameters())
    assert all(p is not store.not_layer.value for p in store.parameters())
    assert torch.equal(store.not_layer.value, torch.full((store.nSymbols,), -.5))
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0, 0] = 1.
    _learn(store, 4, torch.optim.SGD([*store.parameters()], lr=2.), lanes, 1.)
    assert not store.not_layer.value.requires_grad
    assert torch.equal(store.not_layer.value, torch.full((store.nSymbols,), -.5))
    # A symbol that takes another owner begins at the setting.
    moved = torch.zeros(store.nSymbols, dtype=torch.bool)
    moved[0] = True
    store.not_layer.renew(moved)
    assert float(store.not_layer.value[0]) == -.5


def test_a_weight_above_order_zero_stays_at_or_above_zero_while_order_zero_may_go_below():
    from Layers import CLAMPS, set_clamps
    set_clamps('project', CLAMPS['activations'])
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    store.state(2, 4)
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[[3, 4], 0, 0] = 1.
    _learn(store, 8, torch.optim.SGD([*store.parameters()], lr=2.), lanes, -1.)
    sigma = store.order_sigma(1)
    print(sigma.value.tolist()[:4], store.not_layer.value.tolist()[:2])
    assert float(sigma.value.min()) >= 0.
    zero = SelectedSigma(3, 2, full=True, presences=True)
    optimizer = torch.optim.SGD([zero.value], lr=2.)
    for _ in range(8):
        optimizer.zero_grad()
        (zero(torch.ones(3, 1), torch.arange(3), torch.arange(2)) + 1.).square().sum().backward()
        optimizer.step()
    assert float(zero.value.max()) < 0.


def test_a_floating_symbol_given_a_new_owner_has_its_not_at_one_again():
    store, columns = _owners_store()
    with torch.no_grad():
        far = torch.zeros(store.nSymbols, 4)
        far[:, 0] = 100.
        far[5] = 0.
        store.wiring.symbols.copy_(far)
        store.wiring.concepts.copy_(_positions(.1, 1., 10., .2, 0., 50., 50., 50.))
        store.not_layer.value.fill_(-.25)
    sigma = store.order_sigma(1)
    values = torch.zeros(store.nInput, 1)
    values[[columns[1], columns[2]], 0] = 1.
    for _ in range(4):
        sigma(values, torch.arange(store.nInput), torch.tensor([[0]]), stream_rows=True)
    moved = store.reassign_owners()
    assert bool(moved[5])
    assert float(store.not_layer.value[5]) == 1.
    assert bool((store.not_layer.value[~moved] == -.25).all())


def test_an_order_zero_concept_reads_presences_by_signed_weights_with_no_not(monkeypatch):
    """Weights .5 on percept p and -.5 on q, nothing elsewhere: the value is
    nothing with nothing present, above zero with p present, below zero
    with q alone present, and an absent percept moves nothing. The read
    does not call the Not."""
    from Layers import NotLayer3
    from symbol_fixtures import write_place
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = cs.install_order_zero()
    assert sigma.presences
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[x] = 0.
    write_place(sigma, x, p, .5)
    write_place(sigma, x, q, -.5)
    assert sigma.nots is None

    def refused(*args, **kwargs):
        raise AssertionError('order zero reads no Not')
    monkeypatch.setattr(NotLayer3, 'difference', refused)
    monkeypatch.setattr(NotLayer3, 'forward', refused)

    def read(p_present, q_present):
        lanes = torch.zeros(2, 1, 1, 2)
        lanes[0, 0, 0, 0], lanes[1, 0, 0, 0] = p_present, q_present
        return cs.order_zero_field(lanes, [p, q], torch.tensor([x]))[0, 0, 0]
    nothing, for_, against = read(0., 0.), read(1., 0.), read(0., 1.)
    print(dict(nothing=nothing.tolist(), for_=for_.tolist(), against=against.tolist()))
    assert float(nothing.abs().sum()) == 0.
    assert float(for_[0]) > 0. and float(for_[1]) == 0.
    assert float(against[1]) > 0. and float(against[0]) == 0.
    # An absent percept gives nothing, whatever its weight.
    alone = cs.order_zero_field(torch.tensor([[[[1., 0.]]]]), [p], torch.tensor([x]))[0, 0, 0]
    assert torch.equal(alone, for_)


def test_an_order_zero_concept_reads_tanh_w_from_one_percept_alone_and_its_other_weights_learn():
    """With p's weight written by hand at one (the model begins it at the
    random start), the concept reads exactly tanh(1) with p alone present,
    since an absent percept gives nothing whatever its weight; and q's
    weight takes the gradient of the error times its percept's presence."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = cs.install_order_zero()
    write_place(sigma, x, p, 1.)
    W = sigma.value.detach().view(sigma.nOutput, sigma.K)[x]
    assert float(W[q]) != 0.

    def read(p_present, q_present):
        lanes = torch.zeros(2, 1, 1, 2)
        lanes[0, 0, 0, 0], lanes[1, 0, 0, 0] = p_present, q_present
        return cs.order_zero_field(lanes, [p, q], torch.tensor([x]))[0, 0, 0]
    centre = read(1., 0.).detach()
    print(dict(centre=centre.tolist(), other=float(W[q])))
    assert float(centre[0]) == float(torch.tanh(torch.tensor(1.))) and float(centre[1]) == 0.
    # The error on the concept with both present reaches q's weight.
    sigma.value.grad = None
    total = read(1., .5)
    (total[0] - total[1]).backward()
    grad = sigma.value.grad.view(sigma.nOutput, sigma.K)[x]
    derivative = 1. - float(torch.tanh(1. + .5 * W[q])) ** 2
    assert float(grad[q]) == pytest.approx(derivative * .5) and float(grad[p]) == pytest.approx(derivative)


def test_the_way_down_to_order_zero_is_one_signed_number_for_each_presence(monkeypatch):
    """A concept reading p at +1 and q at -1 goes down by the pseudoinverse
    of its row: p is asked +v/2 and q -v/2, one signed number each (no
    lane, no Not); a value below zero asks p below zero and q above."""
    import Salience
    from Layers import NotLayer3

    def refused(*args, **kwargs):
        raise AssertionError('the way down to order zero takes no Not')
    monkeypatch.setattr(NotLayer3, 'difference', refused)
    monkeypatch.setattr(NotLayer3, 'exchange', refused)
    sigma = SelectedSigma(3, 2, full=True, presences=True)
    # Exact numbers: concept 1's weights written by hand, its middle at nothing.
    write_place(sigma, 1, 0, 1.)
    write_place(sigma, 1, 1, 0.)
    write_place(sigma, 1, 2, -1.)
    for v in (.6, -.6):
        concepts = torch.zeros(2, 1, 2)
        concepts[1, 0] = torch.tensor([v, 0.]) if v > 0 else torch.tensor([0., -v])
        asked = Salience.rows_asked(sigma, [0, 1, 2], concepts)
        print(v, asked.tolist())
        assert asked.shape == (3, 1)
        torch.testing.assert_close(asked[:, 0], torch.tensor([v / 2, 0., -v / 2]))


def test_a_definitions_entry_on_a_basic_percept_reads_its_presence_by_signed_weight(monkeypatch):
    """A concept above order zero with an entry on a basic percept's row
    (``percept_entries``) reads that row's presence by the entry's signed
    weight, with no Not: tanh(w p) on its lanes, nothing with the percept
    absent."""
    import FieldProjection
    from Layers import NotLayer3
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 1, 9101)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    cs._concept_allocator.layer(0).percept_entries[(x, p)] = -.5

    def refused(*args, **kwargs):
        raise AssertionError('a basic percept is read with no Not')
    monkeypatch.setattr(NotLayer3, 'difference', refused)

    def read(present):
        lanes = torch.zeros(1, 1, 1, 2)
        lanes[0, 0, 0, 0] = present
        return FieldProjection._close(cs, [x], torch.zeros(1, 1, 1, 2), (lanes, torch.tensor([p])))[0, 0, 0]
    present, absent = read(1.), read(0.)
    print(dict(present=present.tolist(), absent=absent.tolist()))
    torch.testing.assert_close(present, torch.tensor([0., float(torch.tanh(torch.tensor(.5)))]))
    assert float(absent.abs().sum()) == 0.


def test_the_selector_runs_every_wiring_period_of_optimizer_steps():
    """Row 1 states columns 5 to 8 (floating symbols 0 to 3), row 2 column
    9 (symbol 4); with the symbols at 0, 1, 2, ... and row 2 at 2.2, the
    list row 2 reads after a period is its stated symbol, then the nearest
    symbols with an owner: 2, 3, 1, 0, whose owners are 7, 8, 6, 5."""
    store = ConceptStore(40, 4, blocks=(1, 3))
    for column in (5, 6, 7, 8):
        store.state(1, column)
    store.state(2, 9)
    assert store.owners[:5].tolist() == [5, 6, 7, 8, 9] and bool(store.pinned[:5].all())
    sigma = store.order_sigma(1)
    with torch.no_grad():
        store.wiring.symbols.copy_(_positions(*range(store.nSymbols)))
        store.wiring.concepts.copy_(_positions(0., 0., 2.2, 0.))
    optimizer = torch.optim.SGD(store.wiring.parameters(), lr=0.)
    for step in range(store.wiring_period):
        assert sigma.inputs_read(1)[0] == 9
        optimizer.step()
    after = sigma.inputs_read(1)
    print(after)
    assert after == [9, 7, 8, 6, 5]


def _owners_store():
    """A store of eight concept rows, four of order zero (rows 0 to 3, each
    with its pass-through symbol's column) and four of order one; row 4
    states the column of row 2."""
    from symbol_fixtures import store_columns
    store = ConceptStore.square(8, blocks=(4, 4))
    columns = store_columns(store, 0, 1, 2, 3)
    store.state(4, columns[2])
    return store, columns


def test_a_floating_symbol_takes_the_owner_active_with_its_readers_not_the_nearest():
    """Floating symbol 5, in no list, stands at 0 beside row 4, its reader;
    the owners stand at 0.1 (row 0), 1 (row 1), 10 (row 2) and 0.2 (row
    3). In the reads rows 1 and 2 are active and rows 0 and 3 are not:
    symbol 5 takes row 1's column, active with its reader and nearer than
    row 2, and not row 0's, which is nearest. The stated symbol keeps its
    owner, and every other symbol either keeps its own or takes an
    active one."""
    store, columns = _owners_store()
    stated = int(store.stated[4, 0])
    assert int(store.owners[stated]) == columns[2] and bool(store.pinned[stated])
    with torch.no_grad():
        far = torch.zeros(store.nSymbols, 4)
        far[:, 0] = 100.
        far[5] = 0.
        store.wiring.symbols.copy_(far)
        store.wiring.concepts.copy_(_positions(.1, 1., 10., .2, 0., 50., 50., 50.))
    sigma = store.order_sigma(1)
    values = torch.zeros(store.nInput, 1)
    values[[columns[1], columns[2]], 0] = 1.
    for _ in range(4):
        sigma(values, torch.arange(store.nInput), torch.tensor([[0]]), stream_rows=True)
    moved = store.reassign_owners()
    print(dict(owner=int(store.owners[5]), columns=columns))
    assert int(store.owners[5]) == columns[1] and bool(moved[5])
    assert int(store.owners[stated]) == columns[2] and not bool(moved[stated])
    assert set(store.owners[moved].tolist()) <= {columns[1], columns[2]}


def test_a_symbol_with_no_evidence_keeps_its_owner_and_one_that_moves_begins_anew():
    store, columns = _owners_store()
    sigma = store.order_sigma(1)
    store.refresh_candidates()
    before = store.owners.clone()
    assert not bool(store.reassign_owners().any()) and torch.equal(store.owners, before)
    # An entry whose symbol changes owner is drawn again.
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[0, 0] = 7.
    moved = torch.zeros(store.nSymbols, dtype=torch.bool)
    moved[int(store.stated[4, 0])] = True
    sigma.renew(moved)
    assert float(sigma.value.view(sigma.nOutput, sigma.K)[0, 0]) != 7.


def test_a_read_that_keeps_a_gradient_is_kept_for_the_wiring_loss():
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    sigma = store.order_sigma(1)
    assert sigma.inputs_read(0) == [3] and sigma.symbols_read(0) == [0]
    values = torch.rand(8, 1)
    sigma(values, torch.arange(8), torch.tensor([[0], [1]]), stream_rows=True).sum().backward()
    assert len(store.wiring._reads) == 1
    concepts, symbols, weights = store.wiring._reads[0]
    assert set(concepts[weights > 0].tolist()) == {1}
    loss = store.wiring_loss()
    assert loss is not None and loss.requires_grad and not store.wiring._reads
    with torch.no_grad():
        sigma(values, torch.arange(8), torch.tensor([[0]]), stream_rows=True)
    assert not store.wiring._reads


def test_a_checkpoint_keeps_the_positions_the_tables_and_the_weights():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    store.state(2, 5)
    store.state(4, 7)
    store.select()
    with torch.no_grad():
        store.not_layer.value[:3] = torch.tensor([-1., .5, 0.])
    saved = store.orders_state()
    again = ConceptStore(40, 6, blocks=(2, 2, 2))
    again.load_orders_state(saved)
    for one, two in zip(store.orders, again.orders):
        assert torch.equal(one.table, two.table) and torch.equal(one.value, two.value)
    assert torch.equal(store.wiring.symbols, again.wiring.symbols)
    assert torch.equal(store.wiring.concepts, again.wiring.concepts)
    assert torch.equal(store.stated, again.stated) and again._index == store._index
    assert torch.equal(store.owners, again.owners) and torch.equal(store.pinned, again.pinned)
    assert torch.equal(store.values, again.values)
    assert torch.equal(store.not_layer.value, again.not_layer.value) and torch.equal(store.nots, again.nots)


def test_an_older_checkpoint_is_refused():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    with pytest.raises(ValueError, match='teach the model again'):
        store.load_orders_state({1: dict(value=torch.zeros(4), entry_row=torch.zeros(4, dtype=torch.long))})
    sigma = SelectedSigma(4, 2, full=True)
    old = dict(value=torch.zeros(8), entry_row=torch.zeros(8, dtype=torch.long), count=torch.tensor(1))
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(old)
