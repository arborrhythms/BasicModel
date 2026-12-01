"""The Sigmas by geometry (item 1.4, plan of 2026-11-30): each concept above
order zero reads a list of at most ``sigmaInputs`` floating symbols
selected from a wiring space (:class:`Layers.WiringSpace`), its stated
symbols first, then the nearest of the order just below
(:class:`Layers.WiringSelector`); each order's Sigma is an LDU, full on the
indices of those lists (:class:`Layers.SelectedSigma`): a concept's first
place is its slot's diagonal, begun near one, every other entry at the
random start; its way back is the LDU's own and exact where every slot has
its concept. A kept index keeps its number, a new one begins anew; the
positions are learned by skip-gram with negative sampling; a checkpoint
keeps the positions, the tables, the numbers, the slots and the ladders.
Order zero is wired the same way (:class:`Layers.OrderZeroWiring`): each
concept reads at most ``sigmaInputs`` basic percepts, its own first, as its
diagonal.

A concept present at several orders is a ladder: a member far below its
reader is raised a rung at a time to one order below it, and a reader of
something of its own order or above is raised above it, so that nothing
reads within its own order. A concept whose list is full is extended by a
tied concept of its order, the two each reading the other through their
ladders (:meth:`ConceptStore.tied_pairs`); at the top order the statement
is refused and counted.

A statement states its pair and gives neither a weight nor a side. Every
number of every Sigma is signed. Order zero reads each basic percept's
presence with no Not, from 0 to 1, and a concept of order zero, as every
concept, is a value from -1 to 1 on its two lanes, the unsigned split of
its sign: a present percept read by a weight below zero can lower it below
nothing; an absent one contributes nothing.
Above it each column's two lanes are one signed value, for less against
(:class:`Layers.TernaryLayer`, no learned number), and a weight below zero
reads it denied."""
import pytest
import torch

from Layers import ConceptStore, Layer, SelectedSigma, TernaryLayer, WiringSelector, WiringSpace, signed_lanes
from symbol_fixtures import readable, store_columns, wire_percepts, write_place
from test_cs_sparse_weights import _cs, _mint_row


def _positions(*points):
    """Points of the wiring space, each on the first axis."""
    held = torch.zeros(len(points), 4)
    held[:, 0] = torch.tensor(points, dtype=torch.float32)
    return held


def test_the_selector_takes_the_stated_columns_first_then_the_nearest_of_the_order_below():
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
    # Order two reads order one only, nearest first.
    assert table[1].tolist() == [3, 2, -1, -1]


def test_the_selector_is_named_by_its_setting():
    with pytest.raises(ValueError):
        WiringSelector('farthest')
    assert WiringSelector('nearest').select.__self__.name == 'nearest'


def _recording():
    """Every draw of :meth:`Layer.random_start`, kept as it is drawn."""
    starts = []
    original = Layer.random_start

    def recorded(shape, **kwargs):
        drawn = original(shape, **kwargs)
        starts.append(drawn.clone())
        return drawn
    return starts, original, recorded


def test_a_diagonal_begins_near_one_and_every_other_entry_at_the_random_start():
    """A row's first symbol is its slot's diagonal, begun at one plus the
    start drawn; the others at the start drawn, signed; nothing else gives
    a number."""
    sigma = SelectedSigma(16, 2, 3)
    starts, original, recorded = _recording()
    Layer.random_start = staticmethod(recorded)
    try:
        sigma.select([1], torch.tensor([[4, 9, -1]]))
    finally:
        Layer.random_start = staticmethod(original)
    value = sigma.value.detach().view(2, 3)
    assert sigma.diagonal(1) == 3 and sigma.diagonal(0) is None and int(sigma.held[1]) == 4
    drawn = torch.cat([s.reshape(-1) for s in starts])
    print(dict(value=value[1].tolist(), drawn=drawn.tolist()))
    assert float(value[1, 0]) in (1. + drawn).tolist()
    assert float(value[1, 1]) in drawn.tolist() and abs(float(value[1, 1])) < .5
    assert float(value[1, 2]) == 0. and float(value[0].abs().sum()) == 0.
    # W at the diagonal is its d; at the entry on a symbol no slot holds, its number.
    W = sigma.weights().detach()
    assert float(W[1, 0]) == float(value[1, 0]) and float(W[1, 1]) == float(value[1, 1])


def test_a_kept_index_keeps_its_number_and_a_new_one_begins_anew():
    """Two selections of one row: the first symbol kept keeps its diagonal,
    the index kept moves to another place and keeps its number, the index
    new to the row begins at the start, and an index dropped leaves
    nothing."""
    sigma = SelectedSigma(16, 2, 3)
    sigma.select([1], torch.tensor([[4, 9, 2]]))
    first = sigma.value.detach().view(2, 3).clone()
    sigma.select([1], torch.tensor([[4, 11, 9]]))
    after = sigma.value.detach().view(2, 3)
    assert sigma.inputs_read(1) == [4, 11, 9]
    assert float(after[1, 0]) == float(first[1, 0]) and float(after[1, 2]) == float(first[1, 1])
    assert sigma.find(1, 2) is None and float(after[1, 1]) != float(first[1, 2])


def test_a_first_symbol_replaced_lets_its_slot_go_and_the_new_one_begins_as_a_diagonal():
    """Row 0's first symbol 4 is replaced by 9, which it read at its second
    place: 9 becomes its slot's diagonal and begins at one plus a start;
    4, kept at the second place, begins at the start; row 1, which read 4
    through row 0's slot, keeps its number."""
    sigma = SelectedSigma(16, 2, 3)
    sigma.select([0, 1], torch.tensor([[4, 9, -1], [7, 4, -1]]))
    before = sigma.value.detach().view(2, 3).clone()
    sigma.select([0], torch.tensor([[9, 4, -1]]))
    after = sigma.value.detach().view(2, 3)
    print(dict(before=before.tolist(), after=after.tolist()))
    assert int(sigma.held[0]) == 9 and int(sigma.holder[4]) == -1
    assert abs(float(after[0, 0]) - 1.) < .5 and float(after[0, 0]) != float(before[0, 1])
    assert abs(float(after[0, 1])) < .5 and float(after[0, 1]) != float(before[0, 0])
    assert float(after[1, 1]) == float(before[1, 1])


def test_a_kept_index_keeps_its_optimizer_state():
    sigma = SelectedSigma(16, 1, 3)
    sigma.select([0], torch.tensor([[3, 5, -1]]))
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -6)
    sigma(torch.ones(16, 1), torch.arange(16), [0]).sum().backward()
    optimizer.step()
    moment = optimizer.state[sigma.value]['exp_avg'].clone()
    sigma.select([0], torch.tensor([[3, 7, 5]]), optimizer)
    state = optimizer.state[sigma.value]['exp_avg']
    assert float(state[0]) == float(moment[0]) and float(state[2]) == float(moment[1]) and float(state[1]) == 0.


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


def _trained(sigma):
    """Every number of ``sigma`` moved from its start, as learning moves
    them, by hand (the model only learns them)."""
    with torch.no_grad():
        sigma.value.add_(torch.rand_like(sigma.value) * .5 * (sigma.table.reshape(-1) >= 0))
    return sigma


def test_the_way_back_is_exact_down_then_up_and_up_then_down():
    """Three concepts over eight inputs, each reading its own first input
    and the others' (an entry of U or of L by the order of the slots; L's
    products fall at pairs read): reading back what the way back gives
    returns the concepts' sums, and the way back of a read of the held
    inputs returns them. A weight below zero is undone as any other."""
    sigma = _trained(SelectedSigma(8, 3, 3, nonlinear=False))
    sigma.select([0, 1, 2], torch.tensor([[1, 2, 4], [2, 1, 4], [4, 1, 2]]))
    _trained(sigma)
    with torch.no_grad():
        sigma.value[1] = -sigma.value[1].abs()
    kinds = sigma.place_kind.view(3, 3).tolist()
    print(dict(kinds=kinds, upper=sigma.depth_upper, lower=sigma.depth_lower))
    assert [k[0] for k in kinds] == [SelectedSigma.DIAGONAL] * 3 and sigma.depth_lower > 0
    a = torch.randn(3, 2)
    x = sigma.back_rows(a, torch.arange(8))
    assert float(x[[0, 3, 5, 6, 7]].abs().sum()) == 0.
    torch.testing.assert_close(sigma.sums(x, torch.arange(8), torch.arange(3)), a)
    x = torch.zeros(8, 2)
    x[[1, 2, 4]] = torch.randn(3, 2)
    y = sigma.sums(x, torch.arange(8), torch.arange(3))
    torch.testing.assert_close(sigma.back_rows(y, torch.arange(8)), x)
    # The chart undone: the way back of a read value.
    nonlinear = SelectedSigma(8, 3, 3)
    nonlinear.select([0, 1, 2], torch.tensor([[1, 2, 4], [2, 1, 4], [4, 1, 2]]))
    x = torch.zeros(8, 2)
    x[[1, 2, 4]] = torch.rand(3, 2) * .2
    torch.testing.assert_close(nonlinear.reverse(nonlinear(x, torch.arange(8), torch.arange(3)), torch.arange(8)), x)


def test_the_way_back_with_two_concepts_that_share_a_row():
    """Two concepts whose first place reads one input: the first's slot
    holds it, the second's slot holds none (its D is one). Up then down
    returns the input where every slot holds a symbol of its concept, and
    a symbol no slot holds comes back at nothing."""
    sigma = _trained(SelectedSigma(6, 2, 2, nonlinear=False))
    sigma.select([0, 1], torch.tensor([[3, 5], [3, -1]]))
    _trained(sigma)
    assert int(sigma.held[0]) == 3 and int(sigma.held[1]) == -1
    assert sigma.place_kind.view(2, 2)[1, 0] == SelectedSigma.UPPER
    x = torch.zeros(6, 1)
    x[3] = .7
    back = sigma.back_rows(sigma.sums(x, torch.arange(6), torch.arange(2)), torch.arange(6))
    print(back.flatten().tolist())
    torch.testing.assert_close(back, x)
    # Input 5 is held by no slot: what it gave is not returned.
    x[5] = .4
    back = sigma.back_rows(sigma.sums(x, torch.arange(6), torch.arange(2)), torch.arange(6))
    assert float(back[5]) == 0.


def test_order_zero_is_wired_like_every_order():
    """The order-zero Sigma holds ``sigmaInputs`` places for each concept,
    not one for each basic percept; a concept brought by a percept reads it
    first, as its diagonal, and then the admitted percepts nearest it in the
    order-zero wiring space; a percept not admitted is never read."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    percepts = [basic.promote(basic.reserve((7 + k,), ())) for k in range(12)]
    sigma = cs.install_order_zero()
    assert sigma.K == store_K(cs) and sigma.capacity == sigma.nOutput * sigma.K
    assert cs.bring_concept(percepts[3], x)
    read = sigma.inputs_read(x)
    print(read)
    assert read[0] == percepts[3] and sigma.diagonal(x) == x * sigma.K and len(read) == sigma.K
    admitted = cs._order_zero_admitted()
    assert all(bool(admitted[i]) for i in read)
    assert abs(float(sigma.weights()[x, 0]) - 1.) < .5
    assert all(abs(w) < .5 for w in sigma.weights()[x, 1:].tolist())


def store_K(cs):
    return cs._concept_allocator.layer(0).K


def test_order_zero_selects_again_every_wiring_period_and_a_dropped_input_reads_nothing():
    """Every ``wiringPeriod`` optimizer steps that move the order-zero
    positions, each list is selected again: the stated inputs stay first
    (the concept's own row, and with the unit delay that row one step
    back), the rest follow the positions. An input dropped and not replaced holds
    nothing, its weight at zero."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    percepts = [basic.promote(basic.reserve((7 + k,), ())) for k in range(12)]
    sigma = cs.install_order_zero()
    wiring = cs.order_zero_wiring
    cs.bring_concept(percepts[0], x)
    with torch.no_grad():
        where = torch.full((sigma.nInput, wiring.wiring.dim), 100.)
        where[percepts, 0] = torch.arange(len(percepts), dtype=torch.float32)
        wiring.wiring.symbols.copy_(where)
        wiring.wiring.concepts[x] = torch.tensor([11.2, 0., 0., 0.])
    optimizer = torch.optim.SGD(wiring.wiring.parameters(), lr=0.)
    for _ in range(wiring.wiring_period):
        optimizer.step()
    read = sigma.inputs_read(x)
    print(read)
    own = [percepts[0], cs.delayed_input(percepts[0])] if cs.percept_delay else [percepts[0]]
    assert read == (own + [percepts[k] for k in range(11, 0, -1)])[:sigma.K]
    gone = read[-1]
    assert wiring.drop(x, gone) == 1
    assert sigma.find(x, gone) is None and float(sigma.value.view(sigma.nOutput, sigma.K)[x, -1]) == 0.
    assert gone not in sigma.inputs_read(x)


def _kind():
    """Order zero: ``x`` and ``y``; order one: ``A``, stated to read ``x``."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    cs.add_concept_edge(A, x)
    return cs, (x, y, A)


def test_a_stated_relation_is_read_at_once_and_gives_no_weight_by_rule():
    """A stated pair is first in the concept's list, its slot's diagonal,
    begun near one; the rest of the list is the nearest columns of the order
    just below; a row of order zero reads none of the store."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    column, = (store.column_of_thing(thing) for thing in cs.things_reading(A, x))
    order, sigma, local = store.sigma_of(A)
    assert store.stated_columns(A) == [column]
    assert sigma.inputs_read(local)[0] == column and sigma.diagonal(local) == local * sigma.K
    orders = store.column_orders()
    assert all(int(orders[c]) == order - 1 for c in sigma.inputs_read(local)[1:])
    weight = float(sigma.entry([local], [column])[0])
    assert abs(weight - 1.) < .5
    with pytest.raises(ValueError):
        store.state(x, column)


def _square(blocks=(16, 16, 8, 4)):
    """A square store: rows of orders 0 to 3, each with its symbol."""
    return ConceptStore.square(sum(blocks), blocks=blocks)


def _concept(store, order, name):
    """A row of ``order`` holding concept ``name``, with its symbol."""
    row = store._allocate(('concept', name), order)
    store.symbol_table.principal(row, name)
    return row


def test_a_member_two_orders_below_is_raised_a_row_at_a_time():
    """A concept of order 2 states a member of order 0: the member's column
    is given a row at order 1 whose list is its slot's diagonal alone, the
    pass-through of the member's row, and the reader reads that row."""
    store = _square()
    member = _concept(store, 0, 100)
    reader = _concept(store, 2, 200)
    store.state(reader, store.column_of_row(member))
    rows = store.ladder_rows_of(member)
    print(rows)
    assert set(rows) == {0, 1} and rows[0] == member
    raised = rows[1]
    assert store._tensor_row_keys[raised] == (ConceptStore.LADDER, (member, 1))
    _, sigma, local = store.sigma_of(raised)
    assert sigma.inputs_read(local) == [store.column_of_row(member)] and sigma.diagonal(local) is not None
    assert store.stated_columns(reader) == [store.column_of_row(raised)]
    # A member three orders below takes a row at every order between.
    far = _concept(store, 3, 300)
    store.state(far, store.column_of_row(_concept(store, 0, 101)))
    assert set(store.ladder_rows_of(store.row_of(('concept', 101)))) == {0, 1, 2}


def test_a_reader_of_its_own_order_or_above_is_raised_above_it():
    """A concept of order 1 stating a concept of order 1 is raised to order
    2, its row there reads the other; stating one of order 2 it is raised
    to order 3. The first row reads neither: nothing reads within its own
    order."""
    store = _square()
    a, b = _concept(store, 1, 10), _concept(store, 1, 11)
    store.state(a, store.column_of_row(b))
    rows = store.ladder_rows_of(a)
    assert set(rows) == {1, 2}
    _, sigma, local = store.sigma_of(rows[2])
    assert sigma.inputs_read(local) == [store.column_of_row(a), store.column_of_row(b)]
    assert store.stated_columns(a) == []
    c = _concept(store, 2, 12)
    store.state(a, store.column_of_row(c))
    assert set(store.ladder_rows_of(a)) == {1, 2, 3}
    assert store.stated_columns(store.ladder_rows_of(a)[3]) == [store.column_of_row(rows[2]),
                                                                store.column_of_row(c)]
    for row in store._tensor_row_keys:
        for col in store.stated_columns(row):
            source = store.column_row(col)
            assert source is None or store.row_order(source) == store.row_order(row) - 1


def test_a_columns_rows_hold_its_one_concept():
    """Every rung of a ladder maps to its concept; a tied concept
    maps to none."""
    cs = _cs(nS=64, order=3)
    x = _mint_row(cs, 0, 9001)
    A = _mint_row(cs, 2, 9201)
    readable(cs, x)
    cs.add_concept_edge(A, x)
    store = cs._concept_allocator.layer(0)
    rows = store.ladder_rows_of(x)
    assert len(rows) == 2
    assert {cs.concept_id_at_row(r) for r in rows.values()} == {9001}
    assert {store.concept_of_row(r) for r in rows.values()} == {9001}
    assert cs._row_to_concept().get(rows[0]) == 9001


def _full_class(store, members, order=1, name=500):
    """A concept of ``order`` stating each of ``members`` (rows one order
    below)."""
    A = _concept(store, order, name)
    for member in members:
        store.state(A, store.column_of_row(member))
    return A


def test_a_full_concept_is_extended_by_a_tied_concept():
    """Nine members stated on a class of order 1 (``sigmaInputs`` is 8): the
    ninth goes to a second concept of order 1, B, tied to A: B's rung at
    order 2 reads A, A's rung at order 2 reads B, each a diagonal and one
    entry; neither A nor B reads the other at order 1. The joining entries
    begin at the random start."""
    store = _square()
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    assert store.K == 8 and store.stated_columns(A) == [store.column_of_row(m) for m in members[:8]]
    B, = store.tied(A)
    assert store.row_order(B) == 1 and store._tensor_row_keys[B] == (ConceptStore.TIED, (A, 0))
    assert store.stated_columns(B) == [store.column_of_row(members[8])]
    A2, B2 = store.ladder_rows_of(A)[2], store.ladder_rows_of(B)[2]
    print(dict(A=A, B=B, A2=A2, B2=B2))
    assert store.stated_columns(A2) == [store.column_of_row(A), store.column_of_row(B)]
    assert store.stated_columns(B2) == [store.column_of_row(B), store.column_of_row(A)]
    for row, other in ((A2, B), (B2, A)):
        _, sigma, local = store.sigma_of(row)
        assert sigma.inputs_read(local) == store.stated_columns(row)
        assert sigma.diagonal(local) == local * sigma.K
        assert float(sigma.entry([local], [store.column_of_row(other)])[0]) < .5
    assert store.concept_of_row(A2) == 500 and store.concept_of_row(B) is None
    # The tenth statement goes to B too, which has room.
    store.state(A, store.column_of_row(_concept(store, 0, 120)))
    assert store.tied(A) == [B] and len(store.stated_columns(B)) == 2


def test_a_full_concept_in_a_store_of_bare_columns_is_extended_untied():
    """In a store whose columns are not concepts' rows nothing can read a
    concept: the ninth statement goes to a second concept of the order,
    which reads it, and no row is raised."""
    store = ConceptStore(40, 4, blocks=(1, 3))
    for col in range(store.K + 1):
        store.state(1, col)
    B, = store.tied(1)
    assert store.stated_columns(1) == list(range(store.K)) and store.stated_columns(B) == [store.K]
    assert store.ladders() == {}


def test_a_full_list_with_no_row_left_in_its_order_raises_the_capacity_error():
    from Spaces import ConceptRowCapacityError
    store = ConceptStore(40, 2, blocks=(1, 1))
    for col in range(store.K):
        store.state(1, col)
    with pytest.raises(ConceptRowCapacityError, match='capacity exhausted'):
        store.state(1, store.K)


def test_a_full_list_at_the_top_order_is_refused_and_counted():
    """At the top order no rung is above to tie a second concept: the ninth
    statement is refused, counted as a drop, and nothing is made."""
    store = _square((16, 16, 16, 4))
    members = [_concept(store, 2, 100 + k) for k in range(9)]
    A = _concept(store, 3, 500)
    for member in members[:8]:
        store.state(A, store.column_of_row(member))
    keys = dict(store._tensor_rows)
    assert store.state(A, store.column_of_row(members[8])) is None
    assert store.statement_drops == 1 and dict(store._tensor_rows) == keys and store.tied(A) == []


def test_a_tie_with_no_row_above_makes_nothing():
    """A full list whose order above has no free row: the capacity error,
    and no tied concept is made before it."""
    from Spaces import ConceptRowCapacityError
    store = _square((16, 16, 1, 4))
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _concept(store, 1, 500)
    for member in members[:8]:
        store.state(A, store.column_of_row(member))
    _concept(store, 2, 600)
    keys = dict(store._tensor_rows)
    with pytest.raises(ConceptRowCapacityError):
        store.state(A, store.column_of_row(members[8]))
    assert dict(store._tensor_rows) == keys


def _tied(store, members=4):
    """A of order 1 reads ``members`` of order 0 and B of order 1 reads
    another; each reads the other through its ladder."""
    low = [_concept(store, 0, 100 + k) for k in range(members + 1)]
    A, B = _concept(store, 1, 500), _concept(store, 1, 501)
    for member in low[:members]:
        store.state(A, store.column_of_row(member))
    store.state(B, store.column_of_row(low[members]))
    store.state(A, store.column_of_row(B))
    store.state(B, store.column_of_row(A))
    return low, A, B


def test_the_tied_pairs_are_the_concepts_that_read_each_other():
    """Two concepts of order 1 each read the other at order 2: one tied
    pair, its two weights the entries' W, of the kind 'extension'; with one
    named as a word, 'word-object'. A reading one way alone is no tie; a
    full concept and the concept that extends it are a tie."""
    store = _square()
    low, A, B = _tied(store)
    A2, B2 = store.ladder_rows_of(A)[2], store.ladder_rows_of(B)[2]
    sigma, start = store.order_sigma(2), store.order_start(2)
    write_place(sigma, A2 - start, store.column_of_row(B), .25)
    write_place(sigma, B2 - start, store.column_of_row(A), -.5)
    found = store.tied_pairs()
    print(found)
    assert len(found) == 1
    a, b, order, ab, ba, kind = found[0]
    assert (a, b, order, kind) == (A, B, 1, 'extension')
    assert ab == pytest.approx(.25) and ba == pytest.approx(-.5)
    assert store.tied_pairs(words=(500,))[0][5] == 'word-object'
    one_way = _square()
    x, y = _concept(one_way, 1, 10), _concept(one_way, 1, 11)
    one_way.state(x, one_way.column_of_row(y))
    assert one_way.tied_pairs() == []
    full = _square()
    F = _full_class(full, [_concept(full, 0, 100 + k) for k in range(9)])
    extension, = full.tied(F)
    assert [(a, b, kind) for a, b, *_, kind in full.tied_pairs()] == [(min(F, extension), max(F, extension), 'extension')]


def test_the_space_names_a_word_and_its_object_by_the_word_store():
    """:meth:`ConceptualSpace.tied_pairs` gives a pair whose one concept is
    a word (``define``) the kind 'word-object'."""
    from nomination_fixtures import recurrent_word
    cs = _cs(nS=64, order=3)
    word = recurrent_word(cs.interpret, [7], [1], form='felix')
    obj = cs.new_concept(order=0)
    cs._csw_concept_row(0, obj)
    assert cs.interpret.define(word, obj)
    rows = sorted((cs._concept_row_of(word), cs._concept_row_of(obj)))
    assert [(a, b, kind) for a, b, *_, kind in cs.tied_pairs()] == [(rows[0], rows[1], 'word-object')]


def _read_up(store, present, orders):
    """Every row's lanes ``[nOutput, 1, 2]``, the rows of order 0 in
    ``present`` at one for, each order of ``orders`` read through its Sigma
    from the columns of the rows below."""
    lanes = torch.zeros(store.nOutput, 1, 2)
    lanes[list(present), 0, 0] = 1.
    columns = torch.arange(store.nInput)
    for order in orders:
        sigma, start = store.order_sigma(order), store.order_start(order)
        values = TernaryLayer.difference(store.column_lanes(lanes))
        read = sigma(values, columns, torch.arange(sigma.nOutput))
        lanes = torch.cat((lanes[:start], signed_lanes(read), lanes[start + sigma.nOutput:]))
    return lanes


def mutual_parthood_lesson(steps=256, rate=2. ** -4):
    """The proof of concept of mutual parthood (item 1.4, K of 8): a class
    of order 1 stated on nine members of order 0, its ninth in the second
    concept tied to it, taught by repeated reads with Adam: each
    member is presented alone, and the rows of order 2 of both columns (the
    class's and its tied concept's) are taught toward one. No number is written by
    hand. Returns the joining entries' W and the class's rows' values with
    the ninth member alone, before and after, and the losses."""
    store = _square((16, 16, 8))
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    B, = store.tied(A)
    A2, B2 = store.ladder_rows_of(A)[2], store.ladder_rows_of(B)[2]
    sigma = store.order_sigma(2)
    start = store.order_start(2)

    @torch.no_grad()
    def joins():
        return (float(sigma.entry([A2 - start], [store.column_of_row(B)])[0]),
                float(sigma.entry([B2 - start], [store.column_of_row(A)])[0]))

    def ninth():
        with torch.no_grad():
            lanes = _read_up(store, [members[8]], (1, 2))
        return {name: float(lanes[row, 0, 0] - lanes[row, 0, 1])
                for name, row in (('A', A), ('B', B), ('A2', A2), ('B2', B2))}
    before = dict(joins=joins(), ninth=ninth())
    optimizer = torch.optim.Adam([s.value for s in store.orders], lr=rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = 0.
        for member in members:
            lanes = _read_up(store, [member], (1, 2))
            value = lanes[[A2, B2], 0, 0] - lanes[[A2, B2], 0, 1]
            loss = loss + (value - 1.).square().sum()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    return dict(before=before, after=dict(joins=joins(), ninth=ninth()), losses=(losses[0], losses[-1]),
                rows=dict(A=A, B=B, A2=A2, B2=B2))


def test_mutual_parthood_is_learned_by_repeated_reads():
    """The proof of concept (:func:`mutual_parthood_lesson`): the lesson's
    loss goes down; the joining entries are printed, not asserted."""
    found = mutual_parthood_lesson()
    print(found)
    assert found['losses'][1] < found['losses'][0]


def test_a_statement_gives_neither_a_weight_nor_a_side():
    """A stated pair's number is a start (a diagonal's near one, another
    entry's small and signed); the statement takes no side, and a floating
    symbol is a pair pointing at one owner."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    store = cs._concept_allocator.layer(0)
    first, second = cs.add_concept_edge(A, x), cs.add_concept_edge(A, y)
    assert abs(float(store.values[first]) - 1.) < .5 and abs(float(store.values[second])) < .5
    stated = store.stated[A][store.stated[A] >= 0]
    assert set(store.owners[stated].tolist()) == set(store.stated_columns(A))
    import inspect
    for writer in (cs.add_concept_edge, cs.add_thing_edge, cs.link_delayed_concept, store.state):
        assert 'negated' not in inspect.signature(writer).parameters


def test_a_brought_concept_holds_its_row_as_its_diagonal_and_nothing_else_moves():
    """Bringing a concept records it and states the row that brought it
    first in its order-zero list, its slot's diagonal: that place begins at
    one plus a start, and no other concept's list moves."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    sigma = cs.install_order_zero()
    before = sigma.value.detach().clone()
    assert cs.bring_concept(p, x) and cs.concept_percepts(x) == [p]
    changed = (sigma.value.detach() != before).nonzero().flatten()
    assert set((changed // sigma.K).tolist()) == {x}
    assert sigma.inputs_read(x)[0] == p and abs(float(sigma.value[x * sigma.K]) - 1.) < .5
    assert int(sigma.held[x]) == p
    # The row brought its concept already: another records nothing.
    after = sigma.value.detach().clone()
    assert not cs.bring_concept(p, y)
    assert torch.equal(sigma.value.detach(), after)


def test_a_pair_read_by_a_weight_above_zero_and_below_it():
    """Row 1 states column 3 (lanes .8 for, .2 against): read by its weight
    w it gives tanh(w * .6); by -w, tanh(-w * .6); the way back gives the
    column its sum over the weight."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    sigma = store.order_sigma(1)
    w = float(sigma.entry([0], [3])[0])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0] = torch.tensor([.8, .2])
    for n in (1., -1.):
        write_place(sigma, 0, 3, n * w)
        read = sigma(TernaryLayer.difference(lanes), torch.arange(store.nInput), [0])
        print(n, read.tolist())
        torch.testing.assert_close(read[0, 0], torch.tanh(torch.tensor(n * w * .6)))
        back = sigma.back_rows(torch.tensor([[.5], [0.]]), [3])
        torch.testing.assert_close(back[0, 0], torch.tensor(.5 / (n * w)))
    # The way down: a weight's sign passes the pair as it is or exchanged.
    pair = torch.tensor([[.8, .2], [.8, .2]])
    torch.testing.assert_close(TernaryLayer.exchange(pair, torch.tensor([1., -1.])),
                               torch.tensor([[.8, .2], [.2, .8]]))


def _learn(store, steps, optimizer, lanes, target):
    """``steps`` optimizer steps on a loss that pushes every read of
    order one toward ``target``."""
    sigma = store.order_sigma(1)
    for _ in range(steps):
        optimizer.zero_grad()
        read = sigma(TernaryLayer.difference(lanes), torch.arange(store.nInput), torch.arange(sigma.nOutput))
        (read - target).square().sum().backward()
        optimizer.step()


def test_evidence_against_carries_the_weight_below_zero():
    """Row 1 states column 3, which is shown against alone, and its read is
    taught toward one: the weight, begun near one (the slot's diagonal), is
    carried below zero by the gradient alone, and the read goes above zero.
    Nothing is written by hand."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    sigma = store.order_sigma(1)
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0, 1] = 1.
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -5)
    weights = []
    for _ in range(64):
        _learn(store, 1, optimizer, lanes, 1.)
        weights.append(float(sigma.weights()[0, 0]))
    print(dict(weights=weights[::8]))
    assert weights[0] > 0. and weights[-1] < 0.
    read = sigma(TernaryLayer.difference(lanes), torch.arange(store.nInput), [0])
    assert float(read[0, 0]) > 0.
    assert any(order == 1 and concept == 1 and input == 3 for order, concept, input, _ in store.denials())


def test_an_order_zero_concept_reads_presences_by_weights_with_no_not(monkeypatch):
    """Weights .5 on percept p and .25 on q, nothing elsewhere: the value is
    nothing with nothing present and above zero with either present, on
    the for lane, the against lane at nothing; an absent percept moves
    nothing. The read does not call the TernaryLayer."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = wire_percepts(cs, x, p, q)
    write_place(sigma, x, p, .5)
    write_place(sigma, x, q, .25)

    def refused(*args, **kwargs):
        raise AssertionError('order zero reads no TernaryLayer')
    monkeypatch.setattr(TernaryLayer, 'difference', refused)
    monkeypatch.setattr(TernaryLayer, 'forward', refused)

    def read(p_present, q_present):
        lanes = torch.zeros(2, 1, 1, 2)
        lanes[0, 0, 0, 0], lanes[1, 0, 0, 0] = p_present, q_present
        return cs.order_zero_field(lanes, [p, q], torch.tensor([x]))[0, 0, 0]
    nothing, p_alone, q_alone = read(0., 0.), read(1., 0.), read(0., 1.)
    print(dict(nothing=nothing.tolist(), p=p_alone.tolist(), q=q_alone.tolist()))
    assert float(nothing.abs().sum()) == 0.
    assert float(p_alone[0]) > float(q_alone[0]) > 0.
    assert float(p_alone[1]) == 0. and float(q_alone[1]) == 0.
    # An absent percept gives nothing, whatever its weight.
    alone = cs.order_zero_field(torch.tensor([[[[1., 0.]]]]), [p], torch.tensor([x]))[0, 0, 0]
    assert torch.equal(alone, p_alone)


def test_an_order_zero_concept_reads_tanh_w_from_one_percept_alone_and_its_other_weights_learn():
    """With p's weight written by hand at one (the model begins it at the
    random start), the concept reads exactly tanh(1) with p alone present,
    since an absent percept gives nothing whatever its weight; and q's
    weight takes the gradient of the error times its percept's presence."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = wire_percepts(cs, x, p, q)
    write_place(sigma, x, p, 1.)
    W = sigma.weights().detach()[x]
    p_at, q_at = sigma.find(x, p) - x * sigma.K, sigma.find(x, q) - x * sigma.K
    assert float(W[q_at]) != 0.

    def read(p_present, q_present):
        lanes = torch.zeros(2, 1, 1, 2)
        lanes[0, 0, 0, 0], lanes[1, 0, 0, 0] = p_present, q_present
        return cs.order_zero_field(lanes, [p, q], torch.tensor([x]))[0, 0, 0]
    centre = read(1., 0.).detach()
    print(dict(centre=centre.tolist(), other=float(W[q_at])))
    assert float(centre[0]) == float(torch.tanh(torch.tensor(1.))) and float(centre[1]) == 0.
    # The error on the concept with both present reaches q's weight.
    sigma.value.grad = None
    total = read(1., .5)
    (total[0] - total[1]).backward()
    grad = sigma.value.grad.view(sigma.nOutput, sigma.K)[x]
    derivative = 1. - float(torch.tanh(1. + .5 * W[q_at])) ** 2
    assert float(grad[q_at]) == pytest.approx(derivative * .5) and float(grad[p_at]) == pytest.approx(derivative)


def test_the_way_back_to_order_zero_is_one_signed_number_for_each_presence(monkeypatch):
    """Concept 1, whose slot holds p (its diagonal, written at one), reads
    q at .5: the way back gives p what the concept is asked and q, held by
    no slot, nothing; one signed number each (no lane). What is asked
    against a concept of order zero (by a weight below zero one order up)
    comes back below zero."""
    import Salience

    def refused(*args, **kwargs):
        raise AssertionError('the way back to order zero takes no Not')
    monkeypatch.setattr(TernaryLayer, 'difference', refused)
    monkeypatch.setattr(TernaryLayer, 'exchange', refused)
    sigma = SelectedSigma(3, 2, 3)
    sigma.select([1], torch.tensor([[0, 1, 2]]))
    assert sigma.diagonal(1) == 3
    # Exact numbers: concept 1's weights written by hand, its middle at nothing.
    write_place(sigma, 1, 0, 1.)
    write_place(sigma, 1, 1, 0.)
    write_place(sigma, 1, 2, .5)
    for v in (.6, -.6):
        concepts = torch.zeros(2, 1, 2)
        concepts[1, 0] = torch.tensor([v, 0.]) if v > 0 else torch.tensor([0., -v])
        asked = Salience.rows_asked(sigma, [0, 1, 2], concepts)
        print(v, asked.tolist())
        assert asked.shape == (3, 1)
        torch.testing.assert_close(asked[:, 0], torch.tensor([v, 0., 0.]))


def test_a_definitions_entry_on_a_basic_percept_reads_its_presence_by_signed_weight(monkeypatch):
    """A concept above order zero with an entry on a basic percept's row
    (``percept_entries``) reads that row's presence by the entry's signed
    weight, with no Not: tanh(w p) on its lanes, nothing with the percept
    absent."""
    import FieldProjection
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 1, 9101)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    cs._concept_allocator.layer(0).percept_entries[(x, p)] = -.5

    def refused(*args, **kwargs):
        raise AssertionError('a basic percept is read with no TernaryLayer')
    monkeypatch.setattr(TernaryLayer, 'difference', refused)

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
    # An entry whose symbol changes owner is drawn again, a diagonal near one.
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[0, 0] = 7.
    moved = torch.zeros(store.nSymbols, dtype=torch.bool)
    moved[int(store.stated[4, 0])] = True
    sigma.renew(moved)
    assert abs(float(sigma.value.view(sigma.nOutput, sigma.K)[0, 0]) - 1.) < .5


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


def test_a_checkpoint_keeps_the_positions_the_tables_the_numbers_and_the_slots():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    store.state(2, 5)
    store.state(4, 7)
    store.select()
    with torch.no_grad():
        store.order_sigma(1).value[:3] = torch.tensor([-1., .5, 0.])
    saved = store.orders_state()
    again = ConceptStore(40, 6, blocks=(2, 2, 2))
    again.load_orders_state(saved)
    for one, two in zip(store.orders, again.orders):
        assert torch.equal(one.table, two.table) and torch.equal(one.value, two.value)
        assert torch.equal(one.held, two.held) and torch.equal(one.place_kind, two.place_kind)
    assert torch.equal(store.wiring.symbols, again.wiring.symbols)
    assert torch.equal(store.wiring.concepts, again.wiring.concepts)
    assert torch.equal(store.stated, again.stated) and again._index == store._index
    assert torch.equal(store.owners, again.owners) and torch.equal(store.pinned, again.pinned)
    assert torch.equal(store.values, again.values) and store.denials() == again.denials()


def test_a_checkpoint_keeps_the_ladders():
    """The ladders and the tied concepts are in the row map; with it and
    the store's record a store reads as the one saved."""
    store = _square()
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    saved, rows = store.orders_state(), dict(store._tensor_rows)
    again = _square()
    for key, row in rows.items():
        again._tensor_rows[key] = row
        again._tensor_row_keys[row] = key
        if key[0] == 'concept':
            again.symbol_table.principal(row, key[1])
    again.load_orders_state(saved)
    assert again.ladders() == store.ladders() and again.tied(A) == store.tied(A)
    assert again.tied_pairs() == store.tied_pairs()
    lanes = torch.zeros(store.nOutput, 1, 2)
    lanes[members, 0, 0] = 1.
    assert torch.equal(_read_up(store, members, (1, 2)), _read_up(again, members, (1, 2)))
    del saved['orders'][1]['held']
    with pytest.raises(ValueError, match='teach the model again'):
        _square().load_orders_state(saved)


def test_an_older_checkpoint_is_refused():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    with pytest.raises(ValueError, match='teach the model again'):
        store.load_orders_state({1: dict(value=torch.zeros(4), entry_row=torch.zeros(4, dtype=torch.long))})
    sigma = SelectedSigma(4, 2, 2)
    old = dict(value=torch.zeros(8), entry_row=torch.zeros(8, dtype=torch.long), count=torch.tensor(1))
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(old)
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(dict(value=torch.zeros(8)))


def test_the_ternary_layer_gives_for_less_against_and_has_no_parameter():
    """(d) The TernaryLayer's read is one call over every pair, ``[pairs,
    ...]`` in and out: each pair's for less against, graded, within -1 to
    1; it holds no parameter and no buffer."""
    layer = TernaryLayer(5)
    assert not list(layer.parameters()) and not list(layer.buffers())
    pairs = torch.tensor([[.8, .2], [.1, .7], [1., 0.], [0., 1.], [.5, .5]])
    lanes = pairs[:, None, None].expand(5, 3, 4, 2)
    read = layer(lanes)
    assert read.shape == (5, 3, 4)
    torch.testing.assert_close(read[:, 0, 0], torch.tensor([.6, -.6, 1., -1., 0.]))
    assert float(layer(torch.tensor([[2., 0.], [0., 2.]])).abs().max()) == 1.


def _order_zero_lanes(cs, store, percepts, present, rows):
    """Every store row's lanes ``[nOutput, 1, 2]``: the order-zero ``rows``
    read by the order-zero field from ``percepts`` at ``present``, every
    other row at nothing."""
    lanes = torch.zeros(len(percepts), 1, 1, 2)
    lanes[:, 0, 0, 0] = torch.tensor(present)
    field = cs.order_zero_field(lanes, percepts, torch.tensor(rows))[:, :, 0]
    every = torch.zeros(store.nOutput, 1, 2)
    every[rows] = field
    return every


def _order_one(store, lanes, row):
    """Store row ``row``'s value (order one), read from the columns of the
    rows' ``lanes`` through the TernaryLayer and its Sigma."""
    order, sigma, local = store.sigma_of(row)
    assert order == 1
    values = TernaryLayer.difference(store.column_lanes(lanes))
    return sigma(values, torch.arange(store.nInput), torch.tensor([local]))[0, 0]


def test_a_weight_below_zero_at_order_zero_lowers_a_concept_below_nothing():
    """(a) With p's weight at one and q's at -.5 (written by hand), the
    concept reads tanh(1) with p alone, less with p and q, and tanh(-.5)
    with q alone, on its against lane: a present inhibiting percept takes
    it below nothing. Taught toward minus one from random presences, the
    Sigma's weights go below zero and so do the concepts' values, each on
    its against lane alone."""
    cs = _cs(nS=64, order=2)
    rows = [_mint_row(cs, 0, 9001 + k) for k in range(3)]
    x = rows[0]
    basic = cs.basic_percepts
    percepts = [basic.promote(basic.reserve((7 + k,), ())) for k in range(4)]
    p, q = percepts[:2]
    sigma = wire_percepts(cs, x, p, q)
    for row in rows[1:]:
        wire_percepts(cs, row, *percepts)
    write_place(sigma, x, p, 1.)
    write_place(sigma, x, q, -.5)

    def read(p_present, q_present):
        lanes = torch.zeros(2, 1, 1, 2)
        lanes[0, 0, 0, 0], lanes[1, 0, 0, 0] = p_present, q_present
        return cs.order_zero_field(lanes, [p, q], torch.tensor([x]))[0, 0, 0].detach()
    p_alone, both, q_alone = read(1., 0.), read(1., 1.), read(0., 1.)
    print(dict(p=p_alone.tolist(), both=both.tolist(), q=q_alone.tolist()))
    torch.testing.assert_close(p_alone[0], torch.tanh(torch.tensor(1.)))
    torch.testing.assert_close(both[0], torch.tanh(torch.tensor(.5)))
    torch.testing.assert_close(q_alone, torch.stack((torch.tensor(0.), torch.tanh(torch.tensor(.5)))))
    assert float(both[1]) == 0.
    optimizer = torch.optim.Adam([sigma.value], lr=2. ** -3)

    def field(presence):
        lanes = torch.zeros(len(percepts), presence.shape[1], 1, 2)
        lanes[..., 0, 0] = presence
        return cs.order_zero_field(lanes, percepts, torch.tensor(rows))
    for _ in range(32):
        optimizer.zero_grad()
        (field(torch.rand(len(percepts), 8))[..., 0] + 1.).square().sum().backward()
        optimizer.step()
    read = field(torch.rand(len(percepts), 64)).detach()
    print(dict(least_weight=float(sigma.w().min()), least_value=float(read[..., 0].min())))
    assert float(sigma.w().min()) < 0.
    assert float(read[..., 1].max()) > 0.
    assert float((read[..., 0] * read[..., 1]).abs().max()) == 0.


def test_a_weight_below_zero_at_order_one_on_a_present_concept_gives_a_value_below_zero():
    """(b) A of order one reads the column of the order-zero concept x:
    with x's percept present, x is above zero; read by a weight of one, A
    is above zero; by minus one, A is below zero, its negative."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    write_place(wire_percepts(cs, x, p), x, p, 1.)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[0]
    assert store.column_row(column) == x
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    write_place(sigma, local, column, 1.)
    lanes = _order_zero_lanes(cs, store, [p], [1.], [x, y])
    assert float(lanes[x, 0, 0]) > 0. and float(lanes[x, 0, 1]) == 0.
    plain = _order_one(store, lanes, A)
    write_place(sigma, local, column, -1.)
    denied = _order_one(store, lanes, A)
    print(dict(x=lanes[x, 0].tolist(), plain=float(plain), denied=float(denied)))
    assert float(plain) > 0. and float(denied) < 0.
    torch.testing.assert_close(denied, -plain)


def test_an_absent_input_gives_nothing_whatever_its_weights_sign():
    """(c) With x's percept absent, x is at nothing, and A, reading x alone
    by a weight of one or of minus one, is at nothing; at order zero, an
    absent percept read by a weight below zero gives what a percept left
    out gives."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    zero = wire_percepts(cs, x, p, q)
    write_place(zero, x, p, 1.)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[0]
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    lanes = _order_zero_lanes(cs, store, [p], [0.], [x, y])
    assert float(lanes[x].abs().sum()) == 0.
    for weight in (1., -1.):
        write_place(sigma, local, column, weight)
        assert float(_order_one(store, lanes, A)) == 0.
    write_place(zero, x, q, -.5)
    with_q = cs.order_zero_field(torch.tensor([[[[1., 0.]]], [[[0., 0.]]]]), [p, q], torch.tensor([x]))
    without = cs.order_zero_field(torch.tensor([[[[1., 0.]]]]), [p], torch.tensor([x]))
    assert torch.equal(with_q, without)


def test_the_denials_are_exactly_the_entries_below_zero():
    """(e) :meth:`ConceptStore.denials` gives ``(order, concept, input,
    weight)`` for each entry below zero, of every order and, given it, of
    the order-zero Sigma, and nothing else."""
    store = ConceptStore(8, 4, blocks=(1, 2, 1))
    store.state(1, 3)
    store.state(2, 4)
    store.state(3, 5)
    zero = SelectedSigma(4, 2, 4)
    zero.select([0, 1], torch.arange(4).repeat(2, 1))
    with torch.no_grad():
        zero.value.copy_(torch.tensor([.5, -.25, 0., -1., .125, .5, -.5, .25]))
    write_place(store.order_sigma(1), 1, 4, -.75)
    write_place(store.order_sigma(2), 0, 5, -.5)
    expected = [(0, 0, 1, -.25), (0, 0, 3, -1.), (0, 1, 2, -.5)]
    for order in (1, 2):
        sigma, start = store.order_sigma(order), store.order_start(order)
        W, read = sigma.weights().detach(), sigma.owner_table()
        expected += [(order, start + r, int(read[r, k]), float(W[r, k]))
                     for r, k in (W < 0).nonzero().tolist()]
    found = store.denials(zero)
    print(found)
    assert found == expected
    assert (1, 2, 4, pytest.approx(-.75)) in found and (2, 3, 5, pytest.approx(-.5)) in found
    assert all(weight < 0 for *_, weight in found)
