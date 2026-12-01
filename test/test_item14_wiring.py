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
keeps the positions, the tables, the numbers, the slots and the columns.

A concept is a column of rows, one at each order it has reached: a member
far below its reader is raised a row at a time to one order below it, and a
reader of something of its own order or above is raised above it, so that
nothing reads within its own order. A concept whose list is full is given
room by a second concept of its order, the two joined by each reading the
other through their columns (mutual parthood).

A statement states its pair and gives neither a weight nor a side. Every
number of every Sigma is at or above zero. Order zero reads each basic
percept's presence with no Not, so a concept of order zero is a value from
0 to 1 with one lane. Above it each floating symbol reads its owner's pair
through the sign of its own Not number in -1 to 1, begun a little above
zero and learned through the sign by the straight-through estimator (or
fixed by ``notValue``): a present thing first tells against a concept at
order one."""
import pytest
import torch

from Layers import ConceptStore, Layer, NotLayer, SelectedSigma, WiringSelector, WiringSpace, signed_lanes
from symbol_fixtures import readable, store_columns, write_place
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
    start drawn; the others at the size of the start drawn (above order
    zero); nothing else gives a number."""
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
    assert float(value[1, 1]) in drawn.abs().tolist() and float(value[1, 1]) < .5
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
    assert float(after[0, 1]) < .5 and float(after[0, 1]) != float(before[0, 0])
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
    inputs returns them. Through the Not, a symbol read at -1 is given
    back exchanged."""
    sigma = _trained(SelectedSigma(8, 3, 3, nonlinear=False))
    sigma.select([0, 1, 2], torch.tensor([[1, 2, 4], [2, 1, 4], [4, 1, 2]]))
    _trained(sigma)
    with torch.no_grad():
        sigma.nots.value[2] = -1.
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


def test_a_full_sigma_is_the_ldu_of_its_paired_slots():
    """A full Sigma: every concept reads every input; a concept's slot
    holds the input :meth:`SelectedSigma.pair` gives it, its place there
    begun at one plus a start. W is L D U on the paired inputs, a number on
    every other; its way back returns the paired inputs exactly."""
    sigma = SelectedSigma(5, 3, full=True, presences=True, nonlinear=False)
    assert sigma.nnz == 15 and int((sigma.held >= 0).sum()) == 0
    before = sigma.value.detach().clone()
    for row, input in ((0, 3), (1, 0), (2, 4)):
        assert sigma.pair(row, input)
    assert not sigma.pair(1, 2) and not sigma.pair(2, 0)
    changed = (sigma.value.detach() != before).nonzero().flatten().tolist()
    assert changed == [0 * 5 + 3, 1 * 5 + 0, 2 * 5 + 4]
    assert all(abs(float(sigma.value[p]) - 1.) < .5 for p in changed)
    W = sigma.weights().detach()
    x = torch.zeros(5, 2)
    x[[3, 0, 4]] = torch.randn(3, 2)
    y = sigma.sums(x, torch.arange(5), torch.arange(3))
    torch.testing.assert_close(y, W @ x)
    torch.testing.assert_close(sigma.back_rows(y, torch.arange(5)), x)
    a = torch.randn(3, 2)
    torch.testing.assert_close(sigma.sums(sigma.back_rows(a, torch.arange(5)), torch.arange(5), torch.arange(3)), a)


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
    rows = store.column_rows_of(member)
    print(rows)
    assert set(rows) == {0, 1} and rows[0] == member
    raised = rows[1]
    assert store._tensor_row_keys[raised] == (ConceptStore.COLUMN, (member, 1))
    _, sigma, local = store.sigma_of(raised)
    assert sigma.inputs_read(local) == [store.column_of_row(member)] and sigma.diagonal(local) is not None
    assert store.stated_columns(reader) == [store.column_of_row(raised)]
    # A member three orders below takes a row at every order between.
    far = _concept(store, 3, 300)
    store.state(far, store.column_of_row(_concept(store, 0, 101)))
    assert set(store.column_rows_of(store.row_of(('concept', 101)))) == {0, 1, 2}


def test_a_reader_of_its_own_order_or_above_is_raised_above_it():
    """A concept of order 1 stating a concept of order 1 is raised to order
    2, its row there reads the other; stating one of order 2 it is raised
    to order 3. The first row reads neither: nothing reads within its own
    order."""
    store = _square()
    a, b = _concept(store, 1, 10), _concept(store, 1, 11)
    store.state(a, store.column_of_row(b))
    rows = store.column_rows_of(a)
    assert set(rows) == {1, 2}
    _, sigma, local = store.sigma_of(rows[2])
    assert sigma.inputs_read(local) == [store.column_of_row(a), store.column_of_row(b)]
    assert store.stated_columns(a) == []
    c = _concept(store, 2, 12)
    store.state(a, store.column_of_row(c))
    assert set(store.column_rows_of(a)) == {1, 2, 3}
    assert store.stated_columns(store.column_rows_of(a)[3]) == [store.column_of_row(rows[2]),
                                                                store.column_of_row(c)]
    for row in store._tensor_row_keys:
        for col in store.stated_columns(row):
            source = store.column_row(col)
            assert source is None or store.row_order(source) == store.row_order(row) - 1


def test_a_columns_rows_hold_its_one_concept():
    """Every row of a column maps to its concept; a concept made for room
    maps to none."""
    cs = _cs(nS=64, order=3)
    x = _mint_row(cs, 0, 9001)
    A = _mint_row(cs, 2, 9201)
    readable(cs, x)
    cs.add_concept_edge(A, x)
    store = cs._concept_allocator.layer(0)
    rows = store.column_rows_of(x)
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


def test_a_full_concept_is_given_room_by_a_second_joined_by_mutual_parthood():
    """Nine members stated on a class of order 1 (``sigmaInputs`` is 8): the
    ninth goes to a second concept of order 1, B; B's row at order 2 reads
    A, A's row at order 2 reads B, each a diagonal and one entry; neither A
    nor B reads the other at order 1. The joining entries begin at the
    random start."""
    store = _square()
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    assert store.K == 8 and store.stated_columns(A) == [store.column_of_row(m) for m in members[:8]]
    B, = store.rooms(A)
    assert store.row_order(B) == 1 and store._tensor_row_keys[B] == (ConceptStore.ROOM, (A, 0))
    assert store.stated_columns(B) == [store.column_of_row(members[8])]
    A2, B2 = store.column_rows_of(A)[2], store.column_rows_of(B)[2]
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
    assert store.rooms(A) == [B] and len(store.stated_columns(B)) == 2


def test_a_full_concept_in_a_store_of_bare_columns_is_given_room_unjoined():
    """In a store whose columns are not concepts' rows nothing can read a
    concept: the ninth statement goes to a second concept of the order,
    which reads it, and no row is raised."""
    store = ConceptStore(40, 4, blocks=(1, 3))
    for col in range(store.K + 1):
        store.state(1, col)
    B, = store.rooms(1)
    assert store.stated_columns(1) == list(range(store.K)) and store.stated_columns(B) == [store.K]
    assert store.columns() == {}


def test_a_full_list_with_no_row_left_in_its_order_raises_the_capacity_error():
    from Spaces import ConceptRowCapacityError
    store = ConceptStore(40, 2, blocks=(1, 1))
    for col in range(store.K):
        store.state(1, col)
    with pytest.raises(ConceptRowCapacityError, match='capacity exhausted'):
        store.state(1, store.K)


def _read_up(store, present, orders):
    """Every row's lanes ``[nOutput, 1, 2]``, the rows of order 0 in
    ``present`` at one for, each order of ``orders`` read through its Sigma
    from the columns of the rows below."""
    lanes = torch.zeros(store.nOutput, 1, 2)
    lanes[list(present), 0, 0] = 1.
    columns = torch.arange(store.nInput)
    for order in orders:
        sigma, start = store.order_sigma(order), store.order_start(order)
        values = NotLayer.difference(store.column_lanes(lanes))
        read = sigma(values, columns, torch.arange(sigma.nOutput))
        lanes = torch.cat((lanes[:start], signed_lanes(read), lanes[start + sigma.nOutput:]))
    return lanes


def mutual_parthood_lesson(steps=256, rate=2. ** -4):
    """The proof of concept of mutual parthood (item 1.4, K of 8): a class
    of order 1 stated on nine members of order 0, its ninth in the second
    concept that gives it room, taught by repeated reads with Adam: each
    member is presented alone, and the rows of order 2 of both columns (the
    class's and its room's) are taught toward one. No number is written by
    hand. Returns the joining entries' W and the class's rows' values with
    the ninth member alone, before and after, and the losses."""
    store = _square((16, 16, 8))
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    B, = store.rooms(A)
    A2, B2 = store.column_rows_of(A)[2], store.column_rows_of(B)[2]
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
    optimizer = torch.optim.Adam([*(s.value for s in store.orders), store.not_layer.value], lr=rate)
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
    loss goes down and the joining entries stay at or above zero; the
    numbers are printed, not asserted."""
    found = mutual_parthood_lesson()
    print(found)
    assert found['losses'][1] < found['losses'][0]
    assert all(w >= 0. for w in found['after']['joins'])


def test_a_statement_gives_neither_a_weight_nor_a_side():
    """A stated pair's number is a start (a diagonal's near one), at or
    above zero, and its symbol's Not reads it plain (its number begins a
    little above zero, its sign one); the statement takes
    no side, and a floating symbol is a pair pointing at one owner."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    store = cs._concept_allocator.layer(0)
    first, second = cs.add_concept_edge(A, x), cs.add_concept_edge(A, y)
    assert abs(float(store.values[first]) - 1.) < .5 and 0. <= float(store.values[second]) < .5
    assert float(store.nots[first]) == float(store.nots[second]) == 1.
    stated = store.stated[A][store.stated[A] >= 0]
    assert set(store.owners[stated].tolist()) == set(store.stated_columns(A))
    import inspect
    for writer in (cs.add_concept_edge, cs.add_thing_edge, cs.link_delayed_concept, store.state):
        assert 'negated' not in inspect.signature(writer).parameters


def test_a_brought_concept_holds_its_row_as_its_diagonal_and_nothing_else_moves():
    """Bringing a concept records it and pairs its slot of the order-zero
    Sigma with the row that brought it: that place begins at one plus a
    start, and every other number keeps its start."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    sigma = cs.install_order_zero()
    before = sigma.value.detach().clone()
    assert cs.bring_concept(p, x) and cs.concept_percepts(x) == [p]
    changed = (sigma.value.detach() != before).nonzero().flatten().tolist()
    assert changed == [x * sigma.K + p] and abs(float(sigma.value[changed[0]]) - 1.) < .5
    assert int(sigma.held[x]) == p
    # The row brought its concept already: another records nothing.
    after = sigma.value.detach().clone()
    assert not cs.bring_concept(p, y)
    assert torch.equal(sigma.value.detach(), after)


def test_a_pair_at_one_reads_for_less_against_and_at_minus_one_the_exchange():
    """Row 1 states column 3 (lanes .8 for, .2 against): with its symbol's
    Not at one it reads tanh(d * .6); at -1, tanh(-d * .6); the way back
    gives the column its sum over d through the Not."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    position = store.state(1, 3)
    from symbol_fixtures import write_not
    sigma = store.order_sigma(1)
    w = float(store.values[position])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0] = torch.tensor([.8, .2])
    for n in (1., -1.):
        write_not(store, position, n)
        values = NotLayer.difference(lanes)
        read = sigma(values, torch.arange(store.nInput), [0])
        print(n, read.tolist())
        torch.testing.assert_close(read[0, 0], torch.tanh(torch.tensor(n * w * .6)))
        back = sigma.back_rows(torch.tensor([[.5], [0.]]), [3])
        torch.testing.assert_close(back[0, 0], torch.tensor(.5 * n / w))
    # The Not layer's own read: one passes the pair, minus one exchanges it.
    layer = NotLayer(2)
    with torch.no_grad():
        layer.value[1] = -1.
    pair = torch.tensor([[.8, .2], [.8, .2]])
    torch.testing.assert_close(layer(pair), torch.tensor([.6, -.6]))
    torch.testing.assert_close(NotLayer.exchange(pair, layer.degrees()), torch.tensor([[.8, .2], [.2, .8]]))


def _learn(store, steps, optimizer, lanes, target):
    """``steps`` optimizer steps on a loss that pushes every read of
    order one toward ``target``."""
    sigma = store.order_sigma(1)
    for _ in range(steps):
        optimizer.zero_grad()
        read = sigma(NotLayer.difference(lanes), torch.arange(store.nInput), torch.arange(sigma.nOutput))
        (read - target).square().sum().backward()
        optimizer.step()


def test_the_not_stays_within_minus_one_and_one_and_takes_the_gradient():
    from Layers import CLAMPS, set_clamps
    set_clamps('project', CLAMPS['activations'])
    """Column 3 is read against alone and the read is pushed toward one:
    the symbol's Not number takes the gradient through its sign and goes
    below zero, where the entry reads the pair denied, and the clamp after
    each step keeps it at -1 at the least. The weight is written by hand at
    two, so that it does not reach zero (where the Not takes no gradient)
    before the Not crosses zero."""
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
    assert seen[-1] < 0. and float(store.nots[position]) == -1.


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


def test_every_orders_weights_stay_at_or_above_zero():
    """Order one's and order zero's weights are driven toward minus one by
    the loss; each stays at or above zero, by the one bound every Sigma
    has."""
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
    print(zero.value.tolist())
    assert float(zero.value.min()) >= 0. and float(zero.w().min()) >= 0.
    assert float(zero(torch.ones(3, 1), torch.arange(3), torch.arange(2)).min()) >= 0.


def test_a_floating_symbol_given_a_new_owner_has_its_not_at_its_start_again():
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
    assert 0. <= float(store.not_layer.value[5]) < .5
    assert bool((store.not_layer.value[~moved] == -.25).all())


def test_an_order_zero_concept_reads_presences_by_weights_with_no_not(monkeypatch):
    """Weights .5 on percept p and .25 on q, nothing elsewhere: the value is
    nothing with nothing present and above zero with either present, on
    one lane, the against lane at nothing; an absent percept moves nothing;
    a weight below zero cannot be written. The read does not call the
    Not."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = cs.install_order_zero()
    assert sigma.presences
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[x] = 0.
    write_place(sigma, x, p, .5)
    write_place(sigma, x, q, .25)
    with pytest.raises(ValueError):
        write_place(sigma, x, q, -.5)
    assert sigma.nots is None

    def refused(*args, **kwargs):
        raise AssertionError('order zero reads no Not')
    monkeypatch.setattr(NotLayer, 'difference', refused)
    monkeypatch.setattr(NotLayer, 'forward', refused)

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


def test_the_way_back_to_order_zero_is_one_signed_number_for_each_presence(monkeypatch):
    """Concept 1, whose slot holds p (its diagonal, written at one), reads
    q at .5: the way back gives p what the concept is asked and q, held by
    no slot, nothing; one signed number each (no lane, no Not). What is
    asked against a concept of order zero (from a Not one order up) comes
    back below zero."""
    import Salience

    def refused(*args, **kwargs):
        raise AssertionError('the way back to order zero takes no Not')
    monkeypatch.setattr(NotLayer, 'difference', refused)
    monkeypatch.setattr(NotLayer, 'exchange', refused)
    sigma = SelectedSigma(3, 2, full=True, presences=True)
    assert sigma.pair(1, 0)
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
        raise AssertionError('a basic percept is read with no Not')
    monkeypatch.setattr(NotLayer, 'difference', refused)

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
        store.not_layer.value[:3] = torch.tensor([-1., .5, 0.])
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
    assert torch.equal(store.values, again.values)
    assert torch.equal(store.not_layer.value, again.not_layer.value) and torch.equal(store.nots, again.nots)


def test_a_checkpoint_keeps_the_columns():
    """The columns and the concept made for room are in the row map; with
    it and the store's record a store reads as the one saved."""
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
    assert again.columns() == store.columns() and again.rooms(A) == store.rooms(A)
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
    sigma = SelectedSigma(4, 2, full=True)
    old = dict(value=torch.zeros(8), entry_row=torch.zeros(8, dtype=torch.long), count=torch.tensor(1))
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(old)
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(dict(value=torch.zeros(8)))


def test_the_not_gives_the_size_of_for_less_against_whatever_its_numbers_size():
    """The Not's read is one call over every pair, ``[nSymbols, ...]`` in
    and out: each pair's for less against times the sign of its number,
    whatever the number's size."""
    layer = NotLayer(4)
    with torch.no_grad():
        layer.value.copy_(torch.tensor([.001, .9, -.002, -1.]))
    lanes = torch.tensor([[.8, .2], [.8, .2], [.8, .2], [.1, .7]])[:, None, None].expand(4, 3, 5, 2)
    read = layer(lanes)
    assert read.shape == (4, 3, 5)
    torch.testing.assert_close(read[:, 0, 0], torch.tensor([.6, .6, -.6, .6]))
    # Every number begins a little above zero: plain.
    fresh = NotLayer(64).value.detach()
    assert bool((fresh >= 0).all()) and float(fresh.max()) < .5


def test_evidence_against_turns_the_not_while_the_weight_stays_above_zero_and_grows():
    """Row 1 states column 3, which is shown against alone, and its read is
    taught toward one: the symbol's Not number, begun a little above zero,
    is carried below zero by the straight-through estimator, the weight
    reading it stays at or above zero, and once the sign is turned the
    weight grows."""
    from Layers import CLAMPS, set_clamps
    set_clamps('project', CLAMPS['activations'])
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    sigma = store.order_sigma(1)
    symbol = int(sigma.table[0, 0])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0, 1] = 1.
    optimizer = torch.optim.Adam([sigma.value, store.not_layer.value], lr=2 ** -5)
    weights, nots = [], []
    for _ in range(64):
        _learn(store, 1, optimizer, lanes, 1.)
        weights.append(float(sigma.weights()[0, 0]))
        nots.append(float(store.not_layer.value[symbol]))
    turned = next(k for k, n in enumerate(nots) if n < 0)
    print(dict(turned=turned, nots=nots[::8], weights=weights[::8]))
    assert min(weights) >= 0. and nots[-1] < 0.
    assert weights[-1] > weights[turned]


def test_a_symbol_read_only_at_weight_zero_takes_no_gradient_on_its_not():
    """A floating symbol whose only entry is at zero takes nothing on its
    Not number; the symbol read above zero does."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 3)
    store.state(2, 4)
    sigma = store.order_sigma(1)
    write_place(sigma, 1, 4, 0.)
    zero, read = int(sigma.table[1, 0]), int(sigma.table[0, 0])
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[[3, 4], 0, 0] = 1.
    out = sigma(NotLayer.difference(lanes), torch.arange(store.nInput), torch.arange(sigma.nOutput))
    out.sum().backward()
    grad = store.not_layer.value.grad
    assert float(grad[zero]) == 0. and float(grad[read]) != 0.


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
    rows' ``lanes`` through the Not and its Sigma."""
    order, sigma, local = store.sigma_of(row)
    assert order == 1
    values = NotLayer.difference(store.column_lanes(lanes))
    return sigma(values, torch.arange(store.nInput), torch.tensor([local]))[0, 0]


def test_at_order_zero_nothing_tells_against_anything():
    """(a) Every weight of the order-zero Sigma taught toward minus one
    stays at or above zero, and the order-zero concepts read from any
    presences are at or above zero with nothing on the against lane; an
    absent percept gives what a percept left out gives."""
    cs = _cs(nS=64, order=2)
    rows = [_mint_row(cs, 0, 9001 + k) for k in range(3)]
    basic = cs.basic_percepts
    percepts = [basic.promote(basic.reserve((7 + k,), ())) for k in range(4)]
    sigma = cs.install_order_zero()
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
    assert float(sigma.w().min()) >= 0.
    assert float(read[..., 0].min()) >= 0. and float(read[..., 1].abs().max()) == 0.
    presence = torch.rand(len(percepts), 4)
    presence[-1] = 0.
    lanes = torch.zeros(len(percepts) - 1, 4, 1, 2)
    lanes[..., 0, 0] = presence[:-1]
    torch.testing.assert_close(field(presence), cs.order_zero_field(lanes, percepts[:-1], torch.tensor(rows)))


def test_a_present_thing_first_tells_against_a_concept_at_order_one():
    """(b) A concept of order one, A, reads the floating symbol of the
    order-zero concept x through a Not whose number is below zero: with x's
    percept present, x is above zero and A is below zero; with the Not
    plain, A is above zero. The weight A reads x by is at or above zero
    either way."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    write_place(cs.install_order_zero(), x, p, 1.)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[0]
    symbol = int(store.stated[A][0])
    assert int(store.owners[symbol]) == column and store.column_row(column) == x
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    write_place(sigma, local, column, 1.)
    lanes = _order_zero_lanes(cs, store, [p], [1.], [x, y])
    assert float(lanes[x, 0, 0]) > 0. and float(lanes[x, 0, 1]) == 0.
    plain = _order_one(store, lanes, A)
    with torch.no_grad():
        store.not_layer.value[symbol] = -.5
    denied = _order_one(store, lanes, A)
    print(dict(x=lanes[x, 0].tolist(), plain=float(plain), denied=float(denied)))
    assert float(plain) > 0. and float(denied) < 0.
    torch.testing.assert_close(denied, -plain)
    assert float(sigma.w().min()) >= 0.


def test_a_not_on_an_order_zero_concept_not_lit_gives_nothing():
    """(c) With x's percept absent, x is at nothing, and A, reading x alone
    through a Not below zero, is at nothing too: a denial of what is not lit
    gives nothing."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    write_place(cs.install_order_zero(), x, p, 1.)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[0]
    symbol = int(store.stated[A][0])
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
        store.not_layer.value[symbol] = -.5
    write_place(sigma, local, column, 1.)
    lanes = _order_zero_lanes(cs, store, [p], [0.], [x, y])
    assert float(lanes[x].abs().sum()) == 0.
    value = _order_one(store, lanes, A)
    print(dict(A=float(value)))
    assert float(value) == 0.
