"""The Sigmas by admission (item 1.35): each concept above order zero holds a
list of at most ``sigmaInputs`` admitted/stated symbols (1-to-1 with columns,
no wiring space or nearest-neighbor selection); each order's Sigma is an LDU,
full on the indices of those lists (:class:`Layers.SelectedSigma`): a concept's
first place is its slot's diagonal, begun near one, every other entry at the
random start; its way back is the LDU's own and exact where every slot has
its concept. A kept index keeps its number, a new one begins anew; a
checkpoint keeps the tables, the numbers, the slots and the ladders.
Order zero holds only its admitted/stated inputs (:meth:`Layers.SelectedSigma.enable_stated`): each
concept reads at most ``sigmaInputs`` basic percepts, its own first; order
zero holds no pivot, so its own begins at the random start as every other.

A concept present at several orders is a ladder: a member far below its
reader is raised a rung at a time to one order below it, and a reader of
something of its own order or above is raised above it, so that nothing
reads within its own order. A concept whose list is full is extended by a
tied concept of its order, the two each reading the other through their
ladders (:meth:`ConceptStore.tied_pairs`); at the top order the statement
is refused and counted.

A statement states its pair and gives neither a weight nor a side. Every
order is a Pi, a Not and a Sigma: the Not (:class:`Layers.NotLayer`, no
learned number) gives each thing's value and its not-value, the value with
its sign changed times ``architecture.notScale``; every number of every
Sigma is held at or above zero (a diagonal at or above one), on a value or
on a not-value. Order zero reads each basic percept's presence, from 0 to
1, and a concept of order zero, as every concept, is a value from -1 to 1
on its two lanes, the unsigned split of its sign: a present percept read by
its not-value can lower it below nothing; an absent one contributes
nothing. Above it each column's value is its for less against. A read at
zero is let go when the list is selected again (:meth:`Layers.SelectedSigma.draw_sides`,
:meth:`Layers.SelectedSigma.release_zeros`)."""
import pytest
import torch

from Layers import ConceptStore, Layer, NotLayer, SelectedSigma, signed_lanes
from symbol_fixtures import readable, store_columns, wire_percepts, write_place
from test_cs_sparse_weights import _cs, _mint_row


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
    size of the start drawn; the others at the size of the start drawn;
    nothing else gives a number."""
    sigma = SelectedSigma(16, 2, 3)
    starts, original, recorded = _recording()
    Layer.random_start = staticmethod(recorded)
    try:
        sigma.select([1], torch.tensor([[4, 9, -1]]))
    finally:
        Layer.random_start = staticmethod(original)
    value = sigma.value.detach().view(2, 3)
    assert sigma.diagonal(1) == 3 and sigma.diagonal(0) is None and int(sigma.held[1]) == 4
    drawn = torch.cat([s.reshape(-1) for s in starts]).abs()
    print(dict(value=value[1].tolist(), drawn=drawn.tolist()))
    assert float(value[1, 0]) in (1. + drawn).tolist()
    assert float(value[1, 1]) in drawn.tolist() and abs(float(value[1, 1])) < .5
    assert float(value[1, 2]) == 0. and float(value[0].abs().sum()) == 0.
    # W at the diagonal is its d; at the entry on a symbol no slot holds, its number.
    W = sigma.weights().detach()
    assert float(W[1, 0]) == float(value[1, 0]) and abs(float(W[1, 1])) == float(value[1, 1])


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
    inputs returns them. A read of a not-value (input 2 by concept 0,
    input 1 by concept 2) is undone as any other."""
    sigma = _trained(SelectedSigma(8, 3, 3, nonlinear=False))
    sigma.select([0, 1, 2], torch.tensor([[1, 2 + 8, 4], [2, 1, 4], [4, 1 + 8, 2]]))
    _trained(sigma)
    assert sigma.place_negated.view(3, 3).tolist() == [[False, True, False], [False] * 3, [False, True, False]]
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


def test_a_row_of_order_zero_reads_only_what_was_admitted():
    """Order zero holds only what was admitted: bringing a concept admits its own
    percept (plus delayed input when ``percept_delay`` is on) with zero unstated
    nearest neighbors; stating or dropping a percept updates only that row."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    percepts = [basic.promote(basic.reserve((7 + k,), ())) for k in range(12)]
    sigma = cs.install_order_zero()
    assert sigma.K == store_K(cs) and sigma.capacity == sigma.nOutput * sigma.K
    assert cs.bring_concept(percepts[3], x)
    read = sigma.inputs_read(x)
    expected = [percepts[3], cs.delayed_input(percepts[3])] if cs.percept_delay else [percepts[3]]
    assert read == expected
    assert sigma.diagonal(x) is None
    assert cs.add_concept_feature(x, 'bp', percepts[7])
    assert sigma.inputs_read(x) == expected + [percepts[7]]
    assert all(p not in sigma.inputs_read(x) for k, p in enumerate(percepts) if k not in (3, 7))
    assert sigma.drop_input(x, percepts[7]) == 1
    assert percepts[7] not in sigma.inputs_read(x)
    assert sigma.find(x, percepts[7]) is None


def store_K(cs):
    return cs._concept_allocator.layer(0).K


def test_a_learned_read_at_order_zero_keeps_its_slot_and_weight_across_steps():
    """No periodic re-selection runs on order zero: an admitted read keeps its
    place and weight unchanged through any number of optimizer steps."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = (basic.promote(basic.reserve((7 + k,), ())) for k in range(2))
    sigma = cs.install_order_zero()
    assert cs.bring_concept(p, x) and sigma.state_input(x, q)
    place = sigma.find(x, q)
    read_before = sigma.inputs_read(x)
    optimizer = torch.optim.Adam([sigma.value], lr=2. ** -5)
    with torch.no_grad():
        sigma.value.view(-1)[place] = .25
    for _ in range(2049):
        optimizer.zero_grad()
        sigma.value.sum().mul(0.).backward()
        optimizer.step()
    assert sigma.inputs_read(x) == read_before
    assert sigma.find(x, q) == place
    assert float(sigma.value.detach().view(-1)[place]) == pytest.approx(.25)


def _kind():
    """Order zero: ``x`` and ``y``; order one: ``A``, stated to read ``x``."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    cs.add_concept_edge(A, x)
    return cs, (x, y, A)


@pytest.mark.usefixtures('reduced_evidence')
def test_a_stated_relation_is_read_at_once_and_gives_no_weight_by_rule():
    """A stated pair is first in the concept's list, its slot's diagonal,
    begun near one; the rest of the list is the nearest columns of the order
    just below; a row of order zero reads none of the store."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    column, = (store.column_of_thing(thing) for thing in cs.things_reading(A, x))
    order, sigma, local = store.sigma_of(A)
    assert store.stated_columns(A) == [column]
    assert sigma.inputs_read(local) == [column] and sigma.diagonal(local) == local * sigma.K
    orders = store.column_orders()
    assert all(int(orders[c]) == order - 1 for c in sigma.inputs_read(local))
    weight = float(sigma.entry([local], [column])[0])
    assert abs(weight - 1.) < .5
    with pytest.raises(ValueError):
        store.state(x, column)


def test_a_concept_above_order_zero_reads_only_its_stated_symbols():
    cs = _cs(nS=64, order=2)
    a, b, c = (_mint_row(cs, 0, k) for k in (9001, 9002, 9003))
    whole = _mint_row(cs, 1, 9010)
    store = cs._concept_allocator.layer(0)
    assert store.state(whole, store.column_of_row(a)) is not None
    store.select()
    owners = {int(store.owners[s]) for s in store.order_sigma(1).symbols_read(whole - store.order_start(1))}
    assert owners == {store.column_of_row(a)}
    assert {store.column_of_row(b), store.column_of_row(c)}.isdisjoint(owners)


def test_no_optimizer_step_changes_a_list():
    cs = _cs(nS=64, order=2)
    a, b = (_mint_row(cs, 0, k) for k in (9001, 9002))
    whole = _mint_row(cs, 1, 9010)
    store = cs._concept_allocator.layer(0)
    col_a = store.column_of_row(a)
    assert store.state(whole, col_a) is not None
    sigma = store.order_sigma(1)
    local = whole - store.order_start(1)
    reads_before = sigma.inputs_read(local)
    with torch.no_grad():
        place = sigma.find(local, col_a)
        sigma.value.data[place] = 1.25
    w_before = sigma.value.detach().clone()
    opt = torch.optim.Adam([p for s in store.orders for p in (s.value, s.contrary)], lr=2. ** -5)
    for _ in range(2049):
        opt.zero_grad()
        sum(p.sum().mul(0.) for p in (sigma.value, sigma.contrary)).backward()
        opt.step()
    assert sigma.inputs_read(local) == reads_before
    assert torch.equal(sigma.value.detach(), w_before)


def _square(blocks=(16, 16, 8, 4)):
    """A square store: rows of orders 0 to 3, each with its symbol."""
    return ConceptStore.square(sum(blocks), blocks=blocks)


def _concept(store, order, name):
    """A row of ``order`` holding concept ``name``, with its symbol."""
    row = store._allocate(('concept', name), order)
    store.symbol_table.principal(row, name)
    return row


@pytest.mark.usefixtures('reduced_evidence')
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


@pytest.mark.usefixtures('reduced_evidence')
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
    write_place(sigma, B2 - start, store.column_of_row(A), .5, negated=True)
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
        values = NotLayer.difference(store.column_lanes(lanes))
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


@pytest.mark.usefixtures('reduced_evidence')
def test_mutual_parthood_is_learned_by_repeated_reads():
    """The proof of concept (:func:`mutual_parthood_lesson`): the lesson's
    loss goes down; the joining entries are printed, not asserted."""
    found = mutual_parthood_lesson()
    print(found)
    assert found['losses'][1] < found['losses'][0]


@pytest.mark.usefixtures('reduced_evidence')
def test_a_statement_gives_neither_a_weight_nor_a_side():
    """A stated pair's number is a start (a diagonal's near one, another
    entry's small, on a side the wiring draws); the statement takes no
    side, and a floating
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


def test_a_brought_concept_reads_its_row_first_and_nothing_else_moves():
    """Bringing a concept records it and states the row that brought it
    first in its order-zero list. Order zero has no pivots: the place
    begins at the random start, its slot holds no symbol, and no other
    concept's list moves."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    sigma = cs.install_order_zero()
    before = sigma.value.detach().clone()
    assert cs.bring_concept(p, x) and cs.concept_percepts(x) == [p]
    changed = (sigma.value.detach() != before).nonzero().flatten()
    assert set((changed // sigma.K).tolist()) == {x}
    assert sigma.inputs_read(x)[0] == p and 0. < float(sigma.value[x * sigma.K]) < 1.
    assert int(sigma.held[x]) == -1
    # The row brought its concept already: another records nothing.
    after = sigma.value.detach().clone()
    assert not cs.bring_concept(p, y)
    assert torch.equal(sigma.value.detach(), after)


@pytest.mark.usefixtures('reduced_evidence')
def test_a_brought_concept_begun_small_and_one_begun_near_one_come_to_the_same_weight():
    """The start of a brought concept's own place does not decide where it
    ends. Concept x is left at the random start it is brought at; concept
    y's own place is written at one plus its start, as a diagonal began.
    Both are taught the same thing, .6 with their own percept present and
    nothing with it absent, whatever the other's presence: both come to
    read it, and their own weights to atanh(.6), the one weight that
    does."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = cs.install_order_zero()
    assert cs.bring_concept(p, x) and cs.bring_concept(q, y)
    own = torch.tensor([sigma.find(x, p), sigma.find(y, q)])
    write_place(sigma, y, q, 1. + float(sigma.value.detach()[own[1]]))
    begun = sigma.w().detach().view(-1)[own]
    assert float(begun[0]) < 2. ** -4 and float(begun[1]) > 1.
    # Each percept alone, the two together, and neither.
    presence = torch.tensor([[1., 0., 1., 0.], [0., 1., 1., 0.]])
    target = .6 * presence

    def read():
        lanes = torch.zeros(2, presence.shape[1], 1, 2)
        lanes[..., 0, 0] = presence
        field = cs.order_zero_field(lanes, [p, q], torch.tensor([x, y]))
        return field[..., 0, 0] - field[..., 0, 1]
    assert float((read().detach() - target).abs().max()) > .5
    optimizer = torch.optim.Adam([sigma.value], lr=2. ** -5)
    for _ in range(1024):
        optimizer.zero_grad()
        (read() - target).square().sum().backward()
        optimizer.step()
    ended = sigma.w().detach().view(-1)[own]
    print(dict(begun=begun.tolist(), ended=ended.tolist()))
    torch.testing.assert_close(read().detach(), target, atol=1e-5, rtol=0.)
    torch.testing.assert_close(ended, torch.atanh(torch.tensor([.6, .6])), atol=1e-5, rtol=0.)
    assert float((ended[0] - ended[1]).abs()) < 1e-5


@pytest.mark.usefixtures('reduced_evidence')
def test_a_pair_read_by_its_value_and_by_its_not_value():
    """Row 1 states column 5 (its diagonal) and column 3 (lanes .8 for, .2
    against, its value .6): read by a weight w on the value it gives
    tanh(w * .6); on the not-value, tanh(-w * .6), and with ``notScale``
    one half, tanh(-w * .3). The way back of the diagonal gives its column
    its sum over the weight."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 5)
    store.state(1, 3)
    sigma = store.order_sigma(1)
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[0, 2:] = 0.
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0] = torch.tensor([.8, .2])
    w = .5
    for negated, scale, expected in ((False, 1., .3), (True, 1., -.3), (True, .5, -.15)):
        sigma.negation.scale = scale
        write_place(sigma, 0, 3, w, negated=negated)
        read = sigma(NotLayer.difference(lanes), torch.arange(store.nInput), [0])
        print(negated, scale, read.tolist())
        torch.testing.assert_close(read[0, 0], torch.tanh(torch.tensor(expected)))
        assert float(sigma.w(unsigned=True)[sigma.find(0, 3)]) == pytest.approx(w)
    sigma.negation.scale = 1.
    d = float(sigma.entry([0], [5])[0])
    back = sigma.back_rows(torch.tensor([[.5], [0.]]), [5])
    torch.testing.assert_close(back[0, 0], torch.tensor(.5 / d))
    # The way down: a weight's effective sign passes the pair as it is or exchanged.
    pair = torch.tensor([[.8, .2], [.8, .2]])
    torch.testing.assert_close(NotLayer.exchange(pair, torch.tensor([1., -1.])),
                               torch.tensor([[.8, .2], [.2, .8]]))


def _learn(store, steps, optimizer, lanes, target):
    """``steps`` optimizer steps on a loss that pushes every read of
    order one toward ``target``."""
    sigma = store.order_sigma(1)
    for _ in range(steps):
        optimizer.zero_grad()
        read = sigma(NotLayer.difference(lanes), torch.arange(store.nInput), torch.arange(sigma.nOutput))
        (read - target).square().sum().backward()
        optimizer.step()


@pytest.mark.usefixtures('reduced_evidence')
def test_evidence_against_admits_the_not_value():
    """Row 1 states column 5 (its diagonal) and column 3, which is shown
    against alone, and its read is taught toward one, the lists selected
    again every sixteen steps (the boundary). Where the place reads 3's
    value (its side is drawn), its weight falls to zero, and at the
    boundary the list lets it go and the wiring proposes 3 again on a side
    drawn anew, until it reads 3's not-value, whose weight grows; the read
    goes above zero; the denials list it. Nothing is written by hand."""
    store = ConceptStore(8, 3, blocks=(1, 2))
    store.state(1, 5)
    store.state(1, 3)
    sigma = store.order_sigma(1)
    place = sigma.find(0, 3)
    lanes = torch.zeros(store.nInput, 1, 2)
    lanes[3, 0, 1] = 1.
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -5)
    weights = [(bool(sigma.place_negated[place]), float(sigma.w(unsigned=True)[place]))]
    for step in range(256):
        _learn(store, 1, optimizer, lanes, 1.)
        if step % 16 == 15:
            store.select()
        place = sigma.find(0, 3)
        weights.append((bool(sigma.place_negated[place]), float(sigma.w(unsigned=True)[place])))
    print(dict(weights=weights[::8]))
    assert weights[-1][0] and weights[-1][1] > 0.
    assert all(w >= 0. for _, w in weights)
    read = sigma(NotLayer.difference(lanes), torch.arange(store.nInput), [0])
    assert float(read[0, 0]) > 0.
    assert any(order == 1 and concept == 1 and input == 3 for order, concept, input, _ in store.denials())


def _xor_percepts():
    """The four readings of two places x and y, each reading's percepts
    ``[4, x or y, x, y, x and y]`` (each 0 to 1), and the answers of
    exclusive-or."""
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    P = torch.stack([X.amax(1), X[:, 0], X[:, 1], X.prod(1)], 1)
    return P.T.contiguous(), torch.tensor([0., 1., 1., 0.])


def _xor_taught(scale, steps=2048):
    """One concept of order zero over the four percepts of
    :func:`_xor_percepts`, its own the first (its diagonal), wired by an
    order-zero wiring and taught exclusive-or with the Not at ``scale``,
    its list selected again every 64 steps (the boundary)."""
    P, T = _xor_percepts()
    sigma = SelectedSigma(4, 1, 4)
    sigma.negation.scale = float(scale)
    sigma.enable_stated(hold_pivots=True, draw_negated=True)
    sigma.state_input(0, 0, own=True)
    for inp in (1, 2, 3):
        sigma.state_input(0, inp)
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -5)
    for step in range(steps):
        y = sigma(P, torch.arange(4), [0])[0]
        loss = ((y - T) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 64 == 63:
            # The boundary: a read at zero is let go and proposed again.
            sigma.select_stated(optimizer=optimizer)
    return sigma, sigma(P, torch.arange(4), [0])[0].detach()


def test_exclusive_or_is_learned_at_order_zero_through_the_not():
    """``notScale`` one: from random starts, exclusive-or of x and y, read
    from the percepts x or y, x, y and x and y, is learned by one concept of
    order zero, unseeded, every time: x and y is read by its not-value
    (proposed on that side by the wiring), and every weight is at or above
    zero."""
    for _ in range(4):
        sigma, y = _xor_taught(1.)
        print(dict(y=y.tolist(), reads=sigma.reads(0), weights=sigma.value.tolist()))
        assert float((y - _xor_percepts()[1]).abs().max()) < .1
        assert 3 + 4 in sigma.reads(0) and bool((sigma.value >= 0).all())


def test_with_the_not_off_no_present_thing_lowers_a_concept_and_exclusive_or_is_not_learned():
    """``notScale`` nothing (the Not off, Erasmus): no concept reading is
    below zero, and so a reading with x and y both present is never below
    one with x alone: exclusive-or is not learned."""
    P, T = _xor_percepts()
    sigma, y = _xor_taught(0.)
    print(dict(y=y.tolist(), reads=sigma.reads(0)))
    assert bool((y >= 0).all()) and float(y[3]) >= float(y[2]) - 1e-6
    assert float((y - T).abs().max()) > .25
    # Nothing on a not-value reads anything at nothing.
    sigma.select([0], torch.tensor([[0, 1, 2, 3 + 4]]))
    with torch.no_grad():
        sigma.value[3] = 4.
    assert bool((sigma(P, torch.arange(4), [0]) >= 0).all())


def test_a_not_scale_between_scales_every_not_value():
    """``notScale`` one half: a not-value read at weight w lowers the
    concept by half of what it does at one; exclusive-or is still learned."""
    P, T = _xor_percepts()
    sigma = SelectedSigma(4, 1, 2)
    sigma.select([0], torch.tensor([[1, 3 + 4]]))
    with torch.no_grad():
        sigma.value.copy_(torch.tensor([1., 1.]))
    full = sigma.sums(P, torch.arange(4), [0])[0].detach()
    sigma.negation.scale = .5
    half = sigma.sums(P, torch.arange(4), [0])[0].detach()
    torch.testing.assert_close(full, P[1] - P[3])
    torch.testing.assert_close(half, P[1] - .5 * P[3])
    sigma, y = _xor_taught(.5)
    print(dict(y=y.tolist(), reads=sigma.reads(0), weights=sigma.value.tolist()))
    assert float((y - T).abs().max()) < .1


def test_an_order_zero_concept_reads_presences_by_weights_on_their_values(monkeypatch):
    """Weights .5 on percept p's value and .25 on q's, nothing elsewhere:
    the value is nothing with nothing present and above zero with either
    present, on the for lane, the against lane at nothing; an absent
    percept moves nothing. A percept is never brought to a for less
    against (no :meth:`NotLayer.difference`)."""
    cs = _cs(nS=64, order=2)
    x = _mint_row(cs, 0, 9001)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    sigma = wire_percepts(cs, x, p, q)
    write_place(sigma, x, p, .5)
    write_place(sigma, x, q, .25)

    def refused(*args, **kwargs):
        raise AssertionError('order zero takes no for less against')
    monkeypatch.setattr(NotLayer, 'difference', refused)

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


@pytest.mark.usefixtures('reduced_evidence')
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


@pytest.mark.usefixtures('reduced_evidence')
def test_the_way_back_to_order_zero_is_one_signed_number_for_each_presence(monkeypatch):
    """Concept 1, whose slot holds p (its diagonal, written at one), reads
    q at .5: the way back gives p what the concept is asked and q, held by
    no slot, nothing; one signed number each (no lane). What is asked
    against a concept of order zero (by a weight below zero one order up)
    comes back below zero."""
    import Salience

    def refused(*args, **kwargs):
        raise AssertionError('the way back to order zero takes no Not')
    monkeypatch.setattr(NotLayer, 'difference', refused)
    monkeypatch.setattr(NotLayer, 'exchange', refused)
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
        raise AssertionError('a basic percept is read with no for less against')
    monkeypatch.setattr(NotLayer, 'difference', refused)

    def read(present):
        lanes = torch.zeros(1, 1, 1, 2)
        lanes[0, 0, 0, 0] = present
        return FieldProjection.close(cs, [x], torch.zeros(1, 1, 1, 2), (lanes, torch.tensor([p])))[0, 0, 0]
    present, absent = read(1.), read(0.)
    print(dict(present=present.tolist(), absent=absent.tolist()))
    torch.testing.assert_close(present, torch.tensor([0., float(torch.tanh(torch.tensor(.5)))]))
    assert float(absent.abs().sum()) == 0.


def test_a_checkpoint_keeps_the_tables_the_numbers_and_the_slots():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    store.state(2, 5)
    store.state(4, 7)
    store.select()
    with torch.no_grad():
        store.order_sigma(1).value[:3] = torch.tensor([1., .5, 0.])
    saved = store.orders_state()
    again = ConceptStore(40, 6, blocks=(2, 2, 2))
    again.load_orders_state(saved)
    for one, two in zip(store.orders, again.orders):
        assert torch.equal(one.table, two.table) and torch.equal(one.value, two.value)
        assert torch.equal(one.held, two.held) and torch.equal(one.place_kind, two.place_kind)
    assert torch.equal(store.stated, again.stated) and again._index == store._index
    assert torch.equal(store.owners, again.owners)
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
    # Every row's symbol is made again from the rows, the rungs' and the
    # tied concept's included.
    again.symbol_table.restore(store.symbol_table.state(), again.symbol_rows())
    assert again.symbol_table.made() == store.symbol_table.made() == sorted(rows.values())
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
    with pytest.raises(ValueError, match='predates item 1.35'):
        store.load_orders_state({'orders': {}, 'store': {}, 'wiring': {}, 'steps': 0, 'ready': False})
    sigma = SelectedSigma(4, 2, 2)
    old = dict(value=torch.zeros(8), entry_row=torch.zeros(8, dtype=torch.long), count=torch.tensor(1))
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(old)
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(dict(value=torch.zeros(8)))
    with pytest.raises(ValueError, match='predates item 1.35'):
        sigma.load_state_dict({'wiring.symbols': torch.zeros(1)})
    with pytest.raises(ValueError, match='predates item 1.35'):
        sigma.load_state_dict({'order_zero_wiring.stated': torch.zeros(1)})


@pytest.mark.usefixtures('reduced_evidence')
def test_the_not_gives_the_value_and_the_not_value_and_has_no_parameter():
    """(d) The Not holds no parameter and no buffer. From each thing's value
    it gives the value and the not-value, the value with its sign changed
    times its scale, ``[things, ..., 2]``, an absent thing's both at
    nothing; a symbol's value is its for less against, graded, within -1 to
    1, in one call over every pair."""
    layer = NotLayer(5)
    assert not list(layer.parameters()) and not list(layer.buffers()) and layer.scale == 1.
    pairs = torch.tensor([[.8, .2], [.1, .7], [1., 0.], [0., 1.], [.5, .5]])
    lanes = pairs[:, None, None].expand(5, 3, 4, 2)
    value = layer.difference(lanes)
    assert value.shape == (5, 3, 4)
    torch.testing.assert_close(value[:, 0, 0], torch.tensor([.6, -.6, 1., -1., 0.]))
    assert float(layer.difference(torch.tensor([[2., 0.], [0., 2.]])).abs().max()) == 1.
    torch.testing.assert_close(layer(torch.tensor([.6, 0., .25])), torch.tensor([[.6, -.6], [0., 0.], [.25, -.25]]))
    layer.scale = .5
    torch.testing.assert_close(layer(torch.tensor([.6])), torch.tensor([[.6, -.3]]))
    with pytest.raises(ValueError):
        NotLayer(2, scale=2.)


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


@pytest.mark.usefixtures('reduced_evidence')
def test_a_not_value_at_order_zero_lowers_a_concept_below_nothing():
    """(a) With p's weight at one and .5 on q's not-value (written by
    hand), the concept reads tanh(1) with p alone, less with p and q, and
    tanh(-.5) with q alone, on its against lane: a present inhibiting
    percept takes it below nothing. Taught toward minus one from random
    presences, positive reads stay non-negative (no ``common`` parameter and
    no ``value`` below zero) while the negated read on ``q`` stays below
    nothing."""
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
    write_place(sigma, x, q, .5, negated=True)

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
    for step in range(64):
        optimizer.zero_grad()
        taught = field(torch.rand(len(percepts), 8))
        (taught[..., 0] - taught[..., 1] + 1.).square().sum().backward()
        optimizer.step()
    read = field(torch.rand(len(percepts), 64)).detach()
    print(dict(least_weight=float(sigma.value.min()), least_value=float(read[..., 0].min())))
    assert float(sigma.value.min()) >= 0.
    assert float(sigma.w()[~sigma.place_negated].min()) >= 0.
    assert float(sigma.w()[sigma.place_negated].min()) < 0.
    # Without SelectedSigma.common, positive-only rows never drift below zero.
    taught_rows = torch.tensor(rows[1:])
    assert float(sigma.w().detach().view(sigma.nOutput, sigma.K)[taught_rows].min()) >= 0.
    assert float(read[1:, ..., 1].max()) == 0.
    assert float((read[..., 0] * read[..., 1]).abs().max()) == 0.


def _reader_of_second(cs, first, second):
    """A concept of order one stated on ``first`` (its diagonal, on the
    value) and then on ``second``, so that the second may be read by its
    value or its not-value."""
    B = _mint_row(cs, 1, 9102)
    cs.add_concept_edge(B, first)
    cs.add_concept_edge(B, second)
    return B


@pytest.mark.usefixtures('reduced_evidence')
def test_a_not_value_at_order_one_of_a_present_concept_gives_a_value_below_zero():
    """(b) A of order one reads the column of the order-zero concept x:
    with x's percept present, x is above zero; read by a weight of one on
    its value, A is above zero; by one on its not-value, A is below zero,
    its negative."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p = basic.promote(basic.reserve((7,), ()))
    write_place(wire_percepts(cs, x, p), x, p, 1.)
    A = _reader_of_second(cs, y, x)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[1]
    assert store.column_row(column) == x
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    write_place(sigma, local, column, 1.)
    lanes = _order_zero_lanes(cs, store, [p], [1.], [x, y])
    assert float(lanes[x, 0, 0]) > 0. and float(lanes[x, 0, 1]) == 0.
    plain = _order_one(store, lanes, A)
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    write_place(sigma, local, column, 1., negated=True)
    denied = _order_one(store, lanes, A)
    print(dict(x=lanes[x, 0].tolist(), plain=float(plain), denied=float(denied)))
    assert float(plain) > 0. and float(denied) < 0.
    torch.testing.assert_close(denied, -plain)


def test_an_absent_input_gives_nothing_whatever_its_read():
    """(c) With x's percept absent, x is at nothing, and A, reading x alone
    by a weight of one on its value or on its not-value, is at nothing; at
    order zero, an absent percept read by its not-value gives what a
    percept left out gives."""
    cs, (x, y, A) = _kind()
    store = cs._concept_allocator.layer(0)
    basic = cs.basic_percepts
    p, q = basic.promote(basic.reserve((7,), ())), basic.promote(basic.reserve((8,), ()))
    zero = wire_percepts(cs, x, p, q)
    write_place(zero, x, p, 1.)
    A = _reader_of_second(cs, y, x)
    order, sigma, local = store.sigma_of(A)
    column = store.stated_columns(A)[1]
    with torch.no_grad():
        sigma.value.view(sigma.nOutput, sigma.K)[local] = 0.
    lanes = _order_zero_lanes(cs, store, [p], [0.], [x, y])
    assert float(lanes[x].abs().sum()) == 0.
    for negated in (False, True):
        write_place(sigma, local, column, 1., negated=negated)
        assert float(_order_one(store, lanes, A)) == 0.
    write_place(zero, x, q, .5, negated=True)
    with_q = cs.order_zero_field(torch.tensor([[[[1., 0.]]], [[[0., 0.]]]]), [p, q], torch.tensor([x]))
    without = cs.order_zero_field(torch.tensor([[[[1., 0.]]]]), [p], torch.tensor([x]))
    assert torch.equal(with_q, without)


def test_the_denials_are_exactly_the_not_values_read():
    """(e) :meth:`ConceptStore.denials` gives ``(order, concept, input,
    weight)`` for each entry on a not-value whose weight is above zero, of
    every order and, given it, of the order-zero Sigma, and nothing else;
    every weight it gives is at or above zero."""
    store = ConceptStore(8, 4, blocks=(1, 2, 1))
    store.state(1, 3)
    store.state(1, 4)
    store.state(2, 4)
    store.state(2, 6)
    store.state(3, 5)
    store.state(3, 7)
    zero = SelectedSigma(4, 2, 4)
    zero.select([0, 1], torch.tensor([[0, 1 + 4, 2, 3 + 4], [2 + 4, 1, 3 + 4, -1]]))
    with torch.no_grad():
        zero.value.copy_(torch.tensor([1.5, .25, 0., 1., .5, .75, 0., 0.]))
    write_place(store.order_sigma(1), 0, 4, .75, negated=True)
    write_place(store.order_sigma(2), 0, 7, .5, negated=True)
    expected = [(0, 0, 1, .25), (0, 0, 3, 1.), (0, 1, 2, .5)]
    for order in (1, 2):
        sigma, start = store.order_sigma(order), store.order_start(order)
        W, read = sigma.w(unsigned=True).detach().view(sigma.nOutput, sigma.K), sigma.owner_table()
        negated = sigma.place_negated.view(sigma.nOutput, sigma.K)
        expected += [(order, start + r, int(read[r, k]), float(W[r, k]))
                     for r, k in ((W > 0) & negated).nonzero().tolist()]
    found = store.denials(zero)
    print(found)
    assert found == expected
    assert (1, 1, 4, pytest.approx(.75)) in found and (2, 3, 7, pytest.approx(.5)) in found
    assert all(weight > 0 for *_, weight in found)


def test_selected_sigma_back_presence_and_lanes_finite_grad_at_tiny_weight():
    """Sub-floor squared norms in SelectedSigma.back_presence/back_lanes and Sigma4.back_sums keep finite outputs and grads."""
    from Sigma4 import Sigma4

    sigma = SelectedSigma(4, 4, 2, nonlinear=True)
    sigma.enable_stated()
    sigma.state_input(0, 0, None, own=True)
    place = int((sigma.table[0] >= 0).nonzero()[0].item())

    # Normal & small-start parity: exact 1/w pseudoinverse on back_presence and back_lanes.
    for w, exp in ((0.5, 0.25), (1e-4, float(torch.tanh(torch.tensor(1e-4))))):
        with torch.no_grad():
            sigma.value[place] = w
        sums = torch.zeros(4, 1, 2)
        sums[0, 0, 0] = exp
        torch.testing.assert_close(sigma.back_presence(sums, [0]).reshape(-1), torch.tensor([exp / w]), rtol=1e-3, atol=1e-3)
        cols, vals = sigma.back_lanes(sums[:1], torch.tensor([0]))
        assert cols.tolist() == [0]
        torch.testing.assert_close(vals[0, 0], torch.tensor([exp / w, 0.0]), rtol=1e-3, atol=1e-3)

    # Sub-floor/zero weights must never produce NaN/Inf gradients during back_presence, back_lanes, or Sigma4.back_sums.
    sums = torch.zeros(4, 1, 2)
    sums[0, 0, 0] = 0.25
    for tiny in (1e-10, 1e-12, 1e-20, 0.0):
        sigma.value.grad = None
        with torch.no_grad():
            sigma.value[place] = tiny
        out_p = sigma.back_presence(sums, [0])
        out_p.sum().backward()
        assert torch.isfinite(out_p).all() and torch.isfinite(sigma.value.grad).all()

        sigma.value.grad = None
        _, out_l = sigma.back_lanes(sums[:1], torch.tensor([0]))
        out_l.sum().backward()
        assert torch.isfinite(out_l).all() and torch.isfinite(sigma.value.grad).all()

        sig4 = Sigma4(2, 2)
        with torch.no_grad():
            sig4.weight.zero_()
            sig4.weight[0, 0, 0, 0] = tiny
        out_4 = sig4.back_sums(torch.ones(1, 2, 2))
        out_4.sum().backward()
        assert torch.isfinite(out_4).all() and torch.isfinite(sig4.weight.grad).all()
