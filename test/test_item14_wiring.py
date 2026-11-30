"""The Sigmas by geometry (item 1.4, plan of 2026-11-30, S1 to S4): each
concept above order zero reads a list of at most ``sigmaInputs`` columns
selected from a wiring space (:class:`Layers.WiringSpace`), its stated
columns first, then the nearest of lower orders (:class:`Layers.WiringSelector`);
a kept index keeps its weight, a new one begins anew; the positions are
learned by skip-gram with negative sampling; the way down of a concept is
the pseudoinverse of its row; and a checkpoint keeps the positions, the
tables and the weights."""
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
    (:meth:`Layer.random_start`), and an index dropped leaves nothing."""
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
    assert len(starts) == 1 and float(after[1, 0]) == float(starts[0][0, 0])
    assert sigma.find(1, 4) is None and float(after[1, 2]) == 0.


def test_a_kept_index_keeps_its_optimizer_state():
    sigma = SelectedSigma(16, 1, 2)
    sigma.select([0], torch.tensor([[3, 5]]))
    optimizer = torch.optim.Adam([sigma.value], lr=2 ** -6)
    options = torch.stack((torch.ones(16, 1), -torch.ones(16, 1)), -1)
    sigma(options, torch.arange(16), [0]).sum().backward()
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
    """A concept reading inputs 2 and 5 at .5 and -.25 gives each its sum
    times its weight over the sum of the squares of its weights; a concept
    whose weights are all nothing gives nothing, and an input nothing reads
    takes nothing."""
    sigma = SelectedSigma(8, 2, 2, nonlinear=False)
    sigma.select([0, 1], torch.tensor([[2, 5], [3, -1]]))
    write_place(sigma, 0, 2, .5)
    write_place(sigma, 0, 5, -.25)
    write_place(sigma, 1, 3, 0.)
    a = torch.tensor([[.3], [.7]])
    back = sigma.back_rows(a, [2, 5, 3, 0])
    w = torch.tensor([.5, -.25])
    expected = .3 * w / w.square().sum()
    print(back.flatten().tolist())
    assert torch.allclose(back[:2, 0], expected) and float(back[2:].abs().sum()) == 0.
    # The pseudoinverse undoes the row: reading the inputs given back gives the sum again.
    options = torch.zeros(8, 1, 2)
    options[[2, 5], 0, 0] = back[:2, 0]
    assert torch.allclose(sigma.sums(options, torch.arange(8), [0]), a[:1])


def test_a_full_sigma_reads_every_input_and_its_way_down_is_its_rows_pseudoinverse():
    sigma = SelectedSigma(5, 3, full=True, nonlinear=False)
    assert sigma.nnz == 15 and bool((sigma.weights() != 0).all())
    W = sigma.weights().detach()
    options = torch.randn(5, 2, 2)
    expected = W @ options[..., 0]
    assert torch.allclose(sigma.sums(options, torch.arange(5), torch.arange(3)), expected, atol=1e-6)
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
    """A stated pair is first in the concept's list, its weight drawn as any
    new weight is; the rest of the list is the nearest columns of lower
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
    assert weight != 0. and abs(weight) < 1.
    with pytest.raises(ValueError):
        store.state(x, column)


def test_more_stated_columns_than_the_list_holds_are_refused():
    store = ConceptStore(40, 4, blocks=(1, 3))
    for col in range(store.K):
        store.state(1, col)
    assert store.order_sigma(1).inputs_read(0) == list(range(store.K))
    with pytest.raises(ValueError, match='sigmaInputs'):
        store.state(1, store.K)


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
    options = torch.zeros(store.nInput, 1, 2)
    options[[columns[1], columns[2]], 0, 0] = 1.
    for _ in range(4):
        sigma(options, torch.arange(store.nInput), torch.tensor([[0]]), stream_rows=True)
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
    options = torch.stack((torch.rand(8, 1), torch.zeros(8, 1)), -1)
    sigma(options, torch.arange(8), torch.tensor([[0], [1]]), stream_rows=True).sum().backward()
    assert len(store.wiring._reads) == 1
    concepts, symbols, weights = store.wiring._reads[0]
    assert set(concepts[weights > 0].tolist()) == {1}
    loss = store.wiring_loss()
    assert loss is not None and loss.requires_grad and not store.wiring._reads
    with torch.no_grad():
        sigma(options, torch.arange(8), torch.tensor([[0]]), stream_rows=True)
    assert not store.wiring._reads


def test_a_checkpoint_keeps_the_positions_the_tables_and_the_weights():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    store.state(2, 5)
    store.state(4, 7)
    store.select()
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


def test_an_older_checkpoint_is_refused():
    store = ConceptStore(40, 6, blocks=(2, 2, 2))
    with pytest.raises(ValueError, match='teach the model again'):
        store.load_orders_state({1: dict(value=torch.zeros(4), entry_row=torch.zeros(4, dtype=torch.long))})
    sigma = SelectedSigma(4, 2, full=True)
    old = dict(value=torch.zeros(8), entry_row=torch.zeros(8, dtype=torch.long), count=torch.tensor(1))
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(old)
