"""The store above order zero (item 1.4, part 1 of the build of 2026-11-29):
one sparse LDU Sigma for each order, its inputs the rows of every lower
order. A stated relation admits its entry at zero; a row read at an order
has a concept of its own there, its slot's diagonal, begun at one; and the
way back of an order returns each row from its own concept."""
import torch

import Layers
from Layers import SparseLDULayer, SparseSigmaLDU
from symbol_fixtures import readable
from test_cs_sparse_weights import _cs, _mint_row


def _store(cs):
    return cs._concept_allocator.layer(0)


def _kind():
    """Order zero: ``x`` and ``y``; order one: ``A``, stated to read both."""
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    for part in (x, y):
        cs.add_concept_edge(A, part)
    return cs, (x, y, A)


def _column(cs, reader, row):
    store = _store(cs)
    thing, = cs.things_reading(reader, row)
    return store.column_of_thing(thing)


def test_each_order_above_zero_is_a_sparse_sigma_ldu():
    cs = _cs(nS=64, order=2)
    store = _store(cs)
    caps = cs._order_caps()
    assert not hasattr(Layers, 'ConceptualAttentionLayer')
    assert store._order_of_sigma == [order for order in range(1, len(caps)) if caps[order]]
    for order, sigma in zip(store._order_of_sigma, store.orders):
        assert isinstance(sigma, SparseSigmaLDU)
        assert sigma.nOutput == caps[order] and sigma.nInput == store.nInput
        assert store.order_start(order) == cs.order_slice(order)[0]
        # Preallocated: the entries' room is made with the Sigma.
        assert sigma.capacity >= int(store.nInput) + sigma.nOutput


def test_a_stated_relation_admits_its_entry_at_zero():
    cs, (x, y, A) = _kind()
    store = _store(cs)
    _, sigma, local = store.sigma_of(A)
    for part in (x, y):
        entry = sigma.find(local, _column(cs, A, part))
        assert entry is not None and sigma._kind_of(entry) != SparseLDULayer.DIAGONAL
        assert float(sigma.w()[entry]) == 0.
        assert float(store.values[store._index[(A, _column(cs, A, part))]]) == 0.


def test_a_row_read_at_an_order_has_its_own_concept_there_at_one():
    cs, (x, y, A) = _kind()
    store = _store(cs)
    start, end = cs.order_slice(1)
    owners = []
    for part in (x, y):
        column = _column(cs, A, part)
        own = store.owner_of_column(1, column)
        assert own is not None and start <= own < end and own != A
        _, sigma, local = store.sigma_of(own)
        entry = sigma.find(local, column)
        assert sigma._kind_of(entry) == SparseLDULayer.DIAGONAL
        assert float(sigma.w()[entry]) == 1.
        assert cs.concept_id_at_row(own) is not None
        owners.append(own)
    # A second kind reading x makes no second concept of x's own.
    B = _mint_row(cs, 1, 9102)
    cs.add_concept_edge(B, x)
    assert store.owner_of_column(1, _column(cs, A, x)) == owners[0]
    assert sum(1 for key in cs._concept_allocator.owned if key[0] == 1) == 2


def test_back_rows_at_an_order_above_zero_returns_each_row_from_its_own_concept():
    cs, (x, y, A) = _kind()
    store = _store(cs)
    columns = [_column(cs, A, part) for part in (x, y)]
    _, sigma, local = store.sigma_of(A)
    # A learned link changes nothing on the way back: x is returned from
    # its own concept, the link's share undone.
    with torch.no_grad():
        sigma.set_w(sigma.find(local, columns[0]), .5)
    rows = torch.tensor([.75, .25])
    sums = torch.zeros(sigma.nOutput)
    for column, value in zip(columns, rows):
        _, _, own = store.sigma_of(store.owner_of_column(1, column))
        sums[own] += value
    sums[local] += .5 * rows[0]
    back = sigma.back_rows(sums[:, None], columns)[:, 0]
    print(dict(back=back.tolist()))
    torch.testing.assert_close(back, rows)
