"""Implicit growth: the cone of a symbol (rule 72); sigma-pi section 21 and
a certificate of the cone."""
import pytest
import torch


def coded(owner, order, code):
    """A concept of ``order`` whose conceptual code is ``code``."""
    cid = owner.new_concept(order=order)
    row = owner._concept_row_of(cid)
    with torch.no_grad():
        owner.similarity_codebook.W[row].zero_()
        owner.similarity_codebook.W[row, :len(code)] = torch.tensor(code, dtype=owner.similarity_codebook.W.dtype)
    return cid


def test_the_cone_holds_what_is_used_alike_and_keeps_out_what_is_not():
    """Two concepts used alike (a name and a description of one thing) share
    coordinates; the symbol of the name, whose Pi covers the description,
    is the cone over what they share. A member's variation takes a coordinate's weight to nothing; a
    third concept used alike falls in the cone; one used otherwise does not;
    one that holds the cone and what a nearest neighbour adds is against."""
    from test_orders_learned import equality_fixture
    owner, _, alloc = equality_fixture()
    #            shared       varies  other     added
    name = coded(owner, 0, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    description = coded(owner, 0, [1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    third = coded(owner, 0, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    otherwise = coded(owner, 0, [0, 0, 0, 1, 0, 0, 1, 1, 0, 0])
    holder = coded(owner, 0, [1, 1, 1, 1, 0, 0, 0, 0, 1, 1])
    table = alloc.symbol_table()
    symbol = table.of(name)
    table.admit(symbol, description, 1.)
    weights, against = table.cone(owner, symbol)
    print(dict(weights=weights[:10].tolist(), against=against[:10].tolist()))
    # The coordinates the two vary on have no weight.
    assert float(weights[4]) == 0. and float(weights[5]) == 0.
    assert bool((weights[:4] == 1.).all())
    # Used alike: in the cone; used otherwise: out.
    assert table.holds(owner, symbol, third)
    assert not table.holds(owner, symbol, otherwise)
    # What the nearest neighbours add is the against side.
    assert float(against[8]) > 0 and float(against[9]) > 0
    assert not table.holds(owner, symbol, holder)
    # Of the symbols whose Pi covers a concept, the cone of the two holds
    # the third and none holds the one used otherwise.
    covering = [s for s in table.made() if len(table.members(s)) > 1]
    assert [s for s in covering if table.holds(owner, s, third)] == [symbol]
    assert not [s for s in covering if table.holds(owner, s, otherwise)]
    # A concept of another order is never tested against the cone.
    higher = coded(owner, 1, [1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert not table.holds(owner, symbol, higher)
    # Nothing moved: the codes are as written.
    assert float(owner.similarity_codebook.W[owner._concept_row_of(third), :4].sum()) == 4.


def test_the_cone_reads_one_meaning_never_a_join():
    """A join of two unrelated meanings can cover a cone that neither is in:
    the cone reads one code at a time, so neither falls in it."""
    from SymbolCone import for_side, read
    members = torch.tensor([[1., 1., 0., 0.], [1., 1., 0., .5]])
    weights = for_side(members)
    left, right = torch.tensor([1., 0., 0., 0.]), torch.tensor([0., 1., 0., 0.])
    joined = torch.maximum(left, right)
    lanes = read(weights, torch.zeros(4), torch.stack((left, right, joined)))
    print(dict(left=lanes[0].tolist(), right=lanes[1].tolist(), join=lanes[2].tolist()))
    assert float(lanes[0, 0]) == 0. and float(lanes[1, 0]) == 0.
    assert float(lanes[2, 0]) == 1.
