"""A scalar Pi product may combine contrary lanes of different concepts."""
import torch
from Symbols import SymbolTable


def test_a_mixed_product_and_its_inverse_survive_restore():
    table = SymbolTable(2)
    table.principal(0, 40)
    table.principal(1, 41)
    table.weigh(1, 40, .5, lanes=(1, 0))
    inputs = .1 + torch.rand(2, 3, 2, dtype=torch.float64) * .8
    for _ in range(2):
        result = table.read(inputs, (40, 41))
        torch.testing.assert_close(result[1], inputs[1] * inputs[0].flip(-1).sqrt())
        torch.testing.assert_close(table.back(result, (40, 41)), inputs)
        saved = table.state()
        table = SymbolTable(2)
        table.restore(saved, {0: 40, 1: 41})


def test_dense_and_seated_fields_read_the_same_mixed_symbol():
    from Layers import thing_lanes
    from test_item17_symbols import _small_space, weigh

    owner, store, ids, rows = _small_space()
    _, cats, dogs, green, _ = rows
    store.symbol_table.weigh(cats, ids[2], 1., lanes=(1, 0))
    weigh(owner, owner.add_concept_edge(green, cats), 1.)
    field = torch.zeros(store.nOutput, 1, 2)
    field[cats, 0, 0] = .8
    field[dogs, 0, 1] = .5
    expected = torch.tensor([[.4, 0.]])
    torch.testing.assert_close(store.column_lanes(field)[cats], expected)
    seats = [cats, dogs, green]
    view = store.bind(seats)
    at = view._things.index(('sym', cats))
    torch.testing.assert_close(thing_lanes(view, field[seats])[at], expected)
