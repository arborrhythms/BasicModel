"""A scalar Pi product may combine contrary lanes of different concepts."""
import torch
from Symbols import SymbolTable


def test_a_mixed_product_and_its_inverse_survive_restore():
    table = SymbolTable(2)
    table.principal(0, 40)
    table.principal(1, 41)
    table.admit(1, 40, .5, lanes=(1, 0))
    inputs = .1 + torch.rand(2, 3, 2, dtype=torch.float64) * .8
    for _ in range(2):
        result = table.read(inputs, (40, 41))
        torch.testing.assert_close(result[1], inputs[1] * inputs[0].flip(-1).sqrt())
        torch.testing.assert_close(table.back(result, (40, 41)), inputs)
        saved = table.state()
        table = SymbolTable(2)
        table.restore(saved, {0: 40, 1: 41})


def unit_edge(owner, store, reader, member):
    """Construct the single nonzero Sigma edge whose product the checks measure."""
    from test_item17_symbols import weigh
    position = owner.add_concept_edge(reader, member)
    from symbol_fixtures import only_stated
    only_stated(store, reader)
    weigh(owner, position, 1.)
    return position


def test_dense_and_seated_fields_read_the_same_mixed_symbol():
    from Layers import thing_lanes
    from test_item17_symbols import _small_space

    owner, store, ids, rows = _small_space()
    _, cats, dogs, green, _ = rows
    store.symbol_table.admit(cats, ids[2], 1., lanes=(1, 0))
    unit_edge(owner, store, green, cats)
    field = torch.zeros(store.nOutput, 1, 2)
    field[cats, 0, 0] = .8
    field[dogs, 0, 1] = .5
    expected = torch.tensor([[.4, 0.]])
    torch.testing.assert_close(store.column_lanes(field)[cats], expected)
    seats = [cats, dogs, green]
    view = store.bind(seats)
    at = view._things.index(('sym', cats))
    torch.testing.assert_close(thing_lanes(view, field[seats])[at], expected)
    from FieldProjection import close
    closed = close(owner, seats, field[seats, :, None])
    torch.testing.assert_close(closed[2, :, 0], expected.tanh())


def _square(blocks=(16, 16, 8, 4)):
    """A square store: rows of orders 0 to 3, each with its symbol."""
    from Layers import ConceptStore
    return ConceptStore.square(sum(blocks), blocks=blocks)


def _concept(store, order, name):
    """A row of ``order`` holding concept ``name``, with its symbol."""
    row = store._allocate(('concept', name), order)
    store.symbol_table.principal(row, name)
    return row


def test_a_ladder_passes_its_lanes_in_a_store_with_a_mixed_symbol():
    from Layers import thing_lanes
    store = _square()
    member = _concept(store, 0, 100)
    other = _concept(store, 0, 101)
    reader = _concept(store, 2, 200)
    store.symbol_table.admit(other, 100, .5, lanes=(1, 0))
    store.state(reader, store.column_of_row(member))
    rung = store.ladder_rows_of(member)[1]
    field = torch.rand(store.nOutput, 2, 2)
    seats = [member, rung, reader]
    view = store.bind(seats)
    expected = field[rung]
    torch.testing.assert_close(store.column_lanes(field)[rung], expected)
    torch.testing.assert_close(thing_lanes(view, field[seats])[view._things.index(('sym', rung))], expected)


def test_reverse_attribution_uses_the_lane_read_by_each_product():
    from Layers import observed_case_closure, seat_lanes, sigma_transpose
    from test_item17_symbols import _small_space

    owner, store, ids, rows = _small_space()
    _, cats, dogs, green, _ = rows
    unit_edge(owner, store, green, cats)
    seats = [cats, dogs, green]
    request = torch.tensor([[[0., 0.]], [[0., 0.]], [[.7, .2]]])
    for route, expected in [((1, 0), [.2, .7]), ((1, 1), [0., .7])]:
        store.symbol_table.admit(cats, ids[2], 1., lanes=route)
        view = store.bind(seats)
        observed = torch.ones(len(view._things) + 1, 1, 2)
        demanded = sigma_transpose(view, request, observed=observed, start=2, end=3)
        attributed = seat_lanes(view, demanded, len(seats))
        torch.testing.assert_close(attributed[1, 0], torch.tensor(expected))
        torch.testing.assert_close(attributed[0], request[2])
        inferred = observed_case_closure(view, request[:, :, None], observed,
                                         torch.tensor([False, False, True]))
        torch.testing.assert_close(inferred[:2, :, 0], attributed[:2])


def test_forecast_follows_each_learned_lane_in_both_directions():
    from ConceptSpread import spread, stage_values
    from test_item17_symbols import _small_space

    owner, store, ids, rows = _small_space()
    _, cats, dogs, green, _ = rows
    position = unit_edge(owner, store, green, cats)
    sigma, place = store.entry_place(position)
    observed = torch.zeros(owner.nVectors, 1, 2)
    observed[cats, 0, 1] = .7

    def target():
        return spread(owner, observed)[0][green, 0]

    torch.testing.assert_close(target(), torch.tensor([0., .7]))
    with torch.no_grad():
        sigma.contrary[place, 0] = 3.
    torch.testing.assert_close(target(), torch.tensor([.7, 0.]))
    store.symbol_table.admit(cats, ids[2], .5, lanes=(1, 1))
    observed.zero_()
    observed[green, 0, 0] = .8
    down, graph = spread(owner, observed)
    assert down[dogs, 0, 0] == 0 and down[dogs, 0, 1] > 0
    observed.zero_()
    observed[cats, 0] = torch.tensor([.6, .2])
    observed[dogs, 0] = torch.tensor([.1, .25])
    stage = stage_values(owner, observed, structure_=graph)
    torch.testing.assert_close(stage['symbols'][0, 0], torch.tensor([.3, .1]))
