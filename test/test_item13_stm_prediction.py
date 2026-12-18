"""Binding from STM conditions only the order-zero symbol forecast."""
from types import SimpleNamespace

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from OperatorStores import BINARY
from SymbolField import SymbolField, _anticipate_core


def test_plain_mlp_symbol_field_anticipates_and_compiles_fullgraph():
    from test_basicmodel import _populate_test_config
    import torch._dynamo
    _populate_test_config()
    from test_one_attention import opened
    # A Sigma/Pi predictor starts with one forecast for every context.
    owner = opened(SymbolExpectation(4, 4, 4, hidden_dim=16))
    owner.set_symbol_bank(torch.eye(4), orders=torch.tensor([0, 0, 1, 1]))
    # Two symbols at each order: an entry's order is read from its seat.
    tree = Tree.empty(2, 4, 4, percepts=1, order_caps=(2, 2))
    rows = torch.ones(2, dtype=torch.bool)
    for seats in ([0, 1], [2, 3]):
        tree, _ = Tree.deposit(tree, torch.eye(4)[seats], rows, row=torch.tensor(seats))
    occ = tree[Tree.BUFFER].ne(0).any(-1).float()
    lanes = torch.stack((occ, occ * 0.25), -1)
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    field.source_lanes = lanes
    field.anticipate(tree)
    logits = field.pending[1]
    assert (logits[0] - logits[1]).abs().max() > 1e-6
    logits.sum().backward()
    predictor = owner.word_predictor
    if predictor.use_sigma_pi:
        # Both stacks, the context's from its input stage.
        for stack in (predictor.context.stages[0], predictor.local):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in stack.parameters())
    else:
        assert predictor.context[0].weight.grad.abs().sum() > 0
        assert predictor.local.weight.grad.abs().sum() > 0

    compiled = torch.compile(_anticipate_core, backend="eager", fullgraph=True)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    with torch.no_grad():
        e_out = _anticipate_core(owner, lanes, tree[Tree.BUFFER], Tree.orders(tree), tree[Tree.ROWS])
        c_out = compiled(owner, lanes, tree[Tree.BUFFER], Tree.orders(tree), tree[Tree.ROWS])
    assert not dict(torch._dynamo.utils.counters.get('graph_break', {}))
    for e_t, c_t in zip(e_out, c_out):
        torch.testing.assert_close(c_t, e_t)


def test_geometric_part_and_whole_restrict_the_first_operands_domain():
    from Extension import ConceptSet, Context
    from Language import PartLayer, WholeLayer
    from symbol_fixtures import readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    owner = _cs(nS=64, order=2)
    bulb, spare, lamp, lantern = [_mint_row(owner, order, cid) for order, cid in
                                  ((0, 9101), (0, 9102), (1, 9201), (1, 9202))]
    readable(owner, bulb, spare, lamp, lantern)
    weigh(owner, owner.add_concept_edge(lamp, bulb), 1.)
    weigh(owner, owner.add_concept_edge(lantern, spare), 1.)
    weigh(owner, owner.add_concept_edge(lamp, spare), 0.)
    weigh(owner, owner.add_concept_edge(lantern, bulb), 0.)
    context = Context(owner=owner)
    bulbs = ConceptSet(torch.tensor([9101, 9102]), torch.tensor([[.5, .1], [.7, 0.]], requires_grad=True))
    lamps = ConceptSet(torch.tensor([9201, 9202]), torch.tensor([[1., 0.], [0., 0.]]))
    part = PartLayer().compose_extend(bulbs, lamps, context=context)
    torch.testing.assert_close(part.ids, bulbs.ids)
    torch.testing.assert_close(part.values, torch.tensor([[.5, .1], [0., 0.]]))
    part.values[0, 0].backward()
    assert bulbs.values.grad[0, 0] == 1
    bulb_alone = ConceptSet(bulbs.ids[:1], bulbs.values[:1].detach())
    candidates = ConceptSet(lamps.ids, torch.tensor([[1., 0.], [1., 0.]]))
    whole = WholeLayer().compose_extend(candidates, bulb_alone, context=context)
    torch.testing.assert_close(whole.ids, candidates.ids)
    assert 0 < whole.values[0, 0] <= .5 and whole.values[1, 0] == 0
    _, witness = PartLayer().generate_extend(part, bulbs, lamps, context=context)
    assert witness.values[0, 0] > 0 and witness.values[1, 0] == 0


def test_ownerless_part_and_whole_keep_the_candidate_domain_with_unknown_evidence():
    from Extension import ConceptSet
    from Language import PartLayer, WholeLayer
    left = ConceptSet(torch.tensor([2]), torch.tensor([[.8, .1]]))
    right = ConceptSet(torch.tensor([3]), torch.tensor([[.4, .2]]))
    for operator in (PartLayer(), WholeLayer()):
        result = operator.compose_extend(left, right)
        first, second = operator.generate_extend(result, left, right)
        for field, domain in ((result, left), (first, left), (second, right)):
            assert field.missing and torch.equal(field.ids, domain.ids)
            assert torch.equal(field.values, torch.zeros_like(domain.values))


def test_unnamed_point_is_refined_at_its_order_before_it_descends(monkeypatch):
    from Extension import ConceptSet, Context
    from FieldProjection import at_order
    from Language import PartLayer
    from symbol_fixtures import readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    space = _cs(nS=64, order=2)
    member, kind = [_mint_row(space, order, cid) for order, cid in ((0, 901), (1, 902))]
    readable(space, member, kind)
    weigh(space, space.add_concept_edge(kind, member), 1.)
    keys = torch.zeros(space.nVectors, 2)
    keys[member, 0] = keys[kind, 1] = 1.
    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', lambda rows: keys[rows])
    point = torch.tensor([.2, .7], requires_grad=True)
    native = at_order(space, point, order=1)
    region = ConceptSet(native.concept_ids, native.evidence[:, 0, 0])
    candidate = ConceptSet(torch.tensor([901]), torch.tensor([[1., 0.]]))
    assert region.aligned(candidate.ids).sum() == 0
    result = PartLayer().compose_extend(candidate, region, context=Context(owner=space))
    torch.testing.assert_close(result.values, torch.tensor([[.7, 0.]]))
    result.values.sum().backward()
    assert point.grad[1] > 0


def test_book_relations_return_their_witness_fields():
    from Extension import ConceptSet, Context
    from Language import GRAMMAR_LAYER_CLASSES
    from symbol_fixtures import readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row
    from WhereRegistry import WhereRegistry
    owner = _cs(nS=64, order=2)
    atoms = [_mint_row(owner, 0, n) for n in (101, 102, 103)]
    kinds = [_mint_row(owner, 1, n) for n in (201, 202)]
    readable(owner, *atoms, *kinds)
    for kind, weights in zip(kinds, ((1., 1., 0.), (0., 1., 1.))):
        for atom, weight in zip(atoms, weights):
            weigh(owner, owner.add_concept_edge(kind, atom), weight)

    def leaf(n):
        return ConceptSet(torch.tensor([n]), torch.tensor([[1., 0.]]))

    def witnesses(name, x, y):
        result = GRAMMAR_LAYER_CLASSES[name]().compose_extend(leaf(x), leaf(y), context=Context(owner=owner))
        return set(result.ids[result.values[:, 0] > 0].tolist())

    assert witnesses('overlap', 201, 202) == {102}
    assert witnesses('overlap', 101, 101) == {101}
    assert not witnesses('overlap', 101, 102)
    assert witnesses('underlap', 101, 102) == {201}
    assert not witnesses('underlap', 101, 103)
    assert witnesses('complement', 101, 201) == {102}
    assert not witnesses('complement', 201, 201)
    assert not witnesses('complement', 103, 201)
    both = ConceptSet(torch.tensor([101]), torch.ones(1, 2))
    residual = GRAMMAR_LAYER_CLASSES['complement']().compose_extend(both, leaf(201), context=Context(owner=owner))
    torch.testing.assert_close(residual.aligned(both.ids), both.values)
    assert witnesses('connected', 201, 202) == {102}
    registry = WhereRegistry([('image', (4, 4))])
    owner.where_registry = registry
    from BasicPercepts import PlaceRows
    places = PlaceRows(16)
    for number, (cell, atom) in enumerate(zip((0, 1, 5), atoms)):
        wires = registry.encode('image', torch.tensor(cell))
        places.append(number, wires, 1 - wires)
        owner._concept_allocator.brought[number] = atom
    object.__setattr__(owner, '_basic_percepts', SimpleNamespace(place_rows=places))
    assert witnesses('connected', 101, 102) == {101, 102}
    assert witnesses('connected', 102, 101) == {101, 102}
    assert not witnesses('connected', 101, 103)  # corner only


def test_noun_opening_after_clearing_stm_distinguishes_potential_from_evidence():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    keys = torch.eye(4)
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    owner.set_symbol_bank(keys)
    field = SymbolField(owner, strength=0., epsilon=1e-6, saturation='clip')
    tree = Tree.empty(1, 6, 4, percepts=1)
    active = torch.ones(1, dtype=torch.bool)
    tree, _ = Tree.deposit(tree, keys[:1], active, order=0)
    empty = Tree.clear(tree, torch.ones_like(tree[Tree.ROWS], dtype=torch.bool))
    field.anticipate(empty)
    field.everything()
    read = field.read()
    assert not read.observed.any()
    torch.testing.assert_close(read.gains(keys[None]), torch.ones(1, 4))
    field.nothing()
    read = field.read()
    assert not read.expected.any() and not read.gains(keys[None]).any()
    assert not read.gains(torch.full((1, 1, 4), .37)).any()
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending'], _operation_symbols=torch.tensor([8])))
    field.anticipate(tree, language=language)
    assert not field.pending[1].sigmoid().any()
    field.arrive(tree, active)
    assert not field.reports[-1]['content'].any() and not field.loss().any()
    field.from_percepts()
    field.anticipate(empty, language=language)
    lanes = torch.tensor([[.25, .65]])
    read = field.read(incoming_ids=owner._bank_addresses[:1], incoming_lanes=lanes,
                      incoming_rows=active)
    torch.testing.assert_close(read.gains(keys[None]), torch.tensor([[.65, 0., 0., 0.]]))
    torch.testing.assert_close(read.observed[0, 0], lanes[0])
    field.everything()
    torch.testing.assert_close(field.read().gains(keys[None]), torch.ones(1, 4))


def test_internal_identity_compares_all_represented_parts_in_both_directions():
    from Extension import ConceptSet, Context
    from Language import GRAMMAR_LAYER_CLASSES
    from symbol_fixtures import readable, weigh
    from test_cs_sparse_weights import _cs, _mint_row

    owner = _cs(nS=64, order=2)
    atoms = [_mint_row(owner, 0, cid) for cid in (101, 102)]
    kinds = [_mint_row(owner, 1, cid) for cid in (201, 202, 203)]
    readable(owner, *atoms, *kinds)
    for kind, weights in zip(kinds, ((1., 1.), (1., 1.), (1., 0.)), strict=True):
        for atom, weight in zip(atoms, weights, strict=True):
            weigh(owner, owner.add_concept_edge(kind, atom), weight)

    op = GRAMMAR_LAYER_CLASSES['internalIdentity']()
    context = Context(owner=owner)
    def leaf(cid, lanes=(1., 0.)):
        return ConceptSet(torch.tensor([cid]), torch.tensor([lanes]))
    def compare(left, right):
        return op.compose_extend(left, right, context=context)

    left, twin, subset = map(leaf, (201, 202, 203))
    identical = compare(left, twin)
    torch.testing.assert_close(identical.ids, torch.tensor([201, 202]))
    torch.testing.assert_close(identical.values, torch.tensor([[1., 0.], [1., 0.]]))
    partial = compare(left, subset)
    assert (partial.values[:, 1] > 0).all() and (partial.values[:, 0] < 1).all()
    torch.testing.assert_close(partial.values, compare(subset, left).values)
    torch.testing.assert_close(compare(leaf(101), leaf(102)).values,
                               torch.tensor([[0., 1.], [0., 1.]]))
    torch.testing.assert_close(compare(leaf(101), leaf(101, (1., 1.))).values,
                               torch.tensor([[0., 1.]]))
    assert not compare(left, twin.withheld()).values.any()
    assert op.compose_extend(left, twin).missing
    first, second = op.generate_extend(identical, left, twin, context=context)
    assert first is left and second is twin
