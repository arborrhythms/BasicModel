"""Binding from STM conditions only the order-zero symbol forecast."""
from types import SimpleNamespace

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from OperatorStores import OperatorStores, BINARY
from SymbolField import SymbolField


def test_bound_roles_drive_forecast_even_with_identical_pooled_field(monkeypatch):
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        owner = SymbolExpectation(4, 4, 4, hidden_dim=16)
    owner.set_symbol_bank(torch.eye(4), orders=torch.tensor([0, 0, 1, 1]))
    speech = SimpleNamespace(operations=['change'], _operation_symbols=torch.tensor([9]))
    language = SimpleNamespace(parts_of_speech=speech)
    tree = Tree.empty(4, 4, 4, percepts=1)
    rows = torch.ones(4, dtype=torch.bool)
    # All streams observe both lamps and both processes. Apply the ordinary
    # binary writer to the most recent subject and VP of each stream.
    stimuli = torch.tensor([[1, 3, 0, 2], [1, 2, 0, 3], [0, 3, 1, 2], [0, 2, 1, 3]])
    for value in torch.eye(4)[stimuli].unbind(1):
        tree, _ = Tree.deposit(tree, value, rows, order=0)
    stores = OperatorStores()
    stores.open(tree)
    stores.write(torch.ones(4, 4), BINARY, present=rows, operator=torch.full((4,), 9))
    tree = list(stores.close())
    root = Tree.at(tree)
    predictor = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    predictor.anticipate(tree)
    neutral = predictor.pending[1].detach()
    predictor.anticipate(tree, language=language)
    logits = predictor.pending[1]
    torch.testing.assert_close(neutral, neutral[:1].expand_as(neutral))
    torch.testing.assert_close(logits[:, 2:], neutral[:, 2:])
    for swap in (1, 2):
        assert (logits[0, :2] - logits[swap, :2]).abs().max() > 1e-6
    # Release the VP cue after its own round. Keeping its selected units is
    # sufficient to forecast from the noun, and a later noun still matters.
    focus = predictor.focus_process(tree, language)
    subject, verb = tree[Tree.CHILDREN][torch.arange(len(root)), root].unbind(-1)
    released = list(tree)
    released[Tree.BUFFER] = tree[Tree.BUFFER].clone()
    released[Tree.BUFFER][torch.arange(len(root)), verb] = 0.
    predictor.process_state = focus
    with monkeypatch.context() as patch:
        def duplicate(_):
            raise AssertionError('reading an unchanged focus projected the verb twice')
        patch.setattr(owner.word_predictor, 'illuminate', duplicate)
        predictor.anticipate(released, language=language)
    torch.testing.assert_close(predictor.pending[1][:, :2], logits[:, :2])
    released[Tree.BUFFER][torch.arange(len(root)), subject] = torch.eye(4)[1]
    predictor.anticipate(released, language=language)
    assert (predictor.pending[1][0, :2] - logits[0, :2]).abs().max() > 1e-6
    logits[:, :2].sum().backward()
    assert owner.word_predictor.context[0].weight.grad.abs().sum() > 0
    # A rewrite can reuse the same addresses. Refresh just the written stream.
    written = torch.arange(len(root)) == 0
    updated = predictor.focus_process(released, language, previous=focus, written=written)
    fresh = predictor.focus_process(released, language)
    torch.testing.assert_close(updated.units[0], fresh.units[0])
    torch.testing.assert_close(updated.units[1:], focus.units[1:])
    # Losing an operand reverts only that stream to its ordinary forecast.
    tree[Tree.CHILDREN][0, root[0], 0] = -1
    predictor.anticipate(tree, language=language)
    torch.testing.assert_close(predictor.pending[1][0], neutral[0])
    torch.testing.assert_close(predictor.pending[1][1:], logits[1:])


def test_learned_lamp_change_reads_the_bound_noun_after_the_verb(monkeypatch):
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(6, 6, 6, hidden_dim=24)
    # Include the verb keys, so clearing the gate will expose any leak
    # from the still-recognizable verb through the ordinary symbol bank.
    owner.set_symbol_bank(torch.eye(6))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['change'], _operation_symbols=torch.tensor([9])))

    def examples(bindings, levels):
        rows = [(verb, lamp, level) for verb, lamp in bindings for level in levels]
        verbs, lamps, before = map(torch.tensor, zip(*rows))
        noun = torch.zeros(len(rows), 6)
        noun[:, 0], noun[:, 1], noun[:, 2], noun[:, 3] = before, 1 - before, lamps, 1.
        cue = torch.eye(6)[4 + verbs]
        active = torch.ones(len(rows), dtype=torch.bool)
        tree = Tree.empty(len(rows), 4, 6, percepts=1)
        for word in (noun, cue):
            tree, _ = Tree.deposit(tree, word, active, order=0)
        stores = OperatorStores()
        stores.open(tree)
        stores.write(torch.zeros_like(noun), BINARY, present=active, operator=torch.full((len(rows),), 9))
        after = before + .2 - .4 * verbs
        targets = torch.stack((after, lamps), -1)
        return stores.close(), torch.stack((targets, 1 - targets), -1)

    def predict(tree):
        field.anticipate(tree, language=language)
        return field.pending[1][:, :2].sigmoid()

    train, observed = examples([(0, .25), (0, .5), (0, .75), (1, .25), (1, .75)], [.3, .5, .7])
    held, expected = examples([(1, .5), (0, .5)], [.35, .45, .65])
    optimizer = torch.optim.Adam(owner.parameters(), lr=.01)
    for _ in range(450):
        optimizer.zero_grad()
        (predict(train) - observed).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        result = predict(held)
        field.process_state = field.focus_process(held, language)
        released = list(held)
        released[Tree.BUFFER] = held[Tree.BUFFER].clone()
        streams = torch.arange(len(result))
        released[Tree.BUFFER][streams, field.process_state.verb] = 0.
        torch.testing.assert_close(predict(released), result)
        field.process_state = ()
        assert (result - expected).abs().mean((0, 2)).max() < .05
        assert (result[3:, 0, 0] - result[:3, 0, 0]).mean() > .3
        for constant in (0., 1.):
            monkeypatch.setattr(owner.word_predictor, 'illuminate',
                                lambda verb: verb.new_full((len(verb), 24), constant))
            fixed = predict(held)
            torch.testing.assert_close(fixed[3:], fixed[:3])


def test_pending_gate_survives_operand_arrival_and_phrase_closure():
    from OperatorStores import UNARY
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    owner.set_symbol_bank(torch.eye(4))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending', 'compound'], _operation_symbols=torch.tensor([9, 10])))
    active = torch.tensor([True])
    tree = Tree.empty(1, 5, 4, percepts=1)
    tree, _ = Tree.deposit(tree, torch.eye(4)[:1], active, order=0)
    stores = OperatorStores()
    stores.open(tree)
    stores.write(torch.eye(4)[:1], UNARY, present=active, operator=torch.tensor([9]), arity=1)
    tree = stores.close()
    opening = field.focus_process(tree, language)
    assert not opening.bound.any() and opening.root.item() >= 0
    tree, _ = Tree.deposit(tree, torch.eye(4)[1:2], active, order=0)
    # The slot can release the presented word. Only the earlier gate survives.
    tree[Tree.BUFFER][0, opening.verb.item()] = 0
    binding = field.focus_process(tree, language, previous=opening, written=active)
    assert binding.bound.all() and binding.addressed.all()
    assert binding.units is opening.units
    stores.open(tree)
    stores.write(torch.zeros(1, 4), BINARY, present=active, operator=torch.tensor([10]))
    kept = field.focus_process(stores.close(), language, previous=binding, written=active)
    assert kept.bound.all() and kept.units is opening.units
    torch.testing.assert_close(kept.subject, binding.subject)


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


def test_pending_predictor_uses_both_lanes_of_a_reduced_stm_operand(monkeypatch):
    from OperatorStores import UNARY
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    owner.set_symbol_bank(torch.eye(4), orders=torch.tensor([0, 1, 0, 0]))
    predictor = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending', 'union', 'intersection'], _operation_symbols=torch.tensor([8, 9, 10])))
    active = torch.tensor([True, True])
    tree = Tree.empty(2, 8, 4, percepts=1)
    stores = OperatorStores()

    def write(tree, kind, symbol):
        stores.open(tree)
        stores.write(torch.zeros(2, 4), kind, present=active, operator=symbol)
        return stores.close()

    tree, _ = Tree.deposit(tree, torch.eye(4)[2].expand(2, -1), active, order=0)
    tree = write(tree, UNARY, torch.tensor([8, 8]))
    opening = predictor.focus_process(tree, language)
    prior = opening
    slots = []
    for key in (0, 1):
        tree, slot = Tree.deposit(tree, torch.eye(4)[key].expand(2, -1), active, order=key)
        slots.append(slot)
        prior = predictor.focus_process(tree, language, previous=prior, written=active)
        assert prior.units is opening.units
    tree = write(tree, BINARY, torch.tensor([9, 10]))
    predictor.process_state = prior
    sample = torch.arange(2)
    lanes = tree[Tree.BUFFER].new_zeros(*tree[Tree.BUFFER].shape[:2], 2)
    lanes[sample, slots[0]] = torch.tensor([.8, .2])
    lanes[sample, slots[1]] = torch.tensor([.6, .4])
    predictor.source_lanes = lanes
    from SymbolField import reduced_operand
    application = predictor.focus_process(tree, language, previous=prior)
    compiled = torch.compile(reduced_operand, backend="eager", fullgraph=True)
    kept, values, seats = compiled(owner, tree, language, application, lanes)
    assert kept.all() and seats[0, :2].all()
    torch.testing.assert_close(values[:, :2], torch.tensor([[[.8, 0.], [.6, 0.]],
                                                           [[0., .2], [0., .4]]]))
    seen = []
    def capture(module, args):
        seen.append(args[2].clone())
    with owner.word_predictor.register_forward_pre_hook(capture):
        predictor.anticipate(tree, language=language)
    torch.testing.assert_close(seen[0][:, :2], torch.tensor([[[.8, 0.], [.6, 0.]],
                                                            [[0., .2], [0., .4]]]))
    assert not seen[0][:, 2:].any()
    with torch.no_grad():
        owner.word_predictor.participant_update.fill_(1.)
        kept = predictor.focus_process(tree, language, previous=prior)
        predictor.anticipate(tree, language=language, application=kept._replace(units=torch.zeros_like(kept.units)))
        dark = predictor.pending[1]
        predictor.anticipate(tree, language=language, application=kept._replace(units=torch.ones_like(kept.units)))
        delta = predictor.pending[1] - dark
    assert (delta[:, :2] > 0).all()
    torch.testing.assert_close(delta[:, 2:], torch.zeros_like(delta[:, 2:]))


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


def test_modified_verb_keeps_conditioned_process_until_noun_arrives():
    from OperatorStores import UNARY
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=4)
    owner.set_symbol_bank(torch.eye(4))
    net = owner.word_predictor
    with torch.no_grad():
        net.context[0].weight.zero_()
        net.context[0].weight[:, :4].copy_(torch.tensor([[1., 0., 1., 0.],
            [0., 1., 1., 0.], [0., 0., 1., 0.], [1., 1., 0., 0.]]))
        net.context[0].bias.fill_(-.5)
        net.context[2].weight.zero_()
        net.participant_update.zero_()
        net.context[2].weight[2, 3] = 1.
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=['pending', 'compound'], _operation_symbols=torch.tensor([8, 9])))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    active = torch.ones(2, dtype=torch.bool)
    tree = Tree.empty(2, 12, 4, percepts=1)
    stores = OperatorStores()

    def write(tree, kind, op):
        stores.open(tree)
        stores.write(torch.zeros(2, 4), kind, present=active, operator=torch.full((2,), op))
        return stores.close()

    adv, verb, noun = torch.eye(4)[:2], torch.eye(4)[2].expand(2,-1), torch.eye(4)[3].expand(2,-1)
    tree, _ = Tree.deposit(tree, adv, active, order=0)
    tree = write(tree, UNARY, 8)
    modifier = field.focus_process(tree, language)
    tree, _ = Tree.deposit(tree, verb, active, order=0)
    tree = write(tree, BINARY, 9)
    tree = write(tree, UNARY, 8)
    process = field.focus_process(tree, language, previous=modifier)
    compiled_focus = torch.compile(field.focus_process, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled_focus(tree, language, previous=modifier).units, process.units)
    assert not process.bound.any()
    torch.testing.assert_close(process.units, net.refine_process(verb, net.illuminate(adv)))
    torch.testing.assert_close(net.refine_process(verb, torch.ones_like(process.units)), net.illuminate(verb))
    torch.testing.assert_close(net.refine_process(verb, torch.zeros_like(process.units)), torch.zeros_like(process.units))
    assert not torch.equal(process.units[0], process.units[1])
    reverse = net.refine_process(adv, net.illuminate(verb))
    assert not torch.equal(process.units, reverse)
    torch.testing.assert_close(field.focus_process(tree, language).units, process.units)
    broken = list(tree)
    broken[Tree.CHILDREN] = tree[Tree.CHILDREN].clone()
    broken[Tree.CHILDREN][0, modifier.root[0], 0] = -1
    broken[Tree.BUFFER] = tree[Tree.BUFFER].clone()
    broken[Tree.BUFFER][0, -1] = adv[0]
    missing_cue = field.focus_process(broken, language)
    assert not missing_cue.units[0].any()
    torch.testing.assert_close(missing_cue.units[1], process.units[1])
    # Teach opposite changes on one noun, then use the same pending
    # process with a different noun that has never supplied a target.
    train, _ = Tree.deposit(tree, torch.eye(4)[0].expand(2, -1), active, order=0)
    training = field.focus_process(train, language, previous=process, written=active)
    training = training._replace(units=training.units.detach())
    field.anticipate(train, language=language, application=training._replace(units=0 * training.units))
    baseline = field.pending[1][:, 0, 0].detach()
    optimizer = torch.optim.SGD([net.participant_update], lr=.25)
    for _ in range(25):
        field.anticipate(train, language=language, application=training)
        change = field.pending[1][:, 0, 0] - baseline
        loss = (change - torch.tensor([1., -1.])).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    tree, _ = Tree.deposit(tree, noun, active, order=0)
    bound = field.focus_process(tree, language, previous=process, written=active)
    assert bound.bound.all() and bound.units is process.units
    field.anticipate(tree, language=language, application=bound)
    scores = field.pending[1]
    torch.testing.assert_close(scores[0, :3], scores[1, :3])
    assert scores[0, 3, 0] - scores[1, 3, 0] > 1.
    scores[0, 3, 0].backward()
    assert net.context[2].weight.grad.abs().sum() > 0

    # Explicit final read: project the forecast and deposit its M0. The
    # scoped judgement is measured only here, with both lanes available.
    from FieldLogic import reduce
    from FieldProjection import key
    from Understanding import ConceptualField
    poles = scores.detach().sigmoid()
    locations = torch.zeros(2, 1, 2, dtype=torch.long)
    result = ConceptualField(torch.arange(4), poles.transpose(0, 1)[:, :, None],
                             locations, locations, None)
    space = SimpleNamespace(_concept_row_of=int, _row_order=lambda _: 0,
                            similarity_codebook=SimpleNamespace(lookup_rows=lambda rows: torch.eye(4)[rows]))
    point = key(space, result, order=0)[:, 0]
    judged = reduce(poles[:, 3], operation='measure')
    stored, at = Tree.deposit(tree, point, active, order=0, truth=judged)
    torch.testing.assert_close(stored[Tree.BUFFER][torch.arange(2), at], point)
    torch.testing.assert_close(stored[Tree.TRUTH][torch.arange(2), at], judged)
    assert (stored[Tree.ROWS][torch.arange(2), at] < 0).all()


def test_predictor_reads_scoped_evidence_from_stm_children():
    from OperatorStores import UNARY
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    owner.set_symbol_bank(torch.eye(4))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')
    names = ['pending', 'union', 'not', 'non', 'measure']
    marks = torch.arange(10, 15)
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(operations=names, _operation_symbols=marks))
    active = torch.ones(1, dtype=torch.bool)
    stores = OperatorStores()

    def apply_node(tree, name):
        stores.open(tree)
        kind = BINARY if name == 'union' else UNARY
        stores.write(torch.zeros(1, 4), kind, present=active, operator=marks[names.index(name)][None])
        return stores.close()

    def read(operations):
        tree = Tree.empty(1, 12, 4, percepts=1)
        tree, _ = Tree.deposit(tree, torch.eye(4)[2:3], active, order=0)
        tree = apply_node(tree, 'pending')
        lanes = torch.zeros_like(tree[Tree.TRUTH])
        for op in operations:
            if isinstance(op, str):
                tree = apply_node(tree, op)
            else:
                tree, slot = Tree.deposit(tree, torch.eye(4)[op:op+1], active, order=0)
                lanes[0, slot] = torch.tensor([.8, .5] if op == 0 else [.6, .6])
        field.source_lanes = lanes
        inputs = []
        with owner.word_predictor.register_forward_pre_hook(lambda module, args: inputs.append(args[2])):
            field.anticipate(tree, language=language)
        assert not inputs[0][0, 2:].any()
        return inputs[0][0, :2]

    torch.testing.assert_close(read([0, 'not']), torch.tensor([[.5, .8], [0., 0.]]))
    torch.testing.assert_close(read([0, 'non']), torch.zeros(2, 2))
    torch.testing.assert_close(read([0, 'measure']), torch.tensor([[.5, 0.], [0., 0.]]))
    torch.testing.assert_close(read([1, 'not']), torch.tensor([[0., 0.], [.6, .6]]))
    torch.testing.assert_close(read([1, 'measure']), torch.zeros(2, 2))
    torch.testing.assert_close(read([0, 1, 'union', 'not']), torch.tensor([[0., .8], [0., .6]]))
    torch.testing.assert_close(read([0, 'not', 1, 'union']), torch.tensor([[.5, 0.], [.6, 0.]]))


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
    empty = Tree.clear(tree, torch.ones_like(tree[Tree.STACK], dtype=torch.bool))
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
    assert not field.focus_process(tree, language).units.any()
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


def test_reduced_operand_with_conceptual_hierarchy_compiles_fullgraph_parity(monkeypatch):
    import weakref
    import torch._dynamo
    from BasicPercepts import PlaceRows
    from OperatorStores import UNARY
    from SymbolField import reduced_operand
    from WhereRegistry import WhereRegistry
    from symbol_fixtures import readable, weigh
    from test_basicmodel import _populate_test_config
    from test_cs_sparse_weights import _cs, _mint_row

    _populate_test_config()
    space = _cs(nS=64, order=2)
    a1, a2, a3 = [_mint_row(space, 0, cid) for cid in (101, 102, 103)]
    k1, k2 = [_mint_row(space, 1, cid) for cid in (201, 202)]
    readable(space, a1, a2, a3, k1, k2)
    for kind, weights in zip((k1, k2), ((1., 1., 0.), (0., 1., 1.))):
        for atom, weight in zip((a1, a2, a3), weights):
            weigh(space, space.add_concept_edge(kind, atom), weight)

    registry = WhereRegistry([('image', (4, 4))])
    space.where_registry = registry
    places = PlaceRows(16)
    for number, (cell, atom) in enumerate(zip((0, 1, 5), (a1, a2, a3))):
        wires = registry.encode('image', torch.tensor(cell))
        places.append(number, wires, 1 - wires)
        space._concept_allocator.brought[number] = atom
    object.__setattr__(space, '_basic_percepts', SimpleNamespace(place_rows=places))

    width = 4
    keys = torch.zeros(space.nVectors, width)
    for idx, row in enumerate((a1, a2, k1, k2)):
        keys[row, idx] = 1.
    # Un-banked leaf matches k2 at order=1 via similarity codebook lookup.
    monkeypatch.setattr(space.similarity_codebook, 'lookup_rows', lambda rows: keys[rows])

    owner = SymbolExpectation(width, width, 4, hidden_dim=8)
    owner.set_symbol_bank(
        torch.eye(width)[:4],
        addresses=torch.tensor([a1, a2, k1, k2]),
        orders=torch.tensor([0, 0, 1, 1]),
        identities=torch.tensor([101, 102, 201, 202]),
    )
    class _LTMStub:
        def __init__(self, target):
            self._concept_owner = weakref.ref(target)
            self.when_start = None

    ltm_stub = _LTMStub(space)
    owner._ltm_store = ltm_stub
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')

    names = ['pending', 'union', 'intersection', 'part', 'whole', 'overlap', 'underlap', 'complement', 'connected']
    marks = torch.arange(10, 10 + len(names))
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(operations=names, _operation_symbols=marks))
    stores = OperatorStores()

    def build_tree(op_name, left_key, left_order, left_addr, right_key, right_order, right_addr, *, bound=True):
        active = torch.tensor([bound])
        tree = Tree.empty(1, 12, width, percepts=1)
        tree, _ = Tree.deposit(tree, torch.eye(width)[0:1], torch.ones(1, dtype=torch.bool), order=0)
        stores.open(tree)
        stores.write(torch.zeros(1, width), UNARY, present=torch.ones(1, dtype=torch.bool),
                     operator=marks[names.index('pending')][None])
        tree = stores.close()
        tree, l_slot = Tree.deposit(tree, left_key, torch.ones(1, dtype=torch.bool),
                                    order=left_order, identity=left_addr)
        tree, r_slot = Tree.deposit(tree, right_key, torch.ones(1, dtype=torch.bool),
                                    order=right_order, identity=right_addr)
        stores.open(tree)
        stores.write(torch.zeros(1, width), BINARY, present=torch.ones(1, dtype=torch.bool),
                     operator=marks[names.index(op_name)][None])
        tree = stores.close()
        lanes = tree[Tree.BUFFER].new_zeros(*tree[Tree.BUFFER].shape[:2], 2)
        lanes[0, l_slot] = torch.tensor([0.9, 0.1])
        lanes[0, r_slot] = torch.tensor([0.8, 0.2])
        app = field.focus_process(tree, language)._replace(bound=active)
        return tree, app, lanes

    compiled = torch.compile(reduced_operand, backend='eager', fullgraph=True)

    # 1. All-False selected compiles cleanly with zero graph breaks.
    t0, app0, l0 = build_tree('part', torch.eye(width)[0:1], 0, a1, torch.eye(width)[2:3], 1, k1, bound=False)
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    kept0, vals0, seats0 = compiled(owner, t0, language, app0, l0)
    breaks0 = dict(torch._dynamo.utils.counters.get('graph_break', {}))
    assert not breaks0, f"unexpected graph breaks for unselected hierarchy fold: {breaks0}"
    assert not bool(kept0.any()) and not bool(vals0.any()) and not bool(seats0.any())

    # 2. Learned hierarchy definitions + un-banked order=1 leaf match eager bit-for-bit.
    cases = [
        ('part', torch.eye(width)[0:1], 0, a1, torch.eye(width)[2:3], 1, k1),
        ('whole', torch.eye(width)[2:3], 1, k1, torch.eye(width)[0:1], 0, a1),
        ('overlap', torch.eye(width)[2:3], 1, k1, keys[k2:k2 + 1], 1, -1),
        ('underlap', torch.eye(width)[0:1], 0, a1, torch.eye(width)[1:2], 0, a2),
        ('complement', torch.eye(width)[0:1], 0, a1, torch.eye(width)[2:3], 1, k1),
        ('connected', torch.eye(width)[0:1], 0, a1, torch.eye(width)[1:2], 0, a2),
        ('connected', torch.eye(width)[2:3], 1, k1, keys[k2:k2 + 1], 1, -1),
        ('union', torch.eye(width)[0:1], 0, a1, torch.eye(width)[1:2], 0, a2),
        ('intersection', torch.eye(width)[2:3], 1, k1, torch.eye(width)[2:3], 1, k1),
    ]
    for op_name, lk, lo, la, rk, ro, ra in cases:
        t_c, app_c, l_c = build_tree(op_name, lk, lo, la, rk, ro, ra, bound=True)
        e_kept, e_vals, e_seats = reduced_operand(owner, t_c, language, app_c, l_c)
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        c_kept, c_vals, c_seats = compiled(owner, t_c, language, app_c, l_c)
        stats = dict(torch._dynamo.utils.counters.get('stats', {}))
        breaks = dict(torch._dynamo.utils.counters.get('graph_break', {}))
        assert not breaks, f"graph breaks on {op_name}: {breaks}"
        assert stats.get('unique_graphs', 0) == 1, f"expected 1 graph on {op_name}: {stats}"
        assert torch.equal(c_kept, e_kept), op_name
        assert torch.equal(c_seats, e_seats), (op_name, c_seats, e_seats)
        torch.testing.assert_close(c_vals, e_vals, rtol=1e-5, atol=1e-5, msg=op_name)
