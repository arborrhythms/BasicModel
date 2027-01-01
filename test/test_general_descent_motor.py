"""The same SS -> CS -> PS route carries acquired, restored and composed points."""
from types import SimpleNamespace as NS

import torch
import pytest

from CognitiveState import CognitiveState
from Memory import ParseFrontier as C
import GraphPump
from MotorCortex import open_canvas, address, stamp
from SentenceAttends import LookInputs, AttendBuffer
from OrderContract import rule_id


def addressed_state(model, state, slot=0):
    """Supply only the destination of a requested motor command."""
    bank = state.focus_bank.clone()
    point = bank.flatten(0, 1)[state._index(0), 0]
    point = stamp(model._concept_owner(), point, model.where_registry.encode('motor', torch.tensor([slot])))
    bank.flatten(0, 1)[state._index(0), 0] = point
    return state._replace(focus_bank=bank)


def drive(model, state, tree, canvas=None, acting=True, *, compact=False, reading=None, received=None):
    owner = model._concept_owner()
    net = model.attention.network
    motor = model.outputSpace.motor_network
    basis = owner.similarity_codebook.lookup_rows(torch.arange(owner.nVectors), streams=True)
    s = NS(owner=owner, motor_network=motor, attention_network=net, has_act=True,
           codebook_w=basis, motor_text_grid=model.where_registry.encode('motor', torch.arange(16)),
           bank=NS(row_ids=torch.arange(len(owner.basic_percepts.index))))
    from Salience import basis as geometry
    from MotorCortex import vocabulary
    s.motor_basis, s.motor_norms, s.motor_orders = geometry(owner, basis, vocabulary(owner, basis))
    reader = NS(model=model, _walk_state=s, _articulation=lambda inputs, live: None)
    yes = torch.ones(1, dtype=torch.bool)
    inputs = LookInputs(state, None, None, None)
    if canvas is None:
        canvas = open_canvas(1, 16, basis.size(1), basis, model.where_registry, intensity=True)
    buffer = AttendBuffer(None, None, None, None, canvas)
    hidden = torch.rand(1, net.width)
    frontier = None
    if compact:
        from FrontierValues import FrontierValues
        frontier = FrontierValues(model, tree)
        tree = frontier.compact(tree)
        assert tree[C.SOURCES].shape[-1] == tree[C.GAINS].shape[-1] == 2
    motor = GraphPump.motor_intent(reader, inputs, tree, buffer, hidden, yes.float() * acting,
                                   None, yes, frontier=frontier)
    tick = GraphPump.Descent(reader, inputs, inputs, tree, buffer, yes, -yes.long(),
                             frozenset(), None, temporal=yes, motor=motor)
    result = model.reverse(tick, field=None)
    if received is not None:
        received.append(result[2:4])
    return GraphPump.act(reader, result[1], hidden, result[5], reading)


def capture(model, monkeypatch):
    events = []
    def observe(module, method, name):
        original = getattr(module, method)
        def run(*args, **kwargs):
            result = original(*args, **kwargs)
            events.append(name)
            return result
        monkeypatch.setattr(module, method, run)
    observe(model.symbolSpace, 'reverse', 'syntax')
    observe(model._concept_owner(), 'reverse', 'graph')
    observe(model, 'reverse', 'returned')
    observe(model.outputSpace.motor_network, 'junctions', 'motor')
    return events


@pytest.fixture
def clause(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from FieldReverse import spelling
    model = lesson(tmp_path, monkeypatch, 'look done act part activate',
                   {'fourCortices': True, 'attentionBudget': 6})
    try:
        nominate(model, ('Felix', 'Aster', 'Beryl'))
        model.eval()
        owner = model._concept_owner()
        seats = {bytes(spelling(owner.basic_percepts, row)): seat
                 for row, seat in owner._concept_allocator.brought.items()}
        rows = torch.tensor([seats[word] for word in (b'Felix', b'Aster', b'Beryl')])
        words = owner.similarity_codebook.lookup_rows(rows)
        state = CognitiveState.from_open(torch.zeros(1, owner.nVectors, 2)).temporal(words.size(1))
        tree = C.empty(1, 6, words.size(1))
        yield model, rows, words, state, tree, capture(model, monkeypatch)
    finally:
        model.End()


def build(clause, nested):
    model, rows, words, state, tree, events = clause
    live = torch.ones(1, dtype=torch.bool)
    def push(index, tree, state):
        point = words[index].unsqueeze(0)
        tree, node = C.deposit(tree, point, live, row=rows[index].reshape(1))
        focus = state.point(point, live.long()-1)
        return tree, state.advance(state.symbols, focus[:, None], live, syntax=node), node
    def join(tree, state, left, right):
        children = torch.stack((left, right), 1)
        focus = state.contract(words[:1], live, ~live, children=children)
        tree, node = C.deposit(tree, state.unpack_point(focus)[0], live)
        tree = tuple(C.put(tree, node, {C.CHILDREN: children, C.ROWS: rows[:1],
                                        C.RULE: torch.tensor([rule_id('part')])}, live))
        return tree, state.advance(state.symbols, focus[:, None], live, syntax=node), node
    tree, state, first = push(0, tree, state)
    tree, state, second = push(1, tree, state)
    if nested:
        tree, state, third = push(2, tree, state)
        tree, state, second = join(tree, state, second, third)
    return join(tree, state, first, second)


@torch.no_grad()
def test_atomic_descent_and_inactive_motor(clause):
    model, rows, words, state, tree, events = clause
    yes = torch.ones(1, dtype=torch.bool)
    tree, node = C.deposit(tree, words[:1], yes, row=rows[:1])
    state = state.advance(state.symbols, state.point(words[:1], ~yes)[:, None], yes, syntax=node)
    buffer, feedback, _ = drive(model, addressed_state(model, state), tree)
    assert events[:4] == ['syntax', 'graph', 'returned', 'motor']
    assert buffer.painted[3].tolist() == [1] and feedback[0, -1] > 0
    assert torch.equal(buffer.painted[0][:, 0], words[:1])
    quiet, feedback, _ = drive(model, addressed_state(model, state), tree, buffer.painted, acting=False)
    assert not feedback.any()
    for a, b in zip(quiet.painted, buffer.painted, strict=True):
        assert torch.equal(a, b)


@torch.no_grad()
@pytest.mark.parametrize('compact', [False, True])
def test_binary_clause_paints_ordered_strokes_in_one_descent(clause, compact):
    model, _, words, _, _, events = clause
    tree, state, _ = build(clause, False)
    buffer, _, _ = drive(model, addressed_state(model, state), tree, compact=compact)
    assert events == ['syntax', 'graph', 'returned', 'motor', 'motor']
    assert buffer.painted[3].tolist() == [2]
    assert torch.equal(buffer.painted[0][0, :2], words[:2])


@torch.no_grad()
def test_relative_clause_waits_for_linked_activation(clause):
    from GraphPump import linked_operands
    model, _, words, _, _, events = clause
    tree, state, _ = build(clause, True)
    buffer, _, _ = drive(model, addressed_state(model, state), tree)
    assert buffer.painted[3].tolist() == [1]
    tau = linked_operands(state, tree)[1][:, 1]
    assert tau.tolist() == [1]
    state = state.activate(tau, tau >= 0)
    buffer, _, _ = drive(model, addressed_state(model, state, 4), tree, buffer.painted)
    assert events.count('syntax') == events.count('graph') == 2
    assert buffer.painted[3].tolist() == [3]
    assert torch.equal(buffer.painted[0][0, [0, 4, 5]], words)


@torch.no_grad()
def test_silent_conceptual_response_cannot_paint_a_focused_clause(clause, monkeypatch):
    import Salience
    model, _, _, _, _, events = clause
    tree, state, _ = build(clause, False)
    imagine = Salience.imagine

    def silence(*args, **kwargs):
        down, = imagine(*args, **kwargs)
        assert down.any()
        return (torch.zeros_like(down),)

    monkeypatch.setattr(Salience, 'imagine', silence)
    buffer, feedback, _ = drive(model, addressed_state(model, state), tree)
    assert events[:4] == ['syntax', 'graph', 'returned', 'motor']
    assert not buffer.painted[3].any() and not feedback.any()


def test_clause_inverse_uses_shared_contraction_and_preserves_gradients():
    from Language import ClauseInverse
    from WffFrontier import compose, initial
    witnesses = torch.rand(2, 2, 12)
    left, right = witnesses.unbind(1)
    operator = torch.rand_like(left)
    weight = initial(left.size(-1)).requires_grad_()
    live = torch.ones(2, dtype=torch.bool)
    def rails(value):
        return torch.stack((value, torch.zeros_like(value)), -1)
    parent = compose(rails(left), rails(right), operator, live, ~live, weight)
    focus = parent.unbind(-1)[0].detach().requires_grad_()
    children = torch.tensor([[0, 1], [0, 1]])
    rules = torch.tensor([rule_id('part'), rule_id('whole')])
    result, valid = ClauseInverse().reverse(focus, rules, witnesses, children,
                                            torch.full_like(children, -1), live, operator, weight)
    assert valid.all()
    torch.testing.assert_close(result, witnesses)
    result.sum().backward()
    assert focus.grad.abs().sum() > 0 and weight.grad.abs().sum() > 0


@torch.no_grad()
def test_basis_populates_order_zero_forms_and_routes_when_higher_order_empty():
    from types import SimpleNamespace
    import Salience

    n_o0, n_o1, dim = 4, 2, 8
    store = SimpleNamespace(_tensor_row_keys={})
    owner = SimpleNamespace(
        _concept_allocator=SimpleNamespace(layer=lambda _i: store, brought={}),
        order_zero=SimpleNamespace(nOutput=n_o0),
        _order_caps=lambda: (n_o0, n_o1),
    )
    zero_bank = torch.zeros(n_o0 + n_o1, dim)
    forms = torch.tensor([[1., 0., 0., 0., 0., 0., 0., 0.],
                          [0., 1., 0., 0., 0., 0., 0., 0.]])
    bank, norms, orders = Salience.basis(owner, zero_bank, forms)
    assert int(((orders == 0) & (norms > 0)).sum()) == 2
    assert int(((orders == 1) & (norms > 0)).sum()) == 0

    # Continuous focus vector with order=1.0 falls back to occupied order-0 seat.
    focus = torch.tensor([[[0.95, 0.05, 0., 0., 0., 0., 0., 0.]]])
    seq = GraphPump.Sequence(None, focus, torch.tensor([[True]]), torch.tensor([[1.0]]))
    tick = SimpleNamespace(
        motor=seq,
        reader=SimpleNamespace(_walk_state=SimpleNamespace(
            motor_basis=bank, motor_norms=norms, motor_orders=orders)),
        source=torch.zeros(n_o0 + n_o1, 1, 1, 2),
    )
    routed, rows, valid = Salience.route(tick)
    assert bool(valid.all())
    assert int(rows[0, 0]) == 0
    assert float(routed[0, 0, 0, 0]) > 0.9


@torch.no_grad()
def test_concentrate_preserves_pushed_extension_in_temporal_ring():
    from types import SimpleNamespace as NS
    from GraphPump import Descent, concentrate, intent
    from Memory import ParseFrontier
    from SentenceAttends import LookInputs

    active = torch.ones(2, dtype=torch.bool)
    no = ~active
    current = torch.rand(2, 5, 2) + 0.1
    inputs = LookInputs.of(None, None, None, current, None, None, None, None)
    state = inputs.state.temporal(4, 2)
    syntax = ParseFrontier.empty(2, 4, 4)
    control = NS(composition_enabled=False, TREE_OPERATORS=('activate',))
    reader = NS(model=NS(attention=NS(control=control)),
                _walk_state=NS(attention_network=NS(cortex=True), owner=None, recall_bank=None))
    higher_only = torch.zeros(5, 2, 1, 2)
    higher_only[4, :, 0, 0] = 0.25
    tick = Descent(reader, inputs._replace(state=state), inputs, syntax, None, active,
                   torch.tensor([-1, -1]), ('activate',), None, highlighted=(higher_only, active))
    missing = torch.full((2,), -1)
    leaf = NS(peak=NS(row=missing), codes=torch.rand(2, 4))
    updated = concentrate(tick, state, syntax, missing, torch.tensor([True, False]), leaf,
                          no, torch.tensor([0, 0]), no, state.focus[:, 0, 0], active)
    result = updated.inputs.state
    torch.testing.assert_close(result.trace[0, 0], current[0])
    torch.testing.assert_close(result.trace[1, 0], higher_only[:, 1, 0])
    src = intent(updated).source.squeeze(2).transpose(0, 1)
    torch.testing.assert_close(src[0], current[0])
    torch.testing.assert_close(src[1], higher_only[:, 1, 0])


@torch.no_grad()
def test_unified_summit_learns_motor_point_then_silence(clause, monkeypatch):
    from LocalLearning import LocalTrainingStep
    from ViterbiCredit import OnlineCredit
    from MotorCortex import decode, motor_field, vocabulary, match_points
    model, _, words, state, tree, _ = clause
    net = model.attention.network
    heads = net.downward
    assert heads.heads == 1 and not hasattr(net, 'motor')
    stage = heads.stages[-1]
    x = torch.rand(1, net.width)
    read = net.cortex.read
    source = torch.rand(1, read.inputs)
    peak, seat = source.max(1, keepdim=True)
    evidence = torch.cat((read.gather(source).flatten(1), seat.float(), peak), 1)
    yes = torch.ones(1, dtype=torch.bool)
    book = OnlineCredit.empty(x, 1, net.width, net.width)
    book = book._replace(motor_sum=x.new_zeros(1, net.width + evidence.size(1) + 1),
                         pending=book.pending._replace(active=yes, episode=torch.zeros(1, dtype=torch.long)))
    book = book.accumulate_motor(torch.zeros(1, dtype=torch.long), x, evidence, yes)
    params = (stage.sigma.rf_weights, stage.pi.rf_weights, read.rf_weights)
    before = [p.clone() for p in params]
    assert not heads.emit(x)[0].any()
    def train(labels, rounds):
        for _ in range(rounds):
            step = LocalTrainingStep(.001)
            step.teach_summit(net, book, labels)
            updates = step.resolve()
            for p, value in updates.items():
                p.copy_(value)
    goal = addressed_points(model, words[:1], model.where_registry.encode('motor', torch.tensor([0])))
    from What import What
    data = model.inputSpace.data
    monkeypatch.setattr(data, 'has_supervised_outputs', True)
    monkeypatch.setattr(data, 'text_answers', {'train': ['Felix', '']})
    labels = model._summit_labels([What.supervised(0)])
    torch.testing.assert_close(labels[0], goal)
    train(labels, 5)
    idea, order = heads.emit(x)
    assert idea.abs().amax() > 0
    owner = model._concept_owner()
    bank = vocabulary(owner, words)
    state = state.advance(state.symbols, state.point(idea, order), yes)
    painted, _, _ = drive(model, state, tree)
    assert painted.painted[3].item() == 1
    activity = decode(owner, motor_field(model, painted.painted))
    assert activity[match_points(words[:1], bank), 0, 0].item() > 0
    assert all(not torch.equal(p, old) for p, old in zip(params, before))
    train(model._summit_labels([What.supervised(1)]), 2)
    assert heads.emit(x)[0].abs().amax() < idea.abs().amax()


@torch.no_grad()
def test_motor_registry_appends_without_moving_input_or_subjective_boxes(clause):
    model, *_ = clause
    reg = model.where_registry
    # The legacy layout leaves the old STM and concept intervals vacant.
    symbols = 4609 + max(int(space.stm.nodes) for space in model.conceptualSpaces) + model._concept_owner().nVectors
    own = symbols + model._concept_owner().nVectors
    from Proprioception import SEATS
    count = max(SEATS, getattr(model._concept_owner(), 'proprioceptive_rows', 0))
    assert {k: v for k, v in reg.slices.items() if not k.startswith('motor')} == {
        'text': (0, 4096), 'numeric': (4096, 4096), 'scene': (4096, 4097),
        'parts': (4097, 4353), 'wholes': (4353, 4609),
        'symbols': (symbols, own), 'proprioception': (own, own + count)}
    lo, hi = reg.slices['motor']
    assert lo == reg.slices['proprioception'][1] and hi == reg.motor_intensity[0]
    origin, shape = reg.boxes['motor']
    assert origin == (-4096, 0, 0) and shape == (4096, 1, 1)
    own_origin, own_size = reg.boxes['proprioception']
    assert reg.operations_origin == (0, 0, own_origin[2] + own_size[2])
    assert reg.place(torch.tensor([reg.motor_intensity[0]])).tolist() == [[-1, -1, -1]]
    ids = torch.arange(lo, hi)
    assert torch.equal(reg.address(reg.place(ids)), ids)
    assert torch.equal(reg.decode(reg.band(ids)), ids)
    assert reg.is_motor(reg.band(ids)).all()
    assert not reg.is_motor(reg.band(torch.arange(lo))).any()


def addressed_points(model, values, wires):
    end = model.symbolSpace.ltm_store.when_start
    points = values.clone()
    points[..., end-wires.size(-1):end] = wires
    return points


@torch.no_grad()
def test_input_heads_cannot_paint_and_motor_head_cannot_narrow(clause, monkeypatch):
    from MotorCortex import motor_field
    from Output import single_output
    model, _, words, state, tree, events = clause
    reg = model.where_registry
    live = torch.ones(1, dtype=torch.bool)
    ports = torch.tensor([reg.slices[name][0] for name in ('text', 'scene', 'motor')])
    values = addressed_points(model, words, reg.band(ports))
    silent = addressed_points(model, torch.zeros_like(words[:1]), reg.band(ports[-1:]))
    received = []
    for point in (*values[:2], silent[0]):
        sensory = state.advance(state.symbols, state.point(point[None], ~live)[:, None], live)
        buffer, feedback, _ = drive(model, sensory, tree, received=received)
        assert not buffer.painted[3].any() and not feedback.any()
    motor = state.advance(state.symbols, state.point(values[2:], ~live)[:, None], live)
    drive(model, motor, tree, received=received)
    text, scene, blank, painted = received
    for quiet, writing in zip(blank, painted, strict=True):
        torch.testing.assert_close(quiet, writing, rtol=0, atol=0)
    assert not torch.equal(text[1], blank[1]) and not torch.equal(scene[1], blank[1])
    heads = model.attention.network.downward
    basis = (words,) * heads.orders
    requests = heads.project_heads(values[None], torch.zeros(1, 3), basis)
    assert requests.any((-1, -2)).all()
    state = state.temporal(words.size(-1), heads=3)
    mixed = state.advance(state.symbols, state.point(values[None], torch.zeros(1, 3)), live)
    import Salience
    imagine = Salience.imagine
    readings = []
    def observe(owner, requests, **options):
        (down,) = imagine(owner, requests, **options)
        readings.append(down.clone())
        return (down,)
    monkeypatch.setattr(Salience, 'imagine', observe)
    drive(model, mixed, tree, acting=False)
    events.clear()
    buffer, _, _ = drive(model, mixed, tree)
    quiet, active = readings
    assert active.size(2) >= 4 and active.select(2, -1).any()
    assert torch.equal(quiet, active)
    assert events[:4] == ['syntax', 'graph', 'returned', 'motor']
    assert buffer.painted[3].tolist() == [1]
    assert reg.decode(buffer.painted[2][:, 0]).tolist() == [ports[-1]]
    field = motor_field(model, buffer.painted)
    assert single_output(model, NS(grammar_trace=()), field).texts == ('Beryl',)


@torch.no_grad()
def test_motor_address_descends_to_native_intensity(clause, monkeypatch):
    from ImagePercepts import perceive_level
    from MotorCortex import decode, motor_field, vocabulary
    model, _, words, state, tree, events = clause
    owner = model._concept_owner()
    row = perceive_level(owner, .75)
    point = vocabulary(owner, words)[[row]]
    from What import What
    data = model.inputSpace.data
    monkeypatch.setattr(data, 'has_supervised_outputs', True)
    monkeypatch.setattr(data, 'text_answers', {'train': [.75]})
    target, known, speak = model._summit_labels([What.supervised(0)])
    assert known.all() and speak.all()
    origin = model.where_registry.encode('motor_intensity', torch.tensor([0]))
    torch.testing.assert_close(target, addressed_points(model, point, origin))
    wires = origin
    point = addressed_points(model, point, wires)
    live = torch.ones(1, dtype=torch.bool)
    state = state.advance(state.symbols, state.point(point, ~live)[:, None], live)
    buffer, _, _ = drive(model, state, tree)
    assert events[:4] == ['syntax', 'graph', 'returned', 'motor']
    assert buffer.painted[3].tolist() == [1]
    torch.testing.assert_close(buffer.painted[2][:, -1], wires)
    activity = decode(owner, motor_field(model, buffer.painted))
    assert owner.basic_percepts.is_value(row) and activity[row, 0, -1] > 0


@torch.no_grad()
def test_summit_heads_point_target_roundtrip_and_bounded_weights(clause):
    from LocalLearning import LocalTrainingStep
    model, _, words, _, _, _ = clause
    heads = model.attention.network.downward
    reg = model.where_registry
    slot = torch.tensor([reg.slices['motor'][0]])
    goal = addressed_points(model, words[:1].clamp(0., 1.), reg.band(slot))
    logits = heads.point_target(goal)
    assert logits.abs().max().item() <= 1.0 + 1e-6
    roundtrip = heads.activate_point(logits)
    torch.testing.assert_close(roundtrip, goal, atol=1e-5, rtol=1e-5)
    assert bool(reg.is_motor(address(model._concept_owner(), roundtrip)).all())
    assert reg.decode(address(model._concept_owner(), roundtrip)).tolist() == slot.tolist()

    hidden = torch.linspace(0.2, 0.9, heads.stages[0].pi.inputs)[None]
    target = torch.cat((logits, torch.zeros(1, 1)), -1)
    active = torch.ones(1, dtype=torch.bool)
    for _ in range(20):
        step = LocalTrainingStep(0.001)
        heads.teach_points(hidden, target, active, step.answer, step.lr)
        updates = step.resolve()
        heads.stages[-1].sigma.adopt(updates, 0.0)
        for p, val in updates.items():
            p.copy_(val)
    sigma = heads.stages[-1].sigma
    assert sigma.rf_weights.isfinite().all()
    assert sigma.rf_weights.float().norm(dim=-1).max().item() < 15.0
    emitted, _ = heads.emit(hidden)
    assert emitted.min().item() >= -1.0 and emitted.max().item() <= 1.0
    assert bool(reg.is_motor(address(model._concept_owner(), emitted)).all())


@torch.no_grad()
def test_noisy_motor_request_snaps_before_output_and_pyramid(clause):
    from MotorCortex import motor_field
    from Output import single_output
    model, _, words, state, tree, _ = clause
    reg = model.where_registry
    live = torch.ones(1, dtype=torch.bool)
    canvas = open_canvas(1, 8, words.size(-1), words, reg)
    assert not canvas[0].any() and not canvas[1].any()
    for x in (1.2, -1.2):
        place = reg.encoding.encode_place(torch.tensor([[x, 1.13, -.17]]))
        assert reg.decode(place).item() == -1  # Outside every exact box.
        request = addressed_points(model, words[:1], torch.cat((place, place), -1))
        pose = state.advance(state.symbols, state.point(request, ~live)[:, None], live)
        buffer, feedback, _ = drive(model, pose, tree, canvas)
        if x > 0:
            assert not feedback.any()
            assert all(torch.equal(a, b) for a, b in zip(canvas, buffer.painted, strict=True))
    assert torch.equal(canvas[2], buffer.painted[2])
    assert torch.equal(feedback[:, :-2], canvas[2][:, 0])
    answer = single_output(model, NS(grammar_trace=()), motor_field(model, buffer.painted))
    assert answer.texts == ('Felix',)
    assert model._output_target_cost(answer, ['Felix']) < model._output_target_cost(answer, ['Aster'])


@torch.no_grad()
def test_motor_decodes_content_without_address_or_place_conjunctions(clause):
    from MotorCortex import decode, motor_field, vocabulary
    from ImagePercepts import perceive_level
    from Output import single_output
    model, seats, words, *_ = clause
    owner = model._concept_owner()
    basic = owner.basic_percepts
    word = next(r for r, seat in owner._concept_allocator.brought.items() if seat == seats[0])
    level = perceive_level(owner, .75)
    canvas = open_canvas(1, 4, words.size(-1), words, model.where_registry, intensity=True)
    points, power, places, count = canvas
    dorsal = [basic.reserve_place(w, 1-w) for w in places[0]]
    pair = basic.reserve_conjunction(dorsal[:2])
    nested = basic.reserve_conjunction([pair, dorsal[2]])
    assert not basic.one_modality([nested, word])
    bank = vocabulary(owner, words)
    assert not bank[dorsal + [pair, nested]].any()
    for row, slot in ((word, 0), (level, 2)):
        power.zero_()
        points[0, slot] = addressed_points(model, bank[row], 100 * places[0, slot])
        from architecture import WHEN_WIRES
        start = model.symbolSpace.ltm_store.when_start
        points[0, slot, start:start + WHEN_WIRES] = -100.
        power[0, slot] = 1.
        count.fill_(1)
        field = motor_field(model, canvas)
        decoded = decode(owner, field)
        assert decoded[row, 0, slot] == 1 and decoded.sum() == 1
        if row == word:
            assert single_output(model, NS(grammar_trace=()), field).texts == ('Felix',)


@torch.no_grad()
def test_written_columns_ascend_through_shared_sigma_and_reset(clause):
    from MotorCortex import perceive, receptors, vocabulary
    from Salience import basis
    from SentenceAttends import Attends
    model, seats, words, state, tree, events = clause
    owner = model._concept_owner()
    basic = owner.basic_percepts
    live = torch.ones(1, dtype=torch.bool)
    point = addressed_points(model, words[:1], model.where_registry.encode('motor', torch.tensor([0])))
    state = state.advance(state.symbols, state.point(point, ~live)[:, None], live)
    canvas = open_canvas(1, 16, words.size(-1), words, model.where_registry, intensity=True)
    native = {}
    bank, norms, orders = basis(owner, owner.similarity_codebook.lookup_rows(
        torch.arange(owner.nVectors), streams=True), vocabulary(owner, words), native_rows=native)
    table = receptors(owner, canvas[2][0], native, model.where_registry, intensity=True)
    reading = bank, torch.stack((norms, orders), 1), table
    canvas = canvas[0], torch.nn.functional.pad(canvas[1], (0, 1)), *canvas[2:]
    buffer, _, _ = drive(model, state, tree, canvas, reading=reading)
    canvas = buffer.painted
    ids, poles = perceive(canvas, table)
    active = ids[poles > 0].tolist()
    assert len(active) == 2 and active[0] == native[int(seats[0])]
    assert active[1] in basic.place_rows and not basic.one_modality(active)
    assert model.where_registry.is_motor(canvas[2][0, 0])
    assert owner.motor_columns(ids, poles, seats[:1]).any()
    buffer = buffer._replace(unit=live.long(), percepts=live.long()[:, None], activity=live.float()[:, None])
    cleared = Attends._reset_lane_buffer(buffer, live).painted
    assert torch.equal(cleared[2], canvas[2])
    assert not perceive(cleared, table)[1].any()


def test_native_min_dimension_returns_values_and_first_indices():
    import numpy as np
    from NativeScan import _lower
    distance = torch.tensor([[1., .25, .25], [0., 1., 2.]])
    expected = torch.ops.aten.min.dim(distance, 1)
    try:
        import mlx.core as mx
    except ImportError:
        # Exercise the same reduction on hosts without the Apple runtime.
        values, indices = _lower(np, 'min', (distance.numpy(), 1), {}, None, None)
    else:
        with mx.stream(mx.cpu):
            values, indices = _lower(mx, 'min', (mx.array(distance.numpy()), 1), {}, None, None)
            values, indices = np.array(values), np.array(indices)
    torch.testing.assert_close(torch.from_numpy(values), expected[0], rtol=0, atol=0)
    torch.testing.assert_close(torch.from_numpy(indices), expected[1], rtol=0, atol=0)

def test_only_sensorimotor_boundary_demultiplexes():
    import inspect
    from pathlib import Path
    import AttentionRF
    import LocalLearning
    import Salience
    assert not Path(GraphPump.__file__).with_name('MotorDescent.py').exists()
    for fn in (AttentionRF, LocalLearning.LocalTrainingStep.teach_summit, GraphPump.intent,
               GraphPump.concentrate, GraphPump.issue, GraphPump.unroll, Salience.route):
        source = inspect.getsource(fn)
        assert not any(term in source for term in ('when_start', 'WHERE_WIRES', 'WHEN_WIRES', '.addresses('))


@torch.no_grad()
def test_dimmed_noisy_words_keep_their_identity(clause):
    from FieldReverse import spelling
    from MotorCortex import decode, match_points, motor_field, vocabulary
    from test_item17_places import nominate
    model, _, words, *_ = clause
    nominate(model, ('self', 'cat', 'e', 's', 't'))
    owner = model._concept_owner()
    bank = vocabulary(owner, words)
    native = {spelling(owner.basic_percepts, r): r for r in owner._concept_allocator.brought}
    wanted = torch.tensor([native[key] for key in (b'Felix', b'self', b'cat')])
    letters = torch.tensor([native[key] for key in (b'e', b's', b't')])
    partial = .15 * bank[wanted] + .003 * bank[letters]
    assert torch.equal(match_points(partial, bank), wanted)
    canvas = open_canvas(1, 3, bank.size(1), bank, model.where_registry)
    field = motor_field(model, (partial[None], torch.ones_like(canvas[1]), canvas[2], torch.tensor([3])))
    activity = decode(owner, field)
    assert torch.equal(activity[:, 0].argmax(0), wanted)
    assert not activity[letters].any()


@torch.no_grad()
def test_upper_request_resolves_separate_dorsal_and_content_rows(clause):
    from MotorCortex import reconstruct
    model, _, words, *_ = clause
    owner = model._concept_owner()
    grid = model.where_registry
    canvas = open_canvas(1, 4, words.size(1), words, grid)
    # One upper concept has two responding constituents. The louder
    # place supplies no content and the word has no place of its own.
    forms = torch.stack((words[0], torch.zeros_like(words[0])))
    wires = grid.encode('motor', torch.tensor([0, 1]))
    wires[0].zero_()
    named = torch.tensor([True, False])
    walk = NS(owner=owner, motor_basis=forms, receivers=(forms, wires, named, ~named))
    intent = NS(focus=words[1:2, None], where=None, pressure=torch.ones(1),
                gain=torch.ones(1), query=None, displacement=None)
    tick = NS(reader=NS(model=model, _walk_state=walk), motor=NS(intent=intent),
              buffer=NS(painted=canvas))
    down = torch.zeros(2, 1, 1, 2)
    down[:, 0, 0, 0] = torch.tensor([.7, .9])
    world = torch.zeros_like(down)
    def receive():
        return reconstruct(tick, world, down, torch.tensor([[2]]), torch.tensor([[True]]))
    sensory, strokes = receive()
    assert not sensory.any() and strokes.valid.all()
    torch.testing.assert_close(strokes.values[0, 0], words[0])
    torch.testing.assert_close(strokes.where[0, 0], wires[1])
    wires[1] = grid.encode('text', torch.tensor([0]))[0]
    sensory, strokes = receive()
    assert not strokes.valid.any()
    torch.testing.assert_close(sensory, down)


@torch.no_grad()
def test_both_cortices_resolve_promoted_dorsal_edges(clause):
    from MotorCortex import receivers, reconstruct
    from Salience import event_band_asked, event_codes
    from architecture import WHERE_WIRES
    model, _, words, *_ = clause
    owner = model._concept_owner()
    sigma, basic = owner.order_zero, owner.basic_percepts
    reg = model.where_registry
    grid = torch.cat([reg.encode(name, torch.tensor([1])) for name in ('text', 'motor')])
    ids = [basic.reserve_place(w, 1 - w) for w in grid]
    # Identical content in both concepts, with location supplied only by
    # the first Pi. The competing negative edge must not choose a place.
    bank = words.new_zeros(owner.nVectors, words.size(1))
    seats = torch.arange(sigma.rf_start, sigma.rf_start + 2)
    bank[seats] = words[0]
    address(owner, bank).zero_()
    sigma.rf_live[:2] = True
    sigma.rf_indices[:2, :2] = torch.tensor([ids, ids[::-1]])
    sigma.rf_weights[:2, :2] = torch.tensor([[.6, -.9], [.6, -.9]])
    chart = receivers(owner, bank)
    torch.testing.assert_close(chart[1][seats], grid)
    down = words.new_zeros(owner.nVectors, 2, 2)
    down[seats, torch.arange(2), 0] = 1.
    for codes in (None, event_codes(owner, chart[1])):
        band = event_band_asked(owner, down, codes=codes)
        torch.testing.assert_close(band[:, :WHERE_WIRES, 0], grid)
    walk = NS(owner=owner, motor_basis=bank, receivers=chart)
    intent = NS(focus=words[:2, None], where=None, pressure=torch.ones(2),
                gain=torch.ones(2), query=None, displacement=None)
    tick = NS(reader=NS(model=model, _walk_state=walk), motor=NS(intent=intent),
              buffer=NS(painted=open_canvas(2, 4, words.size(1), words, reg)))
    world, strokes = reconstruct(tick, torch.zeros_like(down[:, :, None]), down[:, :, None],
                                 torch.full((2, 1), sigma.nOutput), torch.ones(2, 1, dtype=torch.bool))
    assert world[:, 0].any() and not world[:, 1].any()
    assert strokes.valid.tolist() == [[False], [True]]
    torch.testing.assert_close(strokes.where[:, 0], grid)


@torch.no_grad()
def test_weak_motor_requests_keep_their_stamped_column(clause):
    from Salience import illuminate_motor
    model, _, words, *_ = clause
    registry = model.where_registry
    stamps = registry.motor_grid(16, intensity=True).to(words.device)
    count = registry.motor_text_count(16, intensity=True)
    grid = stamps.expand(count, -1, -1)
    mask = (torch.arange(16, device=words.device) < count).expand(count, -1)
    for strength in (1., .8, .25):
        distance, column = illuminate_motor(grid, stamps[:count] * strength, mask)
        assert torch.equal(column, torch.arange(count, device=words.device))
        if strength == 1.:
            assert not distance.any()


@torch.no_grad()
def test_motor_modality_partition_isolates_text_and_spatial(clause):
    from ImagePercepts import perceive_level
    from MotorCortex import modality_mask, motor_field, vocabulary, write
    from Output import single_output
    from Proprioception import MotorJunctions
    from Salience import illuminate_motor
    model, seats, words, *_ = clause
    owner = model._concept_owner()
    reg = model.where_registry
    word = next(r for r, seat in owner._concept_allocator.brought.items() if seat == seats[0])
    level = perceive_level(owner, .75)
    bank = vocabulary(owner, words)
    canvas = open_canvas(1, 16, bank.size(1), bank, reg, intensity=True)
    text_cols = reg.motor_text_count(16, intensity=True)
    assert 0 < text_cols < 16
    slot_spatial = torch.arange(16, device=bank.device) >= text_cols

    # Scale invariance: an attenuated Slot 0 vector snaps to Slot 0, never Slot 7.
    attenuated_where = 0.5 * canvas[2][0, 0]
    _, scaled_at = illuminate_motor(canvas[2], attenuated_where[None])
    assert int(scaled_at[0]) == 0

    # Modality isolation: a text stroke carrying a spatial address writes
    # strictly into the motor text partition when masked by its modality.
    text_mask = modality_mask(slot_spatial, torch.tensor([False], device=bank.device))
    text_j = MotorJunctions(bank[word][None], torch.ones(1, 1, device=bank.device),
                            canvas[2][0, text_cols][None], torch.ones(1, device=bank.device))
    canvas, _ = write(canvas, text_j, mask=text_mask)
    assert (canvas[1][0, :text_cols, 0] > 0).any()
    assert not (canvas[1][0, text_cols:, 0] > 0).any()
    assert single_output(model, NS(grammar_trace=()), motor_field(model, canvas)).texts[-1].endswith('Felix')

    # Intensity stroke writes strictly into the spatial/intensity partition
    # and never overwrites text slots.
    before_text = canvas[1][0, :text_cols].clone()
    spatial_mask = modality_mask(slot_spatial, torch.tensor([True], device=bank.device))
    spatial_j = MotorJunctions(bank[level][None], torch.ones(1, 1, device=bank.device),
                               canvas[2][0, text_cols][None], torch.ones(1, device=bank.device))
    canvas, _ = write(canvas, spatial_j, mask=spatial_mask)
    torch.testing.assert_close(canvas[1][0, :text_cols], before_text)
    assert (canvas[1][0, text_cols:, 0] > 0).any()
